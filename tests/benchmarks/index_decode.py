"""Compare IndexTTS cold loading or CUDA graph decoding in the installed engine environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from momo_tts.core.hardware import host_path, select_gpu
from momo_tts.core.runtime import manager_state
from momo_tts.core.storage import installation_environment, operation_lock

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve()


def launch(args):
    state = Path.home() / ".local/share/momo-index"
    env = installation_environment(Path.home() / ".config/momo-index/service.env")
    data = Path(env.get("MOMO_TTS_DATA") or env["MOMO_INDEX_DATA"])
    upstream = Path(env.get("MOMO_TTS_UPSTREAM") or state / "upstream")
    card = select_gpu(env["CUDA_VISIBLE_DEVICES"])
    child = dict(os.environ, **env)
    child.update(
        PYTHONPATH=os.pathsep.join((str(ROOT / "src"), str(upstream))),
        PYTHONPYCACHEPREFIX=str(data / "cache/pyc"),
        PATH=host_path(),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    with operation_lock(manager_state() / f"gpu-{card['uuid']}.lock"):
        if (card.get("free_mib") or 0) < 6144:
            raise SystemExit("Run on an idle, supported GPU with at least 6 GiB free.")
        command = [str(data / "venv/bin/python"), "-P", str(HERE), *sys.argv[1:], "--worker"]
        if not args.startup:
            subprocess.run(command, check=True, cwd=data, env=child)
            return

        # Alternate order across consecutive seeds so the first process does
        # not always pay for filling OS page caches. Keep private digests local.
        results = {}
        order = ("stock", "installed") if args.seed % 2 else ("installed", "stock")
        for mode in order:
            result = subprocess.run(
                [*command, "--loader", mode], check=True, cwd=data, env=child, stdout=subprocess.PIPE
            )
            results[mode] = json.loads(result.stdout.splitlines()[-1])
        left, right = results["stock"], results["installed"]
        for key in ("tensors", "pcm"):
            if left.pop(key) != right.pop(key):
                raise RuntimeError(f"IndexTTS startup changed {key}")
        print(json.dumps({"exact": True, "order": order, **results}))


def load_voice(loader):
    import resource

    import torch

    from momo_tts.engines.index_tts import pretrained
    from momo_tts.engines.index_tts.worker import load_engine

    if loader == "stock":
        from indextts.infer_v2_5 import IndexTTS2

        with patch.object(pretrained, "constructor", return_value=IndexTTS2):
            render = load_engine()
    elif loader == "installed":
        # An unknown revision deliberately uses stock loading. Don't report
        # an accelerated comparison if the optimization wasn't exercised.
        with patch.object(pretrained, "_restore", wraps=pretrained._restore) as load:
            render = load_engine()
            load.assert_called_once()
    else:
        return load_engine(), {}
    torch.cuda.synchronize()
    return render, {
        "ready_seconds": time.perf_counter() - started,
        "peak_process_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }


def check_vocoder(device):
    import torch

    from momo_tts.engines.index_tts.acoustics import _headroom

    # One independent scale per phrase, identical values for quiet inputs.
    batch = torch.tensor([[[0, 0.5, -0.33]], [[1.8, -0.72, 0.0]]], device=device)
    bounded = _headroom(None, (), batch)
    assert torch.equal(bounded[0], batch[0])
    torch.testing.assert_close(bounded[1], batch[1] / 2)


def compare(args):
    import random

    import numpy as np
    import torch
    from indextts.gpt.model_v2 import GPT2InferenceModel

    from momo_tts.audio.phrases import speakable
    from momo_tts.contracts.speech import Intent
    from momo_tts.engines.index_tts import flow, semantic
    from momo_tts.engines.index_tts.delivery import controls

    cases = json.loads(HERE.with_name("sentences.json").read_text())
    clips = [Path(args.reference), Path(args.second or args.reference)]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    render, startup = load_voice(args.loader)
    model = render.__wrapped__.__self__
    network = model.gpt
    fast = network.inference_model
    if not isinstance(fast, semantic.DialogueDecoder):
        raise RuntimeError("Graph not enabled. Verify free VRAM, BF16 and the pinned model revision.")

    def measure(model, case, ref, target):
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        network.inference_model = model
        options = controls(Intent(**case.get("intent", {})), case["language"])
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        render(
            spk_audio_prompt=str(ref),
            lang=case["language"],
            text=speakable(case["text"], case.get("pronunciations", {})),
            output_path=str(target),
            **options,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        with wave.open(str(target)) as stream:
            audio = stream.readframes(stream.getnframes())
            duration = stream.getnframes() / stream.getframerate()
        assert audio and any(audio)
        peak = int(np.abs(np.frombuffer(audio, dtype="<i2").astype(np.int32)).max())
        return audio, {
            "peak_s16": peak,
            "seconds": elapsed,
            "duration": duration,
            "rtf": elapsed / duration,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        }

    if args.startup:
        tensors = {}
        for source in (network.named_parameters(), network.named_buffers()):
            for name, value in source:
                data = value.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
                tensors[name] = hashlib.sha256(data).hexdigest()
        pcm = []
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "output.wav"
            for i, case in enumerate(cases):
                audio, _ = measure(fast, case, clips[i % 2], out)
                pcm.append(hashlib.sha256(audio).hexdigest())
        return {
            **startup,
            "tensors": tensors,
            "pcm": pcm,
            "num_tensors": len(tensors),
            "num_clips": len(pcm),
        }

    check_vocoder("cuda")
    if args.flow:
        step = model.s2mel.models["cfm"].decoder.estimator
        if not isinstance(step, flow.FlowStep):
            raise RuntimeError("Install the pinned IndexTTS release before testing its acoustic decoder.")
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "output.wav"
            rows = []
            for i, case in enumerate(cases):
                ref = clips[i % 2]
                # Do not charge either variant for switching reference or building the semantic graph.
                step.enabled = False
                measure(fast, cases[0], ref, out)
                pair = {}
                for mode in ("stock", "graph") if i % 2 else ("graph", "stock"):
                    previous = step.owner
                    step.enabled = mode == "graph"
                    pair[mode] = measure(fast, case, ref, out)
                    if mode == "graph":
                        assert step.enabled and step.owner is not previous, "Flow graph did not run"
                    assert step.inputs is None and step.output is None and not step.active
                assert pair["stock"][0] == pair["graph"][0], f"Acoustic PCM mismatch for case {i}"
                rows.append({name: result[1] for name, result in pair.items()})

            step.enabled = False
            expected = measure(fast, cases[0], clips[0], out)[0]
            step.enabled = True
            with patch.object(flow, "MAX_FRAMES", 1):
                assert measure(fast, cases[0], clips[0], out)[0] == expected
            with patch.object(flow, "MIN_FREE", 2**60):
                assert measure(fast, cases[0], clips[0], out)[0] == expected
            with patch.object(step, "capture", side_effect=RuntimeError("test")):
                assert measure(fast, cases[0], clips[0], out)[0] == expected
                assert not step.enabled and step.owner is None
        return {
            "equal_pcm": len(rows),
            "flow_fallback": True,
            "median_seconds": {
                name: statistics.median(row[name]["seconds"] for row in rows) for name in ("stock", "graph")
            },
            "samples": rows,
        }

    ordinary = GPT2InferenceModel(
        fast.config,
        fast.transformer,
        fast.text_pos_embedding,
        fast.embeddings,
        fast.final_norm,
        fast.lm_head[1],
        kv_cache=True,
    ).eval()

    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "output.wav"
        first = measure(ordinary, cases[0], clips[0], out)[0]
        assert measure(fast, cases[0], clips[0], out)[0] == first
        assert fast.enabled and fast.step is not None and fast.step.graph is not None
        rows = []
        for i, case in enumerate(cases):
            ref = clips[i % 2]
            order = (ordinary, fast) if i % 2 else (fast, ordinary)
            # Prime the changed speaker equally for both decoder paths.
            if clips[0] != clips[1]:
                measure(ordinary, cases[0], ref, out)
            results = {model: measure(model, case, ref, out) for model in order}
            assert results[ordinary][0] == results[fast][0], f"PCM mismatch for case {i}"
            assert fast.enabled
            rows.append({"case": i, "ordinary": results[ordinary][1], "graph": results[fast][1]})

        # Force an early end to the captured region. Generation must continue
        # through the unchanged tuple KV path, even with left padding.
        original = measure(ordinary, cases[1], clips[0], out)[0]
        with patch.object(semantic, "CAPACITY", 72):
            fast.step = None
            assert measure(fast, cases[1], clips[0], out)[0] == original
            assert fast.enabled and fast.step.length == 72
        # Failure during initial capture must retry the same token unsampled.
        fast.step = None
        with patch.object(semantic.DecodeGraph, "_capture", side_effect=RuntimeError("test")):
            assert measure(fast, cases[1], clips[0], out)[0] == original
            assert not fast.enabled
    return {
        "equal_pcm": len(rows),
        "capacity_fallback": True,
        "capture_fallback": True,
        "median_seconds": {
            k: statistics.median(r[k]["seconds"] for r in rows) for k in ("ordinary", "graph")
        },
        "samples": rows,
    }


if __name__ == "__main__":
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--seed", type=int, default=1537)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--flow", action="store_true", help="Compare the same 25 acoustic steps with and without graph replay"
    )
    mode.add_argument("--startup", action="store_true", help="Check cold loading and PCM in separate workers")
    parser.add_argument("--loader", choices=["stock", "installed"], help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if not all(p.is_absolute() and p.is_file() for p in (options.reference, options.second) if p):
        parser.error("Use absolute paths to authorized reference recordings")
    if not options.worker:
        launch(options)
    else:
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            report = compare(options)
        print(json.dumps(report))
