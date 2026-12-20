"""Compare real IndexTTS decoding with and without CUDA graph replay, using the installed environment."""

from __future__ import annotations

import argparse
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


def launch():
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
        subprocess.run(
            [str(data / "venv/bin/python"), "-P", str(HERE), *sys.argv[1:], "--worker"],
            check=True,
            cwd=data,
            env=child,
        )


def compare(args):
    import random

    import numpy as np
    import torch
    from indextts.gpt.model_v2 import GPT2InferenceModel

    from momo_tts.audio.phrases import speakable
    from momo_tts.contracts.speech import Intent
    from momo_tts.engines.index_tts import semantic
    from momo_tts.engines.index_tts.delivery import controls
    from momo_tts.engines.index_tts.worker import load_engine

    cases = json.loads(HERE.with_name("sentences.json").read_text())
    clips = [Path(args.reference), Path(args.second or args.reference)]
    render = load_engine()
    network = render.__wrapped__.__self__.gpt
    fast = network.inference_model
    if not isinstance(fast, semantic.DialogueDecoder):
        raise RuntimeError("Graph not enabled. Verify free VRAM, BF16 and the pinned model revision.")
    ordinary = GPT2InferenceModel(
        fast.config,
        fast.transformer,
        fast.text_pos_embedding,
        fast.embeddings,
        fast.final_norm,
        fast.lm_head[1],
        kv_cache=True,
    ).eval()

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
        return audio, {
            "seconds": elapsed,
            "duration": duration,
            "rtf": elapsed / duration,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--seed", type=int, default=1537)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if not all(p.is_absolute() and p.is_file() for p in (options.reference, options.second) if p):
        parser.error("Use absolute paths to authorized reference recordings")
    if not options.worker:
        launch()
    else:
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            report = compare(options)
        print(json.dumps(report))
