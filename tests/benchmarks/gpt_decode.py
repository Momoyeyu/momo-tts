"""Measure the installed, serialized GPT-SoVITS v2 streaming path, without saving audio."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import uuid
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from momo_tts.core.hardware import host_path, select_gpu
from momo_tts.core.runtime import manager_state
from momo_tts.core.storage import installation_environment, operation_lock

HERE = Path(__file__).resolve()


def launch():
    config = installation_environment(Path.home() / ".config/momo-gpt/service.env")
    data = Path(config["MOMO_TTS_DATA"])
    card = select_gpu(config["CUDA_VISIBLE_DEVICES"])
    env = dict(os.environ, **config)
    env.update(
        PYTHONPATH=str(HERE.parents[2] / "src"),
        PYTHONPYCACHEPREFIX=str(data / "cache/pyc"),
        PATH=host_path(),
        MOMO_TTS_UPSTREAM=config.get(
            "MOMO_TTS_UPSTREAM", str(Path.home() / ".local/share/momo-tts-gpt/upstream")
        ),
        MOMO_TTS_WORKER_PORT="benchmark",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
    )
    with operation_lock(manager_state() / f"gpu-{card['uuid']}.lock"):
        if (card.get("free_mib") or 0) < 3072:
            raise SystemExit("Wait for an idle device with at least 3 GiB free.")
        subprocess.run(
            [str(data / "venv/bin/python"), "-P", str(HERE), *sys.argv[1:], "--worker"],
            cwd=data,
            env=env,
            check=True,
        )


def compare(args):
    import numpy as np
    import torch

    from momo_tts.audio.phrases import speakable
    from momo_tts.audio.reference import Voice, transcript_language
    from momo_tts.contracts.speech import SpeechRequest
    from momo_tts.engines.gpt_sovits import delivery, runtime, stream_decode

    started = time.perf_counter()
    pipeline = runtime.load_upstream().__globals__["tts_pipeline"]
    model = pipeline.t2s_model.model
    graph = model.t2s_transformer
    if not isinstance(graph, stream_decode.StreamDecoder) or not graph.enabled:
        raise RuntimeError("CUDA graph is unavailable for the installed model or device.")
    ordinary = graph.original
    warmup = time.perf_counter() - started
    cases = json.loads(HERE.with_name("sentences.json").read_text())
    voices = [(args.reference, args.transcript)]
    if args.second:
        voices.append((args.second, args.second_transcript))

    def render(decoder, case, speaker):
        filename, words = speaker
        prompt = words.read_text(encoding="utf-8").strip()
        voice = Voice(filename.read_bytes(), prompt, transcript_language(prompt, "auto"))
        model.t2s_transformer = decoder
        query = SpeechRequest(request_id=uuid.uuid4(), reference_id="test", **case)
        text = speakable(query.text, query.pronunciations)
        pcm = []
        first = 0
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for part in delivery.segments(text, query.language):
            req = delivery.payload(query, voice, part)
            del req["ref_audio"], req["ref_audio_name"]
            req.update(
                seed=args.seed,
                ref_audio_path=str(filename),
                streaming_mode=True,
                return_fragment=False,
                fixed_length_chunk=False,
            )
            for hz, chunk in pipeline.run(req):
                assert hz == 32000
                if not first and np.any(chunk):
                    first = time.perf_counter() - t
                pcm.append(chunk)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t
        if not first:
            raise RuntimeError("No audible 32 kHz output")
        audio = np.concatenate(pcm)
        seconds = len(audio) / 32000
        return audio, {
            "first": first,
            "seconds": elapsed,
            "duration": seconds,
            "rtf": elapsed / seconds,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        }

    # Prime the frontend for each language. In particular, loading dictionaries
    # must not skew either side of a hot decode comparison.
    for case in {case["language"]: case for case in cases}.values():
        render(ordinary, case, voices[0])
    render(graph, cases[0], voices[0])
    rows = []
    for i, case in enumerate(cases):
        speaker = voices[i % len(voices)]
        if len(voices) > 1:
            render(ordinary, cases[0], speaker)
        order = (ordinary, graph) if i % 2 else (graph, ordinary)
        steps = graph.steps
        results = {dec: render(dec, case, speaker) for dec in order}
        assert graph.enabled and graph.steps > steps
        assert np.array_equal(results[ordinary][0], results[graph][0]), f"PCM mismatch in case {i}"
        rows.append(
            {
                "case": i,
                "ordinary": results[ordinary][1],
                "graph": results[graph][1],
                "tokens": graph.steps - steps,
            }
        )

    # Guard the fallback boundary after a prefix of real cached tokens.
    reference = render(ordinary, cases[0], voices[0])[0]
    render(graph, cases[0], voices[0])
    assert graph.length > 4
    with patch.object(stream_decode, "CAPACITY", graph.length - 2):
        assert np.array_equal(render(graph, cases[0], voices[0])[0], reference)
        assert graph.length == stream_decode.CAPACITY
    # A failure after partial KV writes must replay precisely the same token.
    with patch.object(graph.layers[-1], "step", side_effect=RuntimeError("simulated failure")):
        assert np.array_equal(render(graph, cases[0], voices[0])[0], reference)
        assert not graph.enabled
    with patch.object(stream_decode.Layer, "capture", side_effect=RuntimeError("simulated capture")):
        test = stream_decode.StreamDecoder(ordinary)
        test.prepare()
        assert not test.enabled
        assert np.array_equal(render(test, cases[0], voices[0])[0], reference)
    return {
        "load_seconds": warmup,
        "equal_pcm": len(rows),
        "capacity_fallback": True,
        "runtime_fallback": True,
        "capture_fallback": True,
        "median": {
            k: {
                metric: statistics.median(row[k][metric] for row in rows)
                for metric in ("first", "seconds", "rtf", "peak_allocated_mib")
            }
            for k in ("ordinary", "graph")
        },
        "samples": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--transcript", required=True, type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--second-transcript", type=Path)
    parser.add_argument("--seed", type=int, default=1537)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if bool(options.second) != bool(options.second_transcript):
        parser.error("Supply --second with --second-transcript")
    for path in (options.reference, options.transcript, options.second, options.second_transcript):
        if path and not (path.is_absolute() and path.is_file()):
            parser.error("Use absolute paths to authorized reference recordings and transcripts")
    if options.worker:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            report = compare(options)
        print(json.dumps(report))
    else:
        launch()
