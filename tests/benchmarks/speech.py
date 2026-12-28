"""Opt-in GPU benchmark using operator-supplied recordings. No fixture voice or customer data.

Run on an idle inference host. See docs/testing.md. This never logs the input,
audio, credentials or request identifiers. Any saved files are private by default.
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import os
import re
import statistics
import struct
import subprocess
import threading
import time
import wave
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4


def memory():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            timeout=2,
            check=True,
            capture_output=True,
            text=True,
        )
        return [int(line) for line in result.stdout.splitlines()]
    except (ValueError, OSError, subprocess.SubprocessError):
        return []


class Service:
    def __init__(self, base, key):
        self.target = urlsplit(base.rstrip("/"))
        if self.target.username or self.target.password or self.target.query or self.target.fragment:
            raise ValueError("Expected only a scheme, host and service path")
        if self.target.scheme != "https" and not (
            self.target.scheme == "http" and self.target.hostname in {"127.0.0.1", "localhost", "::1"}
        ):
            raise ValueError("Run locally on loopback or use HTTPS")
        self.headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}

    @contextmanager
    def request(self, method, suffix, payload=None):
        protocol = (
            http.client.HTTPSConnection if self.target.scheme == "https" else http.client.HTTPConnection
        )
        conn = protocol(self.target.hostname, self.target.port, timeout=190)
        try:
            body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
            conn.request(method, self.target.path + suffix, body, self.headers)
            response = conn.getresponse()
            if not 200 <= response.status < 300:
                raise RuntimeError(f"Service returned HTTP {response.status}")
            yield response
        finally:
            conn.close()

    def json(self, method, path, data=None):
        with self.request(method, path, data) as response:
            return json.loads(response.read() or b"{}")

    @contextmanager
    def lease(self):
        sid = str(uuid4())
        path = "/v1/sessions/" + sid
        stop = threading.Event()
        self.json("PUT", path)

        def renew():
            while not stop.wait(10):
                self.json("PUT", path)

        heartbeat = threading.Thread(target=renew, daemon=True)
        heartbeat.start()
        try:
            yield sid
        finally:
            stop.set()
            heartbeat.join(timeout=3)
            self.json("DELETE", path)


def read_wav(response):
    header = response.read(12)
    if header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise ValueError("Expected WAV")
    sr = None
    for _ in range(64):
        kind, size = struct.unpack("<4sI", response.read(8))
        if kind == b"data" and sr:
            return sr
        if size > 65536:
            break
        data = response.read(size + size % 2)
        if kind == b"fmt ":
            codec, channels, sr, _, _, bits = struct.unpack_from("<HHIIHH", data)
            if (codec, channels, bits) != (1, 1, 16):
                break
    raise ValueError("Invalid WAV")


# Diagnostic threshold (~−50 dBFS), independent of the gateway's much lower
# trimming threshold. A gap excludes both the lead-in and the trailing silence.
_LOW = re.compile(rb"(?:[\x00-\x68]\x00|[\x98-\xff]\xff)+")


def gap_ms(pcm, rate):
    window = (rate // 100) * 2
    previous = None
    longest = 0
    for start in range(0, len(pcm) - window + 1, window):
        if not _LOW.fullmatch(pcm, start, start + window):
            if previous is not None:
                longest = max(longest, start - previous)
            previous = start + window
    return round(longest * 500 / rate)


def summarize(rows):
    summary = {"count": len(rows)}
    for field in ("first", "total", "duration", "rtf", "buffer_deficit", "gap_ms"):
        samples = sorted(row[field] for row in rows)
        summary[field] = statistics.median(samples)
        summary[field + "_p95"] = samples[math.ceil(len(samples) * 0.95) - 1]
    return summary


def reference(engine, audio, language, script):
    body = {"audio_base64": audio, "filename": "reference.wav", "language": language}
    if engine == "gpt" and script:
        body["transcript"] = script.read_text(encoding="utf-8").strip()
    return body


def measure(service, route, body, output):
    start = time.monotonic()
    pcm = bytearray()
    first = None
    lag = 0.0
    with service.request("POST", route, body) as response:
        sr = int(response.headers.get("X-Sample-Rate", 0)) or read_wav(response)
        if not 8000 <= sr <= 96000:
            raise ValueError("Invalid sample rate")
        while block := response.read1(16384):
            dt = time.monotonic() - start
            if len(pcm) + len(block) >= 2:
                if first is None:
                    first = dt
                lag = max(lag, dt - first - len(pcm) / (2 * sr))
            pcm.extend(block)
            if len(pcm) > 32 * 1024 * 1024:
                raise ValueError("Excess speech data")
    seconds = time.monotonic() - start
    if not pcm or len(pcm) % 2:
        raise ValueError("Missing, silent or truncated PCM")
    duration = len(pcm) / (2 * sr)
    if output:
        with output.open("xb") as file, wave.open(file, "wb") as wav:
            wav.setparams((1, 2, sr, 0, "NONE", "PCM"))
            wav.writeframes(pcm)
    # An HTTP success can contain only the decoder's noise floor. Preserve
    # the failed take for listening, but never count it as a fast response.
    if all(_LOW.fullmatch(pcm, i, i + 16384) for i in range(0, len(pcm), 16384)):
        raise ValueError("No samples above the benchmark noise floor")
    return {
        "first": first,
        "total": seconds,
        "duration": duration,
        "gap_ms": gap_ms(pcm, sr),
        "rtf": seconds / duration,
        "buffer_deficit": lag,
        "rate": sr,
    }


def baseline(engine, audio, text, language, transcript, ref_lang):
    if engine == "index":
        return "/v1/audio/speech", {
            "input": text,
            "language": language,
            "reference_audio": audio,
            "reference_name": "reference.wav",
        }
    return "/tts", {
        "text": text,
        "text_lang": language,
        "prompt_text": transcript,
        "prompt_lang": ref_lang,
        "ref_audio": audio,
        "ref_audio_name": "reference.wav",
        "media_type": "wav",
        "streaming_mode": True,
        "text_split_method": "cut5",
        "parallel_infer": True,
    }


def run(args):
    os.umask(0o077)
    out = args.output
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    audio = base64.b64encode(args.reference.read_bytes()).decode("ascii")
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("No sentences")
    client = Service(args.base, args.key_file.read_text().strip())
    caps = client.json("GET", "/v1/capabilities")
    if not caps["ready"]:
        raise RuntimeError("Publish an engine before measuring it")
    engine = caps["engine"]
    report = {"engine": engine, "resident_before": caps["resident"], "memory_before_mib": memory()}
    upload = reference(engine, audio, args.language, args.transcript)
    transcript = upload.get("transcript", "")
    registered = client.json("POST", "/v1/references", upload)
    handle = registered["reference_id"]
    rows = []
    try:
        with client.lease() as sid:
            t = time.monotonic()
            client.json("POST", "/v1/warmup", {"session_id": sid})
            report["warmup"] = time.monotonic() - t
            report["resident_mib"] = memory()
            print("Ready", engine, round(report["warmup"], 3), flush=True)
            # Prime language resources and kernels. Exclude this one request from A/B.
            sample = {
                "text": cases[0]["text"],
                "language": cases[0]["language"],
                "reference_id": handle,
                "request_id": str(uuid4()),
            }
            report["priming"] = measure(client, "/v1/speech", sample, None)
            with (out / "measurements.jsonl").open("x") as ledger:
                for rep in range(args.repeat):
                    for i, case in enumerate(cases):
                        variants = ["legacy", "v1"] if args.compare else ["v1"]
                        if (i + rep) % 2:
                            variants.reverse()
                        for variant in variants:
                            if variant == "v1":
                                route = "/v1/speech"
                                payload = {**case, "reference_id": handle, "request_id": str(uuid4())}
                            else:
                                route, payload = baseline(
                                    engine, audio, case["text"], case["language"], transcript, args.language
                                )
                            name = f"{variant}-{i:02}-{rep:02}"
                            try:
                                result = measure(
                                    client, route, payload, out / (name + ".wav") if args.save_audio else None
                                )
                                row = {
                                    "variant": variant,
                                    "case": i,
                                    "trial": rep,
                                    **result,
                                    "device_mib": memory(),
                                }
                            except (OSError, http.client.HTTPException, ValueError, RuntimeError) as err:
                                row = {
                                    "variant": variant,
                                    "case": i,
                                    "trial": rep,
                                    "error": type(err).__name__,
                                }
                            rows.append(row)
                            print(json.dumps(row), file=ledger, flush=True)
                            print(
                                name,
                                round(row.get("first", 0), 3),
                                round(row.get("rtf", 0), 3),
                                row.get("error", ""),
                                flush=True,
                            )
    finally:
        client.json("DELETE", "/v1/references/" + handle)
    released = time.monotonic()
    while time.monotonic() - released < 60:
        current = client.json("GET", "/v1/health")
        if not current["resident"] or current["sessions"]:
            break
        time.sleep(0.25)
    report["release_check_seconds"] = time.monotonic() - released
    report["resident_after"] = current["resident"]
    # A stopped listener can disappear a little before the CUDA context.
    # Report a separate settled sample. Do not attribute other GPU clients to TTS.
    if not current["sessions"] and not current["resident"]:
        time.sleep(3)
    report["memory_after_mib"] = memory()
    report["errors"] = sum("error" in row for row in rows)
    for v in ("legacy", "v1"):
        subset = [r for r in rows if r["variant"] == v and "error" not in r]
        if subset:
            report[v] = summarize(subset)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    if report["errors"]:
        raise SystemExit("Some requests failed. See the per-case results.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--transcript", type=Path)
    parser.add_argument("--language", choices=["zh", "ja", "en"], default="zh")
    parser.add_argument("--cases", type=Path, default=Path(__file__).with_name("sentences.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 21))
    parser.add_argument("--save-audio", action="store_true")
    run(parser.parse_args())
