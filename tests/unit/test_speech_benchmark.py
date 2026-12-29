"""Exercise the standalone benchmark without importing an inference runtime."""

import io
import json
import struct
import wave
from contextlib import nullcontext
from pathlib import Path
from runpy import run_path

import pytest

from momo_tts.contracts.speech import ReferenceUpload, SpeechRequest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
speech = run_path(str(BENCH / "speech.py"))


def test_tail_latencies_are_observed_samples():
    row = dict(first=0.15, total=0.45, duration=2, rtf=0.225, buffer_deficit=0, gap_ms=340)
    slow = dict(row, first=0.62, total=1.43, gap_ms=580)
    stalled = dict(row, first=4.1, total=4.9, gap_ms=2000)
    for rows in ([stalled, *([row] * 18), slow], [slow, stalled, *([row] * 18)]):
        summary = speech["summarize"](rows)
        assert summary["count"] == 20
        assert summary["first"] == row["first"]
        assert summary["total"] == row["total"]
        assert summary["first_p95"] == slow["first"]
        assert summary["total_p95"] == slow["total"]
        assert summary["gap_ms_p95"] == slow["gap_ms"]
    assert speech["summarize"]([row])["first_p95"] == row["first"]


def test_benchmark_sends_transcript_only_when_used(tmp_path):
    prompt = tmp_path / "unread.txt"
    index = speech["reference"]("index", "AQI=", "ja", prompt)
    assert "transcript" not in index
    assert ReferenceUpload(**index).language == "ja"
    words = "おかえり。また会えたね。"
    prompt.write_text(words, encoding="utf-8")
    gpt = speech["reference"]("gpt", "AQI=", "ja", prompt)
    assert ReferenceUpload(**gpt).transcript == words
    assert "transcript" not in speech["reference"]("gpt", "AQI=", "ja", None)


@pytest.mark.parametrize("rate", [16000, 22050, 32000, 48000])
def test_benchmark_only_counts_internal_gaps(rate):
    block = rate // 100
    quiet = b"\x04\x00" * block
    sound = b"\x49\xff" * block
    signal = quiet * 85 + sound + quiet * 44 + sound + quiet * 4 + sound + quiet * 140
    assert speech["gap_ms"](signal, rate) == round(44 * block * 1000 / rate)
    assert speech["gap_ms"](quiet + sound + quiet, rate) == 0
    assert speech["gap_ms"](sound * 4 + sound[:62], rate) == 0


@pytest.mark.parametrize("suite", ["dialogue", "performance", "reactions", "voice-quality"])
def test_dialogue_benchmark_examples_follow_public_schema(suite):
    examples = json.loads((BENCH / f"{suite}.json").read_text(encoding="utf-8"))
    rows = [
        SpeechRequest(
            request_id="ec62f83a-6097-4c46-8a04-acfb33543648",
            reference_id="clip",
            **case,
        )
        for case in examples
    ]
    assert {row.language for row in rows} == {"zh", "ja", "en"}
    assert {row.intent.delivery for row in rows} == {"neutral", "comfort", "bright", "quiet"}


def test_performance_benchmark_compares_one_line_and_repeats_it_after_switching_languages():
    examples = json.loads((BENCH / "performance.json").read_text(encoding="utf-8"))
    assert len(examples) == 13
    opening = examples[:4]
    assert [case["intent"]["mood"] for case in opening] == ["neutral", "bright", "quiet", "comfort"]
    assert all(case["language"] == "ja" and case["text"] == opening[0]["text"] for case in opening)
    assert examples[-1] == opening[0]
    assert {case["language"] for case in examples[4:-1]} == {"ja", "zh", "en"}


def _measure(samples, path):
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    response = io.BytesIO(pcm)
    response.headers = {"X-Sample-Rate": "32000"}

    class Client:
        def request(self, *_args):
            return nullcontext(response)

    return speech["measure"](Client(), "/v1/speech", {}, path)


@pytest.mark.parametrize("level", [0, -26, 26, -104, 104])
def test_near_silence_is_not_a_fast_success(level, tmp_path):
    saved = tmp_path / "failed.wav"
    with pytest.raises(ValueError, match="noise floor"):
        _measure([0, level, -level, 0] * 3200, saved)
    with wave.open(str(saved), "rb") as sample:
        assert sample.getnframes() == 12800
        assert sample.readframes(4) == struct.pack("<4h", 0, level, -level, 0)


@pytest.mark.parametrize("level", [-32768, -105, 105, 32767])
def test_benchmark_accepts_quiet_speech_across_reads(level):
    result = _measure([0] * 8192 + [level] * 330, None)
    assert result["duration"] == 8522 / 32000
    assert result["gap_ms"] == 0
