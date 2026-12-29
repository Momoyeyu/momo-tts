"""Check the optional, offline comparison separately from both workers."""

import json
import subprocess
import sys
import wave
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from momo_tts.audio.voicing import smooth

PROGRAM = Path(__file__).resolve().parents[1] / "benchmarks" / "phonation.py"


def write(path, samples, rate=32000):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(samples.astype("<i2").tobytes())


@pytest.mark.parametrize("kind", ["clean", "modulated", "quiet", "noise"])
def test_local_review_tool_includes_audio_and_does_not_discard_silence(tmp_path, kind):
    pytest.importorskip("parselmouth")
    compare = run_path(str(PROGRAM))["compare"]
    rate = 32000
    t = np.arange(rate) / rate
    samples = {
        "clean": 10000 * np.sin(2 * np.pi * 250 * t),
        "modulated": (10000 + 5200 * np.sin(2 * np.pi * 60 * t)) * np.sin(2 * np.pi * 250 * t),
        "quiet": np.zeros(rate, dtype="<i2"),
        "noise": np.random.default_rng(5290).normal(0, 1500, rate),
    }[kind].astype("<i2")
    left, right = tmp_path / "before", tmp_path / "after"
    for directory, signal in [(left, samples), (right, smooth(samples, rate))]:
        directory.mkdir()
        write(directory / "case.wav", signal, rate)
    report = compare(left, right)
    assert len(report["review"]) == 1
    assert report["summary"]["after"]["silent_files"] == (kind == "quiet")
    if kind == "quiet":
        assert report["summary"]["unscored"] == ["case.wav"]
        assert report["summary"]["after"]["flagged_percent"] is None
    if kind == "clean":
        assert report["review"][0]["change_ms"] == 0
        assert report["summary"]["unscored"] == []
    if kind == "modulated":
        assert report["summary"]["after"]["median_hnr_db"] > report["summary"]["before"]["median_hnr_db"]
    (right / "case.wav").rename(right / "other.wav")
    with pytest.raises(ValueError, match="same WAV"):
        compare(left, right)


def test_report_retains_silent_cases_excludes_both_sides_and_fails_the_command(tmp_path):
    pytest.importorskip("parselmouth")
    before, after = tmp_path / "before", tmp_path / "after"
    note = 4000 * np.sin(2 * np.pi * 250 * np.arange(32000) / 32000)
    for directory in (before, after):
        directory.mkdir()
        write(directory / "clean.wav", note)
    write(before / "lost.wav", note)
    write(after / "lost.wav", np.zeros(32000))
    result = subprocess.run(
        [sys.executable, str(PROGRAM), str(before), str(after)],
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 1, result.stderr
    data = json.loads(result.stdout)
    assert [r["file"] for r in data["review"]] == ["lost.wav", "clean.wav"]
    assert data["review"][0]["change_ms"] is None
    summary = data["summary"]
    assert summary["unscored"] == ["lost.wav"]
    assert summary["before"]["pairs"] == summary["after"]["pairs"] == 1
    assert summary["before"]["voiced_ms"] == summary["after"]["voiced_ms"]
    assert summary["before"]["silent_files"] == 0 and summary["after"]["silent_files"] == 1


@pytest.mark.parametrize("defect", ["truncated", "stereo", "empty", "rate"])
def test_invalid_input_is_never_counted_as_clean_speech(tmp_path, defect):
    pytest.importorskip("parselmouth")
    path = tmp_path / "corrupt.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((2 if defect == "stereo" else 1, 2, 4000 if defect == "rate" else 32000, 0, "NONE", ""))
        if defect != "empty":
            out.writeframes(bytes(16000))
    if defect == "truncated":
        path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(ValueError, match="corrupt.wav"):
        run_path(str(PROGRAM))["measure"](path)
