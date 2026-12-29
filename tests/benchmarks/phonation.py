"""Compare the same set of local mono speech clips. This only prioritizes listening.

Use separate benchmark output directories. The optional Praat dependency belongs
in this offline tool, not in either worker, the gateway or the game.
"""

import argparse
import json
import math
import statistics
import wave
from pathlib import Path

import numpy as np


def _frames(x, size, hop):
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, size // 2), size)[::hop]


def _votes(flags, width):
    return np.convolve(flags.astype(int), np.ones(width), mode="same")


def _regions(flags):
    edges = np.flatnonzero(np.diff(np.r_[0, flags, 0]))
    return [(int(a * 5), int(b * 5)) for a, b in edges.reshape(-1, 2) if b - a >= 5]


def _modulation(samples, length):
    # Spectrum of the local RMS envelope over 68 ms, from ~29 to ~118 Hz.
    energy = _frames(samples * samples, 24, 8).mean(axis=1)
    envelope = _frames(np.sqrt(energy + 1e-10), 136, 10)[:length]
    bands = np.abs(np.fft.rfft(envelope * np.hanning(136)))
    return np.linalg.norm(bands[:, 2:9], axis=1) / np.maximum(1e-8, bands[:, 0])


def _voicing(samples, broad, local):
    power = np.abs(np.fft.rfft(_frames(samples, 512, 80) * np.hanning(512))) ** 2
    low = power[:, 2:49].sum(axis=1)
    vowel = (low > low.max() * 0.003) & (low > 0.45 * (power.sum(axis=1) + 1e-12))
    voiced = (local > 98) & (broad > 68) & vowel
    body = (_votes(voiced, 13) >= 7) & vowel & (_votes(vowel, 9) >= 7)
    return voiced, body


def _inspect(sound, call):
    if sound.get_total_duration() < 0.15 or sound.get_rms() < 0.0002:
        return None
    sound = sound.resample(16000, 40)
    sound.scale_peak(0.96)
    samples = sound.values[0]
    grid = np.arange(0, len(samples) + 1, 80) / 16000

    def pitch(track):
        return np.interp(grid, track.xs(), track.selected_array["frequency"], left=0, right=0)

    broad = pitch(
        sound.to_pitch_ac(
            time_step=0.005, pitch_floor=65, pitch_ceiling=750, octave_cost=0.018, octave_jump_cost=0.31
        )
    )
    cc = sound.to_pitch_cc(
        time_step=0.005, pitch_floor=95, pitch_ceiling=750, octave_cost=0.04, octave_jump_cost=0.5
    )
    local = pitch(cc)
    voiced, body = _voicing(samples, broad, local)
    if voiced.sum() < 4 or not body.any():
        return None

    harmonics = sound.to_harmonicity_cc(0.005, 95, 0.04, 2)
    hnr = np.interp(grid, harmonics.xs(), harmonics.values[0], left=-200, right=-200).clip(-6, 40)
    variation = _modulation(samples, len(grid))
    jump = (broad > 60) & ((broad < 0.68 * np.median(local[voiced])) | (broad < 0.67 * local))
    suspect = ((hnr < 8) & (variation > 0.095)) | ((hnr < 5) & jump) | ((hnr < 3.5) & (variation > 0.06))
    regions = _regions(body & (_votes(body & suspect, 7) >= 4))
    pulses = call([sound, cc], "To PointProcess (cc)")
    rap = call(pulses, "Get jitter (rap)", 0, 0, 1 / 750, 1 / 95, 1.3)
    return {
        "voiced_ms": int(body.sum() * 5),
        "flagged_ms": sum(end - start for start, end in regions),
        "regions_ms": regions,
        "hnr_db": round(float(np.median(hnr[body])), 2),
        "rap_percent": round(float(rap * 100), 3) if math.isfinite(rap) else None,
    }


def measure(path):
    import parselmouth
    from parselmouth.praat import call

    with wave.open(str(path)) as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError(f"Expected mono PCM16: {path.name}")
        rate = wav.getframerate()
        frames = wav.getnframes()
        if not 8000 <= rate <= 96000 or not 0 < frames <= 60 * rate:
            raise ValueError(f"Expected a speech clip up to 60 s: {path.name}")
        samples = np.frombuffer(wav.readframes(frames), dtype="<i2")
    if len(samples) != frames:
        raise ValueError(f"Incomplete audio: {path.name}")
    info = _inspect(parselmouth.Sound(samples.astype(float) / 32768, rate), call)
    return {
        "duration_ms": round(frames * 1000 / rate, 2),
        "clipped": int((np.abs(samples.astype(np.int32)) >= 32767).sum()),
        "silent": bool(np.abs(samples.astype(np.int32)).max() <= 104),
        "phonation": info,
    }


def _samples(directory):
    paths = {p.name: p for p in directory.glob("*.wav") if p.is_file() and not p.is_symlink()}
    if not paths:
        raise ValueError("Missing WAV files. Run speech.py with --save-audio.")
    return paths


def _aggregate(rows):
    voiced = sum(x["voiced_ms"] for x in rows)
    flagged = sum(x["flagged_ms"] for x in rows)
    rap = [x["rap_percent"] for x in rows if x["rap_percent"] is not None]
    return {
        "pairs": len(rows),
        "voiced_ms": voiced,
        "flagged_ms": flagged,
        "flagged_percent": round(100 * flagged / voiced, 3) if voiced else None,
        "median_hnr_db": statistics.median(x["hnr_db"] for x in rows) if rows else None,
        "median_rap_percent": statistics.median(rap) if rap else None,
    }


def compare(before, after):
    left, right = _samples(before), _samples(after)
    if left.keys() != right.keys():
        raise ValueError("The two folders must contain the same WAV filenames")
    pairs = []
    for name in sorted(left):
        prior, current = measure(left[name]), measure(right[name])
        comparable = all(r["phonation"] is not None and not r["silent"] for r in [prior, current])
        delta = current["phonation"]["flagged_ms"] - prior["phonation"]["flagged_ms"] if comparable else None
        pairs.append({"file": name, "before": prior, "after": current, "change_ms": delta})
    eligible = [row for row in pairs if row["change_ms"] is not None]
    summary = {"files": len(pairs), "unscored": [r["file"] for r in pairs if r["change_ms"] is None]}
    for key in ("before", "after"):
        summary[key] = _aggregate([r[key]["phonation"] for r in eligible])
        summary[key]["clipped_samples"] = sum(r[key]["clipped"] for r in pairs)
        summary[key]["silent_files"] = sum(r[key]["silent"] for r in pairs)
    # Missing voice and increases in flagged duration go to the top of the review list.
    pairs.sort(key=lambda r: (r["change_ms"] is not None, -(r["change_ms"] or 0)))
    return {"summary": summary, "review": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.before, args.after)
    except (OSError, EOFError, ValueError, wave.Error, ImportError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if result["summary"]["after"]["silent_files"]:
        raise SystemExit(1)
