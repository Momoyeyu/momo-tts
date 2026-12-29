"""Reduce cycle-to-cycle roughness in the body of synthesized vowels.

Only the two inference workers load this file. Work on native-rate audio before
packetization, never on a reference recording or a shared playback stream.
"""

from functools import lru_cache
from typing import NamedTuple

import numpy as np

_MIN_RMS = 0.004
_MAX_PEAK = 0.88


def _ramp(x, start, end):
    t = np.clip((x - start) / (end - start), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class _Analysis(NamedTuple):
    window: np.ndarray
    size: int
    weight: np.ndarray
    low: np.ndarray
    lo: int
    hi: int
    bias: np.ndarray
    penalty: np.ndarray
    scale: float


@lru_cache(maxsize=2)
def _analysis(rate):
    """Cache only rate-dependent coefficients. Never retain a recording or its spectrum."""
    radius = round(rate * 0.016)
    window = np.hanning(2 * radius)
    size = 1 << (3 * radius - 1).bit_length()
    bins = np.fft.rfftfreq(size, 1 / rate)
    # Ignore DC and attenuate high harmonics only when estimating the pitch.
    weight = np.clip((4600 - bins) / 3000, 0, 1)
    weight[bins < 60] = 0
    lo, hi = round(rate / 700), round(rate / 84)
    bias = np.correlate(window, window, "full")[len(window) - 1 : len(window) + hi + 1]
    penalty = 0.035 * np.log2(np.arange(lo, hi + 1) / lo)
    scale = 0.5 * size * np.dot(window, window)
    low = bins < 1600
    bias = bias[0] / bias
    for values in (window, weight, low, bias, penalty):
        values.flags.writeable = False
    return _Analysis(window, size, weight, low, lo, hi, bias, penalty, scale)


@lru_cache(maxsize=2)
def _synthesis(rate, hop):
    offset = np.arange(-2 * hop, 2 * hop)
    window = 0.25 * (1 + np.cos(np.pi * offset / (2 * hop)))
    band = _ramp(np.fft.rfftfreq(len(offset), 1 / rate), 5600, 2000)
    edge = _ramp(np.arange(5 * hop), 2 * hop, 5 * hop)
    for values in (offset, window, band, edge):
        values.flags.writeable = False
    return offset, window, band, edge


def _analysis_rows(peak):
    """Select potentially voiced windows without discarding their neighbours."""
    # The one-sided power sum can count DC and Nyquist twice. Even then
    # RMS <= sqrt(2) * peak, so at 70% of the floor the correction is zero.
    active = (peak > 0.7 * _MIN_RMS) & (peak < _MAX_PEAK)
    # Keep both neighbours for the pitch-change guard. Jumps across a
    # skipped span can only affect two rows with zero correction.
    keep = active.copy()
    keep[1:] |= active[:-1]
    keep[:-1] |= active[1:]
    return np.flatnonzero(keep)


def _cycles(frames, peak, plan, hop):
    """Estimate period and confidence on a 5 ms grid, with a 32 ms Hann window."""
    power = abs(np.fft.rfft(frames * plan.window, plan.size)) ** 2
    total = power.sum(axis=1)
    rms = np.sqrt(total / plan.scale)
    power *= plan.weight
    body = power[:, plan.low].sum(axis=1) / (total + 1e-12)
    lo, hi = plan.lo, plan.hi
    corr = np.fft.irfft(power, plan.size)[:, : hi + 2]
    corr = corr / (corr[:, :1] + 1e-8) * plan.bias
    # Prefer the earliest of equivalent peaks. Refine to a fractional sample
    # so that a cycle is not rounded up and down on successive frames.
    scores = corr[:, lo : hi + 1]
    peaks = (scores > corr[:, lo - 1 : hi]) & (scores >= corr[:, lo + 1 : hi + 2])
    rank = np.where(peaks, scores - plan.penalty, -1)
    i = np.arange(len(scores))
    k = lo + np.argmax(rank, axis=1)
    best = corr[i, k]
    left, right = corr[i, k - 1], corr[i, k + 1]
    delta = (right - left) / np.maximum(1e-6, 2 * (2 * best - left - right))
    period = k + np.clip(delta, -0.5, 0.5)
    # Do not drag a note across a rapid pitch change. Leave both clear tones
    # and unreliable estimates alone; only moderately irregular cycles benefit.
    change = np.abs(np.diff(period))
    jump = np.maximum(np.r_[0, change], np.r_[change, 0]) / period
    strength = _ramp(best, 0.50, 0.80) * _ramp(best, 0.99, 0.84)
    strength *= _ramp(body, 0.20, 0.55) * _ramp(rms, _MIN_RMS, 0.021) * _ramp(jump, 0.50, 0.065)
    # Protect attacks, hard stops and near-full-scale transients.
    early = np.mean(frames[:, :hop] ** 2, axis=1)
    late = np.mean(frames[:, -hop:] ** 2, axis=1)
    side = np.minimum(early, late)
    strength *= _ramp(side, 0.004 * rms**2, 0.12 * rms**2 + 1e-8)
    strength *= _ramp(peak, _MAX_PEAK, 0.72)
    strength[~np.any(peaks, axis=1)] = 0
    return period, strength


def _correct(x, rate, hop):
    plan = _analysis(rate)
    width = len(plan.window)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, width // 2), width)[::hop]
    peak = np.maximum(frames.max(axis=1), -frames.min(axis=1))
    rows = _analysis_rows(peak)
    if not rows.size:
        return x
    if len(rows) != len(frames):
        frames, peak = frames[rows], peak[rows]
    period, strength = _cycles(frames, peak, plan, hop)
    active = np.flatnonzero(strength > 0.0001)
    if not len(active):
        return x
    offset, window, band, edge = _synthesis(rate, hop)
    # Apply each estimate on the original clock, including every skipped gap.
    positions = (rows[active] * hop)[:, None] + offset
    pad = 5 * hop
    buf = np.pad(x, pad)
    center = buf[positions + pad]

    def adjacent(delay):
        shift = np.floor(delay).astype(int)
        f = delay - shift
        at = positions + pad + shift
        return buf[at] * (1 - f) + buf[at + 1] * f

    # Average symmetrically about the current sample. Only add the low and
    # mid-band correction; the original aspiration and consonants stay intact.
    delay = period[active, None]
    neighbours = (adjacent(delay) + adjacent(-delay)) * 0.5
    change = (neighbours - center) * window
    change = np.fft.irfft(np.fft.rfft(change) * band)
    dry = center * window
    wet = dry + 0.62 * change
    level = np.linalg.norm(dry, axis=1) / np.maximum(1e-9, np.linalg.norm(wet, axis=1))
    diff = (wet * level.clip(0.99, 1.28)[:, None] - dry) * (0.88 * strength[active, None])
    added = np.bincount((positions + pad).ravel(), weights=diff.ravel(), minlength=len(buf))
    # A native decoder can hand us a partial phrase. Meet it at unity on
    # both sides, without padding or changing the number of output samples.
    delta = added[pad : pad + len(x)]
    delta[: len(edge)] *= edge
    delta[-len(edge) :] *= edge[::-1]
    return _protect(delta, x, hop)


def _protect(delta, original, hop):
    # Scale the correction, not the signal. A zero crossing in a vowel is
    # not silence. Measure neighbouring energy instead of gating samples.
    span = max(1, hop // 3)
    energy = np.cumsum(np.pad(original**2, (span + 1, span)))
    rms = np.sqrt(np.maximum(0, (energy[2 * span + 1 :] - energy[: -2 * span - 1]) / (2 * span + 1)))
    delta *= _ramp(rms, 0.0013, 0.007)
    # Avoid introducing a new peak when several neighbouring cycles add up.
    headroom = np.maximum(0.0, 0.98 - np.abs(original))
    delta *= _ramp(np.abs(delta) / (headroom + 1e-12), 1.0, 0.5)
    return original + delta


def smooth(samples, rate):
    """Return mono S16 samples on the original clock, with bounded scratch space."""
    if rate not in (22050, 32000) or samples.ndim != 1 or samples.dtype != np.int16:
        return samples
    hop = round(rate * 0.005)
    if len(samples) < 12 * hop:
        return samples
    block, overlap = 200 * hop, 10 * hop
    out = samples.copy()
    for start in range(0, len(samples), block):
        stop = min(start + block, len(samples))
        first = max(0, start - overlap)
        last = min(stop + overlap, len(samples))
        x = samples[first:last].astype(float) / 32768
        if np.max(np.abs(x)) < _MIN_RMS:
            continue
        y = _correct(x, rate, hop)[start - first : stop - first]
        out[start:stop] = np.rint(y * 32768).clip(-32768, 32767)
    return out
