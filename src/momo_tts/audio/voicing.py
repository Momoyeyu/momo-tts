"""Reduce cycle-to-cycle roughness in the body of synthesized vowels.

Only the two inference workers load this file. Work on native-rate audio before
packetization, never on a reference recording or a shared playback stream.
"""

import numpy as np


def _ramp(x, start, end):
    t = np.clip((x - start) / (end - start), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def _cycles(x, rate, hop):
    """Estimate period and confidence on a 5 ms grid, with a 32 ms Hann window."""
    radius = round(rate * 0.016)
    width = 2 * radius
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, radius), width)[::hop]
    window = np.hanning(width)
    size = 1 << (3 * radius - 1).bit_length()
    power = abs(np.fft.rfft(frames * window, size)) ** 2
    total = power.sum(axis=1)
    rms = np.sqrt(total / (0.5 * size * np.dot(window, window)))
    bins = np.fft.rfftfreq(size, 1 / rate)
    # Sibilants and air have little low-band energy. Ignore DC and attenuate
    # high harmonics for the lag estimate without filtering the original signal.
    weight = np.clip((4600 - bins) / 3000, 0, 1)
    weight[bins < 60] = 0
    band = power * weight
    body = band[:, bins < 1600].sum(axis=1) / (total + 1e-12)
    lo, hi = round(rate / 700), round(rate / 84)
    corr = np.fft.irfft(band, size)[:, : hi + 2]
    bias = np.correlate(window, window, "full")[width - 1 : width + hi + 1]
    corr = corr / (corr[:, :1] + 1e-8) * (bias[0] / bias)
    # Prefer the earliest of equivalent peaks. Refine to a fractional sample
    # so that a cycle is not rounded up and down on successive frames.
    scores = corr[:, lo : hi + 1]
    peaks = (scores > corr[:, lo - 1 : hi]) & (scores >= corr[:, lo + 1 : hi + 2])
    lags = np.arange(lo, hi + 1)
    rank = np.where(peaks, scores - 0.035 * np.log2(lags / lo), -1)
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
    strength *= _ramp(body, 0.20, 0.55) * _ramp(rms, 0.004, 0.021) * _ramp(jump, 0.50, 0.065)
    # A new onset, a hard stop or a full-scale transient does not have two
    # comparable neighbours. Only act inside a syllable, with peak headroom.
    early = np.mean(frames[:, :hop] ** 2, axis=1)
    late = np.mean(frames[:, -hop:] ** 2, axis=1)
    side = np.minimum(early, late)
    strength *= _ramp(side, 0.004 * rms**2, 0.12 * rms**2 + 1e-8)
    strength *= _ramp(np.max(np.abs(frames), axis=1), 0.88, 0.72)
    strength[~np.any(peaks, axis=1)] = 0
    return period, strength


def _correct(x, rate, hop):
    period, strength = _cycles(x, rate, hop)
    active = np.flatnonzero(strength > 0.0001)
    if not len(active):
        return x
    offset = np.arange(-2 * hop, 2 * hop)
    window = 0.25 * (1 + np.cos(np.pi * offset / (2 * hop)))
    positions = (active * hop)[:, None] + offset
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
    band = _ramp(np.fft.rfftfreq(len(offset), 1 / rate), 5600, 2000)
    change = np.fft.irfft(np.fft.rfft(change) * band)
    dry = center * window
    wet = dry + 0.62 * change
    level = np.linalg.norm(dry, axis=1) / np.maximum(1e-9, np.linalg.norm(wet, axis=1))
    diff = (wet * level.clip(0.99, 1.28)[:, None] - dry) * (0.88 * strength[active, None])
    added = np.bincount((positions + pad).ravel(), weights=diff.ravel(), minlength=len(buf))
    # A native decoder can hand us a partial phrase. Meet it at unity on
    # both sides, without padding or changing the number of output samples.
    delta = added[pad : pad + len(x)]
    edge = _ramp(np.arange(5 * hop), 2 * hop, 5 * hop)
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
        if np.max(np.abs(x)) < 0.004:
            continue
        y = _correct(x, rate, hop)[start - first : stop - first]
        out[start:stop] = np.rint(y * 32768).clip(-32768, 32767)
    return out
