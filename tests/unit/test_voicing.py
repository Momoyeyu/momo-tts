"""Waveform invariants and controlled glottal irregularity. No voice recordings."""

import io
import math
import wave

import numpy as np
import pytest

from momo_tts.audio.voicing import _correct, smooth
from momo_tts.engines.index_tts.worker import _finish_wave

RATES = (22050, 32000)


def pcm(x):
    return np.rint(x * 32768).clip(-32768, 32767).astype("<i2")


def modulated(t, hz=250, flutter=60):
    return pcm((0.4 + 0.208 * np.sin(2 * np.pi * flutter * t)) * np.sin(2 * np.pi * hz * t))


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("hz", [110, 180, 250, 310, 427, 575])
def test_clean_notes_and_natural_pitch_changes_keep_their_envelope(rate, hz):
    t = np.arange(rate) / rate
    phase = 2 * np.pi * hz * t
    for tone in (
        np.sin(phase),
        np.sin(phase + 0.4 * np.sin(2 * np.pi * 5 * t)),
        (0.65 + 0.28 * np.sin(2 * np.pi * 5 * t)) * np.cos(phase),
        np.sin(phase + np.pi * 70 * t**2),
    ):
        clean = pcm(0.45 * tone)
        result = smooth(clean, rate)
        np.testing.assert_allclose(result, clean, rtol=0, atol=16)


@pytest.mark.parametrize("rate", RATES)
@pytest.mark.parametrize("mode", ["amplitude", "phase"])
def test_reduces_fast_modulation_without_detuning_or_muffling(rate, mode):
    t = np.arange(rate) / rate
    flutter = np.sin(2 * np.pi * 60 * t)
    s = modulated(t) if mode == "amplitude" else pcm(0.45 * np.sin(2 * np.pi * 250 * t + 0.42 * flutter))
    # Concurrent high band stands in for the hiss in a consonant.
    s = pcm(s / 32768 + 0.036 * np.sin(2 * np.pi * 7100 * t))
    original = s.copy()
    result = smooth(s, rate)
    before, after = (np.abs(np.fft.rfft(x)) for x in [s, result])
    assert result.shape == s.shape and result.dtype == s.dtype
    assert np.argmax(after) == 250
    assert after[190] + after[310] < 0.9 * (before[190] + before[310])
    assert abs(20 * math.log10(after[7100] / before[7100])) < 0.65
    assert abs(20 * math.log10(np.linalg.norm(result) / np.linalg.norm(s))) < 0.4
    np.testing.assert_array_equal(original, s)
    np.testing.assert_array_equal(smooth(s, rate), result)


@pytest.mark.parametrize("rate", RATES)
def test_does_not_invent_voicing_in_an_attack_pause_or_sibilant(rate):
    rng = np.random.default_rng(5738)
    t = np.arange(rate) / rate
    for x in (
        np.zeros(rate, dtype="<i2"),
        rng.integers(-36, 37, size=rate, dtype=np.int16),
        pcm(rng.standard_normal(rate) * 0.05),
        pcm(0.3 * np.sin(2 * np.pi * 6600 * t)),
        pcm(0.95 * np.sin(2 * np.pi * 230 * t) * (abs(t - 0.5) < 0.1)),
    ):
        np.testing.assert_array_equal(smooth(x, rate), x)
    onset = modulated(t)
    silence = np.zeros(rate // 5, dtype="<i2")
    signal = np.concatenate([silence, onset, silence, onset, silence])
    result = smooth(signal, rate)
    start = len(onset) + len(silence)
    assert np.any(result != signal)
    assert not result[: len(silence)].any()
    assert not result[start : start + len(silence)].any()
    assert not result[-len(silence) :].any()


@pytest.mark.parametrize("rate", RATES)
def test_scratch_block_seams_match_unsplit_signal_and_leave_stream_edges_intact(rate):
    hop = round(rate * 0.005)
    # Extra sample in a last block, deliberately not aligned to a period.
    samples = modulated(np.arange(400 * hop + 1) / rate, hz=257)
    samples.setflags(write=False)
    result = smooth(samples, rate)
    np.testing.assert_array_equal(result, pcm(_correct(samples / 32768, rate, hop)))
    np.testing.assert_array_equal(result[: 2 * hop], samples[: 2 * hop])
    np.testing.assert_array_equal(result[-2 * hop :], samples[-2 * hop :])


@pytest.mark.parametrize("rate", RATES)
def test_peak_headroom_and_tiny_packets(rate):
    hop = round(rate * 0.005)
    signal = modulated(np.arange(rate) / rate)
    assert smooth(signal[: 11 * hop], rate).size == 11 * hop
    for p in [1, hop, 11 * hop, 12 * hop - 1]:
        np.testing.assert_array_equal(smooth(signal[:p], rate), signal[:p])
    signal[rate // 3 : rate // 3 + 3] = [-32768, 32000, 32767]
    result = smooth(signal, rate)
    assert np.all(np.abs(result.astype(float)) <= np.maximum(32113, np.abs(signal.astype(float))))
    assert np.array_equal(result[rate // 3 : rate // 3 + 3], signal[rate // 3 : rate // 3 + 3])
    assert np.any(result != signal)


def test_unsupported_layouts_and_rates_do_not_pass_through_a_speech_decoder():
    samples = modulated(np.arange(48000) / 48000)
    assert smooth(samples, 48000) is samples
    for x in (samples.reshape(-1, 2), samples.astype(np.float32), samples[:0]):
        assert smooth(x, 32000) is x


@pytest.mark.parametrize("rate", [22050, 24000])
def test_index_finishes_only_the_native_wave_and_checks_truncation(rate):
    raw = modulated(np.arange(rate) / rate)
    sink = io.BytesIO()
    with wave.open(sink, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(raw.tobytes())
    data = sink.getvalue()
    finished = _finish_wave(data)
    if rate != 22050:
        assert finished == data
        return
    with wave.open(io.BytesIO(finished)) as wav:
        assert wav.getparams()[:4] == (1, 2, rate, len(raw))
        assert wav.readframes(len(raw)) == smooth(raw, rate).tobytes()
    with pytest.raises(ValueError, match="Incomplete"):
        _finish_wave(data[:-2])


def test_gpt_applies_waveform_correction_to_each_native_block_only():
    from types import SimpleNamespace

    from momo_tts.engines.gpt_sovits.runtime import _finish_output

    calls = []

    def emit(chunk, sr, *, fragment_interval):
        calls.append(fragment_interval)
        return sr, chunk

    pipeline = SimpleNamespace(audio_postprocess=emit)
    _finish_output(pipeline)
    original = modulated(np.arange(32000) / 32000)
    for x in [original, np.zeros(1000, dtype=np.int16), original]:
        rate, result = pipeline.audio_postprocess(x, 32000, fragment_interval=0.12)
        assert rate == 32000
        np.testing.assert_array_equal(result, smooth(x, rate))
    assert calls == [0.12, 0.12, 0.12]


@pytest.mark.parametrize("rate", RATES)
def test_skipped_silent_or_saturated_spans_match_full_analysis_exactly(rate, monkeypatch):
    from momo_tts.audio import voicing

    rng = np.random.default_rng(27)
    hop = round(rate * 0.005)
    voice = modulated(np.arange(rate // 3) / rate, hz=263)
    # Different lengths at the RMS bound, transients, regular silence, and
    # alternating-polarity full-scale intervals. Cross the 1 s scratch boundary.
    gaps = [
        np.zeros(21 * hop + 1, dtype=np.int16),
        np.full(24 * hop + 1, 91, dtype=np.int16),
        np.tile(np.array([-92, 92], dtype=np.int16), 16 * hop),
        rng.integers(-91, 92, size=29 * hop + 9, dtype=np.int16),
        np.full(26 * hop, -32768, dtype=np.int16),
        np.full(27 * hop, 32767, dtype=np.int16),
    ]
    samples = np.concatenate([np.concatenate([gap, voice]) for gap in gaps])
    samples.setflags(write=False)
    result = smooth(samples, rate)
    assert np.any(samples != result)
    monkeypatch.setattr(voicing, "_analysis_rows", lambda peak: np.arange(len(peak)))
    np.testing.assert_array_equal(result, smooth(samples, rate))


@pytest.mark.parametrize("rate", RATES)
def test_no_fft_when_every_window_is_protected_by_peak_headroom(rate, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("A saturated frame reached frequency analysis")

    monkeypatch.setattr(np.fft, "rfft", forbidden)
    samples = np.full(rate // 4, -32768, dtype=np.int16)
    np.testing.assert_array_equal(smooth(samples, rate), samples)


def test_pitch_estimates_keep_both_neighbours_and_the_original_frame_numbers():
    from momo_tts.audio.voicing import _analysis_rows

    peak = np.array([0, 0, 0, 0.13, 0, 0, 0.91, 0.98, 0.14, 0.99, 0])
    assert _analysis_rows(peak).tolist() == [2, 3, 4, 7, 8, 9]
    assert _analysis_rows(np.array([0.12, 0, 0, 0, 0.16])).tolist() == [0, 1, 3, 4]


def test_only_immutable_rate_constants_survive_a_phrase():
    from momo_tts.audio import voicing

    for rate in RATES:
        hop = round(rate * 0.005)
        bins = voicing._analysis(rate)
        windows = voicing._synthesis(rate, hop)
        assert voicing._analysis(rate) is bins
        assert voicing._synthesis(rate, hop) is windows
        for value in (*bins, *windows):
            if isinstance(value, np.ndarray):
                assert not value.flags.writeable
        # Neither an earlier utterance nor its sampling rate changes a later one.
        sample = modulated(np.arange(rate) / rate)
        first = smooth(sample, rate)
        smooth(-sample, rate)
        np.testing.assert_array_equal(smooth(sample, rate), first)
    assert voicing._analysis.cache_info().currsize == 2
    assert voicing._synthesis.cache_info().currsize == 2
