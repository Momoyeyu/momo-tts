"""Serialized GPT worker lifetime, with no CUDA dependency in CI."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from momo_tts.engines.gpt_sovits import runtime


def pipeline():
    def speak(request):
        memory = model.prompt_cache
        if memory.get("ref_audio_path") != request["ref_audio_path"]:
            memory["prompt_semantic"] = request["ref_audio_path"]
            if request.get("fail"):
                raise ValueError("decode failed")
            memory["raw_audio"] = b"unused in v2"
            memory["raw_sr"] = 48000
            memory["ref_audio_path"] = request["ref_audio_path"]
        if memory.get("prompt_text") != request.get("prompt_text"):
            memory["prompt_lang"] = request["prompt_lang"]
            memory["prompt_text"] = request["prompt_text"]
        try:
            yield memory["prompt_semantic"], memory["prompt_lang"]
        finally:
            model.empty_cache()

    model = SimpleNamespace(
        t2s_model=SimpleNamespace(model=SimpleNamespace(infer_panel_naive=Mock())),
        prompt_cache={},
        run=speak,
        empty_cache=Mock(),
        configs=SimpleNamespace(version="v2"),
    )
    return model


def test_borrowed_features_belong_to_the_current_language_and_clip():
    model = pipeline()
    runtime.configure_dialogue(model, Mock(), Mock())
    request = dict(prompt_text="今日", prompt_lang="ja", ref_audio_path="first")
    assert list(model.run(request)) == [("first", "ja")]
    assert "raw_audio" not in model.prompt_cache
    assert list(model.run({**request, "prompt_lang": "zh"})) == [("first", "zh")]
    assert list(model.run(request)) == [("first", "ja")]
    with pytest.raises(ValueError, match="decode failed"):
        list(model.run({**request, "ref_audio_path": "other", "fail": True}))
    assert list(model.run(request)) == [("first", "ja")]


def test_reclaim_cuda_cache_each_time_without_full_gc_on_every_line(monkeypatch):
    collect = Mock()
    monkeypatch.setattr(runtime.gc, "collect", collect)
    release = Mock()
    model = pipeline()
    full = model.empty_cache
    runtime.configure_dialogue(model, release, Mock())
    for _ in range(31):
        model.empty_cache()
    full.assert_not_called()
    assert release.call_count == collect.call_count == 31
    collect.assert_called_with(0)
    model.empty_cache()
    full.assert_called_once_with()
    assert release.call_count == 31
    model.empty_cache()
    assert release.call_count == 32


def test_cancel_and_cleanup_failure_release_the_previous_state():
    model = pipeline()
    full = model.empty_cache
    release = Mock(side_effect=RuntimeError("device changed"))
    runtime.configure_dialogue(model, release, Mock())
    data = dict(prompt_text="hello", prompt_lang="en", ref_audio_path="first")
    gen = model.run(data)
    assert next(gen) == ("first", "en")
    gen.close()
    assert model.prompt_cache.get("ref_audio_path") is None
    full.assert_called_once_with()
    assert list(model.run(data)) == [("first", "en")]
    assert full.call_count == 2


def test_new_pipeline_has_no_shared_counters_or_global_gc_changes():
    a, b = pipeline(), pipeline()
    first, second = a.empty_cache, b.empty_cache
    runtime.configure_dialogue(a, Mock(), Mock())
    runtime.configure_dialogue(b, Mock(), Mock())
    for _ in range(32):
        a.empty_cache()
    b.empty_cache()
    first.assert_called_once_with()
    second.assert_not_called()


def test_other_versions_own_their_waveform_and_cleanup():
    model = pipeline()
    model.configs.version = "v3"
    original, cleanup = model.run, model.empty_cache
    runtime.configure_dialogue(model, Mock(), Mock())
    assert model.run is original and model.empty_cache is cleanup


def test_aborted_read_forces_full_cleanup_and_invalidates_the_reference():
    model = pipeline()
    cleanup = model.empty_cache
    release = Mock()
    runtime.configure_dialogue(model, release, Mock())
    gen = model.run(dict(prompt_text="hello", prompt_lang="en", ref_audio_path="current"))
    next(gen)
    with pytest.raises(RuntimeError, match="cancelled after the first frame"):
        gen.throw(RuntimeError("cancelled after the first frame"))
    cleanup.assert_called_once_with()
    release.assert_not_called()
    assert model.prompt_cache["ref_audio_path"] is None
    assert model.prompt_cache["prompt_text"] is None
    assert "raw_audio" not in model.prompt_cache


def test_rebuilt_decoder_is_bound_once_after_model_error():
    model = pipeline()
    replacement = SimpleNamespace(model=SimpleNamespace(infer_panel_naive=Mock()))
    infer = replacement.model.infer_panel_naive
    original = model.run
    accelerate = Mock()

    def recovering(request):
        if request.get("reload"):
            model.t2s_model = replacement
            raise RuntimeError("weights reloaded")
        yield from original(request)

    model.run = recovering
    runtime.configure_dialogue(model, Mock(), accelerate)
    with pytest.raises(RuntimeError, match="weights reloaded"):
        list(model.run({"reload": True}))
    assert replacement.model.infer_panel_naive.__wrapped__ is infer
    assert accelerate.call_count == 2
    request = dict(prompt_text="一緒に", prompt_lang="ja", ref_audio_path="ref")
    assert list(model.run(request)) == [("ref", "ja")]
    assert replacement.model.infer_panel_naive.__wrapped__ is infer
    assert accelerate.call_count == 2


@pytest.mark.parametrize(
    "reading",
    [
        {"text": "Come in."},
        {"text": "OK，别走。"},
        {"text_lang": "en", "text": "123"},
        {"prompt_lang": "en"},
        {"prompt_text": "ねえ、momo。"},
    ],
)
def test_prepare_english_only_at_first_use_in_either_text(monkeypatch, reading):
    prepare = Mock()
    monkeypatch.setattr(runtime, "_prepare_inflection", prepare)
    model = pipeline()
    runtime.configure_dialogue(model, Mock(), Mock())
    args = dict(
        prompt_text="今日", prompt_lang="ja", ref_audio_path="first", text="おかえり。", text_lang="ja"
    )
    for line in (args, {**args, "text": "你好。", "text_lang": "zh"}):
        assert list(model.run(line)) == [("first", "ja")]
    prepare.assert_not_called()
    for _ in range(2):
        assert list(model.run({**args, **reading})) == [("first", reading.get("prompt_lang", "ja"))]
    prepare.assert_called_once_with()


def test_acoustic_sampling_rebinds_when_only_the_vocoder_is_reloaded():
    model = pipeline()
    first = Mock()
    replacement = Mock()
    model.vits_model = SimpleNamespace(decode_streaming=first)
    model.run = Mock()

    def reload(_request):
        model.vits_model = SimpleNamespace(decode_streaming=replacement)
        raise ValueError("reloaded")

    model.run.side_effect = reload
    runtime.configure_dialogue(model, Mock(), Mock())
    model.vits_model.decode_streaming(1, 2, 3, speed=1.04)
    first.assert_called_once_with(1, 2, 3, speed=1.04, noise_scale=0.28)
    with pytest.raises(ValueError, match="reloaded"):
        list(model.run({}))
    model.vits_model.decode_streaming(1, 2, 3)
    replacement.assert_called_once_with(1, 2, 3, noise_scale=0.28)
    model.vits_model.decode_streaming(1, 2, 3, 0.78)
    replacement.assert_called_with(1, 2, 3, 0.78)
    model.vits_model.decode_streaming(1, 2, 3, noise_scale=0.0, result_length=4)
    replacement.assert_called_with(1, 2, 3, noise_scale=0.0, result_length=4)


def test_other_versions_keep_decoder_and_waveform_as_supplied():
    model = pipeline()
    model.configs.version = "v3"
    acoustic = Mock()
    render = Mock()
    model.vits_model = SimpleNamespace(decode_streaming=acoustic)
    model.audio_postprocess = render
    runtime.configure_dialogue(model, Mock(), Mock())
    assert model.vits_model.decode_streaming is acoustic
    assert model.audio_postprocess is render
