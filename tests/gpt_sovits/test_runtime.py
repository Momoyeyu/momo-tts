import json
from pathlib import Path

import pytest

from momo_tts.engines.gpt_sovits.runtime import prepare_config, verify_source


def test_modified_upstream_is_rejected_before_inference_import(tmp_path):
    (tmp_path / "api_v2.py").write_text('print("modified")')
    with pytest.raises(ValueError, match="upstream"):
        verify_source(tmp_path)


def test_model_configuration_is_explicit_v2_cuda_and_writable_copy(tmp_path):
    models = tmp_path / "models"
    cache = tmp_path / "cache"
    path = prepare_config(models, cache)
    config = json.loads(path.read_text())["custom"]
    assert config["device"] == "cuda" and config["version"] == "v2" and config["is_half"] is True
    assert Path(config["t2s_weights_path"]).is_relative_to(models)
    assert Path(config["vits_weights_path"]).is_relative_to(models)
    assert path.is_relative_to(cache)


@pytest.mark.parametrize(
    "changed",
    [
        "AR/models/t2s_model.py",
        "TTS_infer_pack/TTS.py",
        "TTS_infer_pack/TextPreprocessor.py",
        "module/models.py",
        "module/modules.py",
    ],
)
def test_streaming_adapter_requires_matching_generator_and_consumer(tmp_path, monkeypatch, changed):
    import hashlib

    from momo_tts.engines.gpt_sovits import runtime

    data = b"verified fixture"
    digest = hashlib.sha256(data).hexdigest()
    (tmp_path / ".momo-upstream-revision").write_text(runtime.UPSTREAM_REVISION)
    (tmp_path / "api_v2.py").write_bytes(data)
    monkeypatch.setattr(runtime, "UPSTREAM_API_SHA256", digest)
    for name in runtime._STREAM_SOURCES:
        source = tmp_path / "GPT_SoVITS" / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(data)
        monkeypatch.setitem(runtime._STREAM_SOURCES, name, digest)
    verify_source(tmp_path)
    (tmp_path / "GPT_SoVITS" / changed).write_bytes(b"modified")
    with pytest.raises(ValueError, match="upstream"):
        verify_source(tmp_path)
