import sys
from contextlib import contextmanager
from importlib.util import spec_from_file_location
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest

from momo_tts.engines.index_tts import pretrained


def tensor(shape=(2, 3), dtype="float32", stride=(3, 1)):
    return SimpleNamespace(shape=shape, dtype=dtype, stride=lambda: stride)


@pytest.fixture
def loader(monkeypatch):
    load = Mock()
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(load=load))
    model = Mock()
    model.state_dict.return_value = {"w": tensor(), "b": tensor((2,), stride=(1,))}
    return load, model


@pytest.mark.parametrize("wrapped", [False, True])
def test_voice_uses_checkpoint_storage_directly(loader, wrapped):
    load, model = loader
    state = dict(model.state_dict())
    load.return_value = {"model": state, "epoch": 3} if wrapped else state
    pretrained._restore(model, "voice.pth")
    load.assert_called_once_with("voice.pth", map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict.assert_called_once_with(state, strict=True, assign=True)


@pytest.mark.parametrize("failure", [RuntimeError("unsupported format"), OSError("cannot map")])
def test_unavailable_mapping_retries_once_without_relaxing_weight_loading(loader, failure):
    load, model = loader
    weights = model.state_dict()
    load.side_effect = [failure, {"model": weights}]
    pretrained._restore(model, "voice.pth")
    assert load.call_args_list == [
        call("voice.pth", map_location="cpu", weights_only=True, mmap=True),
        call("voice.pth", map_location="cpu", weights_only=True),
    ]
    model.load_state_dict.assert_called_once_with(weights, strict=True, assign=True)


@pytest.mark.parametrize("defect", ["missing", "extra", "shape", "dtype", "stride"])
def test_incompatible_checkpoint_cannot_expose_empty_weights(loader, defect):
    load, model = loader
    state = dict(model.state_dict())
    if defect == "missing":
        del state["w"]
    elif defect == "extra":
        state["x"] = tensor()
    else:
        state["w"] = {
            "shape": tensor((3, 2)),
            "dtype": tensor(dtype="half"),
            "stride": tensor(stride=(1, 2)),
        }[defect]
    load.return_value = state
    with pytest.raises(RuntimeError, match="does not match"):
        pretrained._restore(model, "voice.pth")
    model.load_state_dict.assert_not_called()


def test_strict_load_failure_is_not_retried(loader):
    load, model = loader
    load.return_value = model.state_dict()
    model.load_state_dict.side_effect = RuntimeError("strict load failed")
    with pytest.raises(RuntimeError, match="strict load failed"):
        pretrained._restore(model, "voice.pth")
    load.assert_called_once()
    model.load_state_dict.assert_called_once()


def test_pinned_constructor_scopes_initialization_and_leaves_global_modules_untouched(tmp_path, monkeypatch):
    script = tmp_path / "infer.py"
    script.write_text(
        "def UnifiedVoice(callback): return callback()\n"
        "def load_checkpoint(*args): return 'upstream'\n"
        "class IndexTTS2:\n"
        "    def __init__(self, callback):\n"
        "        self.voice = UnifiedVoice(callback)\n"
        "        self.load = load_checkpoint\n"
    )
    config = tmp_path / "config.yaml"
    config.write_text("pinned")
    spec = spec_from_file_location("indextts.infer_v2_5", script)
    active = []

    @contextmanager
    def no_init_weights():
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    package = ModuleType("indextts")
    official = SimpleNamespace(IndexTTS2=object)
    monkeypatch.setitem(sys.modules, "indextts", package)
    monkeypatch.setitem(sys.modules, "indextts.infer_v2_5", official)
    monkeypatch.setitem(
        sys.modules, "transformers.modeling_utils", SimpleNamespace(no_init_weights=no_init_weights)
    )
    monkeypatch.setattr(pretrained, "find_spec", lambda name: spec)
    monkeypatch.setattr(pretrained, "ENTRY_SHA256", pretrained.sha256(script))
    monkeypatch.setattr(pretrained, "CONFIG_SHA256", pretrained.sha256(config))
    make = pretrained.constructor(config)
    engine = make(lambda: bool(active))
    assert engine.voice and not active
    assert engine.load is pretrained._restore
    assert sys.modules[spec.name] is official and official.IndexTTS2 is object
    with pytest.raises(ValueError, match="ctor"):
        make(Mock(side_effect=ValueError("ctor")))
    assert not active
    config.write_text("custom")
    assert pretrained.constructor(config) is object
    config.write_text("pinned")
    script.write_text("raise AssertionError('wrong version')")
    assert pretrained.constructor(config) is object
