import importlib.util
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "src/momo_tts/engines/gpt_sovits/stream_decode.py"


@contextmanager
def load_module(free=10**10):
    torch = types.ModuleType("torch")
    torch.no_grad = lambda: lambda fn: fn
    torch.float16 = object()
    torch.is_grad_enabled = lambda: False
    torch.cuda = SimpleNamespace(mem_get_info=lambda: (free, 0))
    nn, functional = types.ModuleType("torch.nn"), types.ModuleType("torch.nn.functional")
    torch.nn, nn.functional = nn, functional
    spec = importlib.util.spec_from_file_location("stream_decode_isolated", SOURCE)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"torch": torch, "torch.nn": nn, "torch.nn.functional": functional}):
        spec.loader.exec_module(module)
        yield module, torch


def make_decoder(mod, torch, shape=(1, 1, 8), mask=None):
    original = SimpleNamespace(blocks=[object()], decode_next_token=Mock(return_value="native"))
    decoder = mod.StreamDecoder(original)
    x = SimpleNamespace(is_cuda=True, dtype=torch.float16, ndim=3, shape=shape)
    cache = [SimpleNamespace(size=lambda _: 4)]
    return decoder, original, x, cache, mask


@pytest.mark.parametrize("version,training", [("v1", False), ("v1", True), ("v2", True)])
def test_non_v2_or_training_is_not_injected(version, training):
    with load_module() as (mod, _):
        original = SimpleNamespace(blocks=[object()])
        model = SimpleNamespace(training=training, t2s_transformer=original)
        pipe = SimpleNamespace(
            configs=SimpleNamespace(version=version), t2s_model=SimpleNamespace(model=model)
        )
        with patch.object(mod.StreamDecoder, "prepare") as prepare:
            mod.accelerate(pipe)
        assert model.t2s_transformer is original and not prepare.called


@pytest.mark.parametrize("shape,mask", [((2, 1, 8), None), ((1, 2, 8), None), ((1, 1, 8), object())])
def test_non_single_or_masked_decode_calls_original(shape, mask):
    with load_module() as (mod, torch):
        decoder, original, x, cache, attn_mask = make_decoder(mod, torch, shape, mask)
        with patch.object(decoder, "_initialize") as initialize:
            assert decoder.decode_next_token(x, cache, cache, attn_mask) == "native"
        initialize.assert_not_called()
        original.decode_next_token.assert_called_once_with(x, cache, cache, attn_mask, True)


def test_low_memory_never_initializes_or_captures():
    with load_module(free=10) as (mod, torch):
        decoder, original, x, cache, mask = make_decoder(mod, torch)
        decoder.original.blocks[0] = SimpleNamespace(qkv_w=SimpleNamespace(is_cuda=True, dtype=torch.float16))
        with patch.object(decoder, "_initialize") as initialize:
            decoder.prepare()
            assert decoder.enabled is False and not initialize.called
            assert decoder.decode_next_token(x, cache, cache, mask) == "native"
            assert decoder.enabled is False and not initialize.called
        original.decode_next_token.assert_called_once_with(x, cache, cache, mask, True)


def test_capture_error_disables_graph_and_falls_back():
    with load_module() as (mod, torch):
        decoder, original, x, cache, mask = make_decoder(mod, torch)
        weight = SimpleNamespace(is_cuda=True, dtype=torch.float16, new_zeros=lambda shape: object())
        decoder.original.blocks[0] = SimpleNamespace(qkv_w=weight, hidden_dim=8)
        with patch.object(decoder, "_initialize", side_effect=RuntimeError("capture boom")) as initialize:
            decoder.prepare()
            assert decoder.enabled is False and decoder.layers == [] and decoder.cache is None
            assert decoder.decode_next_token(x, cache, cache, mask) == "native"
        assert initialize.call_count == 1
        original.decode_next_token.assert_called_once_with(x, cache, cache, mask, True)
