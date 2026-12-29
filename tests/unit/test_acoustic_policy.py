"""The quality policy is independent of CUDA graph capture and BF16 support."""

import sys
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2] / "src/momo_tts/engines/index_tts"


@pytest.fixture
def acoustics(monkeypatch):
    torch = SimpleNamespace(
        nn=SimpleNamespace(Module=object), bfloat16=object(), autocast=Mock(return_value=nullcontext())
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    package = "momo_tts.engines.index_tts."

    class Step:
        def __init__(self, network):
            self.network = network

        def solve(self, infer, *args, **kwargs):
            return infer(*args, **kwargs)

    monkeypatch.setitem(
        sys.modules, package + "flow", SimpleNamespace(FlowStep=Step, supports=lambda solver: solver.accepted)
    )
    spec = spec_from_file_location(package + "isolated_acoustics", ROOT / "acoustics.py")
    m = module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize("bf16", [True, False])
@pytest.mark.parametrize("accepted", [True, False])
def test_conditioning_noise_is_local_to_known_solver_and_does_not_change_explicit_args(
    acoustics, bf16, accepted
):
    solver = SimpleNamespace(estimator=object(), inference=Mock(), accepted=accepted)
    decoder = acoustics.AcousticDecoder(solver, bf16=bf16)
    args = (object(), object(), object(), object(), None, 25)
    kwargs = dict(inference_cfg_rate=0.7)
    decoder.inference(*args, **kwargs)
    expected = kwargs | ({"temperature": 0.5} if accepted else {})
    solver.inference.assert_called_once_with(*args, **expected)
    assert kwargs == {"inference_cfg_rate": 0.7}
    decoder.inference(*args, temperature=0.91, **kwargs)
    solver.inference.assert_called_with(*args, temperature=0.91, **kwargs)
    decoder.inference(*args, 0.88, **kwargs)
    solver.inference.assert_called_with(*args, 0.88, **kwargs)
    if not bf16:
        acoustics.torch.autocast.assert_not_called()


def test_silent_or_small_masks_do_not_change_style_or_mutate_a_cached_clip(monkeypatch):
    import numpy as np

    from momo_tts.engines.gpt_sovits import runtime

    class Tensor(np.ndarray):
        def float(self):
            return self

        def square(self):
            return self * self

        def mean(self, dim, keepdim=False):
            return super().mean(axis=dim, keepdims=keepdim)

        def amax(self):
            return super().max()

        def to(self, dtype):
            return self.astype(dtype)

        def lerp(self, other, t):
            return self * (1 - t) + other * t

    def pooled(x, *, kernel_size, stride, padding):
        assert stride == 1 and kernel_size == 7 and padding == 3
        window = np.lib.stride_tricks.sliding_window_view(
            np.pad(x, ((0, 0), (0, 0), (padding, padding))), kernel_size, axis=-1
        )
        return window.max(axis=-1).view(Tensor)

    monkeypatch.setitem(
        sys.modules, "torch.nn", SimpleNamespace(functional=SimpleNamespace(max_pool1d=pooled))
    )
    voice = SimpleNamespace(
        forward=Mock(side_effect=lambda spec, mask: np.array([mask.sum()], dtype=float).view(Tensor))
    )
    runtime._condition_voice(voice)
    mask = np.ones((1, 1, 100)).view(Tensor)
    for active in [0, 1, 30, 92, 100]:
        x = np.zeros((1, 704, 100)).view(Tensor)
        x[..., 4 : 4 + active] = 1.0
        saved_x = x.copy()
        original = mask.copy()
        before = voice.forward(x, mask)
        if active == 30:
            assert before.item() == pytest.approx(0.35 * 100 + 0.65 * 36)
        else:
            assert before.item() == 100
        np.testing.assert_array_equal(saved_x, x)
        np.testing.assert_array_equal(mask, original)
