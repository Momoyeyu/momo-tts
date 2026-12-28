"""Exercise the pinned v2 per-frame hook contract in the torch-free HTTP environment."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from momo_tts.engines.gpt_sovits.reactions import avoid_stall


class Layer:
    hook = None

    @contextmanager
    def attach(self, hook):
        assert self.hook is None
        self.hook = hook
        try:
            yield
        finally:
            self.hook = None

    register_forward_pre_hook = register_forward_hook = attach


@pytest.fixture
def decoder(monkeypatch):
    reads = []

    def cat(codes, dim):
        assert dim == 1
        values = [c.value for c in codes]
        reads.append(tuple(values))
        return SimpleNamespace(tolist=lambda: [values])

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cat=cat))
    model = SimpleNamespace(ar_audio_embedding=Layer(), ar_predict_layer=Layer())
    yield model, reads
    assert model.ar_audio_embedding.hook is model.ar_predict_layer.hook is None


class Scores(dict):
    def __setitem__(self, index, value):
        batch, code = index
        assert batch == slice(None)
        super().__setitem__(code, value)


def predictions(model, sequence):
    for value in sequence:
        token = SimpleNamespace(value=value, shape=(1, 1 if isinstance(value, int) else 120))
        model.ar_audio_embedding.hook(None, (token,))
        scores = Scores()
        model.ar_predict_layer.hook(None, (), scores)
        yield scores


@pytest.mark.parametrize("code", [0, 1, 486, 831])
@pytest.mark.parametrize("lead", range(8))
def test_exactly_one_repeating_code_is_temporarily_suppressed(decoder, code, lead):
    model, reads = decoder
    # The reference may itself end in silence. The first 16 observations must
    # start with decoded speech, even if the first sample is a pause too.
    run = 16 + (-lead) % 8
    values = [("prompt",)] + [17] * lead + [code] * run + list(range(20, 36))
    actual = list(avoid_stall(model, predictions(model, values)))
    position = lead + run
    assert all(not row for row in actual[:position])
    for row in actual[position : position + 8]:
        assert row == {code: float("-inf")}
    assert not any(actual[position + 8 :])
    assert all(len(window) == 16 for window in reads)


def test_brief_vowels_repetitions_and_new_prompts_do_not_inherit_state(decoder):
    model, reads = decoder
    for seq in [[7] * 15 + [6] + [7] * 15, [7, 6] * 40, [486] * 12 + [("reference",)] + [486] * 15]:
        assert not any(avoid_stall(model, predictions(model, seq)))
    assert len(reads) == 11


def test_stream_cancellation_and_exceptions_remove_both_hooks(decoder):
    model, _ = decoder

    def broken():
        yield from predictions(model, [5] * 16)
        raise RuntimeError("acoustic decode")

    stream = avoid_stall(model, broken())
    assert next(stream) == {}
    stream.close()
    assert model.ar_audio_embedding.hook is model.ar_predict_layer.hook is None
    with pytest.raises(RuntimeError, match="acoustic decode"):
        list(avoid_stall(model, broken()))
    assert not any(avoid_stall(model, predictions(model, [5] * 8)))
