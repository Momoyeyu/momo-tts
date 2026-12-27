"""CPU-only checks of the v2 cursor contract. No need for PyTorch in the manager."""

from itertools import product
from types import SimpleNamespace

import pytest

from momo_tts.engines.gpt_sovits.chunks import bind_chunks


class View:
    """A slice of a one-row, growing token buffer."""

    def __init__(self, data, start, end):
        self.data, self.start, self.end = data, start, end
        self.shape = (1, end - start)

    def storage_offset(self):
        return self.start

    def __getitem__(self, item):
        row, span = item
        assert row == slice(None) and span.stop is None and span.step is None
        return View(self.data, self.start + span.start, self.end)


def decoder(source, version="v2"):
    model = SimpleNamespace(infer_panel_naive=source)
    bind_chunks(
        SimpleNamespace(configs=SimpleNamespace(version=version), t2s_model=SimpleNamespace(model=model))
    )
    return model.infer_panel_naive


def adaptive(infer):
    return infer(streaming_mode=True, mute_emb_sim_matrix=object())


@pytest.mark.parametrize("prefix", [0, 1, 100, 172])
def test_each_generated_position_reaches_the_decoder_once(prefix):
    # Intentionally repeat the same tokens inside the dialogue. The *positions*
    # already consumed, not the token values, tell us what to keep.
    data = [8] * prefix + [3, 3, 7, 7] * 40
    for left, right, tail in product(range(5), range(5), range(5)):
        spans = [(0, 18), (18 - left, 46), (46 - right, 46 + tail)]

        def source(*, spans=spans, **kwargs):
            for i, (a, b) in enumerate(spans):
                yield View(data[: prefix + b], prefix + a, prefix + b), i == 2

        chunks = list(adaptive(decoder(source)))
        positions = [i for view, _ in chunks if view is not None for i in range(view.start, view.end)]
        assert positions == list(range(prefix, prefix + 46 + tail))
        assert [end for _, end in chunks] == [False, False, True]
        assert (chunks[-1][0] is None) == (tail == 0)


def test_first_chunk_is_immediate_and_close_reaches_upstream():
    released = []
    chunk = View([], 3, 40)

    def source(**kwargs):
        try:
            yield chunk, False
            pytest.fail("Reading ahead delays the first audio packet")
        finally:
            released.append(True)

    stream = adaptive(decoder(source))
    assert next(stream) == (chunk, False)
    stream.close()
    assert released == [True]


def test_prefix_only_final_and_same_model_next_request():
    def source(**kwargs):
        yield View([], 14, 40), False
        yield View([], 39, 40), True

    infer = decoder(source)
    for _ in range(2):
        view, end = list(adaptive(infer))
        assert view[0].start == 14 and end == (None, True)


@pytest.mark.parametrize("stream,split", [(False, True), (True, False), (False, False)])
def test_fixed_chunks_or_non_streaming_are_untouched(stream, split):
    result = object()
    opts = dict(streaming_mode=stream, mute_emb_sim_matrix=object() if split else None)

    def source(x, **kwargs):
        assert x == 3 and kwargs == opts
        return result

    assert decoder(source)(3, **opts) is result


def test_other_model_is_unchanged():
    def original():
        return None

    assert decoder(original, "v5") is original


def test_per_utterance_state_and_empty_flush():
    def source(**kwargs):
        yield View([], 0, 18), False
        yield View([], 17, 34), False
        yield None, True

    infer = decoder(source)
    a, b = adaptive(infer), adaptive(infer)
    for stream in [a, b]:
        assert next(stream)[0].start == 0
    for stream in [b, a]:
        assert next(stream)[0].start == 18
        assert next(stream) == (None, True)
        stream.close()
