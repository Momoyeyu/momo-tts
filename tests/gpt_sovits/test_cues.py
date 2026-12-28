"""Pin the cross-language behavior without loading weights, torch, or real voices."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from momo_tts.engines.gpt_sovits.chunks import short_cue
from momo_tts.engines.gpt_sovits.runtime import configure_dialogue

REQUEST = {
    "prompt_text": "まだ起きてる？",
    "prompt_lang": "ja",
    "text": "不许看！",
    "text_lang": "zh",
    "streaming_mode": True,
    "fixed_length_chunk": False,
    "text_split_method": "cut0",
}


@pytest.mark.parametrize("ending", ["", "。", "！", "？", ".", "!", "?"])
@pytest.mark.parametrize("text", ["别怕", "不许看", "我才没有", "你刚刚笑了", "别点旁边那个"])
def test_short_cue_only_counts_characters(text, ending):
    assert short_cue(dict(REQUEST, text=text + ending)) == len(text)


@pytest.mark.parametrize(
    "update",
    [
        {"prompt_text": ""},
        {"prompt_text": " "},
        {"prompt_lang": "zh"},
        {"prompt_lang": "en"},
        {"text_lang": "ja"},
        {"text_lang": "en"},
        {"text_lang": "all_zh"},
        {"streaming_mode": False},
        {"fixed_length_chunk": True},
        {"text_split_method": "cut5"},
        *(
            {"text": s}
            for s in [
                "",
                "嗯。",
                "你怎么还没睡呀",
                "你看！等等！",
                "别、别走",
                "看 你",
                "不许看…",
                "っ我",
                "第1次",
                "打开QQ",
                "momo",
                "好\n吧",
                "别走!!",
                "。不要看",
            ]
        ),
    ],
)
def test_leave_unsupported_requests_alone(update):
    assert short_cue({**REQUEST, **update}) == 0


class Row:
    """Record semantic spans. No device read or tensor materialization is needed."""

    def __init__(self, *shape, begin=0):
        self.shape = shape
        self.begin = begin

    def __getitem__(self, item):
        *leading, span = item
        assert leading == [slice(None)] * (len(self.shape) - 1)
        a, b, step = span.indices(self.shape[-1])
        assert step == 1
        return Row(*self.shape[:-1], b - a, begin=self.begin + a)


class Lengths:
    shape = (1,)

    def __init__(self, count):
        self.count = count

    def __sub__(self, amount):
        return Lengths(self.count - amount)


def arguments(prefix, size):
    width = prefix + 2 * size + 1 + int(size < 4)
    return Row(1, width), Lengths(width), Row(1, 120), Row(1, 1024, width)


def fixture():
    recorded = []

    def infer(*args, **kwargs):
        recorded.append((args, kwargs))
        yield None, True

    def run(inputs):
        v = inputs["args"]
        yield from model.infer_panel_naive(
            *v, max_len=v[0].shape[-1], streaming_mode=True, mute_emb_sim_matrix=object()
        )

    model = SimpleNamespace(infer_panel_naive=infer)
    cache = {
        "phones": [1] * 13,
        "prompt_lang": "ja",
        "prompt_text": REQUEST["prompt_text"],
        "prompt_semantic": object(),
        "refer_spec": object(),
    }
    pipe = SimpleNamespace(
        configs=SimpleNamespace(version="v2"),
        run=run,
        empty_cache=Mock(),
        prompt_cache=cache,
        t2s_model=SimpleNamespace(model=model),
    )
    configure_dialogue(pipe, Mock(), Mock())
    return pipe, recorded


@pytest.mark.parametrize("size", range(2, 7))
def test_reference_spectrum_stays_intact_only_the_semantic_prefix_changes(size):
    pipe, seen = fixture()
    original = pipe.prompt_cache.copy()
    args = arguments(13, size)
    request = dict(REQUEST, text="长" * size + "。", args=args)
    assert list(pipe.run(request)) == [(None, True)]
    (ids, lengths, prompt, bert), options = seen.pop()
    assert ids.begin == bert.begin == 13 + int(size < 4)
    assert ids.shape[-1] == lengths.count == options["max_len"] == bert.shape[-1] == 2 * size + 1
    assert (prompt.shape, prompt.begin) == ((1, 12), 103)
    assert pipe.prompt_cache == original
    assert request["prompt_text"] == original["prompt_text"]
    assert all(row.begin == 0 for row in (args[0], args[2], args[3]))
    list(pipe.run(dict(request, text_lang="ja")))
    assert seen.pop()[0] == args


@pytest.mark.parametrize(
    "bad",
    [
        (0, Row(2, 21)),
        (0, Row(1, 20)),
        (1, Row(2)),
        (2, None),
        (2, Row(1, 3)),
        (2, Row(2, 90)),
        (2, Row(90)),
        (3, Row(1, 1024, 19)),
        (3, Row(2, 1024, 21)),
    ],
)
def test_unexpected_frontend_layout_passes_through(bad):
    pipe, seen = fixture()
    args = list(arguments(13, 3))
    args[bad[0]] = bad[1]
    list(pipe.run(dict(REQUEST, args=args)))
    assert seen.pop()[0] == tuple(args)


def test_cancel_and_other_pipelines_do_not_inherit_the_cue():
    pipe, seen = fixture()
    other, independent = fixture()
    args = arguments(13, 3)
    generator = pipe.run(dict(REQUEST, args=args))
    assert next(generator) == (None, True)
    assert seen.pop()[0][2].shape[-1] == 12

    def outside_frame(p):
        list(p.t2s_model.model.infer_panel_naive(*args, streaming_mode=True, mute_emb_sim_matrix=object()))

    outside_frame(other)
    assert independent.pop()[0] == args
    generator.close()
    outside_frame(pipe)
    assert seen.pop()[0] == args
    assert pipe.prompt_cache["prompt_text"] is None


def test_benchmark_uses_the_real_utterance_policy_and_original_recording():
    import json
    from pathlib import Path
    from uuid import UUID

    from momo_tts.audio.reference import Voice
    from momo_tts.contracts.speech import SpeechRequest
    from momo_tts.engines.gpt_sovits.delivery import payload, segments
    from momo_tts.engines.gpt_sovits.worker import TTSRequest

    voice = Voice(b"example", "まだ起きてる？", "ja")
    path = Path(__file__).parents[1] / "benchmarks/short-cues.json"
    lengths = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        query = SpeechRequest(request_id=UUID(int=1), reference_id="fixture", **item)
        assert segments(query.text, query.language) == [query.text]
        request = TTSRequest.model_validate(payload(query, voice, query.text))
        assert request.ref_audio == voice.base64() and request.prompt_text == voice.transcript
        assert request.prompt_lang == "ja" and request.streaming_mode == 2
        # api_v2.py converts mode 2 to adaptive streaming before calling run().
        params = request.model_dump()
        params.update(streaming_mode=True, fixed_length_chunk=False)
        lengths.append(short_cue(params))
    assert lengths == [2, 2, 3, 3, 3, 4, 4, 5, 5, 6] + [0] * 7
