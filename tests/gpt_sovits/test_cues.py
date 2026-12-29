"""Pin the cross-language behavior without loading weights, torch, or real voices."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from momo_tts.engines.gpt_sovits.chunks import dialogue_line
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
    assert dialogue_line(dict(REQUEST, text=text + ending)).mandarin == len(text)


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
    assert dialogue_line({**REQUEST, **update}) is None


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
        pipe.last_input = inputs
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
        configs=SimpleNamespace(version="v2", mute_tokens={"v2": 5}),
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


@pytest.mark.parametrize(
    "text,count",
    [
        ("Hi，我是 默默", 4),
        ("No，先别按。", 3),
        ("OK， 行吧！", 2),
        ("hello，今天辛苦了", 5),
        ("Wait，等我一小会儿？", 6),
    ],
)
def test_leading_word_keeps_every_target_phone_and_only_rewrites_the_spoken_copy(text, count):
    pipe, seen = fixture()
    prompt = pipe.prompt_cache.copy()
    width = 13 + 4 + 2 * count + 1
    args = (Row(1, width), Lengths(width), Row(1, 120), Row(1, 1024, width))
    request = dict(REQUEST, text=text, args=args)
    line = dialogue_line(request)
    assert line.mixed and line.mandarin == count and not line.reaction
    assert list(pipe.run(request)) == [(None, True)]
    (phones, lengths, semantic, bert), options = seen.pop()
    assert phones.begin == bert.begin == 13
    assert lengths.count == options["max_len"] == phones.shape[-1] == bert.shape[-1] == width - 13
    assert (semantic.shape, semantic.begin) == ((1, 12), 103)
    assert pipe.last_input == dict(request, text=text.replace("，", ", ", 1))
    assert pipe.prompt_cache == prompt and request["text"] == text
    list(pipe.run(dict(request, text_lang="ja")))
    assert seen.pop()[0] == args
    assert pipe.last_input["text"] == text


@pytest.mark.parametrize(
    "text",
    [
        "A，好的",
        "Please，别走",
        "No，行",
        "OK，等一下再去吃饭",
        "No，别、别走",
        "OK， 等1秒",
        "Hi,你好",
        "Hi，先等。再走",
        "Hi，等我！!",
        "Stop，  我  先  看  看",
        "OK，\t先等等",
        "Hi，起床\n",
    ],
)
def test_do_not_guess_a_mixed_language_boundary(text):
    assert dialogue_line(dict(REQUEST, text=text)) is None


@pytest.mark.parametrize(
    "update",
    [
        {"speed_factor": 0.95},
        {"streaming_mode": False},
        {"fixed_length_chunk": True},
        {"text_split_method": "cut5"},
        {"prompt_lang": "zh"},
        {"prompt_text": ""},
    ],
)
def test_mixed_line_uses_normal_path_outside_the_streaming_policy(update):
    request = dict(REQUEST, text="Hi，早上好。", **update)
    assert dialogue_line(request) is None


@pytest.mark.parametrize("width", [13, 20])
def test_skip_shortening_if_initial_word_has_no_phones(width):
    pipe, seen = fixture()
    args = (Row(1, width), Lengths(width), Row(1, 120), Row(1, 1024, width))
    list(pipe.run(dict(REQUEST, text="Hi，早上好。", args=args)))
    assert seen.pop()[0] == args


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
        line = dialogue_line(params)
        lengths.append(line.mandarin if line else 0)
    assert lengths == [2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 0, 0, 5, 0, 0, 0, 0]


@pytest.mark.parametrize("comma", ["，", ","])
@pytest.mark.parametrize(
    "lead,tail",
    [
        ("嗯", "我听到了"),
        ("等下", "先别关"),
        ("慢点说", "不着急"),
        ("今天好累", "想睡觉了"),
        ("我刚才听见了", "再来一次"),
    ],
)
def test_a_mandarin_comma_is_kept_with_both_clauses_and_the_original_voice(comma, lead, tail):
    pipe, calls = fixture()
    text = lead + comma + tail + "。"
    expected = 2 * (len(lead) + len(tail)) + 2
    first_target = 13 + int(len(lead) < 4)
    width = first_target + expected
    inputs = (Row(1, width), Lengths(width), Row(1, 120), Row(1, 1024, width))
    request = dict(REQUEST, text=text, args=inputs)
    before = pipe.prompt_cache.copy()
    assert list(pipe.run(request)) == [(None, True)]
    (phones, lengths, semantic, bert), options = calls.pop()
    assert phones.begin == bert.begin == first_target
    assert phones.shape[-1] == bert.shape[-1] == lengths.count == options["max_len"] == expected
    assert (semantic.shape, semantic.begin) == ((1, 12), 103)
    assert pipe.last_input == request and pipe.prompt_cache == before
    # The next request can opt out without replacing the cached voice.
    list(pipe.run(dict(request, speed_factor=0.90)))
    assert calls.pop()[0] == inputs


@pytest.mark.parametrize("width", [26, 27, 29, 30])
def test_mismatched_comma_layout_never_discards_the_lead(width):
    pipe, calls = fixture()
    args = (Row(1, width), Lengths(width), Row(1, 120), Row(1, 1024, width))
    request = dict(REQUEST, text="等一下，先别点。", args=args)
    assert list(pipe.run(request)) == [(None, True)]
    sent, options = calls.pop()
    assert sent == args and options["max_len"] == width


@pytest.mark.parametrize(
    "lang,text",
    [
        ("zh", "好，行。"),
        ("zh", "收到，明天记得提醒我去公园。"),
        ("zh", "嗯，…要再试吗？"),
        ("zh", "别点，那个，先等等。"),
        ("zh", "走吧，等 1 分钟。"),
        ("zh", "好吧，先别走\n"),
        ("ja", "おかえり……待ってたよ。"),
        ("ja", "ああ、待って、そこ、ダメ。"),
        ("ja", "約束！"),
        ("ja", "えっ？…いたの？"),
        ("ja", "ねえ、明日の朝ごはんはなににしようか？"),
    ],
)
def test_unrelated_dialogue_uses_the_pinned_decoder(lang, text):
    assert dialogue_line(dict(REQUEST, text=text, text_lang=lang)) is None


@pytest.mark.parametrize(
    "text", ["おかえり。", "ね、もう一回だけ。", "えへへ、どう？", "ふふん。ごまかしても、だめ。"]
)
def test_stall_protection_is_independent_of_the_japanese_reaction_retry(text):
    line = dialogue_line(dict(REQUEST, text=text, text_lang="ja"))
    assert line is not None and line.reaction == 0 and not line.mandarin


class Spectrum:
    """Expose the same last-axis energy operations as a single cached reference."""

    def __init__(self, levels):
        self.shape = (1, 1025, len(levels))
        self.levels = levels

    def float(self):
        return self

    def square(self):
        return self

    def mean(self, dim):
        assert dim == 1
        return self

    def sqrt(self):
        return self

    def flatten(self):
        return self

    def max(self):
        return max(self.levels)

    def __ge__(self, floor):
        return Positions([i for i, v in enumerate(self.levels) if v >= floor])


class Positions(list):
    def nonzero(self):
        return self

    def flatten(self):
        return self

    def numel(self):
        return len(self)


@pytest.mark.parametrize("frames,codes", [(0, 0), (1, 0), (4, 0), (6, 3), (10, 5), (28, 14), (72, 36)])
def test_avoid_silent_semantic_prefix_without_modifying_the_reference(frames, codes):
    pipe, seen = fixture()
    levels = [0.3] * (210 - frames) + [0.00007] * frames
    saved = levels.copy()
    spectrum = Spectrum(levels)
    pipe.prompt_cache["refer_spec"] = [(spectrum, None)]
    args = arguments(13, 4)
    request = dict(REQUEST, text="想我了吗？", args=args)
    assert list(pipe.run(request)) == [(None, True)]
    (phones, _, context, bert), _ = seen.pop()
    assert context.shape == (1, 12) and context.begin == 103 - codes
    assert phones.begin == bert.begin == 13 and levels == saved
    assert pipe.prompt_cache["refer_spec"][0][0] is spectrum
    assert pipe.prompt_cache["prompt_text"] == REQUEST["prompt_text"]
    assert args[2].begin == 0


@pytest.mark.parametrize(
    "levels",
    [
        [0.2] * 100 + [0] * 100 + [0.05] * 10,
        [0.1] * 6 + [0] * 204,
        [0] * 210,
        [0.7] * 40 + [0] * 210,
    ],
)
def test_uncertain_or_mismatched_spectrum_and_internal_silence_are_ignored(levels):
    pipe, seen = fixture()
    pipe.prompt_cache["refer_spec"] = [(Spectrum(levels), None)]
    list(pipe.run(dict(REQUEST, text="等一等。", args=arguments(13, 3))))
    assert seen.pop()[0][2].begin == 103


def test_silence_offset_never_leaks_across_references_or_into_two_clauses():
    pipe, seen = fixture()
    long_tail = Spectrum([0.45] * 180 + [0.0001] * 30)
    short_tail = Spectrum([0.35] * 210)
    for spectrum, expected in [(long_tail, 88), (short_tail, 103), (long_tail, 88)]:
        pipe.prompt_cache["refer_spec"] = [(spectrum, None)]
        list(pipe.run(dict(REQUEST, text="先别点。", args=arguments(13, 3))))
        assert seen.pop()[0][2].begin == expected
    width = 13 + 1 + 2 * 6 + 2
    args = Row(1, width), Lengths(width), Row(1, 120), Row(1, 1024, width)
    list(pipe.run(dict(REQUEST, text="等等，别急着开。", args=args)))
    emitted = seen.pop()[0]
    assert emitted[2].begin == 103
    assert emitted[0].begin == 14


@pytest.mark.parametrize("rate", [0.909, 0.911, 0.94, 0.96, 1.0, 1.086])
@pytest.mark.parametrize(
    "text,count,lead,pauses",
    [
        ("等一下，先别点。", 6, 3, 1),
        ("不要点,先取消", 6, 3, 1),
        ("哎？别走呀，我开玩笑的。", 9, 1, 2),
        ("等等……那个，先留着。", 7, 2, 2),
        ("嗯…听到了，我也是。", 7, 1, 2),
        ("你听！别急，我还在呢。", 8, 2, 2),
        ("让我想想……对，在这儿。", 8, 4, 2),
    ],
)
def test_slow_delivery_and_a_pause_before_the_comma_keep_the_whole_target(text, count, lead, pauses, rate):
    pipe, calls = fixture()
    # Upstream adds a period before short openings and one at the end
    # when missing. Two adjacent ellipses collapse into one pause.
    padded = int(lead < 4)
    size = 13 + padded + 2 * count + pauses + 1
    args = (Row(1, size), Lengths(size), Row(1, 120), Row(1, 1024, size))
    request = dict(REQUEST, text=text, args=args, speed_factor=rate)
    first = 13 + (padded if pauses == 1 else 0)
    original = pipe.prompt_cache.copy()
    assert list(pipe.run(request)) == [(None, True)]
    (phones, lengths, prompt, bert), options = calls.pop()
    assert phones.begin == bert.begin == first
    assert phones.shape[1] == bert.shape[-1] == lengths.count == options["max_len"] == size - first
    assert prompt.begin == 103 and prompt.shape == (1, 12)
    assert pipe.last_input == request
    assert pipe.prompt_cache == original
    assert not calls


@pytest.mark.parametrize(
    "change",
    [
        {"speed_factor": 0.90},
        {"prompt_lang": "zh"},
        {"text_split_method": "cut5"},
        {"fixed_length_chunk": True},
        {"text": "等等……先不要点，请再确认一下。"},
        {"text": "嗯？看，哦。"},
        {"text": "等等？！要看，一会儿。"},
        {"text": "刚才…先关掉，按 F12。"},
        {"text": "嗯，别走，我开玩笑的。"},
        {"text": "别点，等一下……好吗？"},
        {"text": "先看\n看，别着急。"},
    ],
)
def test_punctuation_policy_does_not_guess_other_layouts(change):
    request = dict(REQUEST, text="哎？别走呀，我开玩笑的。")
    assert dialogue_line({**request, **change}) is None


def test_mismatched_hesitant_line_keeps_raw_inputs_but_still_breaks_stalls(monkeypatch):
    from momo_tts.engines.gpt_sovits import chunks

    calls = []

    def guarded(model, source):
        calls.append(model)
        yield from source

    monkeypatch.setattr(chunks, "avoid_stall", guarded)
    pipe, recorded = fixture()
    args = arguments(13, 4)
    request = dict(REQUEST, text="诶？看那里，有小鸟。", args=args)
    assert list(pipe.run(request)) == [(None, True)]
    assert calls == [pipe.t2s_model.model]
    assert recorded.pop()[0] == args
    list(pipe.run(dict(request, text="嗯，别走，我开玩笑的。")))
    assert len(calls) == 1
