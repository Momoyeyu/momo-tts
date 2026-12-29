"""Bounded v2 recovery before the first piece of an ordinary short Japanese reaction."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from momo_tts.engines.gpt_sovits.runtime import configure_dialogue


class Tokens:
    def __init__(self, values):
        self.values = values
        self.shape = (1, len(values))
        self.reads = 0

    def storage_offset(self):
        return 120

    def __getitem__(self, pos):
        row, width = pos
        assert row == slice(None) and width in (slice(None, 72), slice(-24, None))
        self.reads += 1
        return Tokens(self.values[width])

    def tolist(self):
        self.reads += 1
        return [self.values]


def attempt(n=12, remaining=52, tone=17):
    return Tokens([tone] * n + list(range(120, 120 + remaining)))


def session(*candidates):
    calls, closed = [], []

    def infer(*args, **options):
        call = len(calls)
        calls.append((args, options))
        try:
            yield from candidates[call]
        finally:
            closed.append(call)

    model = SimpleNamespace(infer_panel_naive=infer)
    prompt = dict(phones=[5] * 23, prompt_text="ここだよ。", prompt_lang="ja")

    def speak(inputs):
        yield from model.infer_panel_naive(
            *inputs["args"],
            streaming_mode=inputs["streaming_mode"],
            mute_emb_sim_matrix=None if inputs.get("fixed_length_chunk") else "mask",
            top_k=5,
            temperature=0.77,
            early_stop_num=inputs.get("limit", 1500),
        )

    cfg = SimpleNamespace(version="v2", mute_tokens={"v2": 5})
    pipe = SimpleNamespace(
        configs=cfg,
        run=speak,
        empty_cache=Mock(),
        prompt_cache=prompt,
        t2s_model=SimpleNamespace(model=model),
    )
    configure_dialogue(pipe, Mock(), Mock())
    params = dict(
        text="え、待って。",
        text_lang="ja",
        prompt_lang="ja",
        prompt_text=prompt["prompt_text"],
        text_split_method="cut0",
        streaming_mode=True,
        fixed_length_chunk=False,
        args=(object(), object(), object(), object()),
    )
    return pipe, params, calls, closed


@pytest.mark.parametrize(
    "text", ["え、待って。", "あ、すごい！", "ね、いいの？", "ん、ほんと", "もう、行く。"]
)
def test_one_local_retry_for_a_long_complete_stuck_vowel(text):
    old, better = attempt(), Tokens([8, 3, 2, 1] * 8)
    pipe, req, calls, closed = session([(old, True)], [(better, True)])
    request = dict(req, text=text)
    assert list(pipe.run(request)) == [(better, True)]
    assert request == {**req, "text": text}
    assert len(calls) == 2 and calls[0][0] == req["args"]
    assert calls[0][1]["early_stop_num"] == 1500
    assert calls[1] == (
        req["args"],
        dict(calls[0][1], early_stop_num=63, chunk_length=64, top_k=8, top_p=0.95, temperature=0.96),
    )
    assert closed == [0, 1]


@pytest.mark.parametrize(
    "update",
    [
        {"text": t}
        for t in (
            "あー、いいね。",
            "ねね、見て。",
            "あ、あ！",
            "ええ、すごい。",
            "ね、見てー！",
            "ううん、そう。",
            "ね、ゆっくりして。",
            "あ、待って…",
            "うそ。",
            "あ。待って。",
            "え、45？",
            "あ、出た出た。",
            "あ、そこそこ。",
            "あ、のんびりして。",
            "え、Go！",
            "そう、そう、そう。",
            "あ、待って！！",
            "あ、まだ、まだ。",
            "あ、 それ。",
            "あ、待って\n",
            "ね、ね、こっち。",
        )
    ]
    + [
        {"text_lang": "zh"},
        {"text_lang": "en"},
        {"prompt_lang": "zh"},
        {"prompt_text": ""},
        {"text_split_method": "cut5"},
        {"fixed_length_chunk": True},
        {"streaming_mode": False},
        {"speed_factor": 0.72},
    ],
)
def test_other_readings_do_not_inspect_tokens(update):
    old = attempt()
    pipe, req, calls, _ = session([(old, True)])
    assert list(pipe.run(dict(req, **update))) == [(old, True)]
    assert old.reads == 0 and len(calls) == 1


@pytest.mark.parametrize(
    "entry",
    [None, attempt(n=11), attempt(12, 51), attempt(39, 29, 5), Tokens([1, 2] * 55)],
)
def test_unrelated_pauses_and_repetitions_are_not_an_error(entry):
    pipe, req, calls, _ = session([(entry, True)])
    assert list(pipe.run(req)) == [(entry, True)]
    assert len(calls) == 1
    if entry is not None and entry.shape[1] < 64:
        assert entry.reads == 0


@pytest.mark.parametrize(
    "retry",
    [
        [],
        [(None, True)],
        [(attempt(5, 2), True)],
        [(attempt(46, 0, 5), True)],
        [(attempt(23, 7, 5), True)],
        [(attempt(12, 28), True)],
        [(attempt(10, 89), True)],
        [(attempt(2, 28), False)],
    ],
)
def test_invalid_second_attempt_keeps_the_entire_first_take(retry):
    old = attempt(17)
    pipe, req, calls, closed = session([(old, True)], retry)
    assert list(pipe.run(req)) == [(old, True)]
    assert len(calls) == 2 and closed == [0, 1]


def test_no_retry_or_read_ahead_while_the_first_packet_is_streaming():
    first = attempt()
    pipe, req, calls, closed = session([(first, False), (None, True)])
    frames = pipe.run(req)
    assert next(frames) == (first, False)
    assert first.reads == 0 and not closed
    frames.close()
    assert closed == [0] and len(calls) == 1
    assert pipe.prompt_cache["ref_audio_path"] is None


def test_a_repeat_on_a_later_packet_never_rewinds_or_merges_the_stream():
    first = Tokens([3, 4] * 10)
    other = attempt(20)
    other.storage_offset = lambda: 140
    pipe, req, calls, closed = session([(first, False), (other, True)])
    stream = pipe.run(req)
    assert next(stream) == (first, False)
    assert list(stream) == [(other, True)]
    assert other.reads == first.reads == 0
    assert len(calls) == 1 and closed == [0]


def test_an_empty_first_stream_does_not_leak_its_policy_to_another_request():
    whole = attempt()
    pipe, req, calls, closed = session([], [(whole, True)])
    assert not list(pipe.run(req))
    assert list(pipe.run(dict(req, text="ゆっくり話そうか。"))) == [(whole, True)]
    assert not whole.reads and closed == [0, 1]


def test_failed_second_decode_releases_both_streams_and_invalidates_features():
    def broken():
        raise RuntimeError("decoder failed")
        yield

    pipe, req, _, closed = session([(attempt(), True)], broken())
    with pytest.raises(RuntimeError, match="decoder failed"):
        list(pipe.run(req))
    assert closed == [0, 1]
    assert pipe.prompt_cache["ref_audio_path"] is None


@pytest.mark.parametrize("limit,cap", [(1500, 72), (-1, 72), (34, 34)])
@pytest.mark.parametrize("forced", [False, True])
def test_never_deliver_a_forced_stop_on_the_second_pass(limit, cap, forced):
    old = attempt(52)
    alternate = Tokens(list(range(100, 100 + cap + int(forced))))
    pipe, req, calls, closed = session([(old, True)], [(alternate, True)])
    expected = old if forced else alternate
    assert list(pipe.run(dict(req, limit=limit))) == [(expected, True)]
    assert calls[1][1]["early_stop_num"] == cap
    assert closed == [0, 1]


@pytest.mark.parametrize(
    "first",
    [
        attempt(312, 32, 5),
        attempt(40, 24, 5),
        Tokens([1, 2, 3, 4] * 28),
        Tokens([5] * 350),
    ],
)
def test_recover_an_unfinished_word_or_an_unreasonably_long_reaction(first):
    other = attempt(4, 24)
    pipe, req, calls, closed = session([(first, True)], [(other, True)])
    assert list(pipe.run(dict(req, text="あ、どうしよう。"))) == [(other, True)]
    assert len(calls) == 2 and closed == [0, 1]
    assert calls[1][0] == calls[0][0]


def test_spoken_content_is_required_even_after_a_long_gap():
    old = attempt(41, 32, 5)
    other = attempt(26, 9, 5)
    pipe, req, _, _ = session([(old, True)], [(other, True)])
    assert list(pipe.run(req)) == [(old, True)]


@pytest.mark.parametrize("n", [11, 12, 15, 24])
def test_mostly_mute_early_stop_can_recover_the_missing_words(n):
    old = Tokens([5] * (n - 1) + [3])
    other = Tokens([2, 4, 3] * 10)
    pipe, req, calls, closed = session([(old, True)], [(other, True)])
    assert list(pipe.run(req)) == [(other, True)]
    assert calls[1][1]["early_stop_num"] == 72
    assert closed == [0, 1]


@pytest.mark.parametrize("n", [12, 24, 25, 38, 63])
def test_short_audible_phrases_are_not_redrawn(n):
    old = Tokens([5] * (n - 4) + [1, 2, 3, 4])
    pipe, req, calls, closed = session([(old, True)])
    assert list(pipe.run(req)) == [(old, True)]
    assert len(calls) == 1 and closed == [0]
    if n > 32:
        assert not old.reads


@pytest.mark.parametrize("kana", ["ん？", "えっ、見て。", "あ、待って。"])
def test_nearly_empty_first_audio_can_be_replaced_without_dropping_the_second_group(kana):
    old = Tokens([5] * 24 + [4])
    other = Tokens([1, 2, 3, 4] * 4)
    pipe, req, calls, _ = session([(old, True)], [(other, True)])
    assert list(pipe.run(dict(req, text=kana))) == [(other if kana == "ん？" else old, True)]
    assert len(calls) == 2 and calls[1][1]["chunk_length"] > calls[1][1]["early_stop_num"]


def test_single_syllable_keeps_the_actors_long_take():
    old = Tokens([1] * 90)
    pipe, req, calls, _ = session([(old, True)])
    assert list(pipe.run(dict(req, text="あ！"))) == [(old, True)]
    assert len(calls) == 1 and old.reads == 0


@pytest.mark.parametrize("limit", [72, 1500, -1, 60])
@pytest.mark.parametrize("valid", [True, False])
def test_only_long_two_group_take_exhausting_full_cap_gets_one_last_draw(limit, valid):
    old = Tokens([1] * 112)
    cap = min(limit, 72) if limit > -1 else 72
    stopped = Tokens(list(range(cap + 1)))
    final = Tokens([7, 8, 9] * 11) if valid else stopped
    pipe, req, calls, closed = session([(old, True)], [(stopped, True)], [(final, True)])
    made_last_draw = cap == 72
    expected = final if made_last_draw and valid else old
    assert list(pipe.run(dict(req, limit=limit))) == [(expected, True)]
    assert closed == ([0, 1, 2] if made_last_draw else [0, 1])
    if made_last_draw:
        assert calls[1] == calls[2]


@pytest.mark.parametrize("retry", [[], [(None, True)], [(attempt(20, 25), True)], [(attempt(), False)]])
def test_unrelated_retry_failures_do_not_trigger_a_third_take(retry):
    old = Tokens([3, 4] * 60)
    pipe, req, calls, closed = session([(old, True)], retry)
    assert list(pipe.run(req)) == [(old, True)]
    assert closed == [0, 1]


def mixed(*packets, limit=1500):
    from momo_tts.engines.gpt_sovits.reactions import recover_mixed

    calls, closed = [], []

    def infer(*args, **kwargs):
        assert len(closed) == len(calls)
        n = len(calls)
        calls.append((args, kwargs))
        try:
            yield from packets[n]
        finally:
            closed.append(n)

    original = {"early_stop_num": limit, "temperature": 0.9, "streaming_mode": True}
    stream = recover_mixed(infer, ("phones", "pitch"), original, 5)
    return stream, calls, closed


@pytest.mark.parametrize("length", [12, 25, 80, 149])
def test_short_mixed_opening_is_immediate_even_if_the_tail_is_long(length):
    first, tail = Tokens([3] * length), Tokens([4] * 180)
    stream, calls, closed = mixed([(first, False), (tail, True)])
    assert next(stream) == (first, False)
    assert closed == [] and not first.reads
    assert list(stream) == [(tail, True)]
    assert len(calls) == 1 and closed == [0] and not tail.reads


def test_cancel_after_first_mixed_packet_closes_the_stream():
    first = Tokens([2] * 52)

    def original():
        yield first, False
        pytest.fail("Read past the first packet")

    stream, _, closed = mixed(original())
    assert next(stream) == (first, False)
    stream.close()
    assert closed == [0]


@pytest.mark.parametrize("tail", [[], [(None, True)], [(Tokens([2] * 8), True)]])
@pytest.mark.parametrize("limit", [-1, 68, 1500])
def test_extreme_mixed_take_replaced_only_after_finishing_original(tail, limit):
    first = Tokens([3] * 150)
    replacement = Tokens([2, 4] * 20)
    stream, calls, closed = mixed([(first, not tail), *tail], [(replacement, True)], limit=limit)
    assert list(stream) == [(replacement, True)] and closed == [0, 1]
    assert calls[0][0] == calls[1][0]
    cap = 68 if limit == 68 else 93
    assert calls[1][1]["chunk_length"] == cap + 1
    assert calls[1][1]["early_stop_num"] == cap


@pytest.mark.parametrize(
    "retry",
    [
        [],
        [(None, True)],
        [(Tokens(list(range(94))), True)],
        [(Tokens([7] * 41), True)],
        [(Tokens([1, 2] * 8), True)],
        [(Tokens([2, 3] * 22), False)],
    ],
)
def test_mixed_retry_cannot_drop_the_original_second_clause_if_it_fails(retry):
    packets = [(Tokens([2] * 166), False), (Tokens([4] * 9), True)]
    stream, _, closed = mixed(packets, retry)
    assert list(stream) == packets and closed == [0, 1]


@pytest.mark.parametrize(
    "packets",
    [
        [],
        [(None, True)],
        [(None, False), (Tokens([6] * 177), True)],
        [(Tokens([3] * 172), False)],
        [(Tokens([3] * 171), False), (Tokens([2] * 8), False), (None, True)],
    ],
)
def test_mixed_policy_cannot_restart_an_incomplete_or_multi_clause_decoder(packets):
    stream, calls, closed = mixed(packets)
    assert list(stream) == packets
    assert len(calls) == 1 and closed == [0]


def two_clauses(*packets, characters=6, limit=1500, profile=(5, 0.9, 0.77)):
    from momo_tts.engines.gpt_sovits.reactions import recover_mandarin

    calls, closed = [], []

    def infer(*args, **options):
        assert len(calls) == len(closed)
        n = len(calls)
        calls.append((args, options))
        try:
            yield from packets[n]
        finally:
            closed.append(n)

    options = dict(top_k=profile[0], top_p=profile[1], temperature=profile[2], early_stop_num=limit)
    return recover_mandarin(infer, ("phones", "features"), options, 5, characters), calls, closed


@pytest.mark.parametrize("characters", range(5, 11))
@pytest.mark.parametrize("offset,replace", [(-1, True), (0, False), (1, False)])
@pytest.mark.parametrize("short", [False, True])
def test_two_clause_bounds_are_for_recovery_not_cropping(characters, offset, replace, short):
    maximum = 10 * characters + 35
    count = 4 * characters + 3 + offset if short else maximum - offset
    original = Tokens([2] * count)
    second = Tokens([3, 4] * 24)
    result, calls, closed = two_clauses([(original, True)], [(second, True)], characters=characters)
    assert list(result) == [(second if replace else original, True)]
    assert closed == ([0, 1] if replace else [0])
    if replace:
        assert calls[0][0] == calls[1][0]
        assert calls[1][1]["early_stop_num"] == maximum
        assert calls[1][1]["chunk_length"] == maximum + 1


@pytest.mark.parametrize(
    "failure",
    [
        [],
        [(None, True)],
        [(Tokens([4, 2] * 12), True)],
        [(Tokens([4, 2] * 48), True)],
        [(Tokens([5] * 80), True)],
        [(Tokens([4, 2] * 21), False)],
    ],
)
def test_unusable_redraw_keeps_the_whole_spoken_sentence(failure):
    first = [(Tokens([5] * 145), False), (None, True)]
    output, calls, closed = two_clauses(first, failure)
    assert list(output) == first
    assert len(calls) == 2 and closed == [0, 1]


def test_unusually_long_chunk_with_only_eos_left_can_still_recover():
    first = [(Tokens([5] * 145), False), (None, True)]
    second = Tokens([2, 3] * 29)
    result, calls, closed = two_clauses(first, [(second, True)], limit=63)
    assert list(result) == [(second, True)] and closed == [0, 1]
    assert calls[1][1]["early_stop_num"] == 63


def test_no_redraw_before_cancellation_or_after_a_packet_was_sent():
    piece = Tokens([5] * 8)

    def packet():
        yield piece, False
        pytest.fail("read ahead into live speech")

    result, calls, closed = two_clauses(packet())
    assert next(result) == (piece, False)
    result.close()
    assert closed == [0] and len(calls) == 1
    chunks = [(piece, False), (Tokens([4] * 172), True)]
    result, calls, closed = two_clauses(chunks)
    assert list(result) == chunks and len(calls) == 1
    chunks = [(Tokens([4] * 172), False), (piece, False), (None, True)]
    result, calls, closed = two_clauses(chunks)
    assert list(result) == chunks and len(calls) == 1


@pytest.mark.parametrize("profile", [(5, 0.90, 0.77), (8, 0.92, 0.98), (15, 1.0, 1.0), (3, 0.80, 0.60)])
def test_first_take_only_tunes_the_two_standard_profiles(profile):
    valid = [(Tokens([3, 4] * 25), True)]
    result, calls, closed = two_clauses(valid, profile=profile)
    assert list(result) == valid and closed == [0]
    observed = tuple(calls[0][1][k] for k in ("top_k", "top_p", "temperature"))
    assert observed == ((8, 0.94, 0.95) if profile[:2] in [(5, 0.9), (8, 0.92)] else profile)


def hum(count):
    # Synthetic categorical pattern, with no real voice codes or recording.
    return Tokens(([7, 9, 10, 7, 12] * (1 + count // 5))[:count])


@pytest.mark.parametrize("n", [23, 24, 72, 128])
def test_alternating_hum_check_is_short_and_does_not_consume_silence(n):
    from momo_tts.engines.gpt_sovits.reactions import _humming

    assert _humming(hum(n), 5) == (n >= 24)
    for seq in [[5] * 84, [5, 1, 5, 2] * 40, list(range(72)) + [3, 4, 5, 6] * 25, list(range(120))]:
        assert not _humming(Tokens(seq), 5)


@pytest.mark.parametrize("lang", ["zh", "ja"])
@pytest.mark.parametrize("replacement", ["ok", "whisper", "another_hum", "cutoff"])
def test_early_replacement_has_to_be_complete_and_voiced(lang, replacement):
    first = hum(90)
    other = {
        "ok": Tokens(list(range(40, 86))),
        "whisper": Tokens([5] * 32),
        "another_hum": hum(54),
        "cutoff": Tokens(list(range(94))),
    }[replacement]
    packets = [(first, True)], [(other, True)]
    if lang == "zh":
        stream, calls, closed = mixed(*packets)
    else:
        pipe, params, calls, closed = session(*packets)
        stream = pipe.run(dict(params, text="ねえ、まだ起きてる？"))
    assert list(stream) == [(other if replacement == "ok" else first, True)]
    assert len(calls) == 2 and closed == [0, 1]
    assert calls[1][0] == calls[0][0]
    assert calls[1][1]["early_stop_num"] == 93


@pytest.mark.parametrize("length", [114, 115, 149])
def test_long_mixed_complete_take_keeps_the_words_and_does_not_restart_after_audio(length):
    original = Tokens(list(range(300, 300 + length)))
    retry = Tokens(list(range(40, 114)))
    stream, calls, closed = mixed([(original, True)], [(retry, True)])
    assert list(stream) == [(retry if length >= 115 else original, True)]
    assert len(calls) == len(closed) == (2 if length >= 115 else 1)


def test_mandarin_hum_can_be_redrawn_only_before_delivery_and_after_natural_end():
    first = hum(54)
    tail = Tokens(list(range(200, 290)))
    answer = Tokens(list(range(104, 157)))
    old = [(first, False), (tail, False), (None, True)]
    for replacement, expected in [(answer, [(answer, True)]), (hum(50), old)]:
        stream, calls, closed = two_clauses(old, [(replacement, True)])
        assert list(stream) == expected
        assert closed == [0, 1]
        assert calls[1][0] == calls[0][0]
    # No unbounded read-ahead when the continuation isn't complete.
    growing = [*old[:2], (tail, False), (None, True)]
    stream, calls, closed = two_clauses(growing)
    assert list(stream) == growing
    assert closed == [0] and len(calls) == 1


def test_unrelated_japanese_and_intentional_holds_do_not_enter_hum_recovery():
    for text in [
        "あー、まだ起きてる？",
        "ねえ……まだ起きてる？",
        "んー。",
        "そう、そう、そう。",
        "今日はどうだった？",
    ]:
        first = hum(90)
        pipe, req, calls, closed = session([(first, True)])
        assert list(pipe.run(dict(req, text=text))) == [(first, True)]
        assert closed == [0] and len(calls) == 1 and not first.reads


def test_a_real_nonterminal_japanese_packet_never_waits_for_the_next_one():
    first = hum(88)
    pipe, req, calls, closed = session([(first, False), (None, True)])
    stream = pipe.run(dict(req, text="ねえ、まだ起きてる？"))
    assert next(stream) == (first, False)
    assert not first.reads and not closed and len(calls) == 1
    stream.close()
    assert closed == [0]


@pytest.mark.parametrize("n,redraw", [(95, False), (96, True), (123, True)])
def test_allow_one_last_try_only_for_a_hum_beyond_the_sentence_budget(n, redraw):
    old = hum(n)
    failed = Tokens([5] * 51)
    clear = Tokens(list(range(101, 168)))
    stream, _, closed = two_clauses([(old, True)], [(failed, True)], [(clear, True)])
    assert list(stream) == [(clear if redraw else old, True)]
    assert closed == ([0, 1, 2] if redraw else [0, 1])


def test_failed_replacement_never_discards_the_fallback_or_keeps_retrying():
    old = hum(120)
    failed = [(Tokens([5] * 61), True)]
    stream, calls, closed = two_clauses([(old, True)], failed, failed)
    assert list(stream) == [(old, True)]
    assert len(calls) == 3 and closed == [0, 1, 2]


@pytest.mark.parametrize("packets,redraw", [(3, True), (5, True), (6, False)])
def test_hum_recovery_bounds_lookahead_even_for_tiny_packets(packets, redraw):
    first = hum(44)
    brief = (Tokens([8, 9]), False)
    original = [(first, False), *([brief] * (packets - 1)), (None, True)]
    clear = Tokens(list(range(120, 182)))
    stream, calls, closed = two_clauses(original, [(clear, True)])
    assert list(stream) == ([(clear, True)] if redraw else original)
    assert closed == ([0, 1] if redraw else [0])


def test_humming_evidence_does_not_assume_all_short_vowel_attacks_are_stuck():
    from momo_tts.engines.gpt_sovits.reactions import _humming

    brief = [3, 4, 1] * 6 + [2, 6, 7, 8, 9, 5]
    assert _humming(Tokens(brief), 5)
    assert not _humming(Tokens(brief + list(range(12, 52))), 5)


@pytest.mark.parametrize(
    "text", ["うん、聞いてるよ。", "はい、どうぞ。", "うん、そっか。", "ね、見てくれた？"]
)
def test_japanese_short_second_word_is_not_lost_when_the_decoder_finishes_too_soon(text):
    old, complete = Tokens(list(range(13))), Tokens(list(range(104, 148)))
    pipe, req, calls, closed = session([(old, True)], [(complete, True)])
    request = dict(req, text=text)
    memory = pipe.prompt_cache.copy()
    assert list(pipe.run(request)) == [(complete, True)]
    assert closed == [0, 1]
    assert calls[1][0] == calls[0][0] == req["args"]
    assert calls[1][1]["early_stop_num"] == 72
    assert calls[1][1]["chunk_length"] == 73
    assert pipe.prompt_cache == memory and request["text"] == text


@pytest.mark.parametrize("length", [23, 24, 27, 28, 29, 40])
def test_japanese_cue_does_not_replace_a_normal_or_incomplete_packet(length):
    original = Tokens(list(range(140, 140 + length)))
    replacement = Tokens(list(range(200, 241)))
    pipe, req, calls, ended = session([(original, True)], [(replacement, True)])
    assert list(pipe.run(dict(req, text="うん、聞いてるよ。"))) == [
        (replacement if length < 28 else original, True)
    ]
    assert len(ended) == len(calls) == (2 if length < 28 else 1)
    pipe, req, calls, ended = session([(original, False), (None, True)])
    first = pipe.run(dict(req, text="うん、聞いてるよ。"))
    assert next(first) == (original, False)
    assert not ended and len(calls) == 1
    first.close()
    assert ended == [0]


@pytest.mark.parametrize(
    "text,expected", [("うっ、ずるい！", 31), ("うん、そっか。", None), ("えっ？", None)]
)
def test_only_a_stop_followed_by_a_comma_needs_extra_opening_context(text, expected):
    full = Tokens(list(range(30, 70)))
    pipe, req, calls, _ = session([(full, True)])
    assert list(pipe.run(dict(req, text=text))) == [(full, True)]
    assert calls[0][1].get("chunk_length") == expected


def test_japanese_sustained_gasp_does_not_become_a_shorter_gasp():
    old = Tokens(list(range(30, 60)) + [3, 4, 2] * 8)
    short = Tokens(list(range(130, 162)))
    complete = Tokens(list(range(180, 230)))
    pipe, req, calls, closed = session([(old, True)], [(short, True)], [(complete, True)])
    assert list(pipe.run(dict(req, text="うっ、ずるい！"))) == [(complete, True)]
    assert len(calls) == 3 and closed == [0, 1, 2]


@pytest.mark.parametrize("limit", [12, 35, 72, 1500])
def test_japanese_retry_limit_and_original_fallback(limit):
    first = Tokens(list(range(11)))
    cutoff = Tokens(list(range(min(limit, 72) + 1)))
    pipe, req, calls, closed = session([(first, True)], [(cutoff, True)], [(cutoff, True)])
    assert list(pipe.run(dict(req, text="ね、見てくれた？", limit=limit))) == [(first, True)]
    assert len(calls) == 3 and closed == [0, 1, 2]
    assert all(c[1]["early_stop_num"] == min(limit, 72) for c in calls[1:])


@pytest.mark.parametrize("retry_duration", [24, 25, 28])
def test_a_second_gasp_does_not_replace_a_cut_off_japanese_response(retry_duration):
    old = Tokens(list(range(100, 125)))
    too_short = Tokens(list(range(200, 200 + retry_duration)))
    complete = Tokens(list(range(300, 329)))
    pipe, req, calls, closed = session([(old, True)], [(too_short, True)], [(complete, True)])
    assert list(pipe.run(dict(req, text="えっ、待って。"))) == [(complete, True)]
    assert len(calls) == 3 and closed == [0, 1, 2]


def test_an_equally_short_japanese_retry_never_displaces_the_original_take():
    old = Tokens(list(range(100, 125)))
    held = Tokens(list(range(200, 225)))
    pipe, req, calls, closed = session([(old, True)], [(held, True)], [(held, True)])
    assert list(pipe.run(dict(req, text="えっ、待って。"))) == [(old, True)]
    assert len(calls) == 3 and closed == [0, 1, 2]
