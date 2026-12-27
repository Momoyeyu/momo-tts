"""Speech pacing and reference integrity at the boundary between dialogue and the engines."""

import struct
from uuid import uuid4

import pytest

from momo_tts.audio.pauses import Pauses
from momo_tts.audio.reference import Voice
from momo_tts.contracts.speech import Intent, SpeechRequest
from momo_tts.engines.gpt_sovits.delivery import payload as gpt_payload
from momo_tts.engines.index_tts.delivery import controls, payload, segments


def request(text, language="zh", **intent):
    return SpeechRequest(
        text=text, language=language, intent=Intent(**intent), reference_id="clip", request_id=uuid4()
    )


@pytest.mark.parametrize(
    ("language", "text"),
    [
        ("zh", "等等，等等！先别点确认。"),
        ("ja", "もう一回、もう一回だけ。"),
        ("en", "No, no. Not yet."),
    ],
)
@pytest.mark.parametrize("mood", ["neutral", "quiet", "comfort", "bright"])
def test_index_limits_generated_loops_without_touching_repeated_words(language, text, mood):
    query = request(text, language, mood=mood)
    source = Voice(b"example", "隣で待ってるよ。", "ja")
    params = controls(query.intent, language)
    assert params["no_repeat_ngram_size"] == 12
    assert params["num_beams"] == 2
    assert segments(text, language) == [text]
    body = payload(query, source, text)
    assert body["input"] == text
    assert body["language"] == language
    assert body["reference_audio"] == source.base64()
    assert "no_repeat_ngram_size" not in body
    assert "transcript" not in body


@pytest.mark.parametrize("rate", [16000, 22050, 32000, 44100, 48000])
@pytest.mark.parametrize(
    ("intent", "limit"),
    [
        ({"mood": "bright"}, 300),
        ({}, 380),
        ({"mood": "comfort"}, 500),
        ({"scene": "night"}, 520),
    ],
)
def test_dialogue_keeps_breaths_and_speech_but_bounds_empty_gaps(rate, intent, limit):
    query = request("今天怎么样？还好吗？", **intent)
    size = rate // 100
    wave = struct.pack("<hh", 580, -580) * size
    near_zero = struct.pack("<h", -24)
    pause = near_zero * (rate * 3)
    breath = struct.pack("<hh", -25, 25) * (size * 3)
    input_audio = wave + pause + breath + pause + wave
    timing = Pauses.for_speech(rate, query)
    assert timing.feed(wave) == wave
    reference = Pauses.for_speech(rate, query).feed(input_audio, final=True)
    for block_size in (14, 513, 4096):
        trimmer = Pauses.for_speech(rate, query)
        pieces = [
            trimmer.feed(input_audio[i : i + block_size]) for i in range(0, len(input_audio), block_size)
        ]
        assert b"".join(pieces) + trimmer.feed(b"", final=True) == reference
    left, right = reference.split(breath)
    assert left.startswith(wave) and right.endswith(wave)
    for silence in (left[len(wave) :], right[: -len(wave)]):
        assert silence == near_zero * (len(silence) // 2)
        assert limit - 1 <= len(silence) * 500 / rate <= limit + 21


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("ちょっと……待って。", {}),
        ("Just... a little.", {}),
        ("先停一下。", {"pace": "slower"}),
        ("Keep your place. " * 12, {}),
        ("别急。\n这一段慢慢来。", {}),
    ],
)
def test_deliberate_pauses_keep_the_original_limit(text, intent):
    trimmer = Pauses.for_speech(16000, request(text, **intent))
    audio = b"aa" * 1600 + b"\0\0" * 12800 + b"bb" * 1600
    assert trimmer.feed(audio, final=True) == audio


def test_japanese_voice_transcript_is_independent_of_mandarin_output():
    voice = Voice(b"tone", "待って、まだだよ。", "ja")
    text = "你等一下，我刚刚还没讲完。"
    body = gpt_payload(request(text), voice, text)
    assert body["text_lang"] == "zh" and body["prompt_lang"] == "ja"
    assert body["prompt_text"] == voice.transcript and body["text"] == text
    assert body["ref_audio"] == voice.base64()


@pytest.mark.parametrize(
    ("text", "language", "prompt_language", "method", "sampling"),
    [
        ("还想玩？", "zh", "ja", "cut0", (5, 0.9, 0.77)),
        ("你等等，我先看一下。", "zh", "ja", "cut0", (5, 0.9, 0.77)),
        ("你等等，我先看一下哦。", "zh", "ja", "cut0", (8, 0.92, 0.98)),
        ("别急着走，我还有话没说完呢。", "zh", "ja", "cut0", (8, 0.92, 0.98)),
        ("别急着走,我还有话没说完呢。", "zh", "ja", "cut0", (8, 0.92, 0.98)),
        ("别急着走，我还有句话没说完呢。", "zh", "ja", "cut5", (8, 0.9, 0.87)),
        ("等等，听我，我也要看。", "zh", "ja", "cut5", (8, 0.9, 0.87)),
        ("别急,我在，慢慢说呀。", "zh", "ja", "cut5", (8, 0.9, 0.87)),
        ("喂,喂,你有没有在听呀？", "zh", "ja", "cut5", (8, 0.9, 0.87)),
        ("你刚才是不是在偷看我呀？", "zh", "ja", "cut5", (8, 0.9, 0.87)),
        ("我没忘记！我只是有点忙。", "zh", "ja", "cut5", (8, 0.9, 0.87)),
        ("别急着走，我还有话没说完呢。", "zh", "zh", "cut5", (8, 0.9, 0.87)),
        ("别急着走，我还有话没说完呢。", "zh", "en", "cut5", (8, 0.9, 0.87)),
        ("もう一回、もう一回だけ。", "ja", "ja", "cut0", (8, 0.92, 0.89)),
        ("今、見た？", "ja", "ja", "cut0", (5, 0.9, 0.77)),
        ("大丈夫。私もそう思ったよ。", "ja", "ja", "cut0", (8, 0.92, 0.89)),
        ("先生、もうちょっとここにいて。", "ja", "ja", "cut5", (8, 0.9, 0.87)),
        ("大丈夫。私もそう思ったよ。", "ja", "zh", "cut5", (8, 0.9, 0.87)),
        ("Hey, don't leave.", "en", "ja", "cut0", (5, 0.9, 0.77)),
    ],
)
def test_cross_language_dialogue_keeps_short_clauses_together(
    text, language, prompt_language, method, sampling
):
    query = request(text, language)
    voice = Voice(b"clip", "Original transcript", prompt_language)
    params = gpt_payload(query, voice, text)
    assert params["text_split_method"] == method
    assert (params["top_k"], params["top_p"], params["temperature"]) == sampling
    assert params["streaming_mode"] == 2
    assert params["text_lang"] == language
    assert params["prompt_lang"] == prompt_language
    assert params["prompt_text"] == voice.transcript
    assert params["text"] == text


def test_no_prompt_keeps_the_target_language_and_sampling():
    text = "等一下，我想再听一遍。"
    body = gpt_payload(request(text), Voice(b"clip", "", "ja"), text)
    assert body["prompt_lang"] == "zh"
    assert body["text_split_method"] == "cut5"


@pytest.mark.parametrize("rate", [16000, 22050, 24000, 32000, 44100, 48000])
@pytest.mark.parametrize("frames", [6, 8, 15])
def test_isolated_floor_noise_cannot_restart_a_long_gap(rate, frames):
    # A few low peaks periodically caused seconds of dead air.
    frame = rate // 100
    syllable = struct.pack("<h", 799) * frame
    floor = struct.pack("<h", 11) * frame
    tick = struct.pack("<h", -31) + floor[2:]
    audio = syllable + (floor * frames + tick) * 30 + syllable
    trim = Pauses.for_speech(rate, request("一起走吧。"))
    delivered = trim.feed(audio, final=True)
    assert len(delivered) < rate * 2
    assert delivered.count(tick) == 30
    assert delivered.startswith(syllable) and delivered.endswith(syllable)
    repeat = Pauses.for_speech(rate, request("一起走吧。"))
    split = [repeat.feed(audio[n : n + 317]) for n in range(0, len(audio), 317)]
    assert b"".join(split) + repeat.feed(b"", final=True) == delivered


@pytest.mark.parametrize("signal", [26, -27, 36, -36, 37, -37])
def test_faint_sustained_onsets_get_their_own_pause(signal):
    syllable = struct.pack("<h", 2099) * 2400
    breath = struct.pack("<h", signal) * 1200
    quiet = b"\x00\x00" * 7200
    spoken = syllable + quiet + breath + quiet + syllable
    assert Pauses.for_speech(24000, request("不用急。")).feed(spoken, final=True) == spoken


@pytest.mark.parametrize("mood", ["bright", "quiet", "comfort"])
def test_japanese_delivery_uses_intent_without_forcing_pace(mood):
    natural = Intent(mood=mood)
    jp = controls(natural, "ja")
    assert 0 < sum(jp["emo_vector"]) < 0.5
    happy, *_, calm = jp["emo_vector"]
    assert (happy > calm) == (mood == "bright")
    assert len(jp["emo_vector"]) == 8
    assert jp["duration_factor"] == 1
    assert controls(Intent(mood=mood, pace="slower"), "ja")["duration_factor"] == 1.07
    assert controls(Intent(mood=mood, pace="faster"), "ja")["duration_factor"] == 0.94
    assert "emo_vector" not in controls(natural, "en")
    assert "emo_vector" not in controls(Intent(), "ja")
    assert controls(Intent(scene="night"), "ja") == controls(Intent(mood="quiet"), "ja")
    jp["emo_vector"][0] = 5
    assert controls(natural, "ja")["emo_vector"][0] < 1


@pytest.mark.parametrize(
    ("text", "override"),
    [
        ("等等，等等，我也要看。", True),
        ("好啦，好啦，先别动了。", True),
        ("好啦，好啦，先别动。", False),
        ("等等， 等等，先别动。", True),
        ("等等,等等，我也要看。", True),
        ("等等,等等,我也要看。", True),
        ("等一下，等一下，我也要看。", False),
        ("等等，等我，先不要走。", False),
        ("没事，没事", False),
        ("NO,NO,你还好吗？", False),
        ("12,12,先别开门呀。", False),
        ("啊，啊，我也听见了。", False),
        ("好啦，好啦，听我说完再决定好不好。", False),
    ],
)
def test_only_repeated_short_mandarin_cues_use_audio_only(text, override):
    original = "ふふ、そこにいたの？"
    voice = Voice(b"clip", original, "ja")
    params = gpt_payload(request(text), voice, text)
    assert params["text"] == text and params["ref_audio"] == voice.base64()
    assert params["prompt_text"] == ("" if override else original)
    assert params["prompt_lang"] == ("zh" if override else "ja")
    if override:
        assert params["text_split_method"] == "cut0"
        assert (params["top_k"], params["top_p"], params["temperature"]) == (8, 0.92, 0.9)
    repeated = gpt_payload(request("你什么时候回来呀？"), voice, "你什么时候回来呀？")
    assert repeated["prompt_text"] == original and repeated["prompt_lang"] == "ja"
    assert gpt_payload(request(text), Voice(b"clip", "今天。", "zh"), text)["prompt_text"] == "今天。"
    assert gpt_payload(request(text, "ja"), voice, text)["prompt_text"] == original
