import struct
from contextlib import ExitStack
from uuid import uuid4

import pytest

from momo_tts.audio.pauses import Pauses
from momo_tts.audio.pcm import pcm_blocks
from momo_tts.audio.phrases import phrases, speakable
from momo_tts.audio.reference import Voice, VoiceRegistry, transcript_language
from momo_tts.audio.scratch import ReferenceFiles
from momo_tts.contracts.speech import Intent, SpeechError, SpeechRequest
from momo_tts.engines.gpt_sovits.delivery import payload
from momo_tts.engines.index_tts.delivery import controls, segments


def test_pronunciations_are_bounded_to_words_and_do_not_mutate_identifiers():
    original = "Hi Nono，叫nono来，nonogram /nono/v1 nono.net contact@nono.test Nono。"
    result = speakable(original, {"nono": "诺诺", "诺诺": "别名"})
    assert result == "Hi 诺诺，叫诺诺来，nonogram /nono/v1 nono.net contact@nono.test 诺诺。"
    assert speakable("Miu! 会吗？", {}) == "Miu! 会吗？"
    assert transcript_language("おはよう", "auto") == "ja"
    assert transcript_language("Just a moment.", "auto") == "en"
    assert transcript_language("早安", "auto") == "zh"
    assert transcript_language("不用猜", "en") == "en"


def test_short_utterances_and_mixed_script_preserve_information():
    assert phrases("嗯，我在。", 40, 16) == ["嗯，我在。"]
    story = "今天写了一个网页。下午一起出去玩吧！回来吃苹果。"
    parts = phrases(story, 40, 16)
    assert "".join(parts) == story
    assert len(parts) == 3
    digits = "The result is 3.14. Wait for me."
    assert phrases(digits, 100, 16) == ["The result is 3.14.", "Wait for me."]


def test_idle_reference_expiry_and_pressure():
    now = [10.0]
    registry = VoiceRegistry(limit=2, ttl=10, clock=lambda: now[0])
    voice = Voice(b"sample", "", "en")
    first, second = registry.store(voice), registry.store(voice)
    assert first != second
    assert registry.use(first) == voice
    registry.store(voice)
    with pytest.raises(SpeechError, match="Register"):
        registry.use(second)
    now[0] += 10.0
    with pytest.raises(SpeechError):
        registry.use(first)


def test_feature_cache_identity_lasts_only_inside_one_worker(tmp_path):
    files = ReferenceFiles(tmp_path)
    with ExitStack() as readers:
        first = readers.enter_context(files.borrow(b"first", ".wav", reuse=True))
        with files.borrow(b"first", ".wav", reuse=True) as simultaneous:
            assert first == simultaneous
        assert first.exists()
        second = readers.enter_context(files.borrow(b"second", ".wav", reuse=True))
        assert second != first and second.read_bytes() == b"second"
    assert not list(tmp_path.iterdir())
    with files.borrow(b"first", ".wav", reuse=True) as same:
        assert same == first
    with ReferenceFiles(tmp_path).borrow(b"first", ".wav", reuse=True) as restarted:
        assert restarted != first


def test_expression_intents_are_advisory_not_model_controls():
    night = Intent(scene="night")
    assert controls(night, "zh")["duration_factor"] > controls(Intent(), "zh")["duration_factor"]
    assert "emo_vector" in controls(night, "zh")
    assert "emo_vector" not in controls(night, "en")
    assert controls(Intent(mood="bright"), "zh")["duration_factor"] < 1
    query = SpeechRequest(request_id=uuid4(), reference_id="r", text="Test", language="en", intent=night)
    gpt = payload(query, Voice(b"fixture", "参考音", "zh"), "Test")
    assert gpt["text_lang"] == "en" and gpt["prompt_lang"] == "zh"
    assert gpt["speed_factor"] < 1 and "emo_vector" not in gpt


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [0, 0xFFFFFFFF, 4])
async def test_wav_metadata_alignment_and_streaming_lengths(length):
    def chunk(tag, content):
        return tag + struct.pack("<I", len(content)) + content + b"\x00" * (len(content) % 2)

    header = b"RIFF\x00\x00\x00\x00WAVE" + chunk(b"JUNK", b"abc")
    header += chunk(b"fmt ", struct.pack("<HHIIHH", 1, 1, 44100, 88200, 2, 16))
    stream = header + b"data" + struct.pack("<I", length) + b"abcd"
    if length == 4:
        stream += chunk(b"LIST", b"untouched")

    async def source():
        for byte in stream:
            yield bytes([byte])

    assert [pair async for pair in pcm_blocks(source())] == [(44100, b"ab"), (44100, b"cd")]


@pytest.mark.asyncio
@pytest.mark.parametrize("data", [b"", b"RIFF\x00\x00\x00\x00WAVEdata\xff\xff\xff\xff", b"wrong format"])
async def test_non_audio_never_reaches_a_pcm_consumer(data):
    async def source():
        yield data

    with pytest.raises(SpeechError):
        async for _ in pcm_blocks(source()):
            pytest.fail("unexpected audio")


def test_index_keeps_a_question_and_its_short_answer_in_the_same_pass():
    line = "星期六要不要一起出门？我知道一家新开的面包店。"
    assert segments(line, "zh") == [line]
    longer = line * 7
    parts = segments(longer, "zh")
    assert len(parts) > 1
    assert all(len(piece) <= 40 for piece in parts)
    assert "".join(parts) == longer


@pytest.mark.parametrize("rate", [22050, 24000, 32000, 44100, 48000])
def test_only_extreme_silence_is_shortened_across_network_packets(rate):
    voice = struct.pack("<hh", -26, 28) * (rate // 2)
    quiet = struct.pack("<hh", -15, 15)
    natural = voice + quiet * (rate // 4) + voice
    stalled = voice + quiet * (rate * 4) + voice

    def render(audio, size):
        trim = Pauses(rate)
        chunks = [trim.feed(audio[i : i + size]) for i in range(0, len(audio), size)]
        return b"".join(chunks) + trim.feed(b"", final=True)

    assert render(natural, 144) == natural
    result = render(stalled, len(stalled))
    assert render(stalled, 138) == result
    assert result.startswith(voice) and result.endswith(voice)
    gap = (len(result) - 2 * len(voice)) / (2 * rate)
    assert 0.85 <= gap <= 0.871


def test_long_leading_silence_never_delivers_fake_first_pcm_or_loses_the_attack():
    pauses = Pauses(32000)
    assert not pauses.feed(b"\x00\x00" * 64000)
    attack = b"\x3f\x00" * 481
    assert pauses.feed(attack) + pauses.feed(b"", final=True) == b"\x00\x00" * 2560 + attack
    assert pauses.heard
