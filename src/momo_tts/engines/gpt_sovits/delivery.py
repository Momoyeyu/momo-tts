"""Acoustic streaming for GPT-SoVITS v2. This model has no emotion-vector input."""

import re

from ...audio.phrases import phrases
from ...audio.reference import Voice
from ...contracts.speech import SpeechRequest

DURATION = (3, 10)
CAPABILITIES = {
    "streaming": "acoustic",
    "expression": "prosody",
    "reference_seconds": DURATION,
    "transcript": "recommended",
}

# Articulation rate and the natural breath between fragments.
_TIMING = {"neutral": (1.0, 0.13), "bright": (1.025, 0.105), "quiet": (0.967, 0.18), "comfort": (0.969, 0.17)}
_SHORT_CJK = 14
# A short repeated lead-in can be read back as Japanese syllables.
_REPEATED_LEAD = re.compile(r"^([一-鿿]{2})[，,] *\1[，,] *[一-鿿]")


def segments(text: str, language: str):
    return phrases(text, 120, 52) if language == "en" else phrases(text, 36, _SHORT_CJK)


def _delivery(voice: Voice, language: str, text: str) -> tuple[str, int, float, float, str]:
    # A separate pass for a short greeting can produce only a breath.
    if len(text) <= 10 or (language == "en" and len(text) <= 72):
        return "cut0", 5, 0.90, 0.77, voice.transcript
    if voice.language == "ja" and voice.transcript and len(text) <= _SHORT_CJK:
        if language == "ja":
            return "cut0", 8, 0.92, 0.89, voice.transcript
        if language == "zh":
            # Use v2 audio-only conditioning for this cue. Retain the original
            # recording and the registered transcript for subsequent phrases.
            if _REPEATED_LEAD.match(text):
                return "cut0", 8, 0.92, 0.90, ""
            if text.count("，") + text.count(",") == 1:
                return "cut0", 8, 0.92, 0.98, voice.transcript
    return "cut5", 8, 0.90, 0.87, voice.transcript


def payload(query: SpeechRequest, voice: Voice, text: str):
    speed, breath = _TIMING[query.intent.delivery]
    speed *= {"natural": 1.0, "slower": 0.94, "faster": 1.06}[query.intent.pace]
    split, top_k, top_p, temperature, prompt = _delivery(voice, query.language, text)
    return {
        "text": text,
        "text_lang": query.language,
        "media_type": "wav",
        "ref_audio_name": "reference.wav",
        "ref_audio": voice.base64(),
        "prompt_text": prompt,
        "prompt_lang": voice.language if prompt else query.language,
        "streaming_mode": 2,
        "text_split_method": split,
        "parallel_infer": True,
        "top_k": top_k,
        "top_p": top_p,
        "temperature": temperature,
        "speed_factor": round(speed, 3),
        "fragment_interval": breath,
    }
