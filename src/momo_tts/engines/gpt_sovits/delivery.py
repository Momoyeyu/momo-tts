"""Acoustic streaming for GPT-SoVITS v2. This model has no emotion-vector input."""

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


def segments(text: str, language: str):
    return phrases(text, 120, 52) if language == "en" else phrases(text, 36, 14)


def payload(query: SpeechRequest, voice: Voice, text: str):
    speed, breath = _TIMING[query.intent.delivery]
    speed *= {"natural": 1.0, "slower": 0.94, "faster": 1.06}[query.intent.pace]
    # Do not force a short foreign greeting into its own inference when the
    # model can carry it into the following sentence. A separate pass often
    # produced only a breath on short English lines with a cross-language voice.
    # A small nucleus avoids the spurious syllables and omissions heard on
    # short replies. Use the original clause boundaries for longer speech.
    single = (query.language == "en" and len(text) <= 72) or len(text) <= 10
    sampling = (5, 0.90, 0.77) if single else (8, 0.90, 0.87)
    return {
        "text": text,
        "text_lang": query.language,
        "media_type": "wav",
        "ref_audio_name": "reference.wav",
        "ref_audio": voice.base64(),
        "prompt_text": voice.transcript,
        "prompt_lang": voice.language if voice.transcript else query.language,
        "streaming_mode": 2,
        "text_split_method": "cut0" if single else "cut5",
        "parallel_infer": True,
        "top_k": sampling[0],
        "top_p": sampling[1],
        "temperature": sampling[2],
        "speed_factor": round(speed, 3),
        "fragment_interval": breath,
    }
