"""IndexTTS 2.5 speaker and emotion controls. No extra sentiment model."""

from ...audio.phrases import phrases
from ...audio.reference import Voice
from ...contracts.speech import Intent, SpeechRequest

DURATION = (1, 15)
CAPABILITIES = {
    "streaming": "phrase",
    "expression": "emotion_vector",
    "reference_seconds": DURATION,
    "transcript": "unused",
}

# Upstream order: happy, angry, sad, afraid, disgusted, melancholic, surprised, calm.
_COLORS = {
    "bright": ([0.27, 0.0, 0.0, 0.0, 0.0, 0.0, 0.03, 0.04], 0.99),
    "quiet": ([0.02, 0.0, 0.0, 0.0, 0.0, 0.06, 0.0, 0.48], 1.04),
    "comfort": ([0.07, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.31], 1.035),
}


def controls(intent: Intent, language: str):
    length = 1.0
    options = {"num_beams": 2, "interval_silence": 135}
    # Neutral follows the speaker. Keep other languages close to the recording.
    if intent.delivery in _COLORS and language == "zh":
        vector, length = _COLORS[intent.delivery]
        options["emo_vector"] = list(vector)
    length *= {"natural": 1.0, "slower": 1.07, "faster": 0.94}[intent.pace]
    options["duration_factor"] = length
    return options


def segments(text: str, language: str):
    return phrases(text, 118, 60) if language == "en" else phrases(text, 40, 16)


def payload(query: SpeechRequest, voice: Voice, text: str):
    return {
        "input": text,
        "language": query.language,
        "reference_name": "reference.wav",
        "reference_audio": voice.base64(),
        "intent": query.intent.model_dump(),
    }
