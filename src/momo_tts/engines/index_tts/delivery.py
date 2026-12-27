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
# Keep Japanese pacing close to the recording. The stronger Mandarin calm
# vector sometimes distorts the voice on short Japanese questions.
_COLORS = {
    "zh": {
        "bright": ((0.27, 0, 0, 0, 0, 0, 0.03, 0.04), 0.99),
        "quiet": ((0.02, 0, 0, 0, 0, 0.06, 0, 0.48), 1.04),
        "comfort": ((0.07, 0, 0, 0, 0, 0.05, 0, 0.31), 1.035),
    },
    "ja": {
        "bright": ((0.18, 0, 0, 0, 0, 0, 0.03, 0.01), 1.0),
        "quiet": ((0, 0, 0, 0, 0, 0.02, 0, 0.19), 1.0),
        "comfort": ((0.07, 0, 0, 0, 0, 0.05, 0, 0.31), 1.0),
    },
}


def controls(intent: Intent, language: str):
    # Prohibit loops of semantic audio tokens, not repeated words in the dialogue.
    options = {"num_beams": 2, "interval_silence": 135, "no_repeat_ngram_size": 12}
    length = 1.0
    color = _COLORS.get(language, {}).get(intent.delivery)
    if color:
        vector, length = color
        options["emo_vector"] = list(vector)
    length *= {"natural": 1.0, "slower": 1.07, "faster": 0.94}[intent.pace]
    options["duration_factor"] = length
    return options


def segments(text: str, language: str):
    # Index produces one acoustic block per request. Splitting a short answer
    # at its first question mark starts a new decoder pass and starves playback.
    # Keep the whole spoken thought together, including the change in inflection.
    limit = 112 if language == "en" else 40
    parts = phrases(text, limit, limit)
    groups: list[str] = []
    for part in parts:
        join = " " if language == "en" else ""
        if groups and len(groups[-1]) + len(join) + len(part) <= limit:
            groups[-1] += join + part
        else:
            groups.append(part)
    return groups


def payload(query: SpeechRequest, voice: Voice, text: str):
    return {
        "input": text,
        "language": query.language,
        "reference_name": "reference.wav",
        "reference_audio": voice.base64(),
        "intent": query.intent.model_dump(),
    }
