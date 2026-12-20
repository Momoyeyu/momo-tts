"""Speech-only text preparation. Never edit the transcript shown by a client."""

from __future__ import annotations

import re
import unicodedata

from ..contracts.speech import SpeechError

# Preserve domains, addresses and path components. A Latin name can touch CJK text.
_PROTECTED = re.compile(
    r"(?:https?://|www\.)[^\s，。！？、]+|"
    r"(?<![a-zA-Z0-9_])(?:[a-zA-Z0-9_+.-]+@)?(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}(?:/[^\s，。！？、]*)?|"
    r"(?:[a-zA-Z]:)?[/\\][\w./\\-]+",
    re.I,
)
_BOUNDARY = re.compile(r"(?<=[。！？!?])(?=[^。！？!?”’」』])|(?<=\.)\s+|\n+")
_SOFT = re.compile(r"(?<=[，、；;,：:])|\s+")


def speakable(text: str, readings: dict[str, str]) -> str:
    text = unicodedata.normalize("NFC", text).strip()
    if not any(ch.isalnum() for ch in text):
        raise SpeechError(422, "invalid_request", "No spoken text")
    if readings:
        names = {k.casefold(): v for k, v in readings.items()}
        parts = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        word = re.compile(rf"(?<![a-z0-9_@/-])(?:{parts})(?![a-z0-9_/-])", re.I)

        # Single pass prevents recursive dictionary entries.
        def replace(span):
            return word.sub(lambda m: names[m.group().casefold()], span)

        pieces, cursor = [], 0
        for match in _PROTECTED.finditer(text):
            pieces.extend((replace(text[cursor : match.start()]), match.group()))
            cursor = match.end()
        pieces.append(replace(text[cursor:]))
        text = "".join(pieces)
    if len(text) > 2000:
        raise SpeechError(422, "invalid_request", "Pronunciation mapping is too long")
    return text


def phrases(text: str, limit: int, lead: int) -> list[str]:
    """Prefer full sentences. Only break a long clause where a speaker can breathe."""
    if len(text) <= lead:
        return [text]
    parts = []
    for sentence in _BOUNDARY.split(text):
        sentence = sentence.strip()
        while len(sentence) > limit:
            stops = [m.end() for m in _SOFT.finditer(sentence[:limit]) if m.end() >= limit // 3]
            at = stops[-1] if stops else limit
            parts.append(sentence[:at].strip())
            sentence = sentence[at:].strip()
        if sentence:
            parts.append(sentence)
    groups = []
    for part in parts:
        if groups and (len(groups[-1]) < 5 or len(part) < 3 or not any(x.isalnum() for x in part)):
            if len(groups[-1]) + len(part) + 1 <= limit:
                groups[-1] += " " + part
                continue
        if any(x.isalnum() for x in part):
            groups.append(part)
    if len(groups) > 64:
        raise SpeechError(422, "invalid_request", "Send fewer sentences at once")
    return groups
