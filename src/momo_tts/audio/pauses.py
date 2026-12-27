"""Bound near-digital silence across inference packets, without resampling speech."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..contracts.speech import SpeechRequest

# An upper bound on uninterrupted near-silence. Never insert a pause or
# shorten the voiced part of a word to fit this budget.
_DIALOGUE_GAP_MS = {"bright": 300, "neutral": 380, "comfort": 500, "quiet": 520}

# s16le from −24 to +24, below −62 dBFS even at the loudest sample. This
# deliberately leaves room tone, breaths and quiet syllables untouched.
_QUIET = re.compile(rb"(?:[\x00-\x18]\x00|[\xe8-\xff]\xff)+")

# A few samples just above the noise floor can punctuate a seconds-long
# silence. Pass these windows through, but require a sustained signal
# before allowing another full pause. A window above ±36 restarts it immediately.
_FAINT = re.compile(rb"(?:[\x00-\x24]\x00|[\xdc-\xff]\xff)+")


class Pauses:
    """A request owns one cursor, including when it spans multiple WAVs.

    Inspect 10 ms windows. Only retain an initial sliver of silence until the
    first non-silent window, so an empty generation never earns HTTP 200.
    During speech, forward packets immediately up to the pause limit. Resume
    with the original attack. Timer state never depends on packet boundaries.
    """

    @classmethod
    def for_speech(cls, rate: int, query: SpeechRequest) -> Pauses:
        """Leave explicit pauses and longer readings at the original limit."""
        text = query.text
        short = len(text) <= (112 if query.language == "en" else 40)
        if (
            not short
            or query.intent.pace == "slower"
            or any(mark in text for mark in ("…", "...", "\n", "\r"))
        ):
            return cls(rate)
        return cls(rate, limit_ms=_DIALOGUE_GAP_MS[query.intent.delivery])

    def __init__(self, rate: int, limit_ms: int = 850):
        self.window = max(1, rate // 100) * 2
        self.limit = rate * limit_ms // 1000 * 2
        self.lead = rate * 80 // 1000 * 2
        self.faint_windows = 0
        self.pending = b""
        self.leading = bytearray()
        self.heard = False
        self.quiet = 0

    def feed(self, data: bytes, *, final=False) -> bytes:
        block = self.pending + data
        end = len(block) if final else len(block) // self.window * self.window
        self.pending = block[end:]
        output = bytearray()
        for offset in range(0, end, self.window):
            window = block[offset : min(end, offset + self.window)]
            if _QUIET.fullmatch(window):
                self.faint_windows = 0
                if not self.heard:
                    self.leading.extend(window)
                    if len(self.leading) > self.lead:
                        del self.leading[: -self.lead]
                elif self.quiet < self.limit:
                    take = min(self.limit - self.quiet, len(window))
                    output.extend(window[:take])
                    self.quiet += take
                continue
            if not self.heard:
                output.extend(self.leading)
                self.leading.clear()
                self.heard = True
            output.extend(window)
            if self.quiet and _FAINT.fullmatch(window):
                self.faint_windows += 1
                if self.faint_windows <= 3:
                    continue
            self.faint_windows = 0
            self.quiet = 0
        return bytes(output)
