"""Bound near-digital silence across inference packets, without resampling speech."""

from __future__ import annotations

import re

# s16le from −24 to +24, below −62 dBFS even at the loudest sample. This
# deliberately leaves room tone, breaths and quiet syllables untouched.
_QUIET = re.compile(rb"(?:[\x00-\x18]\x00|[\xe8-\xff]\xff)+")


class Pauses:
    """A request owns one cursor, including when it spans multiple WAVs.

    Inspect 10 ms windows. Only retain an initial sliver of silence until the
    first non-silent window, so an empty generation never earns HTTP 200.
    During speech, forward packets immediately up to the pause limit. Resume
    with the original attack. Timer state never depends on packet boundaries.
    """

    def __init__(self, rate: int, limit_ms: int = 850):
        self.window = max(1, rate // 100) * 2
        self.limit = rate * limit_ms // 1000 * 2
        self.lead = rate * 80 // 1000 * 2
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
            self.quiet = 0
        return bytes(output)
