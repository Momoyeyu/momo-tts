"""Read uncompressed speech from both paged WAV and open-ended RIFF streams."""

from __future__ import annotations

import struct
from collections.abc import AsyncIterator

from ..contracts.protocol import MAX_WAV
from ..contracts.speech import SpeechError

HEADER_LIMIT = 64 * 1024


def invalid() -> SpeechError:
    return SpeechError(502, "synthesis_failed", "Invalid audio returned by the inference worker")


async def pcm_blocks(source: AsyncIterator[bytes]) -> AsyncIterator[tuple[int, bytes]]:
    """Yield aligned mono signed LE 16-bit samples, never metadata or partial frames."""
    pending = bytearray()

    async def need(end):
        if end > HEADER_LIMIT:
            raise invalid()
        while len(pending) < end:
            block = await anext(source, None)
            if block is None:
                raise invalid()
            pending.extend(block)
            if len(pending) > MAX_WAV:
                raise invalid()

    await need(12)
    if pending[:4] != b"RIFF" or pending[8:12] != b"WAVE":
        raise invalid()
    rate = None
    offset = 12
    while True:
        await need(offset + 8)
        name, size = struct.unpack_from("<4sI", pending, offset)
        offset += 8
        if name == b"data":
            if rate is None or (size not in (0, 0xFFFFFFFF) and (size > MAX_WAV or size % 2)):
                raise invalid()
            break
        end = offset + size + (size & 1)
        await need(end)
        if name == b"fmt ":
            if size < 16:
                raise invalid()
            codec, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", pending, offset)
            if (codec, channels, align, bits) != (1, 1, 2, 16) or not 8000 <= rate <= 96000:
                raise invalid()
        offset = end

    expected = None if size in (0, 0xFFFFFFFF) else size
    del pending[:offset]
    received = 0
    while True:
        n = len(pending) & ~1
        if expected is not None:
            n = min(n, expected - received)
        if received + n > MAX_WAV:
            raise invalid()
        if n:
            received += n
            yield rate, bytes(pending[:n])
            del pending[:n]
        if received == expected:
            return
        block = await anext(source, None)
        if block is None:
            if pending or expected or not received:
                raise invalid()
            return
        pending.extend(block)
