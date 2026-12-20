"""Bounded, per-engine voice registry. The gateway never stores uploaded voices on disk."""

from __future__ import annotations

import base64
import binascii
import re
import secrets
import subprocess
import time
import wave
from collections import OrderedDict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from ..contracts.protocol import MAX_REFERENCE
from ..contracts.speech import ReferenceUpload, SpeechError


@dataclass(frozen=True)
class Voice:
    audio: bytes
    transcript: str
    language: str

    def base64(self):
        return base64.b64encode(self.audio).decode("ascii")


def transcript_language(text: str, choice: str) -> str:
    if choice != "auto":
        return choice
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\u3400-\u9fff]", text):
        return "zh"
    return "en" if text else "auto"


def _pcm(raw: bytes, extension: str) -> tuple[bytes, int]:
    """Use PCM unchanged for normal uploads. Bound compressed input and decoded duration."""
    if extension == "wav":
        try:
            with wave.open(BytesIO(raw)) as source:
                rate = source.getframerate()
                if (source.getnchannels(), source.getsampwidth()) == (1, 2) and 16000 <= rate <= 48000:
                    data = source.readframes(source.getnframes())
                    if len(data) != source.getnframes() * 2:
                        raise ValueError("Truncated audio")
                    return data, rate
        except (wave.Error, EOFError):
            pass

    # Explicit demuxer and pipe-only protocols: never open local paths or network URLs
    # named by an uploaded playlist. One extra second detects overlong recordings.
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-protocol_whitelist",
            "pipe",
            "-threads",
            "1",
            "-f",
            "mov" if extension == "m4a" else extension,
            "-i",
            "pipe:0",
            "-vn",
            "-t",
            "16",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=10,
        check=True,
    )
    return result.stdout, 24000


def prepare(upload: ReferenceUpload, duration: tuple[int, int]) -> Voice:
    try:
        raw = base64.b64decode(upload.audio_base64, validate=True)
        if len(raw) > MAX_REFERENCE:
            raise SpeechError(413, "reference_too_large", "Reference exceeds upload limit")
        pcm, rate = _pcm(raw, Path(upload.filename).suffix[1:].lower())
        if not pcm or len(pcm) % 2 or not any(pcm):
            raise ValueError("Empty recording")
    except (binascii.Error, ValueError, OSError, subprocess.SubprocessError) as exc:
        raise SpeechError(422, "invalid_reference", "Use a clear, decodable recording of one voice") from exc
    if not duration[0] <= len(pcm) / (2 * rate) <= duration[1]:
        raise SpeechError(422, "reference_duration", f"Expected {duration[0]} to {duration[1]} seconds")
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "PCM"))
        wav.writeframes(pcm)
    return Voice(
        buffer.getvalue(), upload.transcript, transcript_language(upload.transcript, upload.language)
    )


class VoiceRegistry:
    """Opaque per-upload handles, bounded by both elapsed time and memory."""

    def __init__(self, *, limit=16, ttl=1800, clock=time.monotonic):
        self._voices: OrderedDict[str, tuple[float, Voice]] = OrderedDict()
        self._limit = limit
        self._ttl = ttl
        self._time = clock

    def expire(self):
        while self._voices and next(iter(self._voices.values()))[0] <= self._time():
            self._voices.popitem(last=False)

    def store(self, voice: Voice) -> str:
        self.expire()
        while len(self._voices) >= self._limit:
            self._voices.popitem(last=False)
        handle = secrets.token_urlsafe(24)
        self._voices[handle] = self._time() + self._ttl, voice
        return handle

    def use(self, handle: str) -> Voice:
        self.expire()
        entry = self._voices.pop(handle, None)
        if entry is None:
            raise SpeechError(404, "reference_missing", "Register the reference again")
        voice = entry[1]
        self._voices[handle] = self._time() + self._ttl, voice
        return voice

    def delete(self, handle: str):
        self._voices.pop(handle, None)
