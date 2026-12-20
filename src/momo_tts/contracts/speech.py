"""Public request types. Inference controls live in the individual engines."""

from __future__ import annotations

import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .protocol import MAX_REFERENCE

Language = Literal["zh", "en", "ja"]
Reading = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[A-Za-z一-鿿ぁ-ゟァ-ヿ々ー ]+$")]


class RequestModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ReferenceUpload(RequestModel):
    filename: str = Field(min_length=1, max_length=255)
    audio_base64: str = Field(min_length=1, max_length=4 * ((MAX_REFERENCE + 2) // 3))
    transcript: str = Field(default="", max_length=4000)
    language: Literal["auto", "zh", "en", "ja"] = "auto"

    @field_validator("filename")
    @classmethod
    def safe_filename(cls, value: str) -> str:
        if not re.fullmatch(r"[^/\\:\x00-\x1f]+\.(wav|mp3|flac|ogg|m4a|aac)", value, re.I):
            raise ValueError("Expected an audio file name")
        return value


class Intent(RequestModel):
    mood: Literal["neutral", "bright", "quiet", "comfort"] = "neutral"
    scene: Literal["chat", "morning", "day", "evening", "night", "intro", "preview", "replay"] = "chat"
    pace: Literal["natural", "faster", "slower"] = "natural"

    @property
    def delivery(self) -> str:
        return "quiet" if self.scene == "night" and self.mood == "neutral" else self.mood


class SpeechRequest(RequestModel):
    request_id: UUID
    reference_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=2000)
    language: Language
    intent: Intent = Field(default_factory=Intent)
    pronunciations: dict[Reading, Reading] = Field(default_factory=dict, max_length=16)
    timeout_ms: int = Field(default=120_000, ge=1000, le=180_000, strict=True)


class Warmup(RequestModel):
    session_id: UUID


class SpeechError(Exception):
    def __init__(self, status: int, code: str, message: str):
        self.status = status
        self.code = code
        self.message = message
        super().__init__(message)
