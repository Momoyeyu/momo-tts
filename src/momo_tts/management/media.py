"""Private, bounded input bundles for model setup and short auditions."""

import base64
import binascii
import io
import json
import os
import shutil
import stat
import tempfile
import wave
from contextlib import contextmanager
from pathlib import Path

from fastapi import HTTPException, Request

from momo_tts.contracts.protocol import AUDITION, MAX_REFERENCE, MAX_WAV


def private_key(path: Path) -> bytes:
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as key_file:
        info = os.fstat(key_file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
            raise RuntimeError("The key file must be private")
        key = key_file.read(258).strip()
    if not 32 <= len(key) <= 256 or any(not 33 <= byte <= 126 for byte in key):
        raise RuntimeError("Invalid key format")
    return key


async def settings_body(request: Request) -> dict:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            raise HTTPException(413, "配置内容过长。")
        body.extend(chunk)
    try:
        data = json.loads(body)
        if not isinstance(data, dict):
            raise TypeError
        return data
    except (TypeError, ValueError, RecursionError) as exc:
        raise HTTPException(422, "配置格式无效。") from exc


def validate_wave(audio: bytes, minimum: float, maximum: float):
    with wave.open(io.BytesIO(audio)) as wav:
        count = wav.getnframes()
        rate = wav.getframerate()
        if not 8000 <= rate <= 192000 or wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError
        if not minimum <= count / rate <= maximum:
            raise ValueError
        frames = wav.readframes(count)
        if len(frames) != count * 2 or not any(frames):
            raise ValueError


def reference(raw: bytes, engine: str) -> tuple[bytes, dict]:
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) - {"audio", "prompt", "language"}:
            raise ValueError
        audio = base64.b64decode(data["audio"], validate=True)
        prompt = data.get("prompt", "").strip()
        language = data["language"]
        if not 0 < len(audio) <= MAX_REFERENCE or len(prompt) > 500 or language not in ("zh", "en", "ja"):
            raise ValueError
        if engine == "gpt" and not prompt:
            raise HTTPException(422, "请填写 GPT-SoVITS 参考音中的原话。")
        validate_wave(audio, 3, 10)
        return audio, {"prompt": prompt, "language": language}
    except (
        AttributeError,
        TypeError,
        KeyError,
        ValueError,
        RecursionError,
        binascii.Error,
        EOFError,
        wave.Error,
    ) as exc:
        raise HTTPException(422, "请选择一段有声音的 3–10 秒单声道 PCM16 WAV，并检查语言与原话。") from exc


def preview_input(data: dict) -> dict:
    text = data.get("text", AUDITION["text"])
    language = data.get("language", "zh")
    if (
        set(data) - {"text", "language"}
        or not isinstance(text, str)
        or not 1 <= len(text.strip()) <= 200
        or not text.strip().isprintable()
        or language not in ("zh", "en", "ja")
    ):
        raise HTTPException(422, "请选择语言，并输入 1–200 字的单行试听台词。")
    if "text" not in data and language == AUDITION["language"]:
        return AUDITION.copy()
    return {"text": text.strip(), "language": language}


def preview_audio(bundle: Path) -> bytes:
    try:
        with os.fdopen(
            os.open(bundle / "speech.wav", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb"
        ) as f:
            info = os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= MAX_WAV:
                raise ValueError
            result = f.read(MAX_WAV + 1)
        if len(result) > MAX_WAV:
            raise ValueError
        validate_wave(result, 0.25, 300)
        return result
    except (OSError, ValueError, EOFError, wave.Error) as exc:
        raise HTTPException(502, "返回的音频无效，请检查引擎与参考音。") from exc


@contextmanager
def private_bundle(directory, name, metadata, audio=None):
    """The job takes ownership on success. All other paths remove the bundle."""
    path = Path(tempfile.mkdtemp(prefix=name + "-", dir=directory))
    try:
        manifest = path / (name + ".json")
        manifest.touch(mode=0o600, exist_ok=False)
        manifest.write_text(json.dumps(metadata), encoding="utf-8")
        if audio is not None:
            wav = path / "reference.wav"
            wav.touch(mode=0o600, exist_ok=False)
            wav.write_bytes(audio)
        yield path
    except BaseException:
        shutil.rmtree(path, ignore_errors=True)
        raise
