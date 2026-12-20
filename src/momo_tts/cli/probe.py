import base64
import io
import json
import os
import time
import urllib.error
import urllib.request
import wave
from contextlib import suppress
from pathlib import Path
from uuid import uuid4

from momo_tts.contracts.protocol import AUDITION, ENGINES, MAX_REFERENCE, MAX_WAV, PROTOCOL, read_key
from momo_tts.core.storage import atomic_write


class LocalRequests(urllib.request.HTTPRedirectHandler):
    """A local management probe must never follow a redirect with its bearer token."""

    def redirect_request(self, *args):
        return None


LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), LocalRequests())
LANGUAGES = ("zh", "en", "ja")


def request(port, route, key, payload=None, timeout=4, *, method=None):
    outgoing = urllib.request.Request(
        f"http://127.0.0.1:{port}{route}",
        json.dumps(payload).encode("utf-8") if payload is not None else None,
        {"Authorization": "Bearer " + key.decode("ascii"), "Content-Type": "application/json"} if key else {},
        method=method,
    )
    return LOOPBACK_OPENER.open(outgoing, timeout=timeout)


def remote_status(port, key):
    try:
        with request(port, "/readyz", key) as response:
            value = json.load(response)
            return value if isinstance(value, dict) else {}
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            try:
                data = json.loads(exc.read(4096))
                if isinstance(data, dict) and data.get("status") == "failed":
                    return {"ready": False, "status": "failed"}
            except ValueError:
                pass
        return {}
    except (OSError, ValueError):
        return {}


def wait_ready(port, key, seconds=0):
    deadline = time.monotonic() + seconds
    while True:
        health = remote_status(port, key)
        if health.get("ready") is True:
            return health
        if health.get("status") == "failed":
            raise RuntimeError("Worker initialization failed. Check make logs before retrying.")
        if time.monotonic() >= deadline:
            raise RuntimeError("Inference worker did not become ready")
        time.sleep(1)


def load_reference(data: Path, name: str):
    bundle = data / "smoke/reference.json"
    if bundle.is_file():
        return json.loads(bundle.read_text())
    # Keep existing IndexTTS deployments working before an operator replaces the test audio.
    legacy = data / "smoke/reference.wav"
    if name == "index" and legacy.is_file():
        return {"audio": base64.b64encode(legacy.read_bytes()).decode(), "prompt": "", "language": "zh"}
    raise RuntimeError("Set a validation reference with make set-reference first")


def make_reference(path, prompt, language):
    if language not in LANGUAGES:
        raise RuntimeError("Reference language must be zh, en or ja")
    with path.open("rb") as reference:
        audio = reference.read(MAX_REFERENCE + 1)
    if len(audio) > MAX_REFERENCE or len(prompt) > 500:
        raise RuntimeError("Reference audio or transcript is too large")
    try:
        with wave.open(io.BytesIO(audio)) as wav:
            if not 8000 <= wav.getframerate() <= 192000:
                raise RuntimeError("Invalid WAV sample rate")
            duration = wav.getnframes() / wav.getframerate()
            frames = wav.readframes(wav.getnframes())
            if (wav.getnchannels(), wav.getsampwidth()) != (1, 2) or not 3 <= duration <= 10:
                raise RuntimeError("Use a mono PCM16 WAV lasting 3–10 seconds")
            if len(frames) != wav.getnframes() * 2 or not any(frames):
                raise RuntimeError("Reference audio is incomplete or silent")
    except (wave.Error, EOFError) as error:
        raise RuntimeError("Invalid WAV reference") from error
    return {"audio": base64.b64encode(audio).decode(), "prompt": prompt.strip(), "language": language}


def _script(language, text):
    if language not in LANGUAGES:
        raise RuntimeError("OUTPUT_LANGUAGE must be zh, en or ja")
    text = (AUDITION["text"] if text is None else text).strip()
    if not text.isprintable() or not 1 <= len(text) <= 200:
        raise RuntimeError("Use 1-200 printable characters for TEXT")
    return text


def synthesize(name, port, key, reference, language="zh", text=None):
    """Exercise a candidate or a pre-v1 gateway before directing game traffic to it."""
    text = _script(language, text)
    if name == "gpt":
        payload = {
            "text": text,
            "text_lang": language,
            "ref_audio": reference["audio"],
            "ref_audio_name": "reference.wav",
            "prompt_lang": reference["language"],
            "prompt_text": reference["prompt"],
            "media_type": "wav",
            "streaming_mode": False,
        }
    else:
        payload = {
            "input": text,
            "language": language,
            "reference_audio": reference["audio"],
            "reference_name": "reference.wav",
        }
    try:
        with request(port, ENGINES[name].speech, key, payload, timeout=165) as response:
            audio = response.read(MAX_WAV + 1)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"Synthesis failed (HTTP {error.code})") from None
    return validate_output(audio, language)


def validate_output(audio, language):
    try:
        if len(audio) > MAX_WAV:
            raise RuntimeError("Audio response exceeds the size limit")
        with wave.open(io.BytesIO(audio)) as wav:
            if not 8000 <= wav.getframerate() <= 192000:
                raise RuntimeError("Invalid WAV sample rate")
            duration = wav.getnframes() / wav.getframerate()
            frames = wav.readframes(wav.getnframes())
            if (wav.getnchannels(), wav.getsampwidth()) != (1, 2) or not 0.25 <= duration <= 300:
                raise RuntimeError("Invalid synthesis result")
            if len(frames) != wav.getnframes() * 2 or not any(frames):
                raise RuntimeError("Silent or incomplete synthesis result")
            print(f"{language}: {wav.getframerate()} Hz, {duration:.2f} s")
            return audio
    except (wave.Error, EOFError) as error:
        raise RuntimeError("Invalid WAV from inference worker") from error


def audition(port, key, reference, script):
    """Render the same v1 speech as the game. Do not leave a new handle in the registry."""
    upload = {
        "filename": "reference.wav",
        "audio_base64": reference["audio"],
        "language": reference["language"],
        "transcript": reference["prompt"],
    }
    with request(port, "/v1/references", key, upload, timeout=30) as response:
        handle = json.loads(response.read(4096))["reference_id"]
    if (
        not isinstance(handle, str)
        or not handle
        or len(handle) > 128
        or not all(c.isascii() and (c.isalnum() or c in "_-") for c in handle)
    ):
        raise RuntimeError("Invalid voice registration")
    try:
        payload = {
            **script,
            "intent": {"scene": "preview"},
            "reference_id": handle,
            "request_id": str(uuid4()),
        }
        with request(port, "/v1/speech", key, payload, timeout=165) as response:
            if (
                response.headers.get("X-Momo-Protocol") != PROTOCOL
                or response.headers.get_content_type() != "audio/pcm"
            ):
                raise RuntimeError("Invalid voice protocol")
            rate = int(response.headers.get("X-Sample-Rate", "0"))
            pcm = response.read(MAX_WAV + 1)
        if not 8000 <= rate <= 96000 or not pcm or len(pcm) % 2 or len(pcm) > MAX_WAV - 44:
            raise RuntimeError("Invalid PCM stream")
        output = io.BytesIO()
        with wave.open(output, "wb") as wav:
            wav.setparams((1, 2, rate, 0, "NONE", "PCM"))
            wav.writeframes(pcm)
        return validate_output(output.getvalue(), script["language"])
    finally:
        with suppress(OSError):
            with request(port, "/v1/references/" + handle, key, method="DELETE"):
                pass


def preview(name, settings):
    bundle = os.environ.get("MOMO_TTS_PREVIEW_BUNDLE")
    if bundle:
        directory = Path(bundle)
        metadata = json.loads((directory / "preview.json").read_text())
        language, text = metadata["language"], metadata["text"]
        readings = metadata.get("pronunciations", {})
        output = directory / "speech.wav"
    else:
        language = os.environ.get("OUTPUT_LANGUAGE") or "zh"
        text = os.environ.get("TEXT") or None
        readings = AUDITION["pronunciations"] if text is None and language == AUDITION["language"] else {}
        output = Path(os.environ["OUTPUT"]).expanduser() if os.environ.get("OUTPUT") else None
    if output and (output.exists() or output.is_symlink()):
        raise RuntimeError("OUTPUT already exists. Choose a new file.")
    port = ENGINES[name].port
    key = read_key(Path(settings["MOMO_TTS_KEY_FILE"]))
    reference = load_reference(Path(settings["MOMO_TTS_DATA"]), name)
    status = wait_ready(port, key)
    if status.get("protocol") == PROTOCOL:
        script = {"language": language, "text": _script(language, text), "pronunciations": readings}
        try:
            audio = audition(port, key, reference, script)
        except urllib.error.HTTPError as error:
            if error.code == 429:
                raise RuntimeError("Gateway is busy. Check free GPU memory and retry.") from None
            raise RuntimeError(f"Voice preview failed (HTTP {error.code})") from None
    else:
        audio = synthesize(name, port, key, reference, language, text)
    if output:
        atomic_write(output, audio, replace=False)
        print(f"Saved WAV: {output}")
