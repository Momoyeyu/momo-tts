import asyncio
import base64
import io
import json
import logging
import os
import tempfile
import wave
from contextlib import asynccontextmanager, redirect_stdout
from pathlib import Path
from typing import Literal

from anyio import to_thread
from fastapi import FastAPI, HTTPException, Request, Response
from pydantic import BaseModel, Field, ValidationError

from ...audio.scratch import ReferenceFiles
from ...contracts.http import authorize, read_body
from ...contracts.protocol import MAX_REFERENCE, MAX_WAV, read_key
from ...contracts.speech import Intent
from .delivery import controls

LOG = logging.getLogger(__name__)
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}


class Speech(BaseModel):
    input: str = Field(min_length=1, max_length=2000)
    language: Literal["zh", "en", "ja"]
    intent: Intent | None = None
    reference_audio: str
    reference_name: str = Field(min_length=1, max_length=255)


def load_engine():
    import torch

    from .acoustics import prepare
    from .pretrained import constructor

    # The selected device is exposed by CUDA_VISIBLE_DEVICES in the per-engine unit.
    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device)[0] >= 8:
        torch.set_float32_matmul_precision("high")

    model_dir = Path(os.environ["MOMO_INDEX_MODELS"])
    config = model_dir / "config.yaml"
    index_tts = constructor(config)
    model = index_tts(
        cfg_path=str(config),
        model_dir=str(model_dir),
        device=str(device),
        use_bf16=torch.cuda.is_bf16_supported(),
        use_cuda_kernel=False,
    )
    return prepare(model)


def render(engine, speech: Speech, suffix: str, reference: bytes, files: ReferenceFiles) -> bytes:
    options = controls(speech.intent, speech.language) if speech.intent else {}
    with files.borrow(reference, suffix, reuse=True) as source, tempfile.TemporaryDirectory() as scratch:
        target = Path(scratch) / "output.wav"
        # Upstream prints normalized dialogue to stdout even with verbose=False.
        with open(os.devnull, "w") as sink, redirect_stdout(sink):
            engine(
                spk_audio_prompt=str(source),
                text=speech.input,
                lang=speech.language,
                output_path=str(target),
                **options,
            )
        with target.open("rb") as output:
            audio = output.read(MAX_WAV + 1)
        if len(audio) > MAX_WAV:
            raise ValueError("Output too large")
        return _finish_wave(audio)


def _finish_wave(audio: bytes) -> bytes:
    """Process a native decoder phrase once, before the gateway splits it into packets."""
    with wave.open(io.BytesIO(audio)) as wav:
        frames = wav.getnframes()
        if (wav.getnchannels(), wav.getsampwidth()) != (1, 2) or not frames:
            raise ValueError("Invalid synthesized audio")
        if wav.getframerate() != 22050:
            return audio
        data = wav.readframes(frames)
        if len(data) != frames * 2:
            raise ValueError("Incomplete synthesized audio")
        params = wav.getparams()

    # Only workers have the inference dependencies. Importing a client or
    # starting the console must not import NumPy or initialize a device.
    import numpy as np

    from ...audio.voicing import smooth

    samples = np.frombuffer(data, dtype="<i2")
    result = smooth(samples, params.framerate)
    if result is samples:
        return audio

    output = io.BytesIO()
    with wave.open(output, "wb") as dst:
        dst.setparams(params)
        dst.writeframes(result.tobytes())
    return output.getvalue()


def create_app(load=load_engine, key=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.key = key if key is not None else read_key()
        app.state.engine = await to_thread.run_sync(load)
        app.state.inference = asyncio.Lock()
        app.state.files = ReferenceFiles()
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/readyz")
    async def ready(request: Request):
        authorize(request, app.state.key)
        return {"ready": True, "engine": "index-tts"}

    @app.post("/v1/audio/speech")
    async def speech(request: Request):
        authorize(request, app.state.key)
        async with app.state.inference:
            raw = await read_body(request)
            try:
                payload = Speech.model_validate(json.loads(raw))
                audio = base64.b64decode(payload.reference_audio, validate=True)
                suffix = Path(payload.reference_name).suffix.lower()
                if not payload.input.strip() or not audio or suffix not in AUDIO_SUFFIXES:
                    raise ValueError
            except (ValidationError, ValueError) as error:
                raise HTTPException(422, "Invalid text, language or reference audio") from error
            if len(audio) > MAX_REFERENCE:
                raise HTTPException(413, "Reference audio too large")
            if await request.is_disconnected():
                return Response(status_code=499)
            try:
                result = await to_thread.run_sync(
                    render, app.state.engine, payload, suffix, audio, app.state.files
                )
            except Exception as error:
                LOG.error("Synthesis failed (%s)", type(error).__name__)
                raise HTTPException(502, "IndexTTS synthesis failed") from error
        return Response(result, media_type="audio/wav")

    return app
