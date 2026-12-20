"""Authenticated v1 surface. None of the discovery calls instantiates a model."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
from uuid import UUID

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from starlette.responses import JSONResponse

from ..audio.reference import prepare
from ..contracts.http import authorize, read_body
from ..contracts.protocol import ENGINES, PROTOCOL
from ..contracts.speech import ReferenceUpload, SpeechError, SpeechRequest, Warmup
from ..engines import PROFILES
from .admission import active_slot, admission, pin
from .residency import SESSION_TTL
from .speech import HEADERS, SpeechStream, failure


async def body(request, model):
    raw = await read_body(request)
    try:
        return model.model_validate_json(raw)
    except ValidationError as exc:
        if model is ReferenceUpload:
            raise SpeechError(422, "invalid_reference", "Invalid reference audio or metadata") from None
        if any(item["loc"] == ("language",) for item in exc.errors(include_input=False)):
            raise SpeechError(422, "unsupported_language", "Unsupported speech language") from None
        raise SpeechError(422, "invalid_request", "Invalid speech request") from None


def attach_v1(app: FastAPI, engine: str):
    state = app.state
    profile = PROFILES[engine]
    endpoint = ENGINES[engine]

    async def authenticated(request: Request):
        authorize(request, state.key)

    router = APIRouter(prefix="/v1", dependencies=[Depends(authenticated)])

    @app.exception_handler(SpeechError)
    @app.exception_handler(TimeoutError)
    async def error(_request, exc):
        return failure(exc)

    @app.exception_handler(HTTPException)
    async def http_failure(request, exc):
        if request.url.path.startswith("/v1/") and request.url.path != "/v1/audio/speech":
            return failure(exc)
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request, _exc):
        return failure(SpeechError(422, "invalid_request", "Invalid request"))

    async def readiness():
        slot = active_slot(state.directory, endpoint.slots)
        ready = bool(slot and (state.directory / "slots" / slot).is_dir())
        model = state.residency
        return {
            "protocol": PROTOCOL,
            "engine": engine,
            "ready": ready,
            "resident": bool(ready and model and await model.loaded(slot)),
            "sessions": model.session_count() if model else 0,
        }

    @router.get("/health")
    async def health():
        return JSONResponse({"alive": True, **await readiness()}, headers=HEADERS)

    @router.get("/capabilities")
    async def capabilities():
        return JSONResponse(
            {
                **await readiness(),
                "capabilities": {
                    **profile.CAPABILITIES,
                    "languages": ["zh", "en", "ja"],
                    "audio": "s16le",
                    "channels": 1,
                    "moods": ["neutral", "bright", "quiet", "comfort"],
                    "pace": ["natural", "slower", "faster"],
                },
            },
            headers=HEADERS,
        )

    @router.get("/engines")
    async def engines():
        return JSONResponse(
            {
                "protocol": PROTOCOL,
                "engines": [
                    {"id": name, "label": spec.label, **PROFILES[name].CAPABILITIES}
                    for name, spec in ENGINES.items()
                ],
            },
            headers=HEADERS,
        )

    @router.post("/references")
    async def register(request: Request):
        async with state.decoders:
            upload = await body(request, ReferenceUpload)
            voice = await asyncio.to_thread(prepare, upload, profile.DURATION)
        return JSONResponse({"reference_id": state.voices.store(voice)}, headers=HEADERS)

    @router.delete("/references/{identifier}")
    async def forget(identifier: str):
        state.voices.delete(identifier)
        return Response(status_code=204, headers=HEADERS)

    @router.put("/sessions/{session}")
    async def renew(session: UUID):
        with admission(state.directory):
            if state.residency:
                state.residency.renew(session)
        return JSONResponse(
            {"expiresIn": SESSION_TTL, "resident": (await readiness())["resident"]}, headers=HEADERS
        )

    @router.delete("/sessions/{session}")
    async def release(session: UUID):
        if state.residency:
            state.residency.release(session)
        return Response(status_code=204, headers=HEADERS)

    @router.post("/warmup")
    async def warmup(request: Request):
        command = await body(request, Warmup)
        with ExitStack() as stack:
            stack.enter_context(admission(state.directory))
            if state.residency:
                state.residency.renew(command.session_id)
            await pin(stack, state, endpoint)
            return JSONResponse(await readiness(), headers=HEADERS)

    @router.post("/speech")
    async def render(request: Request):
        query = await body(request, SpeechRequest)
        return SpeechStream(state, query, state.voices.use(query.reference_id))

    @router.delete("/requests/{request_id}")
    async def cancel(request_id: UUID):
        active = state.requests.get(request_id)
        if active and not active.done():
            active.cancel()
        return Response(status_code=204, headers=HEADERS)

    app.include_router(router)
