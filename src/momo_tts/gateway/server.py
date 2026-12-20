import asyncio
import json
import os
from contextlib import ExitStack, asynccontextmanager, suppress
from pathlib import Path
from uuid import UUID

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from starlette.responses import StreamingResponse

from ..audio.reference import VoiceRegistry
from ..contracts.http import authorize, read_body
from ..contracts.protocol import ENGINES, MAX_WAV, PROTOCOL, read_key
from .admission import active_slot, admission, pin
from .residency import SESSION_TTL, Residency
from .routes import attach_v1


async def expire_voices(voices):
    while True:
        await asyncio.sleep(30)
        voices.expire()


async def bounded_body(upstream):
    size = 0
    async for chunk in upstream.aiter_bytes():
        size += len(chunk)
        if size > MAX_WAV:
            raise HTTPException(502, "Worker response too large")
        yield chunk


class LeasedSpeech(StreamingResponse):
    def __init__(self, upstream: httpx.Response, lease: ExitStack, residency=None):
        self.upstream = upstream
        self.lease = lease
        self.residency = residency
        super().__init__(
            bounded_body(upstream),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type"),
        )

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # Closing the client stream releases the upstream response before retirement.
            with self.lease, anyio.CancelScope(shield=True):
                await self.upstream.aclose()
                if self.residency:
                    self.residency.finished()


def create_app(state_directory=None, key=None, transport=None, engine=None, residency_factory=None):
    name = engine or os.environ.get("MOMO_TTS_ENGINE", "index")
    endpoint = ENGINES[name]

    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = name
        app.state.endpoint = endpoint
        app.state.voices = VoiceRegistry()
        app.state.decoders = asyncio.Semaphore(2)
        app.state.requests = {}
        app.state.directory = state_directory or Path(
            os.environ.get("MOMO_TTS_STATE") or os.environ["MOMO_INDEX_STATE"]
        )
        app.state.key = key if key is not None else read_key()
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(110, connect=2), trust_env=False, transport=transport
        ) as client:
            app.state.client = client
            factory = residency_factory or (Residency if transport is None else None)
            app.state.residency = (
                factory(name, app.state.directory, app.state.key, client) if factory else None
            )
            housekeeping = asyncio.create_task(expire_voices(app.state.voices))
            sweep = None
            if app.state.residency:
                sweep = asyncio.create_task(
                    app.state.residency.sweep(lambda: active_slot(app.state.directory, endpoint.slots))
                )
            try:
                yield
            finally:
                housekeeping.cancel()
                pending = list(app.state.requests.values())
                for task in pending:
                    task.cancel()
                await asyncio.gather(housekeeping, *pending, return_exceptions=True)
                if sweep:
                    sweep.cancel()
                    with suppress(asyncio.CancelledError):
                        await sweep
                    await app.state.residency.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/healthz")
    async def health():
        return {"alive": True}

    @app.put("/session/{session}")
    async def heartbeat(request: Request, session: UUID):
        authorize(request, app.state.key)
        with admission(app.state.directory):
            if app.state.residency:
                app.state.residency.renew(session)
        return {"expiresIn": SESSION_TTL}

    @app.delete("/session/{session}", status_code=204)
    async def release(request: Request, session: UUID):
        authorize(request, app.state.key)
        if app.state.residency:
            app.state.residency.release(session)
        return Response(status_code=204)

    @app.get("/readyz")
    @app.post(endpoint.speech)
    async def forward(request: Request):
        authorize(request, app.state.key)
        residency = app.state.residency
        if request.method == "GET" and residency:
            slot = active_slot(app.state.directory, endpoint.slots)
            configured = bool(slot and (app.state.directory / "slots" / slot).is_dir())
            return Response(
                json.dumps(
                    {
                        "protocol": PROTOCOL,
                        "ready": configured,
                        "resident": configured and await residency.loaded(slot),
                        "sessions": residency.session_count(),
                    }
                ),
                status_code=200 if configured else 503,
                media_type="application/json",
            )
        data = await read_body(request) if request.method == "POST" else None
        timeout = 3 if request.method == "GET" else 110
        headers = {"Authorization": request.headers["Authorization"], "Content-Type": "application/json"}
        with ExitStack() as lease:
            slot = await pin(lease, app.state, endpoint)
            client = app.state.client
            url = f"http://127.0.0.1:{slot}{request.url.path}"
            try:
                outgoing = client.build_request(
                    request.method, url, content=data, headers=headers, timeout=timeout
                )
                upstream = await client.send(outgoing, stream=True)
                if name == "gpt" and request.method == "POST" and upstream.is_success:
                    return LeasedSpeech(upstream, lease.pop_all(), residency)
                # Status and IndexTTS use a bounded, complete response.
                try:
                    body = bytearray()
                    async for chunk in bounded_body(upstream):
                        body.extend(chunk)
                    return Response(
                        bytes(body),
                        status_code=upstream.status_code,
                        media_type=upstream.headers.get("content-type"),
                    )
                finally:
                    with anyio.CancelScope(shield=True):
                        await upstream.aclose()
                    if residency:
                        residency.finished()
            except httpx.HTTPError as error:
                raise HTTPException(503, "Inference worker unavailable") from error

    attach_v1(app, name)
    return app
