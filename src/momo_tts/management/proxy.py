"""Only supported synthesis routes can reach a loopback engine gateway."""

import hmac
import re
from contextlib import ExitStack
from typing import Literal
from uuid import UUID

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from momo_tts.contracts.http import read_body
from momo_tts.contracts.protocol import ENGINES, PROTOCOL
from momo_tts.gateway.server import LeasedSpeech

Engine = Literal["index", "gpt"]
RESPONSE_HEADERS = ("content-type", "cache-control", "x-sample-rate", "x-momo-protocol")


def engine_error(status: int, code: str, message: str):
    return JSONResponse(
        {"error": {"code": code, "message": message, "retryable": status >= 500}},
        status_code=status,
        headers={"X-Momo-Protocol": PROTOCOL, "Cache-Control": "no-store"},
    )


def attach_proxy(app: FastAPI):
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        if request.url.path.startswith(tuple("/" + engine + "/v1/" for engine in ENGINES)):
            return engine_error(422, "invalid_request", "Invalid engine route or identifier")
        return await request_validation_exception_handler(request, exc)

    async def forward(request: Request, engine: Engine, path: str):
        auth = request.headers.get("authorization", "")
        # Never let a misplaced operator credential leave the management service.
        if (
            len(request.headers.getlist("authorization")) != 1
            or not re.fullmatch(r"Bearer [!-~]+", auth)
            or hmac.compare_digest(auth.encode("latin-1"), b"Bearer " + app.state.key)
        ):
            return engine_error(401, "unauthorized", "Engine authorization required")
        headers = {"Authorization": auth}
        if content_type := request.headers.get("content-type"):
            headers["Content-Type"] = content_type
        try:
            data = None if request.method == "GET" else await read_body(request)
        except HTTPException as exc:
            return engine_error(exc.status_code, "request_too_large", "Request too large")
        client = app.state.gateway_client
        try:
            outgoing = client.build_request(
                request.method,
                f"http://127.0.0.1:{ENGINES[engine].port}{path}",
                headers=headers,
                content=data,
            )
            # Do not reuse cookies from a gateway or forward browser cookies.
            outgoing.headers.pop("cookie", None)
            upstream = await client.send(outgoing, stream=True, follow_redirects=False)
        except (httpx.HTTPError, UnicodeError):
            return engine_error(503, "engine_unavailable", "Engine gateway unavailable")
        reply = LeasedSpeech(upstream, ExitStack())
        for name in RESPONSE_HEADERS:
            if name in upstream.headers:
                reply.headers[name] = upstream.headers[name]
        return reply

    @app.get("/v1/engines")
    async def directory():
        return {
            "protocol": PROTOCOL,
            "engines": [
                {"id": name, "label": spec.label, "base": "/" + name} for name, spec in ENGINES.items()
            ],
        }

    @app.get("/{engine}/readyz")
    async def ready(request: Request, engine: Engine):
        return await forward(request, engine, "/readyz")

    @app.api_route("/{engine}/session/{session}", methods=["PUT", "DELETE"])
    async def lease(request: Request, engine: Engine, session: UUID):
        return await forward(request, engine, f"/session/{session}")

    @app.post("/index/v1/audio/speech")
    async def index_speech(request: Request):
        return await forward(request, "index", ENGINES["index"].speech)

    @app.post("/gpt/tts")
    async def gpt_speech(request: Request):
        return await forward(request, "gpt", ENGINES["gpt"].speech)

    @app.get("/{engine}/v1/{route}")
    async def inspect(request: Request, engine: Engine, route: Literal["health", "capabilities", "engines"]):
        return await forward(request, engine, "/v1/" + route)

    @app.post("/{engine}/v1/{route}")
    async def synthesize(request: Request, engine: Engine, route: Literal["references", "speech", "warmup"]):
        return await forward(request, engine, "/v1/" + route)

    @app.delete("/{engine}/v1/references/{reference_id}")
    async def forget(request: Request, engine: Engine, reference_id: str):
        if not re.fullmatch(r"[\w.~-]{1,256}", reference_id, re.ASCII) or reference_id in (".", ".."):
            return engine_error(422, "invalid_reference", "Invalid reference identifier")
        return await forward(request, engine, "/v1/references/" + reference_id)

    @app.api_route("/{engine}/v1/sessions/{session}", methods=["PUT", "DELETE"])
    async def session(request: Request, engine: Engine, session: UUID):
        return await forward(request, engine, f"/v1/sessions/{session}")

    @app.delete("/{engine}/v1/requests/{request_id}")
    async def cancel(request: Request, engine: Engine, request_id: UUID):
        return await forward(request, engine, f"/v1/requests/{request_id}")
