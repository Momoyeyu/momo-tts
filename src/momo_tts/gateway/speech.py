"""One deadline and one slot lease span admission, synthesis and the last PCM frame."""

from __future__ import annotations

import asyncio
from contextlib import ExitStack, aclosing

import anyio
import httpx
from fastapi import HTTPException
from starlette.responses import JSONResponse, Response

from ..audio.pauses import Pauses
from ..audio.pcm import pcm_blocks
from ..audio.phrases import speakable
from ..contracts.protocol import MAX_WAV, PROTOCOL
from ..contracts.speech import SpeechError
from ..engines import PROFILES
from .admission import pin

HEADERS = {"X-Momo-Protocol": PROTOCOL, "Cache-Control": "no-store"}


def failure(exc):
    if isinstance(exc, SpeechError):
        status, code, message = exc.status, exc.code, exc.message
    elif isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        status, code, message = 504, "timeout", "Synthesis timed out"
    elif isinstance(exc, HTTPException) and exc.status_code == 401:
        status, code, message = 401, "unauthorized", "Engine authorization required"
    elif isinstance(exc, HTTPException) and exc.status_code == 413:
        status, code, message = 413, "reference_too_large", "Request exceeds the size limit"
    elif isinstance(exc, HTTPException) and (
        exc.status_code == 429
        or exc.detail in ("Active inference worker is busy", "Engine under maintenance")
    ):
        status, code, message = exc.status_code, "busy", "Engine is busy"
    else:
        status, code, message = 503, "engine_unavailable", "Inference worker unavailable"
    return JSONResponse(
        {"error": {"code": code, "message": message, "retryable": status >= 500 or status == 429}},
        status_code=status,
        headers=HEADERS,
    )


async def synthesize(state, query, voice):
    text = speakable(query.text, query.pronunciations)
    profile = PROFILES[state.engine]
    pieces = profile.segments(text, query.language)
    total = 0
    rate = None
    pauses = None
    with ExitStack() as lease:
        slot = await pin(lease, state, state.endpoint)
        if state.residency:
            lease.callback(state.residency.finished)
        # A previous immutable release may still be active during a rolling upgrade.
        release = state.directory / "slots" / slot
        legacy = release.exists() and not (release / "src/momo_tts").is_dir()
        url = f"http://127.0.0.1:{slot}{state.endpoint.speech}"
        headers = {"Authorization": "Bearer " + state.key.decode("ascii")}
        for piece in pieces:
            payload = profile.payload(query, voice, piece)
            if legacy:
                payload.pop("fragment_interval", None)
                payload.pop("intent", None)
            async with state.client.stream(
                "POST", url, headers=headers, json=payload, timeout=180
            ) as upstream:
                if upstream.status_code == 429 or upstream.status_code == 503:
                    raise SpeechError(503, "busy", "Worker is busy")
                if upstream.status_code != 200:
                    raise SpeechError(502, "synthesis_failed", "Worker could not render the request")
                async for hz, chunk in pcm_blocks(upstream.aiter_bytes()):
                    total += len(chunk)
                    if total > MAX_WAV or (rate is not None and rate != hz):
                        raise SpeechError(502, "synthesis_failed", "Inconsistent worker response")
                    rate = hz
                    if pauses is None:
                        pauses = Pauses.for_speech(hz, query)
                    if audible := pauses.feed(chunk):
                        yield rate, audible
        if pauses is not None and (tail := pauses.feed(b"", final=True)):
            yield rate, tail
    if not pauses or not pauses.heard:
        raise SpeechError(502, "synthesis_failed", "Empty worker response")


class SpeechStream(Response):
    """Commit a success status only after receiving the first real audio samples."""

    def __init__(self, state, query, voice):
        super().__init__()
        self.state = state
        self.query = query
        self.voice = voice
        self.started = False

    async def _send(self, send):
        async with aclosing(synthesize(self.state, self.query, self.voice)) as audio:
            async for rate, chunk in audio:
                if not self.started:
                    headers = {**HEADERS, "X-Sample-Rate": str(rate), "Content-Type": "audio/pcm"}
                    self.started = True
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 200,
                            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
                        }
                    )
                await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b"", "more_body": False})

    async def __call__(self, scope, receive, send):
        request_id = self.query.request_id
        pending = self.state.requests
        if request_id in pending:
            await failure(SpeechError(409, "duplicate_request", "Request already active"))(
                scope, receive, send
            )
            return
        if len(pending) >= 8:
            await failure(SpeechError(429, "busy", "Queue is full"))(scope, receive, send)
            return
        task = asyncio.create_task(self._send(send))
        pending[request_id] = task

        async def disconnected():
            while (await receive())["type"] != "http.disconnect":
                pass

        watch = asyncio.create_task(disconnected())
        try:
            done, _ = await asyncio.wait(
                {task, watch}, timeout=self.query.timeout_ms / 1000, return_when=asyncio.FIRST_COMPLETED
            )
            if task in done:
                if task.cancelled():
                    raise SpeechError(409, "cancelled", "Request cancelled")
                await task
            elif watch not in done:
                raise TimeoutError()
        except (SpeechError, HTTPException, TimeoutError, httpx.HTTPError) as exc:
            if self.started:
                # Never append JSON to audio, or mark a truncated sentence as complete.
                raise RuntimeError("Speech stream interrupted") from None
            await failure(exc)(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                watch.cancel()
                if not task.done():
                    task.cancel()
                await asyncio.gather(task, watch, return_exceptions=True)
                pending.pop(request_id, None)
