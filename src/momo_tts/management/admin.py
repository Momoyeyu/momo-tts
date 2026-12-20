"""Local management API. Only the selected LAN interface or a named proxy can reach it."""

import asyncio
import hmac
import os
import re
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse

from momo_tts.contracts.http import read_body
from momo_tts.contracts.protocol import ENGINES, admin_origin
from momo_tts.core.hardware import diagnostics, gpu_choices
from momo_tts.core.storage import DataLayout, installation_environment

from .jobs import FailedOperation, Jobs, Operation
from .jobs import invoke as _invoke
from .media import (
    preview_audio,
    preview_input,
    private_bundle,
    private_key,
    reference,
    settings_body,
)
from .network import CONSOLE_PORT, private_ipv4
from .proxy import Engine, attach_proxy

STATIC = Path(__file__).resolve().parents[3] / "web"
ASSETS = {
    "index.html",
    "admin.css",
    "admin.js",
    "preview.js",
    "momo-ui.css",
    "momo-mark.svg",
    "momo-wordmark.svg",
    "groove.svg",
}
LOOPBACK = {"127.0.0.1", "::1"}
LOCAL_HOST = re.compile(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?", re.IGNORECASE)
GPU = re.compile(r"auto|[0-9]{1,4}|GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
SECURITY = {
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self'; media-src blob:; form-action 'none'; frame-ancestors 'none'; base-uri 'none'",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Permissions-Policy": "microphone=(), camera=(), geolocation=()",
}


def create_app(
    source=None,
    state_dir=None,
    key=None,
    storage=None,
    public_origin=None,
    lan_address=None,
    gateway_transport=None,
):
    external_origin = admin_origin(
        public_origin if public_origin is not None else os.getenv("MOMO_TTS_ADMIN_ORIGIN", "")
    )
    external_host = urlsplit(external_origin).netloc
    lan = os.getenv("MOMO_TTS_ADMIN_LAN", "") if lan_address is None else lan_address
    lan_host = f"{lan}:{CONSOLE_PORT}" if private_ipv4(lan) else ""

    @asynccontextmanager
    async def lifespan(app):
        app.state.source = Path(source or os.environ["MOMO_TTS_SOURCE"]).resolve(strict=True)
        if not app.state.source.is_dir():
            raise RuntimeError("The admin source must be a directory")
        directory = app.state.directory = Path(state_dir or os.environ["MOMO_TTS_ADMIN_STATE"]).resolve()
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if directory.stat().st_mode & 0o077 or directory.stat().st_uid != os.getuid():
            raise RuntimeError("The admin state directory must be private")
        app.state.key = key if key is not None else private_key(Path(os.environ["MOMO_TTS_ADMIN_KEY_FILE"]))
        app.state.storage = storage if storage is not None else DataLayout()
        app.state.jobs = Jobs(app, _invoke)
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(180, connect=2),
            trust_env=False,
            transport=gateway_transport,
        ) as app.state.gateway_client:
            try:
                yield
            finally:
                await app.state.jobs.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None, redirect_slashes=False)

    @app.middleware("http")
    async def check_host_and_origin(request: Request, call_next):
        host = request.headers.get("host", "")
        peer = request.client.host if request.client else ""
        external = bool(external_host and host.lower() == external_host)
        local = peer in LOOPBACK and (LOCAL_HOST.fullmatch(host) or external)
        trusted_lan = bool(lan_host and host == lan_host and private_ipv4(peer))
        if len(request.headers.getlist("host")) != 1 or not (local or trusted_lan):
            return PlainTextResponse("Console host not allowed", status_code=403, headers=SECURITY)
        origin = request.headers.get("origin")
        expected = external_origin if external else f"{request.url.scheme}://{host}"
        if origin is not None and (origin != expected or len(request.headers.getlist("origin")) != 1):
            return PlainTextResponse("Origin mismatch", status_code=403, headers=SECURITY)
        response = await call_next(request)
        for header, value in SECURITY.items():
            response.headers.setdefault(header, value)
        return response

    def authorize(request: Request):
        provided = request.headers.get("authorization", "").encode("latin-1")
        if len(request.headers.getlist("authorization")) != 1 or not hmac.compare_digest(
            provided, b"Bearer " + app.state.key
        ):
            raise HTTPException(401, "管理密钥有误。")

    auth = [Depends(authorize)]

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/api/status", dependencies=auth)
    async def get_status():
        return await asyncio.gather(*(app.state.jobs.status(engine) for engine in ENGINES))

    @app.get("/api/storage", dependencies=auth)
    async def get_storage():
        layout = app.state.storage
        try:
            return {"data_root": str(layout.root()), "editable": layout.editable()}
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(503, "无法读取数据目录，请检查服务账号的访问权限。") from exc

    @app.post("/api/storage", dependencies=auth)
    async def set_storage(request: Request):
        data = await settings_body(request)
        root = data.get("data_root")
        if set(data) != {"data_root"} or not isinstance(root, str) or not root:
            raise HTTPException(422, "请输入一个可写的绝对路径。")
        if app.state.jobs.tasks:
            raise HTTPException(409, "请等当前任务完成后再修改目录。")
        layout = app.state.storage
        try:
            selected = await asyncio.to_thread(layout.select, root)
        except RuntimeError as exc:
            raise HTTPException(409, "引擎已配置，现有数据需要先迁移。") from exc
        except (ValueError, OSError) as exc:
            raise HTTPException(422, "请选择当前服务账号可写的绝对目录。") from exc
        return {"data_root": str(selected), "editable": layout.editable()}

    @app.get("/api/gpus", dependencies=auth)
    async def get_gpus():
        return await asyncio.to_thread(gpu_choices)

    @app.get("/api/environment", dependencies=auth)
    async def environment():
        try:
            report = await asyncio.to_thread(diagnostics)
        except (RuntimeError, OSError, ValueError) as exc:
            raise HTTPException(503, "环境检查未完成，请刷新后重试。") from exc
        # Status only. Never copy command output, paths or environment variables.
        checks = [{key: check[key] for key in ("name", "required", "ok")} for check in report["checks"]]
        return {"ok": report["ok"], "checks": checks, "gpus": report["gpus"], "free_gib": report["free_gib"]}

    @app.get("/api/{engine}/logs", dependencies=auth)
    async def logs(engine: Engine):
        return list(app.state.jobs.history.get(engine, ()))

    @app.post("/api/{engine}/actions/{action}", dependencies=auth, status_code=202)
    async def action(engine: Engine, action: Operation):
        return app.state.jobs.start(engine, action)

    @app.post("/api/{engine}/api-key", dependencies=auth)
    async def engine_key(engine: Engine):
        directory = Path.home() / ".config" / ("momo-index" if engine == "index" else "momo-gpt")
        configuration = directory / "service.env"
        if not configuration.is_file():
            raise HTTPException(404, "该引擎尚未配置。")
        try:
            values = installation_environment(configuration)
            configured = values.get("MOMO_TTS_KEY_FILE") or values.get("MOMO_INDEX_KEY_FILE")
            path = Path(configured) if configured else directory / "api-key"
            if not path.is_absolute():
                raise RuntimeError("Expected an absolute engine key path")
            token = private_key(path)
            if hmac.compare_digest(token, app.state.key):
                raise RuntimeError("Operator and engine credentials must differ")
            return {"key": token.decode("ascii")}
        except (OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(409, "无法读取此引擎的密钥。") from exc

    @app.post("/api/{engine}/configuration", dependencies=auth, status_code=202)
    @app.post("/api/{engine}/install", dependencies=auth, status_code=202)
    async def configure(engine: Engine, request: Request):
        configuration = await settings_body(request)
        gpu = configuration.get("gpu")
        if set(configuration) != {"gpu"} or not isinstance(gpu, str) or not GPU.fullmatch(gpu):
            raise HTTPException(422, "请选择自动分配或可用的 GPU。")
        action = "install" if request.url.path.endswith("/install") else "configure"
        with private_bundle(app.state.directory, "configuration", configuration) as bundle:
            return app.state.jobs.start(engine, action, bundle)

    @app.post("/api/{engine}/reference", dependencies=auth, status_code=202)
    async def set_reference(engine: Engine, request: Request):
        app.state.jobs.ensure_idle(engine)
        audio, metadata = await asyncio.to_thread(reference, await read_body(request), engine)
        with private_bundle(app.state.directory, "reference", metadata, audio) as bundle:
            return app.state.jobs.start(engine, "set-reference", bundle)

    @app.post("/api/{engine}/preview", dependencies=auth)
    async def preview(engine: Engine, request: Request):
        metadata = preview_input(await settings_body(request))
        jobs = app.state.jobs
        jobs.ensure_idle(engine)
        with private_bundle(app.state.directory, "preview", metadata) as bundle:
            jobs.tasks[engine] = asyncio.current_task()
            jobs.record(engine, "probe", "running")
            try:
                code, _ = await jobs.invoke(app.state.source, engine, "probe", bundle)
                if code:
                    raise HTTPException(502, "合成失败，请检查引擎状态与参考音。")
                audio = await asyncio.to_thread(preview_audio, bundle)
            except FailedOperation as exc:
                jobs.record(engine, "probe", "failed", exc.reason)
                raise HTTPException(502, "试听失败，请查看操作记录。") from exc
            except (OSError, ValueError, TimeoutError, HTTPException) as exc:
                jobs.record(
                    engine, "probe", "failed", "timeout" if isinstance(exc, TimeoutError) else "command"
                )
                if isinstance(exc, HTTPException):
                    raise
                raise HTTPException(503, "试听未完成，请检查推理服务并重试。") from exc
            finally:
                jobs.tasks.pop(engine, None)
                shutil.rmtree(bundle, ignore_errors=True)
            jobs.record(engine, "probe", "done")
            return Response(audio, media_type="audio/wav")

    attach_proxy(app)

    @app.get("/{asset}")
    async def frontend(asset: str):
        if asset not in ASSETS:
            raise HTTPException(404, "Not found")
        return FileResponse(STATIC / asset)

    return app
