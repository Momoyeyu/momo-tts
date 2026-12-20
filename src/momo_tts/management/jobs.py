"""One task per engine. Inputs travel in private files, not shell arguments."""

import asyncio
import json
import math
import os
import shutil
import signal
import time
from collections import deque
from pathlib import Path
from typing import Literal, get_args

from fastapi import HTTPException

from momo_tts.cli.progress import STAGES

Operation = Literal[
    "bootstrap",
    "prepare",
    "deploy",
    "start",
    "stop",
    "restart",
    "reload",
    "rollback",
    "upgrade",
    "probe",
]
ACTIONS = (*get_args(Operation), "configure", "set-reference")
TIMEOUT = {
    "install": 9000,
    "status": 15,
    "configure": 35,
    "prepare": 7200,
    "probe": 180,
    "set-reference": 35,
    "upgrade": 1800,
}
STATUS_FIELDS = {
    "online",
    "configured",
    "active_slot",
    "revision",
    "gpu",
    "reference_configured",
    "prepared",
    "resident",
    "sessions",
    "gateway_online",
    "bootstrapped",
    "previous_revision",
    "pending_gateway_update",
}


# Retain an actionable failure class, never process output or user data.
DIAGNOSTICS = {
    "busy": (b"gateway is busy", b"conflicting operation", b"environment in use"),
    "gpu": (
        b"no nvidia gpu",
        b"gpu is unavailable",
        b"cuda out of memory",
        b"insufficient free gpu",
        b"outofmemoryerror",
    ),
    "disk": (b"no space left on device", b"disk quota", b"read-only file system"),
    "permission": (b"permission denied", b"must be writable"),
    "network": (
        b"could not resolve",
        b"connection timed out",
        b"connection refused",
        b"network is unreachable",
    ),
    "environment": (b"missing tools", b"systemd is unavailable", b"check path"),
    "reference": (b"validation reference", b"invalid wav", b"invalid synthesis", b"reference transcript"),
    "gateway": (b"address already in use", b"gateway did not start"),
    "worker": (b"worker did not become ready", b"candidate deployment failed", b"synthesis failed"),
}


async def diagnostic_code(stream):
    # Keep bounded overlap to catch substrings split by a stream boundary.
    tail = b""
    cause = None
    while block := await stream.read(4096):
        if cause is None:
            text = tail + block.lower()
            cause = next(
                (name for name, patterns in DIAGNOSTICS.items() if any(p in text for p in patterns)), None
            )
            tail = text[-48:]
    return cause or "command"


class FailedOperation(RuntimeError):
    def __init__(self, reason):
        self.reason = reason


async def invoke(source: Path, engine: str, action: str, bundle: Path | None = None):
    env = os.environ.copy()
    for name in (
        "MOMO_TTS_ADMIN_KEY_FILE",
        "MOMO_TTS_REFERENCE_BUNDLE",
        "MOMO_TTS_CONFIGURATION_BUNDLE",
        "MOMO_TTS_PREVIEW_BUNDLE",
        "MAKEFLAGS",
        "MFLAGS",
        "MAKEFILES",
        "DATA_ROOT",
        "OUTPUT",
        "TEXT",
        "PROMPT",
        "GPU",
        "REFERENCE",
        "LANGUAGE",
        "OUTPUT_LANGUAGE",
    ):
        env.pop(name, None)
    if bundle is not None:
        if action in ("configure", "install"):
            env["MOMO_TTS_CONFIGURATION_BUNDLE"] = str(bundle / "configuration.json")
        elif action == "set-reference":
            env["MOMO_TTS_REFERENCE_BUNDLE"] = str(bundle)
        elif action == "probe":
            env["MOMO_TTS_PREVIEW_BUNDLE"] = str(bundle)
    capture = action == "status"
    process = await asyncio.create_subprocess_exec(
        "make",
        "--silent",
        "--no-print-directory",
        "-C",
        str(source),
        action,
        f"ENGINE={engine}",
        env=env,
        start_new_session=True,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE if capture else asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    diagnostic = asyncio.create_task(diagnostic_code(process.stderr))
    try:
        async with asyncio.timeout(TIMEOUT.get(action, 1200)):
            output = bytearray()
            if capture:
                while chunk := await process.stdout.read(4096):
                    output.extend(chunk)
                    if len(output) > 16384:
                        raise ValueError("Unexpected status size")
            code = await process.wait()
            cause = await diagnostic
            if code and not capture:
                raise FailedOperation(cause)
            return code, bytes(output)
    finally:
        if process.returncode is None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    await asyncio.wait_for(process.wait(), 3)
                    break
                except TimeoutError:
                    pass
        diagnostic.cancel()
        await asyncio.gather(diagnostic, return_exceptions=True)


def progress(value):
    """Project only machine-readable progress. CLI output can include paths and credentials."""
    if not isinstance(value, dict) or value.get("action") not in ACTIONS:
        return None
    stage = value.get("stage")
    state = value.get("state")
    if not isinstance(stage, str) or stage not in STAGES or state not in ("running", "failed", "done"):
        return None
    percent, stamp = value.get("percent"), value.get("updated_at")
    return {
        "action": value["action"],
        "stage": stage,
        "state": state,
        "percent": percent if type(percent) is int and 0 <= percent <= 100 else None,
        "updated_at": stamp if type(stamp) in (int, float) and math.isfinite(stamp) else 0,
    }


class Jobs:
    def __init__(self, app, runner):
        self.source = app.state.source
        self.invoke = runner
        self.tasks: dict[str, asyncio.Task] = {}
        self.last = {}
        self.history = {}

    def ensure_idle(self, engine):
        if engine in self.tasks:
            raise HTTPException(409, "此引擎正在执行操作。")

    def record(self, engine, action, state, reason=None):
        entry = {"action": action, "state": state, "updated_at": time.time()}
        if reason:
            entry["reason"] = reason
        self.last[engine] = entry
        self.history.setdefault(engine, deque(maxlen=24)).append(entry)
        return entry

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def snapshot(self, engine):
        code, output = await self.invoke(self.source, engine, "status")
        details = json.loads(output)
        if code or not isinstance(details, dict):
            raise ValueError("Invalid engine status")
        result = {key: details.get(key) for key in STATUS_FIELDS}
        result["progress"] = progress(details.get("progress"))
        return result

    async def status(self, engine):
        # A make status subprocess can observe the old files just before the
        # operation finishes. Never pair that snapshot with a newer "done".
        observed = self.last.get(engine)
        try:
            result = await self.snapshot(engine)
            latest = self.last.get(engine)
            if latest is not observed and latest["state"] != "running":
                result = await self.snapshot(engine)
            observed = latest
        except (OSError, ValueError, TimeoutError):
            result = {"status_unavailable": True}
        return {"engine": engine, "job": observed, **result}

    def start(self, engine, action, bundle=None):
        self.ensure_idle(engine)
        entry = self.record(engine, action, "running")
        task = asyncio.create_task(self.run(engine, action, bundle))
        self.tasks[engine] = task
        if bundle is not None:
            # Also clean up a task cancelled before its coroutine first runs.
            task.add_done_callback(lambda _: shutil.rmtree(bundle, ignore_errors=True))
        return entry

    async def run(self, engine, action, bundle):
        try:
            # Make owns the same installation sequence and retry policy as the terminal.
            code, _ = await self.invoke(self.source, engine, action, bundle)
            if code:
                raise FailedOperation("command")
            self.record(engine, action, "done")
        except FailedOperation as exc:
            self.record(engine, action, "failed", exc.reason)
        except (OSError, ValueError, TimeoutError) as exc:
            self.record(
                engine, action, "failed", "timeout" if isinstance(exc, TimeoutError) else "unavailable"
            )
        finally:
            self.tasks.pop(engine, None)
