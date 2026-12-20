"""Read-only host checks for both the operator CLI and the management API."""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from ..contracts.protocol import ENGINES
from .storage import DataLayout


def host_path():
    """User units often lack the operator's PATH, especially on WSL."""
    paths = [
        Path.home() / ".local/share/momo-tts/tools/bin",
        Path.home() / ".local/bin",
        *os.environ.get("PATH", os.defpath).split(os.pathsep),
        "/usr/local/bin",
        "/usr/lib/wsl/lib",
    ]
    return os.pathsep.join(dict.fromkeys(str(p) for p in paths if p and Path(p).is_absolute()))


def _output(name, *args):
    command = shutil.which(name, path=host_path())
    if not command:
        return ""
    try:
        result = subprocess.run(
            [command, *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=4,
            check=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return ""
    return result.stdout.strip()


def gpu_choices():
    """No CUDA imports. Missing memory counters are common on virtual devices."""
    rows = _output(
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free", "--format=csv,noheader,nounits"
    )
    if not rows:
        rows = _output("nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader")
    result = []
    for row in csv.reader(rows.splitlines(), skipinitialspace=True):
        if len(row) not in (3, 5):
            continue
        index, uuid, name, *memory = (item.strip() for item in row)
        if not index.isdecimal() or not re.fullmatch(
            r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid
        ):
            continue
        total, free = [int(v) if v.isdecimal() else None for v in memory] if memory else (None, None)
        result.append({"index": int(index), "uuid": uuid, "name": name, "total_mib": total, "free_mib": free})
    return result


def select_gpu(requested="", devices=None):
    devices = gpu_choices() if devices is None else devices
    if not devices:
        raise RuntimeError("No NVIDIA GPU detected. Check the driver with nvidia-smi and run make doctor.")
    if requested and requested != "auto":
        for card in devices:
            if requested in (str(card["index"]), card["uuid"]):
                return card
        raise RuntimeError("GPU is unavailable. Run make gpus and choose a listed index or UUID.")
    return max(
        devices,
        key=lambda d: (d["free_mib"] if d["free_mib"] is not None else -1, d["total_mib"] or 0, -d["index"]),
    )


def has_startup_space(engine: str, gpu: dict) -> bool:
    """Detect a busy card, not a minimum hardware spec. A smaller idle card
    can still use an upstream low-memory path. Some drivers omit counters."""
    free, total = gpu.get("free_mib"), gpu.get("total_mib")
    if free is None:
        return True
    expected = ENGINES[engine].startup_mib
    return free >= (min(expected, int(0.90 * total)) if total else expected)


def user_manager_ready():
    # A degraded user manager can still start units. Query a property, not is-system-running.
    return bool(_output("systemctl", "--user", "show", "--property=Version", "--value"))


def diagnostics():
    checks = []

    def check(name, ok, detail, *, required=True):
        checks.append({"name": name, "ok": bool(ok), "required": required, "detail": detail[:180]})

    root = DataLayout().root()
    target = root
    while not target.exists() and target != target.parent:
        target = target.parent
    try:
        free = round(shutil.disk_usage(target).free / 2**30, 2)
    except OSError:
        free = 0
    check("python", sys.version_info >= (3, 11), sys.version.split()[0])
    bus = user_manager_ready()
    check(
        "systemd", bus, "User manager ready" if bus else "Log in to a Linux account with user systemd enabled"
    )
    for name in ("git", "make", "bash", "uv", "curl", "ffmpeg", "ffprobe"):
        version = _output(name, "-version" if name in {"ffmpeg", "ffprobe"} else "--version")
        hint = "Installed automatically during setup" if name == "uv" else f"Install {name} and check PATH"
        check(name, version, version.splitlines()[0] if version else hint, required=name != "uv")
    devices = gpu_choices()
    check("nvidia-smi", devices, f"{len(devices)} devices" if devices else "Check the NVIDIA driver")
    writable = target.is_dir() and free > 0 and os.access(target, os.W_OK | os.X_OK)
    check("storage", writable, f"{free} GiB available" if writable else "Choose a writable DATA_ROOT")
    return {
        "ok": all(item["ok"] for item in checks if item["required"]),
        "checks": checks,
        "gpus": devices,
        "data_root": str(root),
        "free_gib": free,
    }
