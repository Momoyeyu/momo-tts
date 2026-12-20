"""User-unit operations and a common idle guard shared by engine and console updates."""

from __future__ import annotations

import os
import subprocess
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from momo_tts.contracts.protocol import ENGINES, read_key
from momo_tts.core.runtime import SOURCE
from momo_tts.core.storage import atomic_write, operation_lock

from .probe import remote_status

CONSOLE = "momo-tts-console.service"


def run(*args, **kwargs):
    return subprocess.run(args, cwd=SOURCE, check=True, **kwargs)


def systemctl(*args, **kwargs):
    return run("systemctl", "--user", *args, **kwargs)


def active(service):
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", service],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=4,
        )
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def units():
    return Path.home() / ".config/systemd/user"


@contextmanager
def maintenance(installation, settings):
    """Exclude new admissions, then check the gateway and every outstanding stream."""
    with ExitStack() as stack:
        stack.enter_context(operation_lock(installation.state / "maintenance.lock"))
        if active(installation.gateway) and installation.active_slot():
            health = remote_status(installation.endpoint.port, read_key(Path(settings["MOMO_TTS_KEY_FILE"])))
            if not health or health.get("sessions", 0):
                raise RuntimeError("Gateway is busy or unreachable. Retry after the last client disconnects.")
        for slot in installation.endpoint.slots:
            # The idle sweeper also takes the slot lock as a worker exits.
            # A real stream already holds the admission guard above. Give only
            # retirement a bounded grace period without forcing any worker down.
            deadline = time.monotonic() + 3
            while True:
                try:
                    stack.enter_context(operation_lock(installation.state / f"{slot}.lock"))
                    break
                except RuntimeError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.1)
        yield


def reload_files(backups):
    for path, previous in backups.items():
        if previous is None:
            path.unlink(missing_ok=True)
        else:
            data, mode = previous
            atomic_write(path, data, mode)
    systemctl("daemon-reload")


@contextmanager
def unit_changes(paths):
    """Roll back managed scripts, environment and user units on launch failure."""
    backups = {}
    for path in paths:
        if path.is_symlink():
            raise RuntimeError(f"Cannot replace a symbolic link: {path}")
        backups[path] = (path.read_bytes(), path.stat().st_mode & 0o777) if path.is_file() else None
    try:
        yield
    except BaseException:
        reload_files(backups)
        raise


def wait_until(check, message, seconds=15):
    deadline = time.monotonic() + seconds
    while not check():
        if time.monotonic() >= deadline:
            raise RuntimeError(message)
        time.sleep(0.25)


def logs(engine=None):
    value = os.environ.get("LINES") or "80"
    if not value.isdigit() or not 1 <= int(value) <= 5000:
        raise ValueError("Use LINES=1..5000")
    args = ["journalctl", "--user", "--no-pager", "-n", value]
    if engine:
        args.extend(["-u", f"momo-{engine}-gateway.service"])
        for slot in ENGINES[engine].slots:
            args.extend(["-u", f"momo-{engine}-worker@{slot}.service"])
    else:
        args.extend(["-u", CONSOLE])
    run(*args)
