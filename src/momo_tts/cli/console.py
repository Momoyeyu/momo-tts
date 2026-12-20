"""Install, update or remove the user-level management daemon."""

from __future__ import annotations

import os
import secrets
import subprocess
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

from momo_tts.contracts.protocol import ENGINES, admin_origin, read_key
from momo_tts.core.runtime import (
    DEPLOY,
    SOURCE,
    manager_state,
    require_systemd,
    require_tools,
    snapshot,
)
from momo_tts.core.storage import (
    DataLayout,
    atomic_write,
    installation_environment,
    operation_lock,
    write_environment,
)
from momo_tts.management.network import CONSOLE_PORT, console_address

from .probe import request
from .system import (
    CONSOLE,
    active,
    maintenance,
    systemctl,
    unit_changes,
    units,
    wait_until,
)


def private_key(path: Path):
    if not path.exists():
        atomic_write(path, secrets.token_urlsafe(32) + "\n", replace=False)
    if (
        path.is_symlink()
        or not path.is_file()
        or path.stat().st_mode & 0o077
        or path.stat().st_uid != os.getuid()
    ):
        raise RuntimeError(f"Keep this key private to the service account: {path}")
    return read_key(path)


def console_settings():
    location = DataLayout().config / "console.env"
    return installation_environment(location) if location.is_file() else {}


def urls(settings):
    urls = [f"http://127.0.0.1:{CONSOLE_PORT}"]
    if host := settings.get("MOMO_TTS_ADMIN_LAN"):
        urls.append(f"http://{host}:{CONSOLE_PORT}")
    if origin := settings.get("MOMO_TTS_ADMIN_ORIGIN"):
        urls.append(origin)
    return urls


@contextmanager
def idle_console():
    # The console also proxies synthesis. Do not tear it down in the middle of
    # a browser installation, client session or streaming response.
    from .control import Installation

    with ExitStack() as stack:
        for name in ENGINES:
            installation = Installation(name)
            if installation.env_path.is_file():
                stack.enter_context(operation_lock(installation.state / "deployment.lock"))
                stack.enter_context(maintenance(installation, installation.settings()))
        yield


def _listening():
    try:
        # A public static asset is enough. Never send a secret to an unverified listener.
        with request(CONSOLE_PORT, "/", None, timeout=1):
            return active(CONSOLE)
    except OSError:
        return False


def _launch(settings, *, running):
    config = DataLayout().config
    env = config / "console.env"
    previous = config / "previous-console.env"
    runner = manager_state() / "console-run"
    unit = units() / CONSOLE
    old = console_settings()
    try:
        with unit_changes([env, previous, runner, unit]):
            if old.get("MOMO_TTS_ADMIN_RUNTIME") and old.get("MOMO_TTS_ADMIN_RUNTIME") != settings.get(
                "MOMO_TTS_ADMIN_RUNTIME"
            ):
                write_environment(previous, old)
            write_environment(env, settings)
            atomic_write(runner, (DEPLOY / "console-run").read_bytes(), 0o700)
            atomic_write(unit, (DEPLOY / CONSOLE).read_bytes(), 0o644)
            systemctl("daemon-reload")
            systemctl("enable", CONSOLE)
            systemctl("restart" if running else "start", CONSOLE)
            wait_until(_listening, "Management service did not start. Run make logs.")
    except BaseException:
        with suppress(subprocess.CalledProcessError):
            if running:
                systemctl("restart", CONSOLE)
            elif not old:
                systemctl("disable", "--now", CONSOLE)
        raise


def install_console(*, reload=False):
    require_systemd()
    require_tools("git", "make", "bash")
    config = DataLayout().config
    state = manager_state()
    with operation_lock(state / "deployment.lock"):
        previous = console_settings()
        binding = os.environ.get("ADMIN_BIND") or previous.get("MOMO_TTS_ADMIN_BIND") or "auto"
        lan = console_address(binding)
        origin = admin_origin(os.environ.get("ADMIN_ORIGIN") or previous.get("MOMO_TTS_ADMIN_ORIGIN", ""))
        root = DataLayout().select(os.environ.get("DATA_ROOT"))
        runtime = snapshot(state, root, console=True)
        key = Path(previous.get("MOMO_TTS_ADMIN_KEY_FILE", config / "admin-key"))
        private_key(key)
        jobs = Path(previous.get("MOMO_TTS_ADMIN_STATE", state / "console"))
        jobs.mkdir(parents=True, exist_ok=True, mode=0o700)
        if jobs.is_symlink() or jobs.stat().st_uid != os.getuid() or jobs.stat().st_mode & 0o077:
            raise RuntimeError("The management job directory must be private")
        settings = {
            **previous,
            "MOMO_TTS_ADMIN_KEY_FILE": str(key),
            "MOMO_TTS_SOURCE": str(SOURCE),
            "MOMO_TTS_ADMIN_STATE": str(jobs),
            "MOMO_TTS_ADMIN_PYTHON": str(runtime / "env/bin/python"),
            "MOMO_TTS_ADMIN_RUNTIME": str(runtime),
            "MOMO_TTS_ALLOWED_DATA_ROOT": str(root),
            "MOMO_TTS_ADMIN_BIND": binding,
            "MOMO_TTS_ADMIN_LAN": lan,
        }
        if origin:
            settings["MOMO_TTS_ADMIN_ORIGIN"] = origin
        else:
            settings.pop("MOMO_TTS_ADMIN_ORIGIN", None)
        running = active(CONSOLE)
        if running and (previous != settings or reload):
            with idle_console():
                _launch(settings, running=True)
        elif not running:
            _launch(settings, running=False)
        for url in urls(settings):
            print(f"Management URL: {url}")
        print(f"Admin key file: {key}")
        print(f"Data root: {root}")


def manage_console(action):
    require_systemd()
    with operation_lock(manager_state() / "deployment.lock"):
        unit = units() / CONSOLE
        if not unit.is_file():
            if action == "uninstall":
                print("Management service is not installed")
                return
            raise RuntimeError("Install the management service with make deploy first.")
        if action == "start":
            systemctl("start", CONSOLE)
            wait_until(_listening, "Management service did not start. Run make logs.")
            return
        with idle_console():
            if action == "rollback":
                previous = DataLayout().config / "previous-console.env"
                if not previous.is_file():
                    raise RuntimeError("No previous management deployment is available.")
                saved = installation_environment(previous)
                if not (Path(saved["MOMO_TTS_ADMIN_RUNTIME"]) / "env/bin/python").is_file():
                    raise RuntimeError("The previous management environment is unavailable.")
                # Keep the latest network, key and storage choices when reverting only code.
                current = console_settings()
                for key in ("MOMO_TTS_ADMIN_RUNTIME", "MOMO_TTS_ADMIN_PYTHON"):
                    current[key] = saved[key]
                _launch(current, running=active(CONSOLE))
            elif action == "uninstall":
                if unit.is_symlink() or unit.read_bytes() != (DEPLOY / CONSOLE).read_bytes():
                    raise RuntimeError("The user unit has been customized. Refusing to remove it.")
                systemctl("disable", "--now", CONSOLE)
                unit.unlink()
                systemctl("daemon-reload")
                print("Removed management unit. Engine services, data and private keys are retained.")
            else:
                systemctl(action, CONSOLE)
                if action == "restart":
                    wait_until(_listening, "Management service did not restart. Run make logs.")
