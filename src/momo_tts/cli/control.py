"""One entry point for Make, local operators and management jobs."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from contextlib import ExitStack, nullcontext, suppress
from pathlib import Path

from momo_tts.contracts.protocol import ENGINES, read_key
from momo_tts.core.hardware import diagnostics, gpu_choices, has_startup_space, host_path, select_gpu
from momo_tts.core.runtime import (
    DEPLOY,
    SOURCE,
    ensure_uv,
    manager_state,
    require_systemd,
    require_tools,
    runtime_version,
    snapshot,
)
from momo_tts.core.storage import (
    DataLayout,
    atomic_link,
    atomic_write,
    installation_environment,
    operation_lock,
    read_text,
    write_environment,
)

from .console import (
    console_settings,
    install_console,
    manage_console,
    private_key,
    urls,
)
from .probe import (
    load_reference,
    make_reference,
    preview,
    remote_status,
    request,
    synthesize,
    wait_ready,
)
from .progress import Progress
from .system import (
    CONSOLE,
    active,
    logs,
    maintenance,
    run,
    systemctl,
    unit_changes,
    units,
    wait_until,
)

RELEASE = re.compile(r"[0-9a-f]{40}")


class Installation:
    def __init__(self, name):
        self.name = name
        self.endpoint = ENGINES[name]
        self.state = Path.home() / f".local/share/momo-{name}"
        self.config = Path.home() / f".config/momo-{name}"
        self.env_path = self.config / "service.env"
        self.key_file = self.config / "api-key"
        self.units = units()
        self.gateway = f"momo-{name}-gateway.service"
        self.current = self.state / "gateway-current"
        self.progress = Progress(self.state)

    def worker(self, slot):
        return f"momo-{self.name}-worker@{slot}.service"

    def settings(self):
        if not self.env_path.is_file():
            raise RuntimeError(f"Run make configure ENGINE={self.name} first.")
        values = installation_environment(self.env_path)
        data = values.get("MOMO_TTS_DATA") or values["MOMO_INDEX_DATA"]
        key = values.get("MOMO_TTS_KEY_FILE") or values["MOMO_INDEX_KEY_FILE"]
        values.update(
            MOMO_TTS_ENGINE=self.name,
            MOMO_TTS_STATE=str(self.state),
            MOMO_TTS_DATA=data,
            MOMO_TTS_KEY_FILE=key,
        )
        return values

    def configure(self):
        if os.environ.get("DATA_DIR"):
            raise RuntimeError("Use DATA_ROOT for both engines.")
        bundle = os.environ.get("MOMO_TTS_CONFIGURATION_BUNDLE")
        gpu = json.loads(Path(bundle).read_text())["gpu"] if bundle else os.environ.get("GPU", "")
        layout = DataLayout()
        with layout.exclusive():
            root = layout.select_locked(os.environ.get("DATA_ROOT"))
            if self.env_path.exists():
                configured = self.settings()["CUDA_VISIBLE_DEVICES"]
                if gpu not in ("", "auto", configured):
                    requested = select_gpu(gpu)
                    if configured not in (requested["uuid"], str(requested["index"])):
                        raise RuntimeError("Engine is already configured with a different GPU.")
                print(f"{self.endpoint.label} already configured")
                return
            selected = select_gpu(gpu)
            self.progress.update("configuring")
            data = root / layout.engine_directories[self.name]
            for path in (data, data / "cache", data / "tmp", data / "smoke"):
                if path.is_symlink():
                    raise RuntimeError("Use a physical engine data directory under DATA_ROOT.")
                path.mkdir(exist_ok=True, mode=0o700)
            private_key(self.key_file)
            settings = {
                "MOMO_TTS_ENGINE": self.name,
                "MOMO_TTS_STATE": self.state,
                "MOMO_TTS_DATA": data,
                "MOMO_TTS_KEY_FILE": self.key_file,
                "CUDA_VISIBLE_DEVICES": selected["uuid"],
                "XDG_CACHE_HOME": data / "cache",
                "TMPDIR": data / "tmp",
                "HF_HOME": data / "cache/huggingface",
                "MODELSCOPE_CACHE": data / "cache/modelscope",
                "UV_CACHE_DIR": data / "cache/uv",
                "UV_PYTHON_INSTALL_DIR": data / "python",
            }
            old = (
                self.state / "upstream"
                if self.name == "index"
                else Path.home() / ".local/share/momo-tts-gpt/upstream"
            )
            settings["MOMO_TTS_UPSTREAM"] = old if (old / ".git").is_dir() else data / "upstream"
            if self.name == "index":
                settings.update(
                    MOMO_INDEX_MODELS=data / "checkpoints",
                    HF_HUB_CACHE=data / "checkpoints/hf_cache",
                    UV_PROJECT_ENVIRONMENT=data / "venv",
                )
            write_environment(self.env_path, settings)
        print(f"{self.endpoint.label} configured on {selected['name']}")

    def prepare(self, settings):
        require_systemd()
        require_tools("bash", "git", "curl", "ffmpeg", "ffprobe")
        select_gpu(settings["CUDA_VISIBLE_DEVICES"])
        self.progress.update("environment")
        ensure_uv()
        script = SOURCE / "src/momo_tts/engines" / self.endpoint.module / "prepare"
        env = dict(os.environ, **settings)
        env.update(PATH=host_path(), MOMO_TTS_SOURCE=str(SOURCE), PYTHONPATH=str(SOURCE / "src"))
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VIRTUAL_ENV", "MOMO_TTS_ADMIN_KEY_FILE"):
            env.pop(key, None)
        with maintenance(self, settings):
            if any(active(self.worker(slot)) for slot in self.endpoint.slots):
                raise RuntimeError("Inference environment in use. Wait for idle retirement before preparing.")
            self.progress.update("installing")
            with subprocess.Popen(
                ["bash", str(script)],
                cwd=SOURCE,
                env=env,
                stdout=subprocess.PIPE,
                text=True,
                errors="replace",
            ) as process:
                for line in process.stdout:
                    self.progress.parse(line)
                    print(line, end="", flush=True)
                if process.wait() != 0:
                    raise RuntimeError(
                        "Preparation failed. Verified resources are retained. Retry make prepare."
                    )
            atomic_write(self.state / "prepared", settings["MOMO_TTS_DATA"] + "\n")

    def prepared(self, data):
        if not (data / "venv/bin/python").is_file():
            return False
        if read_text(self.state / "prepared") == str(data):
            return True
        # Infer the state of deployments created before completion markers existed.
        return bool(
            self.active_slot() and (data / ("checkpoints" if self.name == "index" else "models")).is_dir()
        )

    def bootstrap(self, settings):
        require_systemd()
        self.progress.update("environment")
        target = snapshot(self.state, DataLayout().root())
        templates = {
            self.state / "run": (DEPLOY / "run").read_text().replace("@MODULE@", self.endpoint.module)
        }
        for template, filename in (("gateway", self.gateway), ("worker", self.worker(""))):
            text = (DEPLOY / f"{template}.service.in").read_text()
            templates[self.units / filename] = (
                text.replace("@ENGINE@", self.name)
                .replace("@LABEL@", self.endpoint.label)
                .replace("@PORT@", self.endpoint.port)
            )
        running = active(self.gateway)
        previous = self.current.resolve() if self.current.is_symlink() else None
        if (
            running
            and target == previous
            and all(p.is_file() and p.read_text() == v for p, v in templates.items())
        ):
            return
        self.progress.update("gateway")
        (self.state / "slots").mkdir(exist_ok=True)
        with maintenance(self, settings):
            try:
                with unit_changes(templates):
                    atomic_link(self.current, target)
                    for path, text in templates.items():
                        atomic_write(path, text, 0o700 if path.name == "run" else 0o644)
                    systemctl("daemon-reload")
                    for slot in self.endpoint.slots:
                        systemctl("disable", self.worker(slot))
                    systemctl("enable", self.gateway)
                    systemctl("restart" if running else "start", self.gateway)
                    self.wait_gateway()
            except BaseException:
                if previous:
                    atomic_link(self.current, previous)
                else:
                    self.current.unlink(missing_ok=True)
                with suppress(subprocess.CalledProcessError):
                    if running:
                        systemctl("restart", self.gateway)
                    else:
                        systemctl("disable", "--now", self.gateway)
                raise

    def wait_gateway(self):
        def alive():
            try:
                with request(self.endpoint.port, "/healthz", None, timeout=1) as reply:
                    return json.load(reply).get("alive") is True and active(self.gateway)
            except (ValueError, OSError):
                return False

        wait_until(alive, f"Gateway did not start. Run make logs ENGINE={self.name}.")

    def start(self):
        require_systemd()
        if not (self.units / self.gateway).is_file():
            raise RuntimeError("Run make bootstrap first.")
        self.progress.update("gateway")
        systemctl("enable", "--now", self.gateway)
        self.wait_gateway()

    def stop(self, settings):
        require_systemd()
        with maintenance(self, settings):
            self.progress.update("stopping")
            systemctl("disable", "--now", self.gateway)

    def active_slot(self):
        value = read_text(self.state / "active")
        if value and value not in self.endpoint.slots:
            raise RuntimeError("Active worker pointer is invalid")
        return value

    def revision(self, slot):
        link = self.state / "slots" / slot
        return link.resolve().name if link.is_symlink() else ""

    def stage(self, revision):
        if not RELEASE.fullmatch(revision):
            raise RuntimeError("Invalid release revision")
        releases = self.state / "releases"
        releases.mkdir(exist_ok=True)
        destination = releases / revision
        if not destination.is_dir():
            with tempfile.TemporaryDirectory(dir=releases) as temp:
                archive = Path(temp) / "source.tar"
                run("git", "archive", "--output", str(archive), revision)
                extract = Path(temp) / "source"
                extract.mkdir()
                run("tar", "-xf", str(archive), "-C", str(extract))
                os.replace(extract, destination)
        return destination

    def point(self, slot, target):
        atomic_link(self.state / "slots" / slot, target)

    def retire(self, slot):
        # Never stop a slot in use. The shared lease covers the entire response.
        wait_until(lambda: self._stop_idle(slot), f"Slot {slot} is still serving a response.", 160)

    def _stop_idle(self, slot):
        try:
            with operation_lock(self.state / f"{slot}.lock"):
                systemctl("stop", self.worker(slot))
                return True
        except RuntimeError:
            return False

    def set_reference(self, settings):
        self.progress.update("reference")
        bundle = os.environ.get("MOMO_TTS_REFERENCE_BUNDLE")
        if bundle:
            directory = Path(bundle)
            metadata = json.loads((directory / "reference.json").read_text())
            path, prompt, language = directory / "reference.wav", metadata["prompt"], metadata["language"]
        else:
            if not os.environ.get("REFERENCE"):
                raise RuntimeError("Set REFERENCE to a 3–10 second mono PCM16 WAV.")
            path = Path(os.environ["REFERENCE"]).expanduser()
            prompt = os.environ.get("PROMPT", "")
            language = os.environ.get("LANGUAGE") or "zh"
        reference = make_reference(path, prompt, language)
        if self.name == "gpt" and not reference["prompt"]:
            raise RuntimeError("GPT-SoVITS needs the exact reference transcript")
        file = Path(settings["MOMO_TTS_DATA"]) / "smoke/reference.json"
        if file.is_file():
            atomic_write(file.with_name("previous-reference.json"), file.read_bytes())
        atomic_write(file, json.dumps(reference))
        print("Validation reference saved")

    def status(self):
        state = {
            "engine": self.name,
            "online": False,
            "configured": self.env_path.is_file(),
            "active_slot": None,
            "revision": None,
            "gpu": None,
            "data_dir": None,
            "reference_configured": False,
            "resident": False,
            "sessions": 0,
            "gateway_online": False,
            "prepared": False,
            "previous_revision": None,
            "pending_gateway_update": False,
            "bootstrapped": (self.units / self.gateway).is_file(),
            "progress": self.progress.read(),
        }
        if state["configured"]:
            settings = self.settings()
            data = Path(settings["MOMO_TTS_DATA"])
            reference = (data / "smoke/reference.json").is_file() or (
                self.name == "index" and (data / "smoke/reference.wav").is_file()
            )
            slot = self.active_slot()
            online = active(self.gateway)
            health = (
                remote_status(self.endpoint.port, read_key(Path(settings["MOMO_TTS_KEY_FILE"])))
                if online
                else {}
            )
            state.update(
                gpu=settings["CUDA_VISIBLE_DEVICES"],
                data_dir=str(data),
                active_slot=slot or None,
                revision=self.revision(slot) or None,
                reference_configured=reference,
                online=bool(slot and health.get("ready")),
                gateway_online=online,
                prepared=self.prepared(data),
                previous_revision=read_text(self.state / "previous-release") or None,
                pending_gateway_update=state["bootstrapped"]
                and read_text(self.current / "version") != runtime_version(),
                resident=health.get("resident") is True,
                sessions=health.get("sessions", 0),
            )
        return state

    def avoid_double_residency(self, gpu):
        # Reserve the card for this validation only. Never retire another
        # engine or a third-party process to make space for a candidate.
        identifiers = {gpu["uuid"], str(gpu["index"])}
        for name in ENGINES:
            if name == self.name:
                continue
            other = Installation(name)
            if not other.env_path.is_file() or other.settings()["CUDA_VISIBLE_DEVICES"] not in identifiers:
                continue
            if any(active(other.worker(slot)) for slot in other.endpoint.slots):
                raise RuntimeError("Another engine is using this GPU. Retry when it returns to idle.")

    def switch(self, action, settings):
        if not active(self.gateway):
            raise RuntimeError("Run make bootstrap first.")
        previous = self.active_slot()
        candidate = next(slot for slot in self.endpoint.slots if slot != previous)
        current_revision = self.revision(previous)
        kept = self.revision(candidate)
        rollback_file = self.state / "previous-release"
        rollback_before = read_text(rollback_file)
        if action == "restart":
            release = current_revision
        elif action == "rollback":
            release = rollback_before or kept
            if not release or release == current_revision:
                raise RuntimeError("There is no different release to roll back to.")
        else:
            release = run("git", "rev-parse", "HEAD", capture_output=True, text=True).stdout.strip()
        if not release:
            raise RuntimeError("There is no release yet. Run make deploy first.")
        reference = load_reference(Path(settings["MOMO_TTS_DATA"]), self.name)
        key = read_key(Path(settings["MOMO_TTS_KEY_FILE"]))
        self.progress.update("staging")
        target = self.stage(release)
        gpu = select_gpu(settings["CUDA_VISIBLE_DEVICES"])
        # Do not try to hold two model copies on a small or busy device. Block
        # admissions only for the idle, single-worker path; preserve existing sessions.
        limited = (gpu["total_mib"] or 0) < 12 * 1024 or (gpu["free_mib"] or 0) < 6144
        with operation_lock(manager_state() / f"gpu-{gpu['uuid']}.lock"):
            if limited:
                self.avoid_double_residency(gpu)
            self.retire(candidate)
            with maintenance(self, settings) if limited and previous else nullcontext():
                if limited and previous and active(self.worker(previous)):
                    systemctl("stop", self.worker(previous))
                if not has_startup_space(self.name, select_gpu(gpu["uuid"])):
                    raise RuntimeError("Insufficient free GPU memory. Retry once the GPU is idle.")
                self.point(candidate, target)
                try:
                    self.progress.update("starting")
                    subprocess.run(
                        ["systemctl", "--user", "reset-failed", self.worker(candidate)],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    systemctl("start", self.worker(candidate))
                    wait_ready(candidate, key, 600)
                    self.progress.update("verifying")
                    synthesize(self.name, candidate, key, reference)
                    self.progress.update("switching")
                    if current_revision and current_revision != release:
                        atomic_write(rollback_file, current_revision + "\n")
                    elif not rollback_before and kept and kept != current_revision:
                        # A pre-release-marker install may only have the spare slot.
                        atomic_write(rollback_file, kept + "\n")
                    atomic_write(self.state / "active", candidate + "\n")
                except BaseException as error:
                    with suppress(subprocess.CalledProcessError, OSError):
                        systemctl("stop", self.worker(candidate))
                    if kept:
                        self.point(candidate, self.state / "releases" / kept)
                    else:
                        (self.state / "slots" / candidate).unlink(missing_ok=True)
                    if read_text(rollback_file) != rollback_before:
                        if rollback_before:
                            atomic_write(rollback_file, rollback_before + "\n")
                        else:
                            rollback_file.unlink(missing_ok=True)
                    if isinstance(error, (KeyboardInterrupt, SystemExit)):
                        raise
                    raise RuntimeError(
                        f"Candidate deployment failed. Live endpoint unchanged. {error}"
                    ) from error
            if previous and not limited:
                self.progress.update("draining")
                try:
                    self.retire(previous)
                except (RuntimeError, OSError, subprocess.CalledProcessError):
                    print(f"Traffic switched. Slot {previous} still needs retirement.", file=sys.stderr)
        print(f"{self.endpoint.label} active on slot {candidate} ({release[:12]})")


def key_locations():
    console = console_settings()
    paths = {"admin": console.get("MOMO_TTS_ADMIN_KEY_FILE") or str(DataLayout().config / "admin-key")}
    for name in ENGINES:
        service = Installation(name)
        paths[name] = (
            service.settings()["MOMO_TTS_KEY_FILE"] if service.env_path.is_file() else str(service.key_file)
        )
    return paths


def status(engine=None):
    if engine:
        return Installation(engine).status()
    return {
        "console": {"running": active(CONSOLE), "urls": urls(console_settings())},
        "data_root": str(DataLayout().root()),
        "engines": [Installation(name).status() for name in ENGINES],
    }


def execute(action, name):
    if action == "doctor":
        print(json.dumps(diagnostics()))
    elif action == "gpus":
        print(json.dumps(gpu_choices()))
    elif action == "keys":
        print(json.dumps(key_locations()))
    elif action == "status":
        print(json.dumps(status(name)))
    elif action == "logs":
        logs(name)
    elif action == "backup":
        from .backup import backup

        services = [Installation(key) for key in ENGINES]
        with ExitStack() as stack:
            for directory in (manager_state(), *(service.state for service in services)):
                stack.enter_context(operation_lock(directory / "deployment.lock", shared=True))
            backup(services, key_locations())
    elif action == "install" and name:
        service = Installation(name)
        with service.progress.job("configure"):
            service.configure()
        settings = service.settings()
        if not service.prepared(Path(settings["MOMO_TTS_DATA"])):
            with service.progress.job("prepare"):
                service.prepare(settings)
        with service.progress.job("bootstrap"):
            service.bootstrap(settings)
    elif action in ("console", "install") or (not name and action in {"deploy", "upgrade", "reload"}):
        install_console(reload=action in {"deploy", "upgrade", "reload"})
    elif action == "uninstall":
        if name:
            raise RuntimeError("Use make uninstall without ENGINE to remove the management unit only.")
        manage_console(action)
    elif not name and action in {"start", "stop", "restart", "rollback"}:
        manage_console(action)
    elif action == "probe":
        # Probe the live gateway while a different candidate is warming up.
        # The gateway owns the speech lease, so a safe drain will still wait.
        service = Installation(name or "index")
        preview(service.name, service.settings())
    else:
        service = Installation(name or "index")
        with service.progress.job(action):
            if action == "configure":
                service.configure()
                return
            settings = service.settings()
            if action in {"deploy", "reload", "upgrade", "restart", "rollback"}:
                if action == "upgrade":
                    service.bootstrap(settings)
                service.switch(action, settings)
            elif action == "start":
                service.start()
            else:
                {
                    "prepare": service.prepare,
                    "bootstrap": service.bootstrap,
                    "stop": service.stop,
                    "set-reference": service.set_reference,
                }[action](settings)


def main():
    commands = (
        "doctor",
        "gpus",
        "configure",
        "prepare",
        "bootstrap",
        "deploy",
        "install",
        "console",
        "start",
        "stop",
        "restart",
        "reload",
        "upgrade",
        "rollback",
        "probe",
        "status",
        "set-reference",
        "logs",
        "keys",
        "backup",
        "uninstall",
    )
    parser = argparse.ArgumentParser(prog="momo-tts", description=__doc__)
    parser.add_argument("action", choices=commands)
    parser.add_argument("--engine", choices=tuple(ENGINES))
    for option in (
        "gpu",
        "data-root",
        "admin-bind",
        "admin-origin",
        "reference",
        "prompt",
        "language",
        "output-language",
        "text",
        "output",
        "lines",
    ):
        parser.add_argument("--" + option, default=argparse.SUPPRESS)
    options = vars(parser.parse_args())
    name = options.pop("engine") or os.environ.get("ENGINE")
    if name and name not in ENGINES:
        parser.error("Use ENGINE=index or ENGINE=gpt")
    action = options.pop("action")
    os.environ.update({key.upper(): value for key, value in options.items()})
    previous = os.umask(0o077)
    try:
        execute(action, name)
    except (RuntimeError, OSError, subprocess.SubprocessError, KeyError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1) from None
    finally:
        os.umask(previous)


if __name__ == "__main__":
    main()
