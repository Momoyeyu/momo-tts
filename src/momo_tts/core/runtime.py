"""Immutable, user-private application and dependency snapshots for systemd."""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from .hardware import host_path, user_manager_ready
from .storage import atomic_link, atomic_write, operation_lock

SOURCE = Path(__file__).resolve().parents[3]
DEPLOY = SOURCE / "deploy/systemd"

# Official PyPI wheel for the inference host (Linux x86_64). Pin both bytes
# and version; a minimal distro may have neither pip nor the python3-venv package.
UV_WHEEL = (
    "https://files.pythonhosted.org/packages/40/15/63fb7a6908db2f03716c4a50aea7e27a7440fe6a09854282c401139afaf7/"
    "uv-0.9.22-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
)
UV_SHA256 = "1f45e1e0f26dd47fa01eb421c54cfd39de10fd52ac0a9d7ae45b92fce7d92b0b"


def manager_state():
    return Path.home() / ".local/share/momo-tts"


def require_systemd():
    if not user_manager_ready():
        raise RuntimeError(
            "User systemd is unavailable. Sign in to a Linux user session and check systemctl --user status. "
            "For headless hosts see docs/operations.md."
        )


def require_tools(*names):
    missing = [name for name in names if not shutil.which(name, path=host_path())]
    if missing:
        raise RuntimeError("Missing tools: " + ", ".join(missing) + ". See docs/operations.md.")


def _private_uv(path):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "amd64"):
        raise RuntimeError("Automatic uv setup requires Linux x86_64. Install uv manually on this platform.")
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        wheel = Path(temp) / "uv.whl"
        with urlopen(UV_WHEEL, timeout=60) as response, wheel.open("wb") as dest:
            while chunk := response.read(256 * 1024):
                if dest.tell() + len(chunk) > 24 * 1024 * 1024:
                    raise RuntimeError("Unexpected uv wheel size")
                dest.write(chunk)
        with wheel.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != UV_SHA256:
                raise RuntimeError("uv wheel checksum mismatch. Check the network or install uv manually.")
        binary = Path(temp) / "uv"
        with (
            ZipFile(wheel) as package,
            package.open("uv-0.9.22.data/scripts/uv") as src,
            binary.open("wb") as out,
        ):
            shutil.copyfileobj(src, out)
        binary.chmod(0o700)
        os.replace(binary, path)


def ensure_uv():
    location = manager_state() / "tools/bin/uv"
    with operation_lock(location.parent / "setup.lock", wait=True):
        command = shutil.which("uv", path=host_path())
        if not command:
            try:
                _private_uv(location)
            except OSError as exc:
                raise RuntimeError(
                    "Cannot download the private uv executable. Install uv and retry."
                ) from exc
            command = str(location)
        subprocess.run([command, "--version"], stdout=subprocess.DEVNULL, check=True)
    return command


def dependency_environment(data_root: Path):
    """Keep the previous interpreter intact until a new environment imports successfully."""
    requirements = SOURCE / "requirements.txt"
    signature = hashlib.sha256(requirements.read_bytes() + sys.version.encode()).hexdigest()[:20]
    base = manager_state() / "environments"
    directory = base / signature
    environment = dict(os.environ, PATH=host_path(), UV_CACHE_DIR=str(data_root / "manager-cache"))
    environment.pop("PYTHONPATH", None)
    environment.pop("VIRTUAL_ENV", None)
    with operation_lock(base / "build.lock", wait=True):
        if directory.is_symlink() and (directory / "bin/python").is_file():
            return directory.resolve()
        uv = ensure_uv()
        # venv shebangs use absolute paths, so the venv itself never moves.
        target = Path(tempfile.mkdtemp(prefix="runtime-", dir=base))
        try:
            python = target / "bin/python"
            subprocess.run([uv, "venv", "--python", sys.executable, str(target)], env=environment, check=True)
            subprocess.run(
                [uv, "pip", "install", "--python", str(python), "-r", str(requirements)],
                env=environment,
                check=True,
            )
            subprocess.run(
                [str(python), "-I", "-c", "import fastapi, httpx, uvicorn"], env=environment, check=True
            )
            atomic_link(directory, target)
        except BaseException:
            shutil.rmtree(target)
            raise
    return target


def application_files(console):
    roots = [SOURCE / "src/momo_tts"]
    if console:
        roots.append(SOURCE / "web")
    for root in roots:
        for path in sorted(root.rglob("*")):
            if (
                not path.is_file()
                or path.is_symlink()
                or any(
                    part.startswith(".") or part in {"__pycache__", "node_modules"}
                    for part in path.relative_to(root).parts
                )
            ):
                continue
            if path.suffix == ".py" or root.name == "web":
                yield path.relative_to(SOURCE), path


def runtime_version(console=False):
    digest = hashlib.sha256((SOURCE / "requirements.txt").read_bytes())
    for relative, path in application_files(console):
        digest.update(str(relative).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()[:20]


def snapshot(state: Path, root: Path, *, console=False):
    environment = dependency_environment(root)
    version = runtime_version(console)
    folder = state / "runtimes"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    release = folder / f"{version}-{environment.name}"
    if release.is_dir():
        return release
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        stage = Path(temp) / "code"
        stage.mkdir(mode=0o700)
        for relative, path in application_files(console):
            dest = stage / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        (stage / "env").symlink_to(environment)
        atomic_write(stage / "version", version + "\n")
        entry = "momo_tts.management.admin" if console else "momo_tts.gateway.server"
        subprocess.run(
            [str(environment / "bin/python"), "-P", "-c", f"from {entry} import create_app"],
            cwd=stage,
            env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(stage / "src")),
            check=True,
        )
        os.replace(stage, release)
    return release
