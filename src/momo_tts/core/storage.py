"""Private user storage shared by the console and local operators."""

import fcntl
import os
import shlex
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar


def atomic_write(path: Path, content: str | bytes, mode=0o600, *, replace=True):
    """Publish only a complete file. Never overwrite a pre-existing key or export."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(content.encode() if isinstance(content, str) else content)
            file.flush()
            os.fchmod(file.fileno(), mode)
            os.fsync(file.fileno())
            if replace:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def atomic_link(path: Path, target: Path):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        link = Path(temp) / "pointer"
        link.symlink_to(target)
        os.replace(link, path)


@contextmanager
def operation_lock(path: Path, *, shared=False, wait=False):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with path.open("a") as lock:
        flags = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        try:
            fcntl.flock(lock, flags if wait else flags | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                "A conflicting operation or request is still running. Retry once idle."
            ) from None
        yield


def read_text(path):
    return path.read_text().strip() if path.is_file() else ""


def installation_environment(path):
    values = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, _, value = line.partition("=")
        fields = shlex.split(value)
        if len(fields) != 1:
            raise RuntimeError("Invalid installation configuration")
        values[key] = fields[0]
    return values


def write_environment(path, settings):
    # Values are literal for systemd and this module. No shell sources the file.
    for name, value in settings.items():
        if not name.isidentifier() or any(char in str(value) for char in ("\n", "\r", "\x00", "'")):
            raise ValueError("Unsupported character in service environment")
    atomic_write(path, "".join(f"{key}={shlex.quote(str(value))}\n" for key, value in settings.items()))


class DataLayout:
    engine_directories: ClassVar[dict[str, str]] = {"index": "index-tts", "gpt": "gpt-sovits"}

    def __init__(self, home=None):
        self.home = Path.home() if home is None else home
        self.config = self.home / ".config/momo-tts"
        self.root_file = self.config / "data-root"

    def root(self):
        selected = read_text(self.root_file)
        legacy = self.config / "console.env"
        if not selected and legacy.is_file():
            selected = installation_environment(legacy).get("MOMO_TTS_ALLOWED_DATA_ROOT")
        if not selected:
            for engine, directory in self.engine_directories.items():
                env = self.home / f".config/momo-{engine}/service.env"
                if env.is_file():
                    values = installation_environment(env)
                    data = values.get("MOMO_TTS_DATA") or values.get("MOMO_INDEX_DATA")
                    if data and Path(data).is_absolute():
                        path = Path(data)
                        # Old standalone IndexTTS installations used the root itself.
                        selected = path.parent if path.name == directory else path
                        break
        return Path(selected or self.home / ".local/share/momo-tts-data").expanduser().resolve()

    def editable(self):
        return not any(
            (self.home / f".config/momo-{name}/service.env").is_file() for name in self.engine_directories
        )

    @contextmanager
    def exclusive(self):
        with operation_lock(self.config / "storage.lock", wait=True):
            yield

    def select(self, value=None):
        with self.exclusive():
            return self.select_locked(value)

    def select_locked(self, value):
        current = self.root()
        candidate = Path(value).expanduser() if value else current
        if not candidate.is_absolute() or any(
            not char.isprintable() or char == "'" for char in str(candidate)
        ):
            raise ValueError("DATA_ROOT must be a simple absolute path")
        candidate = candidate.resolve()
        if candidate == Path(candidate.anchor) or any(
            not c.isprintable() or c == "'" for c in str(candidate)
        ):
            raise ValueError("DATA_ROOT must be a directory below the filesystem root")
        if candidate != current and not self.editable():
            raise RuntimeError("The data root is already configured for an engine")
        candidate.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not os.access(candidate, os.W_OK | os.X_OK):
            raise PermissionError("The data root must be writable by the service account")
        if candidate != current or not self.root_file.is_file():
            atomic_write(self.root_file, str(candidate) + "\n")
        return candidate
