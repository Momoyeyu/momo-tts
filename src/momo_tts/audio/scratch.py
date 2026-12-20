"""Reuse the last voice's native condition cache without retaining its waveform.

Both upstream libraries compare path strings before re-encoding the speaker.
Equal clips get the same worker-private path. A different upload, even under the
same filename, must never hit that cache. Drop files after the last reader.
"""

from __future__ import annotations

import hashlib
import secrets
import shutil
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path


class ReferenceFiles:
    def __init__(self, root: Path | None = None):
        self.root = root
        self.secret = secrets.token_bytes(32)
        self._active: dict[Path, int] = {}
        self._lock = threading.Lock()

    @contextmanager
    def borrow(self, raw: bytes, suffix: str, *, reuse: bool):
        if not reuse:
            with tempfile.TemporaryDirectory(prefix="speech-", dir=self.root) as folder:
                path = Path(folder) / ("reference" + suffix)
                path.write_bytes(raw)
                yield path
            return
        name = hashlib.blake2b(raw, key=self.secret, digest_size=24).hexdigest()
        folder = (self.root or Path(tempfile.gettempdir())) / ("speech-" + name + suffix)
        path = folder / ("reference" + suffix)
        with self._lock:
            count = self._active.get(path, 0)
            if not count:
                folder.mkdir(mode=0o700)
                try:
                    path.write_bytes(raw)
                except BaseException:
                    shutil.rmtree(folder)
                    raise
            self._active[path] = count + 1
        try:
            yield path
        finally:
            with self._lock:
                self._active[path] -= 1
                if not self._active[path]:
                    self._active.pop(path)
                    shutil.rmtree(folder)
