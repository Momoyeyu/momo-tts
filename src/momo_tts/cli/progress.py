"""Expose only structured stages to the management API, never arbitrary process output."""

from __future__ import annotations

import json
import re
import time
from contextlib import contextmanager
from pathlib import Path

from momo_tts.core.storage import atomic_write, operation_lock

STAGES = {
    "checking": "Checking host requirements",
    "configuring": "Saving the engine configuration",
    "environment": "Preparing the Python environment",
    "downloading": "Downloading model resources",
    "installing": "Installing dependencies",
    "gateway": "Starting the gateway",
    "reference": "Checking the reference audio",
    "staging": "Staging the worker release",
    "starting": "Starting the candidate worker",
    "verifying": "Verifying synthesis",
    "switching": "Switching the active release",
    "draining": "Waiting for the previous worker",
    "stopping": "Stopping the engine",
    "done": "Completed",
    "failed": "Operation failed",
}


class Progress:
    def __init__(self, directory: Path):
        self.path = directory / "progress.json"
        self.lock = directory / "deployment.lock"
        self.action = None
        self.last = None

    @contextmanager
    def job(self, action):
        with operation_lock(self.lock):
            self.action = action
            self.update("checking", 0)
            try:
                yield
            except BaseException:
                self.update("failed")
                raise
            else:
                self.update("done", 100)
            finally:
                self.action = None

    def update(self, stage, percent=None):
        if not self.action or self.last == (stage, percent):
            return
        self.last = stage, percent
        payload = {
            "action": self.action,
            "stage": stage,
            "message": STAGES[stage],
            "updated_at": time.time(),
            "state": stage if stage in {"done", "failed"} else "running",
            "percent": percent,
        }
        atomic_write(self.path, json.dumps(payload) + "\n")

    def parse(self, line):
        match = re.fullmatch(
            r"MOMO_PROGRESS (downloading|installing|environment|verifying)(?: (\d{1,3}))?", line.strip()
        )
        if match:
            stage, percent = match.groups()
            self.update(stage, min(100, int(percent)) if percent else None)
        elif line.startswith(("Downloading ", "Verified ")) and (
            self.last is None or self.last[0] != "downloading"
        ):
            self.update("downloading")

    def read(self):
        try:
            result = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(result, dict):
            return None
        if result.get("state") == "running":
            # Jobs killed by power loss or SIGKILL cannot record their own failure.
            try:
                with operation_lock(self.lock):
                    current = json.loads(self.path.read_text())
                    if current == result:
                        result.update(stage="failed", state="failed", percent=None, message=STAGES["failed"])
                    else:
                        result = current
            except (OSError, RuntimeError, ValueError):
                pass
        return result
