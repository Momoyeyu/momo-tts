"""Drive the management API through Make with a disposable Linux-style home.

The only synthetic commands describe the test GPU and an inactive service.
No user manager or hardware is touched. A warm worker is unnecessary for setup.
"""

import base64
import io
import json
import os
import secrets
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient

from momo_tts.management.admin import create_app


class TestConsoleMake(unittest.TestCase):
    def test_configuration_and_reference_reach_the_cli_and_remain_private(self):
        source = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp).resolve()
            bin_path = home / ".local/bin"
            bin_path.mkdir(parents=True)
            gpu = f"GPU-{uuid4()}"
            for name, command in {
                "nvidia-smi": f"echo '0, {gpu}, Synthetic accelerator, 16384, 12288'",
                "systemctl": "exit 1",
            }.items():
                tool = bin_path / name
                tool.write_text("#!/bin/sh\n" + command + "\n")
                tool.chmod(0o700)
            env = {
                "HOME": str(home),
                "PATH": str(bin_path) + os.pathsep + os.defpath,
                "PYTHON": sys.executable,
                "MOMO_TTS_ADMIN_KEY_FILE": str(home / "admin-key"),
                "MOMO_TTS_SOURCE": str(source),
                "MOMO_TTS_ADMIN_STATE": str(home / "jobs"),
            }
            secret = secrets.token_urlsafe(32)
            admin = home / "admin-key"
            admin.write_text(secret)
            admin.chmod(0o600)
            auth = {"Authorization": "Bearer " + secret}
            with (
                patch.dict(os.environ, env, clear=True),
                TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12800)) as client,
            ):

                def finish(engine):
                    for _ in range(50):
                        result = client.get("/api/status", headers=auth)
                        self.assertEqual(result.status_code, 200)
                        self.assertNotIn("data_dir", result.text)
                        self.assertNotIn(secret, result.text)
                        state = next(entry for entry in result.json() if entry["engine"] == engine)
                        if state["job"]["state"] != "running":
                            self.assertEqual(state["job"]["state"], "done")
                            return state
                        time.sleep(0.05)
                    self.fail("Management operation did not finish")

                data = home / "audio files"
                response = client.post("/api/storage", json={"data_root": str(data)}, headers=auth)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(client.get("/api/gpus", headers=auth).json()[0]["free_mib"], 12288)
                for engine, folder in (("index", "index-tts"), ("gpt", "gpt-sovits")):
                    response = client.post(f"/api/{engine}/configuration", headers=auth, json={"gpu": "auto"})
                    self.assertEqual(response.status_code, 202)
                    configured = finish(engine)
                    self.assertTrue(configured["configured"])
                    self.assertEqual(configured["gpu"], gpu)
                    self.assertFalse(client.get("/api/storage", headers=auth).json()["editable"])
                    raw = io.BytesIO()
                    with wave.open(raw, "wb") as output:
                        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                        output.writeframes(b"\x01\x02" * 64000)
                    transcript = "literal $HOME and 中文"
                    audio = base64.b64encode(raw.getvalue()).decode()
                    response = client.post(
                        f"/api/{engine}/reference",
                        headers=auth,
                        json={
                            "audio": audio,
                            "prompt": transcript,
                            "language": "zh",
                        },
                    )
                    self.assertEqual(response.status_code, 202)
                    self.assertTrue(finish(engine)["reference_configured"])
                    record = data / folder / "smoke/reference.json"
                    self.assertEqual(record.stat().st_mode & 0o777, 0o600)
                    self.assertEqual(json.loads(record.read_text())["prompt"], transcript)
                    logs = client.get(f"/api/{engine}/logs", headers=auth).text
                    self.assertNotIn(transcript, logs)
                    self.assertNotIn(audio[:50], logs)
                    self.assertNotIn(secret, logs)
                    self.assertFalse(list((home / "jobs").iterdir()))
