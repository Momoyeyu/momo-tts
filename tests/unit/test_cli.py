import io
import json
import os
import tempfile
import unittest
import wave
from email.message import Message
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from momo_tts.cli import probe
from momo_tts.cli.progress import Progress
from momo_tts.core import hardware, runtime
from momo_tts.core.storage import atomic_write


def wave_bytes(seconds=3, silent=False):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        wav.writeframes((b"\x00\x00" if silent else b"\x01\x02") * int(seconds * 8000))
    return stream.getvalue()


class TestDiagnostics(unittest.TestCase):
    def test_discovery_selects_most_free_and_keeps_stable_uuid(self):
        ids = [f"GPU-{uuid4()}" for _ in range(2)]
        output = "\n".join(
            f"{i}, {key}, Test, 8192, {free}"
            for i, (key, free) in enumerate(zip(ids, [1024, 7168], strict=True))
        )
        with patch.object(hardware, "_output", return_value=output):
            devices = hardware.gpu_choices()
        self.assertEqual(hardware.select_gpu("auto", devices)["uuid"], ids[-1])
        self.assertEqual(hardware.select_gpu(str(devices[0]["index"]), devices)["uuid"], ids[0])
        self.assertEqual(hardware.select_gpu(ids[0], devices)["free_mib"], 1024)
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            hardware.select_gpu(f"GPU-{uuid4()}", devices)
        with self.assertRaisesRegex(RuntimeError, "NVIDIA"):
            hardware.select_gpu("auto", [])

    def test_partial_counters_and_wsl_search(self):
        uuid = f"GPU-{uuid4()}"
        with patch.object(hardware, "_output", return_value=f"1, {uuid}, Card, [N/A], [N/A]\ninvalid"):
            self.assertIsNone(hardware.gpu_choices()[0]["free_mib"])
        self.assertIn("/usr/lib/wsl/lib", hardware.host_path().split(os.pathsep))

    def test_unavailable_tools_do_not_prevent_doctor(self):
        with patch.object(hardware, "_output", return_value=""):
            result = hardware.diagnostics()
        self.assertFalse(result["ok"])
        self.assertEqual(result["gpus"], [])
        self.assertFalse(next(item for item in result["checks"] if item["name"] == "uv")["required"])

    def test_uv_must_be_verified_before_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "uv"
            with (
                patch.object(runtime.platform, "system", return_value="Linux"),
                patch.object(runtime.platform, "machine", return_value="x86_64"),
                patch.object(runtime, "urlopen", return_value=io.BytesIO(b"invalid")),
                self.assertRaisesRegex(RuntimeError, "checksum"),
            ):
                runtime._private_uv(path)
            self.assertFalse(path.exists())


class TestProbeAndProgress(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        key = self.root / "key"
        atomic_write(key, uuid4().hex)
        self.settings = {"MOMO_TTS_KEY_FILE": str(key), "MOMO_TTS_DATA": str(self.root)}
        wav = self.root / "reference.wav"
        wav.write_bytes(wave_bytes())
        reference = probe.make_reference(wav, "sample", "en")
        atomic_write(self.root / "smoke/reference.json", json.dumps(reference))

    def test_preview_is_private_and_writes_real_response_bytes(self):
        os.environ["MOMO_TTS_PREVIEW_BUNDLE"] = str(self.root)
        os.environ["OUTPUT"] = str(self.root / "unrelated.wav")
        expected = wave_bytes(1)
        message = "Text $VAR 東"
        atomic_write(self.root / "preview.json", json.dumps({"text": message, "language": "ja"}))
        with (
            patch.object(probe, "wait_ready"),
            patch.object(probe, "request", return_value=io.BytesIO(expected)) as request,
        ):
            probe.preview("gpt", self.settings)
        payload = request.call_args.args[3]
        self.assertEqual((payload["text"], payload["text_lang"]), (message, "ja"))
        self.assertFalse(payload["streaming_mode"])
        self.assertEqual((self.root / "speech.wav").read_bytes(), expected)
        self.assertEqual((self.root / "speech.wav").stat().st_mode & 0o777, 0o600)
        self.assertFalse((self.root / "unrelated.wav").exists())
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            probe.preview("gpt", self.settings)

    def test_cli_default_is_the_same_for_each_language(self):
        with patch.object(probe, "wait_ready"):
            for lang in ("en", "ja", "zh"):
                for engine in ("gpt", "index"):
                    target = self.root / f"{lang}-{engine}.wav"
                    os.environ.update(OUTPUT=str(target), OUTPUT_LANGUAGE=lang)
                    with patch.object(probe, "request", return_value=io.BytesIO(wave_bytes())) as request:
                        probe.preview(engine, self.settings)
                    data = request.call_args.args[3]
                    self.assertEqual(data["text" if engine == "gpt" else "input"], "Hi，我是 momo")
                    self.assertTrue(target.is_file())

    def test_v1_preview_uses_the_game_route_and_releases_its_private_handle(self):
        wave_data = wave_bytes(1)
        api = {"ready": True, "protocol": "momo-tts/v1"}

        def stream(raw):
            body = io.BytesIO(raw)
            body.headers = Message()
            body.headers["X-Sample-Rate"] = "8000"
            body.headers["X-Momo-Protocol"] = api["protocol"]
            body.headers["Content-Type"] = "audio/pcm"
            return body

        for raw in (wave_data[44:], b"bad"):
            target = self.root / "sample.wav"
            os.environ.update(OUTPUT=str(target))
            if target.exists():
                target.unlink()
            with (
                patch.object(probe, "wait_ready", return_value=api),
                patch.object(
                    probe,
                    "request",
                    side_effect=[
                        io.BytesIO(b'{"reference_id":"voice_1"}'),
                        stream(raw),
                        io.BytesIO(),
                    ],
                ) as call,
            ):
                if raw == b"bad":
                    with self.assertRaisesRegex(RuntimeError, "Invalid PCM"):
                        probe.preview("gpt", self.settings)
                    self.assertFalse(target.exists())
                else:
                    probe.preview("gpt", self.settings)
                    self.assertEqual(target.read_bytes(), wave_data)
            ref, speech, forget = call.call_args_list
            self.assertEqual(ref.args[1], "/v1/references")
            self.assertEqual(ref.args[3]["transcript"], "sample")
            self.assertEqual(speech.args[1], "/v1/speech")
            self.assertEqual(speech.args[3]["intent"], {"scene": "preview"})
            self.assertEqual(speech.args[3]["reference_id"], "voice_1")
            self.assertEqual(speech.args[3]["pronunciations"], {"momo": "默默"})
            self.assertNotIn("audio_base64", speech.args[3])
            self.assertEqual(forget.args[1], "/v1/references/voice_1")
            self.assertEqual(forget.kwargs["method"], "DELETE")

    def test_invalid_or_silent_speech_is_never_exported(self):
        path = self.root / "silent.wav"
        os.environ["OUTPUT"] = str(path)
        for body in (b"not audio", wave_bytes(silent=True), wave_bytes(0.1), wave_bytes()[:-20]):
            with (
                patch.object(probe, "wait_ready"),
                patch.object(probe, "request", return_value=io.BytesIO(body)),
                self.assertRaises(RuntimeError),
            ):
                probe.preview("index", self.settings)
            self.assertFalse(path.exists())

    def test_progress_never_exposes_logs_and_marks_interrupted_work(self):
        task = Progress(self.root)
        with task.job("prepare"):
            task.parse("Downloading private-url")
            task.parse("MOMO_PROGRESS downloading 62")
            task.parse("arbitrary ignored log")
            live = Progress(self.root).read()
            self.assertEqual((live["state"], live["stage"], live["percent"]), ("running", "downloading", 62))
            self.assertNotIn("private", str(live))
            with self.assertRaisesRegex(RuntimeError, "conflicting"), Progress(self.root).job("deploy"):
                self.fail("Conflicting task acquired the lock")
        self.assertEqual(task.read()["state"], "done")
        atomic_write(task.path, json.dumps(live))
        self.assertEqual(task.read()["state"], "failed")
