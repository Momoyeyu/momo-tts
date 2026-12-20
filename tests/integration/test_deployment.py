"""Exercise release decisions exclusively inside synthetic user accounts."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from momo_tts.cli import console, control, system
from momo_tts.core.storage import atomic_write, operation_lock


class TestDeployment(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.home)}, clear=True))
        self.card = {
            "index": len(control.ENGINES),
            "uuid": f"GPU-{uuid4()}",
            "free_mib": 18432,
            "total_mib": 24576,
            "name": "Simulated",
        }
        self.enterContext(patch.object(control, "select_gpu", return_value=self.card))
        self.install = control.Installation("gpt")
        self.install.configure()
        self.settings = self.install.settings()
        self.enterContext(patch.object(control, "active", return_value=True))
        self.enterContext(patch.object(system, "active", return_value=True))
        self.health = self.enterContext(
            patch.object(system, "remote_status", return_value={"ready": True, "sessions": 0})
        )
        self.commands = self.enterContext(patch.object(control, "systemctl"))
        self.enterContext(patch.object(control, "require_systemd"))
        self.enterContext(patch.object(control, "load_reference", return_value={}))
        self.ready = self.enterContext(patch.object(control, "wait_ready"))
        self.speech = self.enterContext(patch.object(control, "synthesize"))
        self.enterContext(patch.object(control.subprocess, "run"))
        self.head = self.enterContext(patch.object(control, "run"))
        self.current, self.previous, self.candidate = ("a" * 40, "b" * 40, "c" * 40)
        self.head.return_value.stdout = self.candidate
        self.live, self.spare = self.install.endpoint.slots
        self.rollback = self.install.state / "previous-release"
        self.marker = self.install.state / "active"
        self.releases = self.install.state / "releases"
        for revision in (self.candidate, self.current, self.previous):
            (self.releases / revision).mkdir(parents=True)
        self.install.point(self.live, self.releases / self.current)
        self.install.point(self.spare, self.releases / self.previous)
        atomic_write(self.marker, self.live)
        atomic_write(self.rollback, self.previous)

    def test_bad_candidate_restores_spare_without_touching_live_worker(self):
        self.speech.side_effect = RuntimeError("no synthesis")
        with self.assertRaisesRegex(RuntimeError, "Live endpoint unchanged"):
            self.install.switch("deploy", self.settings)
        self.assertTrue(
            all(call.args[-1] == self.install.worker(self.spare) for call in self.commands.call_args_list)
        )
        self.assertEqual(self.install.active_slot(), self.live)
        self.assertEqual(self.install.revision(self.live), self.current)
        self.assertEqual(self.install.revision(self.spare), self.previous)
        self.assertEqual(self.rollback.read_text(), self.previous)

    def test_healthy_candidate_switches_only_after_synthesis_then_rolls_back(self):
        def verify(*args):
            self.assertEqual(self.install.active_slot(), self.live)
            self.assertEqual(args[1], self.spare)

        self.speech.side_effect = verify
        self.install.switch("reload", self.settings)
        self.speech.side_effect = None
        self.assertEqual(self.install.active_slot(), self.spare)
        self.assertEqual(self.install.revision(self.spare), self.candidate)
        self.assertEqual(self.rollback.read_text().strip(), self.current)
        self.assertEqual(self.commands.call_args.args, ("stop", self.install.worker(self.live)))
        self.install.switch("restart", self.settings)
        self.assertEqual(self.rollback.read_text().strip(), self.current)
        self.install.switch("rollback", self.settings)
        self.assertEqual(self.install.revision(self.install.active_slot()), self.current)
        self.assertEqual(self.rollback.read_text().strip(), self.candidate)

    def test_candidate_cannot_start_on_a_saturated_device(self):
        self.card.update(free_mib=1024, total_mib=8192)
        with self.assertRaisesRegex(RuntimeError, "Insufficient free GPU"):
            self.install.switch("deploy", self.settings)
        self.speech.assert_not_called()
        self.assertEqual(self.install.revision(self.spare), self.previous)
        self.assertEqual(self.install.active_slot(), self.live)

    def test_low_memory_never_kills_sessions_or_streams(self):
        self.card.update(free_mib=4096, total_mib=8192)
        self.health.return_value = {"sessions": 1}
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.install.switch("deploy", self.settings)
        self.health.return_value = {"sessions": 0}
        with (
            operation_lock(self.install.state / f"{self.live}.lock", shared=True),
            self.assertRaisesRegex(RuntimeError, "conflicting"),
        ):
            self.install.switch("deploy", self.settings)
        self.assertTrue(
            all(call.args[-1] != self.install.worker(self.live) for call in self.commands.call_args_list)
        )
        self.assertEqual(self.install.active_slot(), self.live)
        self.speech.assert_not_called()

    def test_low_memory_uses_one_slot_while_idle_and_keeps_a_recoverable_pointer(self):
        self.card.update(free_mib=4096, total_mib=8192)
        self.speech.side_effect = RuntimeError("candidate failed")
        with self.assertRaisesRegex(RuntimeError, "Live endpoint unchanged"):
            self.install.switch("reload", self.settings)
        calls = [entry.args for entry in self.commands.call_args_list]
        self.assertLess(
            calls.index(("stop", self.install.worker(self.live))),
            calls.index(("start", self.install.worker(self.spare))),
        )
        self.assertEqual(self.install.active_slot(), self.live)
        self.assertEqual(self.install.revision(self.spare), self.previous)
        self.speech.side_effect = None
        self.install.switch("deploy", self.settings)
        self.assertEqual(self.install.active_slot(), self.spare)

    def test_old_spare_pointer_survives_same_version_restart(self):
        self.rollback.unlink()
        self.install.switch("restart", self.settings)
        self.assertEqual(self.rollback.read_text().strip(), self.previous)
        self.install.switch("rollback", self.settings)
        self.assertEqual(self.install.revision(self.install.active_slot()), self.previous)

    def test_rejected_active_pointer_does_not_clobber_rollback_marker(self):
        def write(path, value):
            if path == self.marker:
                raise OSError("disk unavailable")
            atomic_write(path, value)

        with (
            patch.object(control, "atomic_write", side_effect=write),
            self.assertRaisesRegex(RuntimeError, "unchanged"),
        ):
            self.install.switch("deploy", self.settings)
        self.assertEqual(self.install.active_slot(), self.live)
        self.assertEqual(self.rollback.read_text().strip(), self.previous)

    def test_other_engine_is_not_stopped_to_free_a_card(self):
        self.card.update(total_mib=8192)
        control.Installation("index").configure()
        with self.assertRaisesRegex(RuntimeError, "Another engine"):
            self.install.switch("deploy", self.settings)
        self.commands.assert_not_called()

    def test_probe_can_use_live_gateway_during_candidate_checks(self):
        with self.install.progress.job("deploy"), patch.object(control, "preview") as preview:
            control.execute("probe", self.install.name)
            preview.assert_called_once()
            self.assertEqual(self.install.progress.read()["action"], "deploy")

    def test_install_skips_a_successful_model_preparation(self):
        with (
            patch.object(control.Installation, "prepared", return_value=True),
            patch.object(control.Installation, "prepare") as prepare,
            patch.object(control.Installation, "bootstrap") as gateway,
        ):
            control.execute("install", self.install.name)
            prepare.assert_not_called()
            gateway.assert_called_once()

    def test_stop_refuses_a_busy_gateway(self):
        self.health.return_value = {"sessions": 1}
        with self.assertRaisesRegex(RuntimeError, "busy"):
            self.install.stop(self.settings)
        self.commands.assert_not_called()

    def test_bootstrap_failure_restores_legacy_files(self):
        self.install.units.mkdir(parents=True)
        old_script = self.install.state / "run"
        old_unit = self.install.units / self.install.gateway
        atomic_write(old_script, "previous entry", 0o700)
        atomic_write(old_unit, "previous unit", 0o644)
        with (
            patch.object(control, "snapshot", return_value=self.home / "new"),
            patch.object(system, "systemctl"),
            patch.object(self.install, "wait_gateway", side_effect=RuntimeError("bad gateway")),
            self.assertRaisesRegex(RuntimeError, "bad gateway"),
        ):
            self.install.bootstrap(self.settings)
        self.assertFalse(self.install.current.is_symlink())
        self.assertEqual(old_script.read_text(), "previous entry")
        self.assertEqual(old_unit.read_text(), "previous unit")

    def test_existing_installation_backup_does_not_copy_models(self):
        speech = Path(self.settings["MOMO_TTS_DATA"]) / "smoke/reference.json"
        atomic_write(speech, "{}")
        atomic_write(speech.parent.parent / "models/huge", b"excluded")
        archive = self.home / "backup.tar.gz"
        os.environ["OUTPUT"] = str(archive)
        control.execute("backup", None)
        self.assertEqual(archive.stat().st_mode & 0o777, 0o600)
        with tarfile.open(archive) as tar:
            self.assertIn("gpt/smoke/reference.json", tar.getnames())
            self.assertNotIn("huge", str(tar.getnames()))
            self.assertEqual(tar.extractfile("gpt/api-key").read(), self.install.key_file.read_bytes())
            index = json.load(tar.extractfile("manifest.json"))
            self.assertEqual(index["engines"]["gpt"]["slots"][self.live], self.current)
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            control.execute("backup", None)


class TestManagement(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(
            patch.dict(os.environ, {"HOME": str(self.home), "ADMIN_BIND": "loopback"}, clear=True)
        )
        self.enterContext(patch.object(console, "require_systemd"))
        self.enterContext(patch.object(console, "require_tools"))
        self.enterContext(patch.object(system, "systemctl"))
        self.commands = self.enterContext(patch.object(console, "systemctl"))
        self.running = self.enterContext(patch.object(console, "active", return_value=True))
        self.snapshot = self.enterContext(
            patch.object(console, "snapshot", return_value=self.home / "revision")
        )
        self.listener = self.enterContext(
            patch.object(console, "request", return_value=contextlib.nullcontext())
        )
        self.enterContext(patch.object(system.time, "sleep"))

    def test_first_setup_and_removal_preserve_data_and_keys(self):
        self.running.side_effect = [False, True]
        self.listener.side_effect = [ConnectionRefusedError(), contextlib.nullcontext()]
        with contextlib.redirect_stdout(io.StringIO()) as output:
            console.install_console(reload=True)
        self.assertEqual(self.listener.call_count, 2)
        self.assertEqual(self.listener.call_args.args[:3], (console.CONSOLE_PORT, "/", None))
        admin = Path(control.key_locations()["admin"])
        secret = admin.read_text()
        self.assertNotIn(secret.strip(), output.getvalue())
        self.assertEqual(admin.stat().st_mode & 0o777, 0o600)
        self.assertFalse(control.Installation("gpt").env_path.exists())
        self.assertFalse(control.Installation("index").env_path.exists())
        console.manage_console("uninstall")
        self.assertEqual(admin.read_text(), secret)
        self.assertFalse((system.units() / system.CONSOLE).exists())
        self.assertTrue(control.DataLayout().root().is_dir())

    def test_repeat_install_keeps_bind_root_and_supports_rollback(self):
        old = self.home / "revision"
        atomic_write(old / "env/bin/python", b"")
        console.install_console(reload=True)
        previous = console.console_settings()
        key = Path(previous["MOMO_TTS_ADMIN_KEY_FILE"]).read_bytes()
        self.snapshot.return_value = self.home / "new"
        console.install_console(reload=True)
        self.assertNotEqual(
            previous["MOMO_TTS_ADMIN_RUNTIME"], console.console_settings()["MOMO_TTS_ADMIN_RUNTIME"]
        )
        console.manage_console("rollback")
        self.assertEqual(console.console_settings(), previous)
        self.assertEqual(Path(previous["MOMO_TTS_ADMIN_KEY_FILE"]).read_bytes(), key)

    def test_failed_upgrade_restores_last_good_console(self):
        console.install_console(reload=True)
        previous = console.console_settings()
        self.snapshot.return_value = self.home / "new"
        with (
            patch.object(console, "wait_until", side_effect=RuntimeError("not reachable")),
            self.assertRaisesRegex(RuntimeError, "not reachable"),
        ):
            console.install_console(reload=True)
        self.assertEqual(console.console_settings(), previous)


@unittest.skipUnless(shutil.which("make"), "requires Make")
class TestMake(unittest.TestCase):
    def test_terminal_uses_project_src_and_validates_engine(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            operator = {"HOME": str(root), "PYTHON": sys.executable, "PATH": os.defpath}
            entry = control.SOURCE / "scripts/momo-tts"
            base = [str(entry), "status", "--engine", "index"]
            state = json.loads(subprocess.check_output(base, env=operator))
            self.assertFalse(state["configured"])
            status = subprocess.check_output(
                ["make", "--silent", "status", "ENGINE=index"], cwd=control.SOURCE, env=operator
            )
            self.assertEqual(json.loads(status), state)
            check = subprocess.run(
                ["make", "--silent", "configure", "ENGINE=missing"],
                check=False,
                cwd=control.SOURCE,
                env=operator,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(check.returncode, 0)
            self.assertIn("ENGINE=index", check.stderr)
