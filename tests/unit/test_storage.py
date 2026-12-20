import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from momo_tts.cli import control
from momo_tts.core.storage import DataLayout, atomic_write, write_environment


class StorageTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ, {"HOME": str(self.home)}, clear=True))
        self.gpu = {"name": "Test device", "uuid": f"GPU-{uuid4()}"}
        self.enterContext(patch("momo_tts.cli.control.select_gpu", return_value=self.gpu))

    def test_default_project_deploy_starts_console_without_engine(self):
        with patch("sys.argv", ["control", "deploy"]), patch.object(control, "install_console") as install:
            control.main()
            install.assert_called_once_with(reload=True)

    def test_shared_root_allocates_sibling_engine_directories(self):
        root = self.home / "test disk" / "speech"
        os.environ["DATA_ROOT"] = str(root)
        for name, folder in DataLayout.engine_directories.items():
            installation = control.Installation(name)
            installation.configure()
            settings = installation.settings()
            self.assertEqual(settings["MOMO_TTS_DATA"], str(root / folder))
            self.assertEqual(settings["MOMO_TTS_UPSTREAM"], str(root / folder / "upstream"))
            self.assertEqual(settings["CUDA_VISIBLE_DEVICES"], self.gpu["uuid"])
            self.assertEqual(installation.key_file.stat().st_mode & 0o777, 0o600)
            before = [file.read_bytes() for file in (installation.key_file, installation.env_path)]
            installation.configure()
            self.assertEqual(
                before, [file.read_bytes() for file in (installation.key_file, installation.env_path)]
            )
        self.assertEqual(DataLayout().root(), root)
        with self.assertRaisesRegex(RuntimeError, "already configured"):
            DataLayout().select(str(self.home / "different"))

    def test_existing_console_data_root_remains_the_default(self):
        root = self.home / "ssd"
        write_environment(self.home / ".config/momo-tts/console.env", {"MOMO_TTS_ALLOWED_DATA_ROOT": root})
        self.assertEqual(DataLayout().root(), root)

    def test_old_index_and_gpt_sources_are_preserved(self):
        root = self.home / "legacy"
        old = control.Installation("index")
        write_environment(
            old.env_path,
            {
                "MOMO_INDEX_DATA": root,
                "MOMO_INDEX_KEY_FILE": old.key_file,
                "CUDA_VISIBLE_DEVICES": self.gpu["uuid"],
                "CUSTOM_SETTING": "literal $HOME",
            },
        )
        original = old.env_path.read_bytes()
        old.configure()
        self.assertEqual(old.settings()["MOMO_TTS_DATA"], str(root))
        self.assertEqual(old.env_path.read_bytes(), original)
        self.assertEqual(DataLayout().root(), root)
        upstream = self.home / ".local/share/momo-tts-gpt/upstream"
        (upstream / ".git").mkdir(parents=True)
        other = control.Installation("gpt")
        other.configure()
        self.assertEqual(other.settings()["MOMO_TTS_UPSTREAM"], str(upstream))

    def test_reject_unsafe_root_and_refuse_symlinked_engine_data(self):
        storage = DataLayout()
        for value in ("relative", "/", str(self.home / "quote'"), str(self.home / "line\nbreak")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                storage.select(value)
        root = storage.select(str(self.home / "disk"))
        (root / "index-tts").symlink_to(self.home)
        with self.assertRaisesRegex(RuntimeError, "physical"):
            control.Installation("index").configure()
        self.assertFalse((self.home / "smoke").exists())

    def test_non_overwriting_write_is_atomic_and_private(self):
        file = self.home / "test"
        atomic_write(file, b"first", replace=False)
        with self.assertRaises(FileExistsError):
            atomic_write(file, b"second", replace=False)
        self.assertEqual(file.read_bytes(), b"first")
        self.assertEqual(list(self.home.iterdir()), [file])
