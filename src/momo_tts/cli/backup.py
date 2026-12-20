"""Small, private recovery archives. The model data stays on its original disk."""

from __future__ import annotations

import io
import json
import os
import tarfile
import tempfile
import time
from pathlib import Path

from momo_tts.core.storage import DataLayout

from .system import CONSOLE, units


def backup(services, keys):
    layout = DataLayout()
    default = layout.root() / "backups" / time.strftime("momo-tts-%Y%m%d-%H%M%S.tar.gz")
    output = Path(os.environ.get("OUTPUT") or default).expanduser()
    if output.exists() or output.is_symlink():
        raise RuntimeError("OUTPUT already exists. Choose a new backup path.")
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    files = {
        "manager/admin-key": Path(keys["admin"]),
        "manager/unit.service": units() / CONSOLE,
        **{
            f"manager/{name}": layout.config / name
            for name in ("data-root", "console.env", "previous-console.env")
        },
    }
    record = {"format": 1, "data_root": str(layout.root()), "engines": {}}
    for service in services:
        if not service.env_path.is_file():
            continue
        name = service.name
        data = Path(service.settings()["MOMO_TTS_DATA"])
        files[f"{name}/api-key"] = Path(keys[name])
        files[f"{name}/service.env"] = service.env_path
        for unit in (service.gateway, service.worker("")):
            files[f"{name}/{unit}"] = units() / unit
        for filename in ("reference.json", "reference.wav", "previous-reference.json"):
            files[f"{name}/smoke/{filename}"] = data / "smoke" / filename
        for filename in ("active", "previous-release", "prepared"):
            files[f"{name}/{filename}"] = service.state / filename
        record["engines"][name] = {
            "data": str(data),
            "slots": {slot: service.revision(slot) for slot in service.endpoint.slots},
        }
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "backup"
        with tarfile.open(staged, "w:gz") as archive:
            for relative, path in files.items():
                if path.is_symlink():
                    raise RuntimeError(f"Refusing to archive a symbolic link: {relative}")
                if path.is_file():
                    archive.add(path, arcname=relative, recursive=False)
            payload = json.dumps(record, indent=2).encode()
            member = tarfile.TarInfo("manifest.json")
            member.size, member.mode = len(payload), 0o600
            archive.addfile(member, io.BytesIO(payload))
        staged.chmod(0o600)
        os.link(staged, output)
    print(f"Private configuration backup: {output}")
    print("Contains keys and validation audio when configured. Models and environments are not included.")
