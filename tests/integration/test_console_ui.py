"""Playwright checks for the real operator page.

CI uses a temporary HOME, genuine HTTP and disposable simulated engine operations.
The optional command-line mode targets an explicitly chosen loopback deployment.
The browser and server can run on different machines with a controlled loopback
forward. --home is a disposable *test driver* directory with mode-0600
.config/momo-tts/admin-key. The live run installs an engine, replaces its test
reference, deploys if necessary, then synthesizes and plays an actual WAV.
Only use it with an isolated deployment. Do not use a production profile.

Example (all file arguments are local to the machine running this driver):

  PYTHONPATH=src python tests/integration/test_console_ui.py \
    --url http://127.0.0.1:19890 --home "$TEST_HOME" \
    --key-file "$TEST_HOME/.config/momo-tts/admin-key" \
    --engine gpt --gpu auto --reference "$TEST_HOME/reference.wav" \
    --prompt-file "$TEST_HOME/transcript.txt" --language zh --output "$TEST_HOME/result.wav"

Never print operator credentials, transcripts, binary responses or host paths.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import os
import secrets
import socket
import struct
import tempfile
import threading
import time
import unittest
import wave
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

try:
    from playwright.sync_api import expect, sync_playwright
except ImportError:
    sync_playwright = None


def tone(seconds):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        frames = (
            3000 * math.sin(n * 0.13) * math.sin(n * 0.0008) ** 2 * math.sin(n * 0.00024) ** 2
            for n in range(16000 * seconds)
        )
        out.writeframes(b"".join(struct.pack("<h", int(frame)) for frame in frames))
    return stream.getvalue()


class DemoHost:
    def __init__(self, home: Path):
        self.home = home
        self.gpu = "GPU-" + str(uuid4())
        self.cards = [
            {"index": 0, "name": "Studio A", "uuid": self.gpu, "total_mib": 24576, "free_mib": 17008},
            {
                "index": 1,
                "name": "Studio B",
                "uuid": "GPU-" + str(uuid4()),
                "total_mib": 16384,
                "free_mib": 8064,
            },
        ]
        self.status = {
            name: {
                "configured": False,
                "prepared": False,
                "bootstrapped": False,
                "online": False,
                "gateway_online": False,
                "reference_configured": False,
                "sessions": 0,
                "resident": False,
            }
            for name in ("index", "gpt")
        }
        self.events = []
        self.fail = True

    def diagnostics(self):
        return {
            "gpus": self.cards,
            "free_gib": 218.6,
            "ok": True,
            "checks": [
                {"name": name, "required": name != "uv", "ok": name != "uv", "detail": "private output"}
                for name in ("python", "systemd", "uv", "ffmpeg", "nvidia-smi", "storage")
            ],
        }

    async def invoke(self, source, engine, action, bundle=None):
        state = self.status[engine]
        if action == "status":
            return 0, json.dumps(state).encode()
        self.events.append((engine, action))
        if action == "install":
            for name, flag in (
                ("configure", "configured"),
                ("prepare", "prepared"),
                ("bootstrap", "bootstrapped"),
            ):
                if not state[flag]:
                    code, result = await self.invoke(source, engine, name, bundle)
                    if code:
                        return code, result
            return 0, b""
        if action == "configure":
            selected = json.loads((bundle / "configuration.json").read_text())["gpu"]
            state.update(configured=True, gpu=self.gpu if selected == "auto" else selected)
            directory = self.home / f".config/momo-{engine}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "service.env").touch()
            key = directory / "api-key"
            key.write_text(secrets.token_urlsafe(32))
            key.chmod(0o600)
        elif action == "prepare":
            state["progress"] = {
                "action": action,
                "state": "running",
                "stage": "downloading",
                "message": "private output",
                "percent": 58,
                "updated_at": time.time(),
            }
            await asyncio.sleep(1.1 if self.fail else 0.12)
            state.pop("progress")
            if self.fail:
                self.fail = False
                return 1, b"private output"
            state.update(prepared=True)
        elif action == "bootstrap":
            state.update(bootstrapped=True, gateway_online=True)
        elif action == "set-reference":
            state.update(reference_configured=True)
        elif action == "deploy":
            state.update(online=True, revision="a" * 40, active_slot="fixture", previous_revision="b" * 40)
        elif action == "stop":
            state.update(online=False, gateway_online=False)
        elif action == "start":
            state.update(online=True, gateway_online=True)
        elif action in ("upgrade", "rollback"):
            new = "d" * 40 if action == "upgrade" else state["previous_revision"]
            state.update(revision=new, previous_revision=state["revision"])
        elif action == "probe":
            request = json.loads((bundle / "preview.json").read_bytes())
            if request["text"] != "Hi，我是 momo":
                return 1, b"unexpected audition"
            (bundle / "speech.wav").write_bytes(tone(1))
        return 0, b""


@contextmanager
def isolated_console():
    import uvicorn

    from momo_tts.management import admin

    with tempfile.TemporaryDirectory() as temp, socket.socket(socket.AF_INET) as listener:
        home = Path(temp)
        host = DemoHost(home)
        key = secrets.token_urlsafe(36)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        root = f"http://127.0.0.1:{port}"
        app = admin.create_app(
            source=home,
            state_dir=home / "manager",
            key=key.encode(),
            storage=admin.DataLayout(home),
            public_origin="",
            lan_address="",
        )
        server = uvicorn.Server(uvicorn.Config(app, access_log=False, log_level="error", proxy_headers=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        with (
            patch.object(admin, "_invoke", host.invoke),
            patch.object(admin, "diagnostics", host.diagnostics),
            patch.object(admin, "gpu_choices", lambda: host.cards),
            patch.object(Path, "home", return_value=home),
        ):
            thread.start()
            try:
                for _ in range(150):
                    if server.started:
                        break
                    time.sleep(0.02)
                if not server.started:
                    raise RuntimeError("Test service did not start")
                yield host, root, key
            finally:
                server.should_exit = True
                thread.join(timeout=5)


@contextmanager
def browser_page(binary=None):
    if not sync_playwright:
        raise RuntimeError("Install Playwright and its Chromium browser before running the console check")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=binary, headless=True)
        try:
            page = browser.new_page(
                viewport={"width": 1366, "height": 850}, locale="zh-CN", accept_downloads=True
            )
            page.set_default_timeout(12000)
            yield page
        finally:
            browser.close()


def capture(page, folder, name):
    if folder:
        folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Only capture unprivileged visual structure, never operator-supplied fields.
        hidden = ["#key-value:visible", "#data-root:visible"]
        if name in ("before", "audition"):
            hidden.extend(
                [
                    "#storage-path:visible",
                    "#prompt:visible",
                    "#audio-name:visible",
                    "#service-address:visible",
                ]
            )
        else:
            # The synthetic host uses a random temporary directory, not a real account.
            page.evaluate("""() => {
              const field = document.getElementById("storage-path");
              if (field.textContent) field.textContent = "~/.local/share/momo-tts-data";
            }""")
        page.screenshot(
            path=folder / (name + ".png"),
            full_page=True,
            animations="disabled",
            mask_color="#332e3a",
            mask=[page.locator(s) for s in hidden],
        )


def login(page, url, key):
    page.goto(url)
    page.locator("#key").fill(key)
    page.locator("#login-form button").click()
    page.locator("#workspace").wait_for(state="visible", timeout=45000)
    assert not page.locator("#key").input_value()


def wait_for(page, selector, seconds=30):
    """Watch server state, failing early on an actionable deployment error."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        widget = page.locator(selector)
        if widget.is_visible() and widget.is_enabled():
            return
        if page.locator("#action-error").is_visible() or page.locator("#sync-error").is_visible():
            raise RuntimeError("The operator page reported an error")
        if page.locator('#task[data-tone="error"]').is_visible():
            raise RuntimeError("The active operation failed. Check the protected operator log.")
        page.wait_for_timeout(300)
    raise TimeoutError("Timed out waiting for the next stage")


def reference(page, recording, prompt, language):
    page.locator("#audio").set_input_files(recording)
    page.locator(f'#reference-language input[value="{language}"]').locator("..").click()
    if prompt:
        page.locator("#prompt").fill(prompt)
    page.locator("#reference-form button[type=submit], #reference-form button:not([type])").click()


def audition(page, engine, output=None):
    wait_for(page, "#generate", 900)
    assert page.locator("#preview-text").input_value() == "Hi，我是 momo"
    with page.expect_response(
        lambda res: res.url.endswith(f"/api/{engine}/preview"), timeout=200000
    ) as response:
        page.locator("#generate").click()
    if not response.value.ok or response.value.headers.get("content-type") != "audio/wav":
        raise RuntimeError("No generated WAV received")
    body = response.value.body()
    with wave.open(io.BytesIO(body)) as stream:
        assert stream.getnchannels() == 1 and stream.getsampwidth() == 2
        assert stream.getnframes() / stream.getframerate() >= 0.25
        assert any(stream.readframes(stream.getnframes()))
    page.locator("#play").click()
    expect(page.locator("#seek")).not_to_have_value("0")
    if output:
        with output.open("xb") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(body)
    assert page.locator("#service-address").inner_text().endswith("/" + engine)
    assert not page.locator("#key-value").input_value()


def demo(folder=None, binary=None):
    with browser_page(binary) as page, isolated_console() as (host, url, key):
        errors = []
        page.on("pageerror", lambda exc: errors.append(type(exc).__name__))
        page.goto(url)
        capture(page, folder, "login")
        page.locator("#key").fill("incorrect")
        page.locator("#login-form button").click()
        expect(page.locator("#login-error")).to_be_visible()
        login(page, url, key)
        capture(page, folder, "install")
        page.locator("#diagnostics").click()
        expect(page.locator("#checks")).to_contain_text("自动安装")
        expect(page.locator("#checks")).not_to_contain_text("private output")
        page.keyboard.press("Escape")
        page.locator("#edit-storage").click()
        page.locator("#data-root").fill(str(host.home / "second disk"))
        page.locator("#storage-form button").click()
        expect(page.locator("#sheet")).not_to_be_visible()
        expect(page.locator("#storage-path")).to_contain_text("second disk")
        page.locator("#gpu-choices label").last.click()
        page.locator('[data-action="install"]').click()
        page.locator("#refresh").click()
        expect(page.locator("#percent")).to_have_text("58%")
        capture(page, folder, "download")
        expect(page.locator("#task")).to_contain_text("失败", timeout=8000)
        expect(page.locator("#task")).not_to_contain_text("private output")
        page.locator('[data-action="install"]').click()
        wait_for(page, "#reference-form")
        assert host.events.count(("index", "configure")) == 1
        assert host.events.count(("index", "prepare")) == 2
        assert host.status["index"]["gpu"] == host.cards[-1]["uuid"]
        assert not page.locator("#edit-storage").is_visible()
        item = {"name": "fixture.wav", "mimeType": "audio/wav", "buffer": tone(4)}
        capture(page, folder, "reference")
        reference(page, item, "", "zh")
        wait_for(page, '[data-action="deploy"]')
        page.locator('[data-action="deploy"]').click()
        audition(page, "index")
        capture(page, folder, "ready")
        for width in (320, 390, 768):
            page.set_viewport_size({"width": width, "height": 844})
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            capture(page, folder, "ready-" + str(width))
        page.set_viewport_size({"width": 1280, "height": 820})
        page.locator("#show-key").click()
        expect(page.locator("#key-value")).to_be_visible()
        page.locator('[data-engine="gpt"]').click()
        assert not page.locator("#key-value").input_value()
        page.locator('[data-action="install"]').click()
        wait_for(page, "#reference-form")
        assert page.locator("#prompt").evaluate("el => el.required")
        reference(page, item, "合成测试", "ja")
        wait_for(page, '[data-action="deploy"]')
        page.locator('[data-action="deploy"]').click()
        audition(page, "gpt")
        for action in ("restart", "reload", "upgrade", "rollback", "stop"):
            page.locator("#show-maintenance").click()
            if action == "restart":
                capture(page, folder, "maintenance")
            page.locator("#commands button[data-operation=" + action + "]").click()
            page.locator("#apply").click()
            expect(page.locator("#show-maintenance")).to_be_enabled()
            assert ("gpt", action) in host.events
        wait_for(page, '[data-action="start"]')
        page.locator('[data-action="start"]').click()
        wait_for(page, "#generate")
        page.locator("#show-logs").click()
        expect(page.locator("#logs")).to_contain_text("停止")
        capture(page, folder, "operations")
        page.keyboard.press("Escape")
        page.locator("#logout").click()
        assert not page.locator("#key-value").input_value()
        assert page.evaluate("!localStorage.length && !sessionStorage.length")
        assert not errors, "Unhandled browser error"


@unittest.skipUnless(
    sync_playwright and os.environ.get("MOMO_TEST_CONSOLE_UI") == "1",
    "Opt in with MOMO_TEST_CONSOLE_UI=1 and a Playwright Chromium installation",
)
class TestConsoleUI(unittest.TestCase):
    def test_isolated_operator_flow(self):
        demo(binary=os.getenv("MOMO_TEST_CHROMIUM"))


def deployed(args):
    target = urlsplit(args.url)
    if (
        target.scheme != "http"
        or target.hostname != "127.0.0.1"
        or target.username is not None
        or target.password is not None
        or target.path not in ("", "/")
        or target.query
        or target.fragment
    ):
        raise ValueError("Only an explicit loopback HTTP URL is supported")
    if not args.home or not args.key_file or not args.reference or not args.engine:
        raise ValueError("Supply --home, --key-file, --reference and --engine")
    home = args.home.resolve(strict=True)
    if (
        home == Path.home().resolve()
        or home == Path("/")
        or not args.key_file.is_file()
        or args.key_file.is_symlink()
        or args.key_file.resolve(strict=True) != home / ".config/momo-tts/admin-key"
    ):
        raise ValueError("Select an isolated deployment home and its private management key file")
    if args.key_file.stat().st_mode & 0o077:
        raise ValueError("The operator key must have private permissions")
    if args.output and (args.output.exists() or args.output.is_symlink()):
        raise ValueError("Choose a new output file")
    key = args.key_file.read_text().strip()
    prompt = args.prompt_file.read_text().strip() if args.prompt_file else ""
    if args.engine == "gpt" and not prompt:
        raise ValueError("Supply the transcript with --prompt-file for GPT-SoVITS")
    with browser_page(args.chromium) as page:
        login(page, args.url, key)
        page.locator(f'[data-engine="{args.engine}"]').click()
        capture(page, args.screenshot_dir, "before")
        if page.locator("#installation").is_visible():
            if args.gpu != "auto" and page.locator("#gpu-choices").is_visible():
                choices = page.locator("#gpu-choices input")
                index = next(
                    (i for i, choice in enumerate(choices.all()) if choice.input_value() == args.gpu), None
                )
                if index is None and args.gpu.isdecimal():
                    index = next(
                        (
                            i
                            for i, row in enumerate(page.locator("#gpu-choices label").all())
                            if row.inner_text().startswith("GPU " + args.gpu + " ")
                        ),
                        None,
                    )
                if index is None:
                    raise RuntimeError("Requested GPU not listed")
                choices.nth(index).locator("..").click()
            page.locator('[data-action="install"]').click()
            wait_for(page, "#reference-form:visible, #edit-reference:visible", 9200)
        if not page.locator("#reference-form").is_visible():
            page.locator("#edit-reference").click()
        reference(page, str(args.reference), prompt, args.language)
        wait_for(page, "#edit-reference", 60)
        if page.locator("#offline").is_visible():
            page.locator('[data-action="start"]').click()
            wait_for(page, "#show-maintenance")
        if page.locator("#publish").is_visible():
            page.locator('[data-action="deploy"]').click()
        audition(page, args.engine, args.output)
        capture(page, args.screenshot_dir, "audition")
        page.locator("#logout").click()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run an isolated console check or an explicit loopback deployment"
    )
    parser.add_argument("--url")
    parser.add_argument("--home", type=Path)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--language", choices=("zh", "en", "ja"), default="zh")
    parser.add_argument("--engine", choices=("index", "gpt"))
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--screenshot-dir", type=Path)
    parser.add_argument("--chromium")
    arguments = parser.parse_args()
    try:
        if arguments.url:
            deployed(arguments)
        else:
            demo(arguments.screenshot_dir, arguments.chromium)
    except Exception as error:
        if arguments.url:
            raise SystemExit("Console check failed: " + type(error).__name__) from None
        raise
    print("PASS console operator flow")
