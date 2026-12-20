import asyncio
import base64
import io
import json
import tempfile
import threading
import time
import unittest
import wave
from ipaddress import IPv4Network
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import httpx
from fastapi.testclient import TestClient

from momo_tts.core.storage import DataLayout
from momo_tts.management.admin import create_app

KEY = b"local-admin-console-key-for-tests-only"
AUTH = {"Authorization": f"Bearer {KEY.decode()}"}
LOCAL = "http://127.0.0.1:19890"


class AdminTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.data_root = self.directory / "data"
        self.data_root.mkdir()
        self.layout = DataLayout(self.directory)
        self.layout.select(str(self.data_root))
        self.app = create_app(self.directory, self.directory / "state", key=KEY, storage=self.layout)

    def client(self, host="127.0.0.1"):
        return TestClient(self.app, base_url=LOCAL, client=(host, 34321))

    def test_checks_physical_host_origin_and_token(self):
        with self.client() as client:
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("语音管理", home.text)
            self.assertIn("frame-ancestors 'none'", home.headers["Content-Security-Policy"])
            self.assertEqual(client.get("/api/status").status_code, 401)
            self.assertEqual(client.get("/", headers={"Host": "foreign.test"}).status_code, 403)
            self.assertEqual(
                client.post(
                    "/api/index/actions/deploy", headers={**AUTH, "Origin": "https://foreign.test"}
                ).status_code,
                403,
            )
        with self.client(host="198.51.100.1") as client:
            self.assertEqual(client.get("/", headers=AUTH).status_code, 403)

    def test_https_proxy_uses_explicit_host_and_origin(self):
        origin = "https://console.example.test"
        app = create_app(
            self.directory,
            self.directory / "state",
            key=KEY,
            storage=self.layout,
            public_origin=origin,
        )

        # TLS terminates before uvicorn. Forwarded headers alone confer no trust.
        async def fake(*args):
            return 0, b"{}"

        with (
            patch("momo_tts.management.admin._invoke", fake),
            TestClient(app, base_url=LOCAL, client=("127.0.0.1", 12345)) as client,
        ):
            host = {"Host": "console.example.test"}
            self.assertEqual(client.get("/", headers=host).status_code, 200)
            self.assertEqual(client.get("/api/status", headers=host).status_code, 401)
            self.assertEqual(client.get("/api/status", headers={**host, **AUTH}).status_code, 200)
            self.assertEqual(
                client.post(
                    "/api/index/actions/probe",
                    headers={
                        **host,
                        **AUTH,
                        "Origin": "http://console.example.test",
                        "X-Forwarded-Proto": "https",
                    },
                ).status_code,
                403,
            )
            self.assertEqual(
                client.post(
                    "/api/index/actions/probe",
                    headers={
                        **host,
                        **AUTH,
                        "Origin": origin,
                    },
                ).status_code,
                202,
            )
            self.assertEqual(
                client.get(
                    "/",
                    headers={
                        "Host": "foreign.example.test",
                        "X-Forwarded-Host": host["Host"],
                    },
                ).status_code,
                403,
            )
        with TestClient(
            create_app(
                self.directory,
                self.directory / "state",
                key=KEY,
                storage=self.layout,
                public_origin=origin,
            ),
            base_url=origin,
            client=("198.51.100.1", 12345),
        ) as client:
            self.assertEqual(client.get("/api/status", headers=AUTH).status_code, 403)

    def test_direct_lan_and_unified_api_keep_separate_keys(self):
        lan, peer = (str(host) for host in IPv4Network("10.0.0.0/30").hosts())
        origin = f"http://{lan}:19890"
        engine_key = "fixture-gpt-key"
        index_key = "fixture-index-key"
        outgoing = []

        def gateway(request):
            outgoing.append((request.method, request.url.port, request.url.path))
            expected = index_key if request.url.port == 19880 else engine_key
            if request.headers["Authorization"] != "Bearer " + expected:
                return httpx.Response(401)
            if request.url.path == "/tts":
                return httpx.Response(200, content=b"RIFF\x00pcm", headers={"Content-Type": "audio/wav"})
            return httpx.Response(200, json={"ready": True})

        app = create_app(
            self.directory,
            self.directory / "state",
            key=KEY,
            storage=self.layout,
            lan_address=lan,
            gateway_transport=httpx.MockTransport(gateway),
        )
        with TestClient(app, base_url=origin, client=(peer, 12345)) as client:
            self.assertEqual(client.get("/").status_code, 200)
            self.assertEqual(client.get("/", headers={"Host": "foreign.example.test"}).status_code, 403)
            self.assertEqual(client.get("/api/status").status_code, 401)
            self.assertEqual(client.get("/gpt/readyz").status_code, 401)
            self.assertEqual(client.get("/gpt/readyz", headers=AUTH).status_code, 401)
            auth = {"Authorization": "Bearer " + engine_key, "Origin": origin}
            response = client.post("/gpt/tts", json={"text": "hello"}, headers=auth)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, b"RIFF\x00pcm")
            self.assertEqual(response.headers["Content-Type"], "audio/wav")
            self.assertEqual(client.get("/api/status", headers=auth).status_code, 401)
            self.assertEqual(client.get("/index/readyz", headers=auth).status_code, 401)
            self.assertEqual(
                client.get("/index/readyz", headers={"Authorization": "Bearer " + index_key}).status_code, 200
            )
            session = "/gpt/session/702c20fc-e31a-43d4-b77f-8540ba773669"
            self.assertEqual(
                client.put(session, headers={**auth, "Origin": "https://foreign.example.test"}).status_code,
                403,
            )
            self.assertEqual(client.put(session, headers=auth).status_code, 200)
            self.assertEqual(
                outgoing,
                [
                    ("POST", 19884, "/tts"),
                    ("GET", 19880, "/readyz"),
                    ("GET", 19880, "/readyz"),
                    ("PUT", 19884, session.removeprefix("/gpt")),
                ],
            )
        with TestClient(
            create_app(
                self.directory, self.directory / "state", key=KEY, storage=self.layout, lan_address=lan
            ),
            base_url=origin,
            client=("198.51.100.1", 12345),
        ) as client:
            self.assertEqual(client.get("/", headers=AUTH).status_code, 403)

    def test_status_allowlist_and_single_job_per_engine(self):
        invoked = []
        entered = threading.Event()
        allow_finish = threading.Event()

        async def fake(source, engine, action, bundle=None):
            if action == "status":
                return 0, json.dumps(
                    {
                        "configured": True,
                        "online": True,
                        "revision": "test-version",
                        "reference_configured": True,
                        "api_key": "never exposed",
                        "resident": False,
                        "sessions": 0,
                    }
                ).encode()
            invoked.append((engine, action, bundle))
            entered.set()
            await asyncio.to_thread(allow_finish.wait, 3)
            return 0, b"private CLI output"

        with patch("momo_tts.management.admin._invoke", fake), self.client() as client:
            self.assertEqual(client.post("/api/index/actions/ls", headers=AUTH).status_code, 422)
            self.assertEqual(client.post("/api/unknown/actions/deploy", headers=AUTH).status_code, 422)
            response = client.post("/api/index/actions/deploy", headers={**AUTH, "Origin": LOCAL})
            self.assertEqual(response.status_code, 202)
            self.assertTrue(entered.wait(2))
            self.assertEqual(client.post("/api/index/actions/restart", headers=AUTH).status_code, 409)
            snapshot = client.get("/api/status", headers=AUTH)
            self.assertEqual(snapshot.json()[0]["job"]["state"], "running")
            self.assertNotIn("never exposed", snapshot.text)
            self.assertIs(snapshot.json()[0]["resident"], False)
            self.assertEqual(snapshot.json()[0]["sessions"], 0)
            allow_finish.set()
            for _ in range(20):
                snapshot = client.get("/api/status", headers=AUTH)
                if snapshot.json()[0]["job"]["state"] == "done":
                    break
                time.sleep(0.01)
            self.assertEqual(snapshot.json()[0]["job"]["state"], "done")
            self.assertNotIn("private CLI output", snapshot.text)
            self.assertEqual(invoked, [("index", "deploy", None)])

    def test_reference_is_private_and_does_not_turn_text_into_parameters(self):
        completed = threading.Event()
        transcript = "你好，${HOME} 只是本段录音中的台词。"
        source = io.BytesIO()
        with wave.open(source, "wb") as recording:
            recording.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
            recording.writeframes(b"\x01\x02" * 32000)
        encoded = base64.b64encode(source.getvalue()).decode()
        observed = {}

        async def fake(root, engine, action, bundle=None):
            metadata = bundle / "reference.json"
            observed.update(
                invocation=(engine, action),
                wav=(bundle / "reference.wav").read_bytes(),
                metadata=json.loads(metadata.read_bytes()),
                permissions=metadata.stat().st_mode & 0o777,
            )
            completed.set()
            return 0, b""

        with patch("momo_tts.management.admin._invoke", fake), self.client() as client:
            response = client.post(
                "/api/gpt/reference",
                headers=AUTH,
                json={"audio": encoded[:-8], "language": "zh", "prompt": transcript},
            )
            self.assertEqual(response.status_code, 422)
            response = client.post(
                "/api/gpt/reference",
                headers=AUTH,
                json={"audio": encoded, "language": "zh", "prompt": transcript},
            )
            self.assertEqual(response.status_code, 202)
            self.assertTrue(completed.wait(2))
        self.assertEqual(observed["invocation"], ("gpt", "set-reference"))
        self.assertEqual(observed["wav"], source.getvalue())
        self.assertEqual(observed["metadata"], {"prompt": transcript, "language": "zh"})
        self.assertEqual(observed["permissions"], 0o600)
        self.assertEqual(list((self.directory / "state").iterdir()), [])

    def test_storage_is_global_and_locked_after_configuration(self):
        selected = self.directory / "second disk" / "speech"
        with self.client() as client:
            self.assertEqual(client.get("/api/storage").status_code, 401)
            self.assertEqual(
                client.get("/api/storage", headers=AUTH).json(),
                {
                    "data_root": str(self.data_root.resolve()),
                    "editable": True,
                },
            )
            self.assertEqual(
                client.post("/api/storage", headers=AUTH, json={"data_root": "relative"}).status_code, 422
            )
            response = client.post("/api/storage", headers=AUTH, json={"data_root": str(selected)})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"data_root": str(selected.resolve()), "editable": True})
            service = self.directory / ".config/momo-index/service.env"
            service.parent.mkdir()
            service.touch()
            self.assertEqual(
                client.post(
                    "/api/storage",
                    headers=AUTH,
                    json={
                        "data_root": str(self.data_root),
                    },
                ).status_code,
                409,
            )
            self.assertEqual(
                client.get("/api/storage", headers=AUTH).json(),
                {
                    "data_root": str(selected.resolve()),
                    "editable": False,
                },
            )

    def test_configuration_only_accepts_gpu_choice(self):
        entered = threading.Event()
        result = {}
        gpu = f"GPU-{uuid4()}"

        async def fake(source, engine, action, bundle=None):
            metadata = bundle / "configuration.json"
            result.update(
                engine=engine,
                action=action,
                metadata=json.loads(metadata.read_bytes()),
                permissions=metadata.stat().st_mode & 0o777,
            )
            entered.set()
            return 0, b""

        with patch("momo_tts.management.admin._invoke", fake), self.client() as client:
            endpoint = "/api/index/configuration"
            self.assertEqual(
                client.post(
                    endpoint,
                    headers=AUTH,
                    json={
                        "data_dir": str(self.data_root),
                        "gpu": gpu,
                    },
                ).status_code,
                422,
            )
            self.assertEqual(
                client.post(endpoint, headers=AUTH, json={"gpu": "GPU-not-a-uuid"}).status_code, 422
            )
            response = client.post(endpoint, headers=AUTH, json={"gpu": gpu})
            self.assertEqual(response.status_code, 202)
            self.assertTrue(entered.wait(2))
        self.assertEqual(
            result,
            {
                "engine": "index",
                "action": "configure",
                "metadata": {"gpu": gpu},
                "permissions": 0o600,
            },
        )
        self.assertEqual(list((self.directory / "state").iterdir()), [])

    def test_engine_key_requires_explicit_authorized_copy_and_private_regular_file(self):
        home = self.directory / "home"
        directory = home / ".config/momo-gpt"
        directory.mkdir(parents=True)
        (directory / "service.env").touch()
        key_path = directory / "api-key"
        key_path.write_text("a" * 32)
        key_path.chmod(0o600)
        with patch("momo_tts.management.admin.Path.home", return_value=home), self.client() as client:
            endpoint = "/api/gpt/api-key"
            self.assertEqual(client.post(endpoint).status_code, 401)
            self.assertEqual(client.get(endpoint, headers=AUTH).status_code, 405)
            self.assertEqual(
                client.post(endpoint, headers={**AUTH, "Origin": "https://foreign.test"}).status_code, 403
            )
            response = client.post(endpoint, headers=AUTH)
            self.assertEqual(response.json(), {"key": "a" * 32})
            self.assertEqual(response.headers["Cache-Control"], "no-store")
            key_path.chmod(0o640)
            self.assertEqual(client.post(endpoint, headers=AUTH).status_code, 409)
            key_path.rename(directory / "other")
            key_path.symlink_to(directory / "other")
            self.assertEqual(client.post(endpoint, headers=AUTH).status_code, 409)

    def test_public_directory_and_private_inspection(self):
        from momo_tts.contracts.protocol import ENGINES

        with self.client() as client:
            result = client.get("/v1/engines")
            self.assertEqual(
                result.json(),
                {
                    "protocol": "momo-tts/v1",
                    "engines": [
                        {"id": engine, "label": item.label, "base": "/" + engine}
                        for engine, item in ENGINES.items()
                    ],
                },
            )
            for endpoint in ("environment", "gpus", "index/logs"):
                self.assertEqual(client.get("/api/" + endpoint).status_code, 401)
            for endpoint in ("install", "preview", "reference", "api-key"):
                self.assertEqual(client.post("/api/index/" + endpoint).status_code, 401)
            self.assertEqual(
                client.get("/api/storage", headers={**AUTH, "Origin": "https://foreign.test"}).status_code,
                403,
            )
            self.assertEqual(client.get("/", headers={"Host": "foreign.test@127.0.0.1"}).status_code, 403)
            for asset in (
                "admin.css",
                "admin.js",
                "momo-ui.css",
                "preview.js",
                "momo-mark.svg",
                "groove.svg",
            ):
                self.assertEqual(client.get("/" + asset).status_code, 200)
            self.assertEqual(client.get("/admin.py").status_code, 404)

    def test_proxy_keeps_pcm_headers_and_exact_methods_omits_other_headers(self):
        from momo_tts.contracts.protocol import ENGINES

        calls = []
        token = "Bearer engine-" + uuid4().hex
        raw = b"\x01\x00\xff\x7f"

        def gateway(request):
            calls.append((request.method, request.url.port, request.url.path, request.content))
            self.assertEqual(request.headers["authorization"], token)
            self.assertNotIn("x-foreign", request.headers)
            self.assertNotIn("cookie", request.headers)
            if request.method in ("POST", "PUT"):
                self.assertEqual(request.headers["content-type"], "application/json; charset=utf-8")
            if request.url.path == "/v1/speech":
                return httpx.Response(
                    200,
                    content=raw,
                    headers={
                        "content-type": "audio/pcm",
                        "x-sample-rate": "24000",
                        "x-momo-protocol": "momo-tts/v1",
                        "cache-control": "private, no-store",
                        "x-private": "do not copy",
                    },
                )
            if request.method == "DELETE":
                return httpx.Response(204)
            return httpx.Response(200, json={"ok": True})

        app = create_app(
            self.directory,
            self.directory / "state",
            key=KEY,
            storage=self.layout,
            gateway_transport=httpx.MockTransport(gateway),
        )
        session = str(uuid4())
        reference = "r-A_C." + uuid4().hex
        headers = {
            "authorization": token,
            "content-type": "application/json; charset=utf-8",
            "cookie": "session=not-forwarded",
            "x-foreign": "not-forwarded",
        }
        cases = [
            ("GET", "/v1/health"),
            ("GET", "/v1/capabilities"),
            ("GET", "/v1/engines"),
            ("POST", "/v1/references"),
            ("POST", "/v1/speech"),
            ("POST", "/v1/warmup"),
            ("PUT", "/v1/sessions/" + session),
            ("DELETE", "/v1/sessions/" + session),
            ("DELETE", "/v1/requests/" + session),
            ("DELETE", "/v1/references/" + reference),
        ]
        with TestClient(app, base_url=LOCAL, client=("127.0.0.1", 12345)) as client:
            for engine in ENGINES:
                for method, path in cases:
                    endpoint = "/" + engine + path
                    self.assertEqual(client.request(method, endpoint, headers=AUTH).status_code, 401)
                    data = b'{"request_id":"fixture","timeout_ms":7000}' if method in ("POST", "PUT") else b""
                    reply = client.request(method, endpoint, content=data, headers=headers)
                    self.assertEqual(reply.status_code, 204 if method == "DELETE" else 200)
                    self.assertEqual(calls[-1], (method, int(ENGINES[engine].port), path, data))
                    if path == "/v1/speech":
                        self.assertEqual(reply.content, raw)
                        self.assertEqual(reply.headers["content-type"], "audio/pcm")
                        self.assertEqual(reply.headers["x-sample-rate"], "24000")
                        self.assertEqual(reply.headers["x-momo-protocol"], "momo-tts/v1")
                        self.assertEqual(reply.headers["cache-control"], "private, no-store")
                        self.assertNotIn("x-private", reply.headers)
            for method, path in (
                ("POST", "anything"),
                ("DELETE", "requests/not-a-uuid"),
                ("DELETE", "references/bad%3Fid"),
                ("PUT", "sessions/invalid"),
            ):
                self.assertEqual(
                    client.request(method, "/index/v1/" + path, headers=headers).status_code, 422
                )
            self.assertEqual(len(calls), len(cases) * len(ENGINES))

    def test_reference_for_index_needs_no_transcript_and_rejects_empty_audio(self):
        def encoded(sample):
            source = io.BytesIO()
            with wave.open(source, "wb") as recording:
                recording.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
                recording.writeframes(sample * 32000)
            return base64.b64encode(source.getvalue()).decode()

        async def fake(*args):
            return 0, b""

        with patch("momo_tts.management.admin._invoke", fake), self.client() as client:
            data = {"audio": encoded(b"\0\0"), "language": "zh"}
            self.assertEqual(client.post("/api/index/reference", json=data, headers=AUTH).status_code, 422)
            data["audio"] = encoded(b"\x01\x02")
            self.assertEqual(client.post("/api/gpt/reference", json=data, headers=AUTH).status_code, 422)
            self.assertEqual(client.post("/api/index/reference", json=data, headers=AUTH).status_code, 202)

    def test_install_retries_same_cli_command_and_isolates_progress_by_engine(self):
        invoked = []
        configured = set()
        fail = True

        async def fake(source, engine, action, bundle=None):
            nonlocal fail
            if action == "status":
                return 0, json.dumps(
                    {
                        "configured": engine in configured,
                        "progress": {
                            "action": "prepare",
                            "stage": "downloading",
                            "state": "running",
                            "percent": 47,
                            "updated_at": 123,
                            "message": "sensitive raw logs",
                        },
                    }
                ).encode()
            invoked.append((engine, action))
            if action == "install":
                configured.add(engine)
                self.assertEqual(json.loads((bundle / "configuration.json").read_bytes()), {"gpu": "auto"})
            if action == "install" and fail:
                fail = False
                return 1, b"sensitive raw logs"
            return 0, b""

        with patch("momo_tts.management.admin._invoke", fake), self.client() as client:

            def install(target):
                response = client.post("/api/index/install", headers=AUTH, json={"gpu": "auto"})
                self.assertEqual(response.status_code, 202)
                for _ in range(30):
                    result = client.get("/api/status", headers=AUTH)
                    self.assertNotIn("sensitive raw logs", result.text)
                    self.assertEqual(result.json()[0]["progress"]["percent"], 47)
                    if result.json()[0]["job"]["state"] == target:
                        return
                    time.sleep(0.01)
                self.fail(target)

            install("failed")
            install("done")
            self.assertEqual(invoked, [("index", "install"), ("index", "install")])
            history = client.get("/api/index/logs", headers=AUTH)
            self.assertNotIn("sensitive raw logs", history.text)
            self.assertIn("failed", history.text)
            self.assertEqual(client.get("/api/gpt/logs", headers=AUTH).json(), [])

    def test_preview_returns_only_generated_audio_and_removes_the_bundle(self):
        rendered = io.BytesIO()
        with wave.open(rendered, "wb") as recording:
            recording.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            recording.writeframes(b"\x01\x02" * 24000)
        inputs = []

        async def fake(source, engine, action, bundle=None):
            self.assertEqual(action, "probe")
            inputs.append(json.loads((bundle / "preview.json").read_bytes()))
            (bundle / "speech.wav").write_bytes(rendered.getvalue())
            return 0, b"sensitive raw logs"

        with patch("momo_tts.management.admin._invoke", fake), self.client() as client:
            payload = {"text": "$(literal) text", "language": "ja"}
            for body in ({}, payload):
                response = client.post("/api/index/preview", headers=AUTH, json=body)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["content-type"], "audio/wav")
                self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual(response.content, rendered.getvalue())
            for data in ({"text": ""}, {"text": "x" * 201}, {"file": "anywhere"}, {"language": "xx"}):
                self.assertEqual(client.post("/api/index/preview", headers=AUTH, json=data).status_code, 422)
            self.assertEqual(
                inputs,
                [{"text": "Hi，我是 momo", "language": "zh", "pronunciations": {"momo": "默默"}}, payload],
            )
            self.assertEqual(list((self.directory / "state").iterdir()), [])

    def test_v1_rejects_the_admin_key_without_sending_it_to_any_gateway(self):
        requests = []

        def gateway(request):
            requests.append(request.headers["authorization"])
            raise httpx.ConnectError("synthetic provider diagnostic, not for clients")

        app = create_app(
            self.directory,
            self.directory / "state",
            key=KEY,
            storage=self.layout,
            gateway_transport=httpx.MockTransport(gateway),
        )
        with TestClient(app, base_url=LOCAL, client=("127.0.0.1", 12345)) as client:
            for headers in ({}, AUTH):
                response = client.post("/index/v1/speech", headers=headers)
                self.assertEqual(response.status_code, 401)
                self.assertIs(response.json()["error"]["retryable"], False)
            self.assertEqual(requests, [])
            response = client.get("/index/v1/health", headers={"authorization": "Bearer engine-test"})
            self.assertEqual(requests, ["Bearer engine-test"])
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.headers["x-momo-protocol"], "momo-tts/v1")
            self.assertIs(response.json()["error"]["retryable"], True)
            self.assertNotIn("provider diagnostic", response.text)

    def test_failure_classification_does_not_expose_process_output(self):
        makefile = self.directory / "Makefile"
        makefile.write_text(
            "install:\n"
            '\t@test -f "$$MOMO_TTS_CONFIGURATION_BUNDLE"\n'
            "\t@echo 'private data: No space left on device' >&2\n"
            "\t@exit 2\n"
        )
        with self.client() as client:
            request = client.post("/api/index/install", headers=AUTH, json={"gpu": "auto"})
            self.assertEqual(request.status_code, 202)
            for _ in range(100):
                history = client.get("/api/index/logs", headers=AUTH)
                if history.json()[-1]["state"] != "running":
                    break
                time.sleep(0.01)
            self.assertEqual(history.json()[-1]["reason"], "disk")
            self.assertNotIn("private data", history.text)
            self.assertNotIn("No space left", history.text)

    def test_invalid_preview_does_not_expose_the_reference_or_keep_files(self):
        async def fake(source, engine, action, bundle):
            (bundle / "speech.wav").write_bytes(b"private invalid content")
            return 0, b""

        with patch("momo_tts.management.admin._invoke", fake), self.client() as client:
            result = client.post("/api/gpt/preview", headers=AUTH, json={})
            self.assertEqual(result.status_code, 502)
            self.assertNotIn("private", result.text)
            self.assertEqual(list((self.directory / "state").iterdir()), [])
            self.assertEqual(client.get("/api/gpt/logs", headers=AUTH).json()[-1]["state"], "failed")

    def test_custom_key_location_and_operator_key_mixup(self):
        home = self.directory / "home"
        directory = home / ".config/momo-index"
        directory.mkdir(parents=True)
        custom_key = home / "test-key"
        custom_key.write_bytes(KEY)
        custom_key.chmod(0o600)
        (directory / "service.env").write_text(f"MOMO_INDEX_KEY_FILE='{custom_key}'\n")
        with patch("momo_tts.management.admin.Path.home", return_value=home), self.client() as client:
            endpoint = "/api/index/api-key"
            self.assertEqual(client.post(endpoint, headers=AUTH).status_code, 409)
            custom_key.write_text("e" * 48)
            self.assertEqual(client.post(endpoint, headers=AUTH).json(), {"key": "e" * 48})

    def test_concurrent_engines_do_not_share_work_or_success_state(self):
        running = threading.Event()
        release = threading.Event()

        async def fake(source, engine, action, bundle=None):
            if action == "status":
                return 0, b"{}"
            if engine == "gpt":
                running.set()
                await asyncio.to_thread(release.wait, 3)
            return 0, b""

        with patch("momo_tts.management.admin._invoke", fake), self.client() as client:
            for engine in ("gpt", "index"):
                response = client.post(f"/api/{engine}/install", json={"gpu": "auto"}, headers=AUTH)
                self.assertEqual(response.status_code, 202)
            self.assertTrue(running.wait(2))
            responses = {entry["engine"]: entry for entry in client.get("/api/status", headers=AUTH).json()}
            self.assertEqual(responses["gpt"]["job"]["state"], "running")
            self.assertEqual(responses["index"]["job"]["state"], "done")
            self.assertEqual(client.post("/api/gpt/preview", json={}, headers=AUTH).status_code, 409)
            self.assertEqual(
                client.post(
                    "/api/storage", json={"data_root": str(self.data_root)}, headers=AUTH
                ).status_code,
                409,
            )
            release.set()
