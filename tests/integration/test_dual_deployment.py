import fcntl
import tempfile
import unittest
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from momo_tts.contracts.protocol import ENGINES
from momo_tts.gateway import server as gateway


class TestDualGateway(unittest.TestCase):
    def test_gpt_preserves_stream_bytes_and_holds_slot_lease(self):
        key = b"fixture-gpt-key"
        received = []
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            lock = directory / "19885.lock"
            lock.touch()
            (directory / "active").write_text("19885")

            class Audio(httpx.AsyncByteStream):
                async def __aiter__(self):
                    with lock.open("rb") as candidate:
                        with self_case.assertRaises(BlockingIOError):
                            fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    yield b"RIFF streaming header"
                    yield b"PCM payload"

            self_case = self

            def worker(request):
                received.append((request.url.port, request.url.path, request.headers["Authorization"]))
                return httpx.Response(200, stream=Audio(), headers={"Content-Type": "audio/wav"})

            app = gateway.create_app(directory, key, httpx.MockTransport(worker), engine="gpt")
            with TestClient(app) as client:
                self.assertEqual(client.post("/tts", json={}).status_code, 401)
                self.assertEqual(client.post("/v1/audio/speech", json={}).status_code, 404)
                response = client.post("/tts", json={}, headers={"Authorization": "Bearer fixture-gpt-key"})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.content, b"RIFF streaming headerPCM payload")
                self.assertEqual(received, [(19885, "/tts", "Bearer fixture-gpt-key")])
                with lock.open("rb") as candidate:
                    fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertNotEqual(ENGINES["index"].slots, ENGINES["gpt"].slots)


class TestResidency(unittest.IsolatedAsyncioTestCase):
    async def test_idle_retirement_waits_for_sessions_and_streams(self):
        from unittest.mock import AsyncMock
        from uuid import uuid4

        from momo_tts.gateway.residency import Residency

        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            path = directory / "19885.lock"
            path.touch()
            residency = Residency("gpt", directory, b"fixture", None)
            residency.command = AsyncMock(return_value=0)
            session = uuid4()
            residency.renew(session)

            def slot():
                return "19885"

            await residency.retire_idle(slot)
            residency.command.assert_not_awaited()
            residency.release(session)
            with path.open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                await residency.retire_idle(slot)
                residency.command.assert_not_awaited()
            await residency.retire_idle(slot)
            residency.command.assert_any_await("stop", "19885")
