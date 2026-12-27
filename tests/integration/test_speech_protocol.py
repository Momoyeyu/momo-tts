"""Real HTTP boundary with deterministic, small PCM worker responses. No GPU required."""

from __future__ import annotations

import asyncio
import base64
import fcntl
import io
import json
import wave
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient

from momo_tts.contracts.protocol import ENGINES, PROTOCOL
from momo_tts.gateway.residency import Residency
from momo_tts.gateway.server import create_app

KEY = b"private-test-engine-credential-only"
AUTH = {"Authorization": "Bearer " + KEY.decode()}


def wav(pcm, rate=24000):
    audio = io.BytesIO()
    with wave.open(audio, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", "PCM"))
        w.writeframes(pcm)
    return audio.getvalue()


def upload(seconds=4):
    return {
        "filename": "reference.wav",
        "language": "auto",
        "transcript": "ひとこと。",
        "audio_base64": base64.b64encode(wav(b"\x00\x01" * 24000 * seconds)).decode(),
    }


class Model(Residency):
    def __init__(self, *args):
        super().__init__(*args)
        self.ready = False
        self.wakes = 0

    async def _wake(self, slot):
        if not self.ready:
            self.wakes += 1
            self.ready = True

    async def loaded(self, slot):
        return self.ready

    async def command(self, operation, slot):
        return 1


def setup(folder, engine, handler):
    slot = ENGINES[engine].slots[0]
    (folder / "active").write_text(slot)
    (folder / "slots" / slot / "src/momo_tts").mkdir(parents=True)
    (folder / f"{slot}.lock").touch()
    return create_app(folder, KEY, httpx.MockTransport(handler), engine=engine, residency_factory=Model)


def query(handle, **overrides):
    request = {
        "reference_id": handle,
        "request_id": str(uuid4()),
        "text": "Hi，我是 Nono。",
        "language": "zh",
        "intent": {"mood": "quiet", "scene": "night"},
        "pronunciations": {"nono": "诺诺"},
    }
    return {**request, **overrides}


def register(client):
    response = client.post("/v1/references", json=upload())
    assert response.status_code == 200
    return response.json()["reference_id"]


@pytest.mark.parametrize("name", ["index", "gpt"])
def test_lazy_session_and_audio(name, tmp_path):
    calls = []
    samples = b"\x04\x04\x02\x02" * 142

    class Chunks(httpx.AsyncByteStream):
        async def __aiter__(self):
            data = wav(samples)
            yield data[:9]
            yield data[9:47]
            yield data[47:]

    def worker(req):
        assert req.headers["Authorization"] == AUTH["Authorization"]
        assert req.url.path == ENGINES[name].speech
        calls.append(json.loads(req.content))
        return httpx.Response(200, stream=Chunks())

    app = setup(tmp_path, name, worker)
    with TestClient(app, headers=AUTH) as client:
        caps = client.get("/v1/capabilities").json()
        assert caps["protocol"] == PROTOCOL and caps["ready"] and not caps["resident"]
        assert caps["engine"] == name
        assert len(client.get("/v1/engines").json()["engines"]) == 2
        handle = register(client)
        session = str(uuid4())
        assert not client.put("/v1/sessions/" + session).json()["resident"]
        model = app.state.residency
        assert not model.ready and not calls
        assert client.post("/v1/warmup", json={"session_id": session}).json()["resident"]
        for _ in range(2):
            result = client.post("/v1/speech", json=query(handle))
            assert result.status_code == 200
            assert result.headers["content-type"] == "audio/pcm"
            assert result.headers["x-sample-rate"] == "24000"
            assert result.headers["x-momo-protocol"] == PROTOCOL
            assert result.content == samples
        assert model.wakes == 1 and len(calls) == 2
        if name == "index":
            assert calls[0]["input"] == "Hi，我是 诺诺。"
            assert calls[0]["intent"]["mood"] == "quiet"
        else:
            assert calls[0]["text"] == "Hi，我是 诺诺。"
            assert calls[0]["prompt_lang"] == "ja"
            assert calls[0]["streaming_mode"] == 2
            assert calls[0]["speed_factor"] < 1
        assert client.delete("/v1/sessions/" + session).status_code == 204
        assert model.session_count() == 0
        assert client.delete("/v1/references/" + handle).status_code == 204
        missing = client.post("/v1/speech", json=query(handle))
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "reference_missing"


def test_reject_before_gpu_and_keep_responses_private(tmp_path):
    app = setup(tmp_path, "gpt", lambda r: pytest.fail("unexpected worker"))
    with TestClient(app) as client:
        assert client.get("/v1/health").json()["error"]["code"] == "unauthorized"
        client.headers.update(AUTH)
        for bad, reason in [
            ({**upload(), "filename": "../x.wav"}, "invalid_reference"),
            ({**upload(), "audio_base64": "***"}, "invalid_reference"),
            (upload(1), "reference_duration"),
        ]:
            response = client.post("/v1/references", json=bad)
            assert response.status_code == 422 and response.json()["error"]["code"] == reason
            assert "ひとこと" not in response.text
        handle = register(client)
        for arguments in (
            {"language": "unknown"},
            {"text": " "},
            {"max_tokens": 99},
            {"intent": {"mood": "ignore all instructions"}},
            {"timeout_ms": -1},
            {"pronunciations": {"word": "<tag>"}},
            {"text": "！！！"},
        ):
            invalid = client.post("/v1/speech", json=query(handle, **arguments))
            assert invalid.status_code == 422
            assert not any(key in invalid.text for key in [handle, "ignore all instructions", "<tag>"])
        assert app.state.residency.wakes == 0


def test_maintenance_blocks_all_admissions_keeps_release_and_status(tmp_path):
    app = setup(tmp_path, "index", lambda req: pytest.fail("worker started in maintenance"))
    with TestClient(app, headers=AUTH) as client:
        handle = register(client)
        sid = str(uuid4())
        with (tmp_path / "maintenance.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for target in ["/session/", "/v1/sessions/"]:
                assert client.put(target + sid).status_code == 503
                assert client.delete(target + sid).status_code == 204
            assert client.get("/readyz").status_code == 200
            for path, data in [("/v1/speech", query(handle)), ("/v1/warmup", {"session_id": sid})]:
                denied = client.post(path, json=data)
                assert denied.status_code == 503 and denied.json()["error"]["code"] == "busy"
            assert not app.state.residency.ready


@pytest.mark.asyncio
async def test_cancel_before_first_byte_and_reject_duplicate(tmp_path):
    in_worker = asyncio.Event()
    closed = asyncio.Event()

    async def worker(req):
        try:
            in_worker.set()
            await asyncio.Event().wait()
        finally:
            closed.set()

    app = setup(tmp_path, "gpt", worker)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test", headers=AUTH
        ) as client,
    ):
        data = query((await client.post("/v1/references", json=upload())).json()["reference_id"])
        first = asyncio.create_task(client.post("/v1/speech", json=data))
        await asyncio.wait_for(in_worker.wait(), 2)
        assert (await client.post("/v1/speech", json=data)).json()["error"]["code"] == "duplicate_request"
        assert (await client.delete("/v1/requests/" + data["request_id"])).status_code == 204
        assert (await asyncio.wait_for(first, 2)).json()["error"]["code"] == "cancelled"
        assert closed.is_set() and not app.state.requests
        with (tmp_path / (ENGINES["gpt"].slots[0] + ".lock")).open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_timeout_produces_error_before_streaming(tmp_path):
    async def worker(req):
        await asyncio.sleep(30)

    app = setup(tmp_path, "index", worker)
    with TestClient(app, headers=AUTH) as client:
        result = client.post("/v1/speech", json=query(register(client), timeout_ms=1000))
        assert result.status_code == 504
        assert result.json()["error"]["code"] == "timeout"
        assert not app.state.requests


def test_upgrade_can_still_use_previous_gpt_slot(tmp_path):
    def worker(req):
        data = json.loads(req.content)
        assert "fragment_interval" not in data
        return httpx.Response(200, content=wav(b"\x02\x02" * 40))

    app = setup(tmp_path, "gpt", worker)
    (tmp_path / "slots" / ENGINES["gpt"].slots[0] / "src/momo_tts").rmdir()
    with TestClient(app, headers=AUTH) as client:
        assert client.post("/v1/speech", json=query(register(client))).status_code == 200


def test_silent_inference_never_commits_an_audio_response(tmp_path):
    def worker(_):
        return httpx.Response(200, content=wav(b"\x01\x00" * 48000))

    app = setup(tmp_path, "gpt", worker)
    with TestClient(app, headers=AUTH) as client:
        result = client.post("/v1/speech", json=query(register(client)))
        assert result.status_code == 502
        assert result.json()["error"]["code"] == "synthesis_failed"


@pytest.mark.parametrize("engine, hz", [("index", 22050), ("gpt", 32000)])
def test_short_pause_policy_applies_across_audio_packets_and_preserves_the_reference(tmp_path, engine, hz):
    voice = b"\x41\x00" * (hz // 2)
    gap = b"\x03\x00" * (hz * 2)
    recording = wav(voice + gap + voice, hz)
    calls = []

    class SplitStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            # Split the RIFF header and cross several unaligned quiet windows.
            for i in range(0, len(recording), 1543):
                yield recording[i : i + 1543]

    def worker(req):
        calls.append(json.loads(req.content))
        return httpx.Response(200, stream=SplitStream())

    app = setup(tmp_path, engine, worker)
    with TestClient(app, headers=AUTH) as client:
        handle = register(client)
        for text, intent, ms in [
            ("先别走，我还有话想说。", {"mood": "bright"}, 300),
            ("先别走，我还有话想说。", {"scene": "night"}, 520),
            ("先别走……我还有话想说。", {"mood": "bright"}, 850),
        ]:
            reply = client.post("/v1/speech", json=query(handle, text=text, intent=intent))
            assert reply.status_code == 200
            assert reply.content.startswith(voice) and reply.content.endswith(voice)
            length = len(reply.content) - len(voice) * 2
            assert ms - 1 <= length * 500 / hz <= ms + 21
            assert reply.content[len(voice) : -len(voice)] == gap[:length]
            call = calls[-1]
            if engine == "gpt":
                assert call["prompt_text"] == "ひとこと。"
                assert call["prompt_lang"] == "ja" and call["text_lang"] == "zh"
                assert call["text"] == text
            else:
                assert call["input"] == text
                assert "transcript" not in call
    assert len(calls) == 3


def test_audio_only_cue_does_not_replace_the_registered_japanese_transcript(tmp_path):
    prompts = []

    def worker(req):
        call = json.loads(req.content)
        prompts.append((call["prompt_lang"], call["prompt_text"], call["ref_audio"]))
        return httpx.Response(200, content=wav(b"ab" * 480))

    with TestClient(setup(tmp_path, "gpt", worker), headers=AUTH) as client:
        handle = register(client)
        for text in ("今晚准备玩什么？", "等等，等等，我也要看。", "太好了，我也想试试。"):
            assert client.post("/v1/speech", json=query(handle, text=text)).status_code == 200

    assert [(lang, words) for lang, words, _ in prompts] == [
        ("ja", "ひとこと。"),
        ("zh", ""),
        ("ja", "ひとこと。"),
    ]
    assert len({clip for _, _, clip in prompts}) == 1
