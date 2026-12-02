"""Unit tests against a fake Moses server (no network, no key)."""

import json

import aiohttp
import pytest
from aiohttp import web
from livekit.agents import APIStatusError
from livekit.agents import stt as agents_stt

from livekit import rtc
from livekit.plugins import moses


class Fake:
    def __init__(self, close_code=None):
        self.close_code = close_code
        self.received = []
        self.headers = None
        self.query = None
        self.connections = 0

    async def stt(self, request):
        self.connections += 1
        self.headers, self.query = request.headers, dict(request.query)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        if self.close_code:
            await ws.close(code=self.close_code)
            return ws
        await ws.send_str(json.dumps({"type": "ready"}))
        audio = 0
        open_utt = False
        async for msg in ws:
            if msg.type == aiohttp.WSMsgType.BINARY:
                audio += len(msg.data)
                if audio == len(msg.data):
                    open_utt = True
                    await ws.send_str(json.dumps({"type": "speech_started", "id": 1, "at": 0}))
                    await ws.send_str(json.dumps({"type": "partial", "id": 1, "text": "hallo"}))
                continue
            m = json.loads(msg.data)
            self.received.append(m)
            if m["type"] == "flush" and open_utt:          # like the server: only an open utterance has a final
                open_utt = False
                await ws.send_str(json.dumps({"type": "final", "id": 1, "text": "hallo welt", "start": 0.0,
                                              "end": 0.5, "language": "de"}))
            elif m["type"] == "end":
                await ws.send_str(json.dumps({"type": "done", "audio_s": audio / 32000}))
                await ws.close()
        return ws

    async def tts(self, request):
        self.connections += 1
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str(json.dumps({"type": "ready"}))
        async for msg in ws:
            m = json.loads(msg.data)
            self.received.append(m)
            if m["type"] == "end":
                for _ in range(3):
                    await ws.send_bytes(bytes(4800))
                await ws.send_str(json.dumps({"type": "done"}))
        return ws


async def start(fake):
    app = web.Application()
    app.router.add_get("/stt/realtime", fake.stt)
    app.router.add_get("/tts/realtime", fake.tts)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


def frames(n=10):
    return [rtc.AudioFrame(bytes(640), 16000, 1, 320) for _ in range(n)]


@pytest.mark.asyncio
async def test_stt_stream_flush_gives_final():
    fake = Fake()
    runner, base = await start(fake)
    try:
        async with aiohttp.ClientSession() as session:
            stt = moses.STT(api_key="mk_test", language="de", base_url=base, http_session=session)
            stream = stt.stream()
            for f in frames():
                stream.push_frame(f)
            stream.flush()
            stream.end_input()
            events = [ev async for ev in stream]
    finally:
        await runner.cleanup()
    types = [e.type for e in events]
    assert agents_stt.SpeechEventType.START_OF_SPEECH in types
    finals = [e for e in events if e.type == agents_stt.SpeechEventType.FINAL_TRANSCRIPT]
    assert [f.alternatives[0].text for f in finals] == ["hallo welt"]
    assert agents_stt.SpeechEventType.END_OF_SPEECH in types
    assert any(e.type == agents_stt.SpeechEventType.RECOGNITION_USAGE for e in events)
    assert {"type": "flush"} in fake.received
    assert fake.query["language"] == "de" and fake.query["sample_rate"] == "16000"
    assert fake.headers["Authorization"] == "Bearer mk_test"
    assert fake.headers["User-Agent"].startswith("livekit-plugins-moses/")


@pytest.mark.asyncio
async def test_stt_rejected_key_is_not_retried():
    fake = Fake(close_code=4401)
    runner, base = await start(fake)
    try:
        async with aiohttp.ClientSession() as session:
            stt = moses.STT(api_key="mk_bad", base_url=base, http_session=session)
            stream = stt.stream()
            for f in frames(3):
                stream.push_frame(f)
            with pytest.raises(APIStatusError) as err:
                async for _ in stream:
                    pass
    finally:
        await runner.cleanup()
    assert "invalid API key" in str(err.value)
    assert fake.connections == 1


@pytest.mark.asyncio
async def test_tts_stream_and_connection_reuse():
    fake = Fake()
    runner, base = await start(fake)
    try:
        async with aiohttp.ClientSession() as session:
            tts = moses.TTS(api_key="mk_test", voice="german/juergen", base_url=base, http_session=session)
            for text in ("Hallo Welt.", "Noch ein Satz."):
                stream = tts.stream()
                stream.push_text(text)
                stream.end_input()
                audio = [ev async for ev in stream]
                assert sum(a.frame.duration for a in audio) == pytest.approx(0.3, abs=0.01)
            await tts.aclose()
    finally:
        await runner.cleanup()
    assert fake.connections == 1                     # the second answer reused the warm connection
    types = [m["type"] for m in fake.received]
    assert types.count("end") == 2 and "warmup" in types
    assert fake.received[0] == {"type": "config", "voice": "german/juergen"}
