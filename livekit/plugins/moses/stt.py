# Copyright 2026 Moses AI
# SPDX-License-Identifier: Apache-2.0

"""Moses speech-to-text for LiveKit Agents.

Streaming uses ``wss://moses-ai.com/stt/realtime``: partial transcripts while the user speaks, a final per
utterance. The agent's turn handling flushes the stream at the end of a turn (``manual_flush``), so the final
comes at once. ``recognize()`` uses the file endpoint ``/stt/v1/audio/transcriptions``.

With ``ai_detection=True`` (an add-on, billed on top) the server also judges whether the voice is AI-generated:
the STT emits ``"ai_speech"`` with each verdict (``"ai"``, ``"real"`` or ``"uncertain"``, about every 12 s of
speech when streaming); ``recognize()`` results carry it in ``alternatives[0].metadata["ai_speech"]``.

With ``diarization=True`` (an add-on, billed on top) every final transcript carries ``speaker_id`` (``"S1"``,
``"S2"``, ... in the order people first speak, valid within one stream), and ``metadata["turns"]``: who spoke when.
"""

from __future__ import annotations

import asyncio
import json
import weakref
from dataclasses import dataclass, replace
from urllib.parse import urlencode

import aiohttp
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    stt,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import AudioBuffer, is_given

from livekit import rtc

from ._common import (
    DEFAULT_BASE_URL,
    PERMANENT_CLOSE_CODES,
    STT_LANGUAGES,
    base_code,
    headers,
    resolve_api_key,
    ws_url,
)
from .log import logger

SAMPLE_RATE = 16000
_CHUNK_MS = 50


@dataclass
class _STTOptions:
    language: str | None
    endpoint_ms: int | None
    interim_results: bool
    base_url: str
    ai_detection: bool = False
    diarization: bool = False
    max_speakers: int | None = None


def _check_language(language: str | None) -> str | None:
    code = base_code(language)
    if code is None or code == "auto":
        return None
    if code not in STT_LANGUAGES:
        raise ValueError(f"language {language!r} isn't supported; use one of {sorted(STT_LANGUAGES)} or None")
    return code


class STT(stt.STT):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        language: str | None = None,
        endpoint_ms: int | None = None,
        interim_results: bool = True,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
        ai_detection: bool = False,
        diarization: bool = False,
        max_speakers: int | None = None,
    ) -> None:
        """Create a Moses STT (25 European languages, hosted in Germany, nothing stored).

        Args:
            api_key: A Moses key with the STT scope. Defaults to the ``MOSES_API_KEY`` environment variable.
            language: Language code (``de``, ``en``, ...) or ``None`` to detect it. Set it when you know it: short
                utterances are then decoded again in that language when they come out as English.
            endpoint_ms: The server's end-of-utterance pause, 100-3000 ms (server default 300). The agent's
                turn detection usually ends the utterance first by flushing the stream.
            interim_results: Whether to emit partial transcripts.
            base_url: The Moses base URL.
            http_session: An aiohttp session to use instead of the agent's shared one.
            ai_detection: AI speech detection (an add-on, billed per second on top of STT): whether the voice is
                AI-generated. Listen with ``stt.on("ai_speech", callback)``; the callback gets a dict with
                ``verdict`` (``"ai"``, ``"real"`` or ``"uncertain"``), ``p_ai`` and ``channel``.

        Example::

            stt = moses.STT(language="en", ai_detection=True)

            @stt.on("ai_speech")
            def on_ai_speech(verdict: dict) -> None:
                if verdict["verdict"] == "ai":
                    ...  # e.g. step up verification, hand over to a human

            diarization: Speaker labels (an add-on, billed per second on top of STT): each final transcript gets
                ``speaker_id`` (``"S1"``, ``"S2"``, ...) without extra delay; ``metadata["turns"]`` says who spoke
                when within it. Fixed when a stream opens.
            max_speakers: With ``diarization``: at most this many speakers (1-20) in a stream.
        """
        if max_speakers is not None and not 1 <= max_speakers <= 20:
            raise ValueError("max_speakers must be 1-20")
        super().__init__(
            capabilities=stt.STTCapabilities(
                streaming=True,
                interim_results=interim_results,
                manual_flush=True,
                offline_recognize=True,
                diarization=diarization,
            )
        )
        self._api_key = resolve_api_key(api_key)
        self._opts = _STTOptions(
            language=_check_language(language),
            endpoint_ms=endpoint_ms,
            interim_results=interim_results,
            base_url=base_url,
            ai_detection=ai_detection,
            diarization=diarization,
            max_speakers=max_speakers,
        )
        self._session = http_session
        self._streams = weakref.WeakSet[SpeechStream]()

    @property
    def model(self) -> str:
        return "moses-stt"

    @property
    def provider(self) -> str:
        return "Moses"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _recognize_impl(
        self,
        buffer: AudioBuffer,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> stt.SpeechEvent:
        lang = _check_language(language) if is_given(language) else self._opts.language
        form = aiohttp.FormData()
        form.add_field("file", rtc.combine_audio_frames(buffer).to_wav_bytes(), filename="audio.wav",
                       content_type="audio/wav")
        form.add_field("response_format", "json")
        if lang:
            form.add_field("language", lang)
        if self._opts.ai_detection:
            form.add_field("ai_detection", "true")
        if self._opts.diarization:
            form.add_field("diarization", "true")
        try:
            async with self._ensure_session().post(
                f"{self._opts.base_url.rstrip('/')}/stt/v1/audio/transcriptions",
                data=form,
                headers=headers(self._api_key),
                timeout=aiohttp.ClientTimeout(total=60, sock_connect=conn_options.timeout),
            ) as res:
                if res.status != 200:
                    raise APIStatusError(message=await res.text(), status_code=res.status, body=None)
                data = await res.json()
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIStatusError:
            raise
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from None

        verdict = data.get("ai_speech")
        if isinstance(verdict, dict):
            self.emit("ai_speech", verdict)
        meta: dict = {}
        if isinstance(verdict, dict):
            meta["ai_speech"] = verdict
        speakers = data.get("speakers")
        if isinstance(speakers, list):
            meta["speakers"] = speakers
        top = max(speakers, key=lambda x: x.get("speech_s") or 0)["speaker"] if speakers else None
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[
                stt.SpeechData(language=data.get("language") or lang or "", text=data.get("text") or "",
                               end_time=float(data.get("duration") or 0), speaker_id=top,
                               metadata=meta or None)
            ],
        )

    def stream(
        self,
        *,
        language: NotGivenOr[str] = NOT_GIVEN,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> SpeechStream:
        opts = replace(self._opts)
        if is_given(language):
            opts.language = _check_language(language)
        stream = SpeechStream(stt=self, opts=opts, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    def update_options(
        self,
        *,
        language: NotGivenOr[str | None] = NOT_GIVEN,
        endpoint_ms: NotGivenOr[int | None] = NOT_GIVEN,
    ) -> None:
        """Change the language or endpoint; open streams apply it at once, without reconnecting."""
        if is_given(language):
            self._opts.language = _check_language(language)
        if is_given(endpoint_ms):
            self._opts.endpoint_ms = endpoint_ms
        for stream in self._streams:
            stream.update_options(language=language, endpoint_ms=endpoint_ms)

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()


class SpeechStream(stt.SpeechStream):
    def __init__(self, *, stt: STT, opts: _STTOptions, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt, conn_options=conn_options, sample_rate=SAMPLE_RATE)
        self._stt: STT = stt
        self._opts = opts
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._request_id = ""
        self._speaking = False
        self._audio_s = 0.0
        #: With ``ai_detection``: the verdicts so far, one per block of about 12 s of speech.
        self.ai_speech_blocks: list[dict] = []
        #: With ``ai_detection``: the verdict over the whole stream, once the server sent ``done``.
        self.ai_speech: dict | None = None
        #: With ``diarization``: each speaker's speech time (``[{"speaker", "speech_s"}]``), once ``done`` came.
        self.speakers: list[dict] | None = None

    def update_options(
        self,
        *,
        language: NotGivenOr[str | None] = NOT_GIVEN,
        endpoint_ms: NotGivenOr[int | None] = NOT_GIVEN,
    ) -> None:
        if is_given(language):
            self._opts.language = _check_language(language)
        if is_given(endpoint_ms):
            self._opts.endpoint_ms = endpoint_ms
        ws = self._ws
        if ws is not None and not ws.closed:
            asyncio.ensure_future(ws.send_str(json.dumps({"type": "config", **self._config_fields()})))

    def _config_fields(self) -> dict:
        fields: dict = {"language": self._opts.language or "auto", "interim": self._opts.interim_results,
                        "vad_events": True}
        if self._opts.endpoint_ms:
            fields["endpoint_ms"] = int(self._opts.endpoint_ms)
        return fields

    async def _connect_ws(self) -> aiohttp.ClientWebSocketResponse:
        params = {"sample_rate": SAMPLE_RATE}
        for key, value in self._config_fields().items():
            params[key] = str(value).lower() if isinstance(value, bool) else value
        if self._opts.ai_detection:
            params["ai_detection"] = "true"       # only in the address: fixed when the stream opens
        if self._opts.diarization:
            params["diarization"] = "true"        # the same
            if self._opts.max_speakers:
                params["max_speakers"] = int(self._opts.max_speakers)
        url = ws_url(self._opts.base_url, "/stt/realtime") + "?" + urlencode(params)
        try:
            return await asyncio.wait_for(
                self._stt._ensure_session().ws_connect(url, headers=headers(self._stt._api_key), heartbeat=20),
                self._conn_options.timeout,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(message=f"Moses STT refused the connection: {e.message}", status_code=e.status,
                                 body=None) from None
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from None

    async def _run(self) -> None:
        closing = False
        ws = await self._connect_ws()
        self._ws = ws
        self._input_ch.restart_provider_clock()

        async def send_task() -> None:
            nonlocal closing
            stream = utils.audio.AudioByteStream(sample_rate=SAMPLE_RATE, num_channels=1,
                                                 samples_per_channel=SAMPLE_RATE * _CHUNK_MS // 1000)
            async for data in self._input_ch:
                if isinstance(data, rtc.AudioFrame):
                    for frame in stream.write(data.data.tobytes()):
                        self._audio_s += frame.duration
                        await ws.send_bytes(frame.data.tobytes())
                elif isinstance(data, self._FlushSentinel):
                    for frame in stream.flush():
                        self._audio_s += frame.duration
                        await ws.send_bytes(frame.data.tobytes())
                    await ws.send_str(json.dumps({"type": "flush"}))
                    self._report_usage()
            closing = True
            await ws.send_str(json.dumps({"type": "end"}))

        async def recv_task() -> None:
            while True:
                msg = await ws.receive()
                if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING):
                    code = ws.close_code or -1
                    if closing and code in (1000, -1):
                        return
                    if code in PERMANENT_CLOSE_CODES:
                        raise APIStatusError(message=f"Moses STT: {PERMANENT_CLOSE_CODES[code]}",
                                             status_code=code - 4000, body=None, retryable=False)
                    raise APIStatusError(message=f"Moses STT closed the connection ({code})", status_code=code,
                                         body=None, retryable=True)
                if msg.type == aiohttp.WSMsgType.ERROR:
                    raise APIConnectionError("Moses STT connection lost") from ws.exception()
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                event = json.loads(msg.data)
                if self._handle_event(event):
                    return

        tasks = [asyncio.create_task(send_task()), asyncio.create_task(recv_task())]
        try:
            await asyncio.gather(*tasks)
        finally:
            self._report_usage()
            self._ws = None
            await utils.aio.gracefully_cancel(*tasks)
            await ws.close()

    def _handle_event(self, event: dict) -> bool:
        """Turn a server event into speech events; True when the stream is done."""
        kind = event.get("type")
        if kind == "ready":
            self._request_id = utils.shortuuid()
        elif kind == "speech_started":
            if not self._speaking:
                self._speaking = True
                self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.START_OF_SPEECH,
                                                           request_id=self._request_id))
            self._mark_provider_progress()
        elif kind == "partial":
            text = (event.get("text") or "").strip()
            if text:
                self._event_ch.send_nowait(stt.SpeechEvent(
                    type=stt.SpeechEventType.INTERIM_TRANSCRIPT, request_id=self._request_id,
                    alternatives=[self._speech_data(event, text)]))
            self._mark_provider_progress()
        elif kind == "final":
            text = (event.get("text") or "").strip()
            if text:
                self._event_ch.send_nowait(stt.SpeechEvent(
                    type=stt.SpeechEventType.FINAL_TRANSCRIPT, request_id=self._request_id,
                    alternatives=[self._speech_data(event, text)]))
            if self._speaking:
                self._speaking = False
                self._event_ch.send_nowait(stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH,
                                                           request_id=self._request_id))
            self._mark_provider_progress()
        elif kind == "revision":
            logger.debug("revision of utterance %s: %r", event.get("id"), event.get("text"))
        elif kind == "error":
            logger.warning("Moses STT error %s: %s", event.get("code"), event.get("message"))
        elif kind == "ai_speech":
            verdict = {k: v for k, v in event.items() if k != "type"}
            self.ai_speech_blocks.append(verdict)
            self._stt.emit("ai_speech", verdict)
        elif kind == "done":
            if isinstance(event.get("ai_speech"), dict):
                self.ai_speech = event["ai_speech"]
            if isinstance(event.get("speakers"), list):
                self.speakers = event["speakers"]
            return True
        return False

    def _speech_data(self, event: dict, text: str) -> stt.SpeechData:
        start = float(event.get("start") or 0.0)
        end = float(event.get("end") or 0.0)
        return stt.SpeechData(
            language=event.get("language") or self._opts.language or "",
            text=text,
            start_time=start + self.start_time_offset if end else 0.0,
            end_time=end + self.start_time_offset if end else 0.0,
            confidence=1.0,
            speaker_id=event.get("speaker"),
            metadata={"turns": event["turns"]} if event.get("turns") else None,
        )

    def _report_usage(self) -> None:
        if self._audio_s > 0:
            self._event_ch.send_nowait(stt.SpeechEvent(
                type=stt.SpeechEventType.RECOGNITION_USAGE, request_id=self._request_id,
                recognition_usage=stt.RecognitionUsage(audio_duration=self._audio_s)))
            self._audio_s = 0.0


__all__ = ["STT", "SpeechStream"]
