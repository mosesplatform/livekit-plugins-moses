# Copyright 2026 Moses AI
# SPDX-License-Identifier: Apache-2.0

"""Moses text-to-speech for LiveKit Agents.

Streaming uses ``wss://moses-ai.com/tts/realtime``: the LLM's text goes out as it is generated (Moses cuts it
into clauses and sentences itself), audio comes back while the rest is still being written. ``synthesize()``
uses ``POST /tts/v1/audio/speech``.

One answer at a time per connection; connections are pooled and warmed up (a worker reserved, the voice loaded),
so the next answer starts without a new handshake. A connection whose answer was interrupted is closed rather
than reused, so no audio of the old answer can leak into the next one.
"""

from __future__ import annotations

import asyncio
import json
import weakref
from dataclasses import dataclass, replace

import aiohttp
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIError,
    APIStatusError,
    APITimeoutError,
    tts,
    utils,
)
from livekit.agents.types import NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

from ._common import (
    DEFAULT_BASE_URL,
    PERMANENT_CLOSE_CODES,
    TTS_LANGUAGES,
    base_code,
    headers,
    resolve_api_key,
    ws_url,
)
from .log import logger

SAMPLE_RATE = 24000


@dataclass
class _TTSOptions:
    voice: str
    language: str | None
    first_chunk_chars: int | None
    base_url: str

    def config(self) -> dict:
        fields: dict = {"type": "config", "voice": self.voice}
        if self.language:
            fields["language"] = self.language
        if self.first_chunk_chars is not None:
            fields["first_chunk_chars"] = self.first_chunk_chars
        return fields


def _check_language(language: str | None) -> str | None:
    code = base_code(language)
    if code is None:
        return None
    if code not in TTS_LANGUAGES:
        raise ValueError(f"language {language!r} isn't supported; use one of {sorted(TTS_LANGUAGES)} or None")
    return code


class TTS(tts.TTS):
    def __init__(
        self,
        *,
        api_key: str | None = None,
        voice: str = "alba",
        language: str | None = None,
        first_chunk_chars: int | None = None,
        warmup: bool = True,
        base_url: str = DEFAULT_BASE_URL,
        http_session: aiohttp.ClientSession | None = None,
    ) -> None:
        """Create a Moses TTS (7 languages, own voices, hosted in Germany, nothing stored).

        Args:
            api_key: A Moses key with the TTS scope. Defaults to the ``MOSES_API_KEY`` environment variable.
            voice: ``alba`` and 20 more English voices, ``german/juergen``, ``french/estelle``,
                ``italian/giovanni``, ``portuguese/rafael``, ``spanish/lola``, ``dutch/daan``, or your own voice
                ``clone:<name>``. List: ``GET https://moses-ai.com/tts/v1/voices``.
            language: ``en de fr it pt es nl``. A voice without a language prefix (also ``clone:<name>``) then
                speaks that language. ``None`` keeps the voice's language.
            first_chunk_chars: Minimum length before the first segment of an answer may be cut at a comma
                (server default 30). Lower means earlier first audio.
            warmup: Reserve a worker and load the voice when a connection opens, for the fastest first audio.
            base_url: The Moses base URL.
            http_session: An aiohttp session to use instead of the agent's shared one.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True, aligned_transcript=False),
            sample_rate=SAMPLE_RATE,
            num_channels=1,
        )
        self._api_key = resolve_api_key(api_key)
        self._opts = _TTSOptions(voice=voice, language=_check_language(language),
                                 first_chunk_chars=first_chunk_chars, base_url=base_url)
        self._warmup = warmup
        self._session = http_session
        self._pool = utils.ConnectionPool[aiohttp.ClientWebSocketResponse](
            connect_cb=self._connect_ws,
            close_cb=self._close_ws,
            max_session_duration=3600,
            mark_refreshed_on_get=True,
        )
        self._streams = weakref.WeakSet[SynthesizeStream]()

    @property
    def model(self) -> str:
        return "moses-tts"

    @property
    def provider(self) -> str:
        return "Moses"

    def _ensure_session(self) -> aiohttp.ClientSession:
        if not self._session:
            self._session = utils.http_context.http_session()
        return self._session

    async def _connect_ws(self, timeout: float) -> aiohttp.ClientWebSocketResponse:
        try:
            ws = await asyncio.wait_for(
                self._ensure_session().ws_connect(ws_url(self._opts.base_url, "/tts/realtime"),
                                                  headers=headers(self._api_key), heartbeat=20),
                timeout,
            )
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except aiohttp.WSServerHandshakeError as e:
            raise APIStatusError(message=f"Moses TTS refused the connection: {e.message}", status_code=e.status,
                                 body=None) from None
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from None
        await ws.send_str(json.dumps(self._opts.config()))
        if self._warmup:
            await ws.send_str(json.dumps({"type": "warmup"}))
        return ws

    async def _close_ws(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        try:
            if not ws.closed and self._warmup:
                await ws.send_str(json.dumps({"type": "release"}))
        except Exception:
            pass
        await ws.close()

    def prewarm(self) -> None:
        self._pool.prewarm()

    def update_options(
        self,
        *,
        voice: NotGivenOr[str] = NOT_GIVEN,
        language: NotGivenOr[str | None] = NOT_GIVEN,
        first_chunk_chars: NotGivenOr[int | None] = NOT_GIVEN,
    ) -> None:
        """Change the voice or language; the next answer uses them."""
        if is_given(voice):
            self._opts.voice = voice
        if is_given(language):
            self._opts.language = _check_language(language)
        if is_given(first_chunk_chars):
            self._opts.first_chunk_chars = first_chunk_chars

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    def stream(self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS) -> SynthesizeStream:
        stream = SynthesizeStream(tts=self, conn_options=conn_options)
        self._streams.add(stream)
        return stream

    async def aclose(self) -> None:
        for stream in list(self._streams):
            await stream.aclose()
        self._streams.clear()
        await self._pool.aclose()


class ChunkedStream(tts.ChunkedStream):
    """A whole text through ``POST /tts/v1/audio/speech``; the audio streams while it's made."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        body: dict = {"input": self._input_text, "voice": self._opts.voice, "response_format": "pcm"}
        if self._opts.language:
            body["language"] = self._opts.language
        try:
            async with self._tts._ensure_session().post(
                f"{self._opts.base_url.rstrip('/')}/tts/v1/audio/speech",
                headers=headers(self._tts._api_key),
                json=body,
                timeout=aiohttp.ClientTimeout(total=60, sock_connect=self._conn_options.timeout),
            ) as resp:
                if resp.status != 200:
                    raise APIStatusError(message=await resp.text(), status_code=resp.status, body=None)
                output_emitter.initialize(request_id=utils.shortuuid(), sample_rate=SAMPLE_RATE, num_channels=1,
                                          mime_type="audio/pcm")
                async for data, _ in resp.content.iter_chunks():
                    output_emitter.push(data)
                output_emitter.flush()
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from None


class SynthesizeStream(tts.SynthesizeStream):
    """Streams text in and audio out over a pooled realtime connection."""

    def __init__(self, *, tts: TTS, conn_options: APIConnectOptions):
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        output_emitter.initialize(request_id=request_id, sample_rate=SAMPLE_RATE, num_channels=1,
                                  mime_type="audio/pcm", stream=True)
        output_emitter.start_segment(segment_id=request_id)
        input_done = asyncio.Event()

        async def send_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            # A pooled connection may still carry the settings of an earlier stream.
            await ws.send_str(json.dumps(self._opts.config()))
            async for data in self._input_ch:
                if isinstance(data, self._FlushSentinel):
                    await ws.send_str(json.dumps({"type": "flush"}))
                    continue
                if data:
                    self._mark_started()
                    await ws.send_str(json.dumps({"type": "text", "text": data}))
            await ws.send_str(json.dumps({"type": "end"}))
            input_done.set()

        async def recv_task(ws: aiohttp.ClientWebSocketResponse) -> None:
            while True:
                msg = await ws.receive()
                if msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING):
                    code = ws.close_code or -1
                    if code in PERMANENT_CLOSE_CODES:
                        raise APIStatusError(message=f"Moses TTS: {PERMANENT_CLOSE_CODES[code]}",
                                             status_code=code - 4000, body=None, retryable=False)
                    raise APIStatusError(message=f"Moses TTS closed the connection ({code})", status_code=code,
                                         request_id=request_id, body=None, retryable=True)
                if msg.type == aiohttp.WSMsgType.ERROR:
                    raise APIConnectionError("Moses TTS connection lost") from ws.exception()
                if msg.type == aiohttp.WSMsgType.BINARY:
                    output_emitter.push(msg.data)
                    continue
                if msg.type != aiohttp.WSMsgType.TEXT:
                    continue
                event = json.loads(msg.data)
                kind = event.get("type")
                if kind == "done" and input_done.is_set():
                    output_emitter.end_input()
                    return
                if kind == "error":
                    if event.get("code") in ("too_many_sessions", "rate_limited"):
                        raise APIStatusError(message=f"Moses TTS: {event.get('message')}", status_code=429,
                                             request_id=request_id, body=event)
                    raise APIError(f"Moses TTS error: {event.get('message')}", body=event, retryable=False)
                if kind == "lease_expired":
                    logger.debug("worker reservation ended (%s); speech continues", event.get("reason"))

        try:
            async with self._tts._pool.connection(timeout=self._conn_options.timeout) as ws:
                self._acquire_time = self._tts._pool.last_acquire_time
                self._connection_reused = self._tts._pool.last_connection_reused
                tasks = [asyncio.create_task(send_task(ws)), asyncio.create_task(recv_task(ws))]
                try:
                    await asyncio.gather(*tasks)
                finally:
                    await utils.aio.gracefully_cancel(*tasks)
        except asyncio.TimeoutError:
            raise APITimeoutError() from None
        except APIError:
            raise
        except asyncio.CancelledError:
            # Interrupted: the pool dropped that connection (its audio may still be in flight); open a warm
            # one in the background for the next answer.
            self._tts.prewarm()
            raise
        except Exception as e:
            raise APIConnectionError(type(e).__name__) from e
