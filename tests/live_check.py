"""Live check against moses-ai.com (needs MOSES_API_KEY with TTS and STT scopes).

Streams a sentence through TTS (token by token), feeds the audio into a streaming STT at real-time pace, flushes
the stream as the agent's turn handling does, then runs the same audio through recognize().

    MOSES_API_KEY=mk_... python tests/live_check.py
"""

import asyncio
import time

import aiohttp
from livekit.agents import stt as agents_stt

from livekit import rtc
from livekit.plugins import moses

TEXT = "Guten Morgen! Ich möchte gerne einen Termin für nächsten Dienstag um zehn Uhr vereinbaren."


async def main():
    async with aiohttp.ClientSession() as session:
        tts = moses.TTS(voice="german/juergen", language="de", http_session=session)
        stt = moses.STT(language="de", http_session=session)

        tts.prewarm()
        await asyncio.sleep(1.0)
        stream = tts.stream()
        t0 = time.perf_counter()
        for word in TEXT.split(" "):
            stream.push_text(word + " ")
        stream.end_input()
        frames, first = [], None
        async for ev in stream:
            if first is None:
                first = time.perf_counter() - t0
            frames.append(ev.frame)
        audio = rtc.combine_audio_frames(frames)
        print(f"TTS stream: {audio.duration:.2f} s of audio, first audio after {1000 * first:.0f} ms")

        # 24 kHz TTS audio -> 16 kHz in 20 ms frames
        resampler = rtc.AudioResampler(24000, 16000)
        pcm = b"".join(bytes(f.data) for f in resampler.push(audio)) + b"".join(
            bytes(f.data) for f in resampler.flush())
        chunk = 640
        frames16 = [rtc.AudioFrame(pcm[i:i + chunk], 16000, 1, len(pcm[i:i + chunk]) // 2)
                    for i in range(0, len(pcm) - chunk + 1, chunk)]

        sst = stt.stream()
        events = []

        async def read():
            async for ev in sst:
                events.append((time.perf_counter(), ev))

        reader = asyncio.create_task(read())
        t = time.perf_counter()
        for f in frames16:
            sst.push_frame(f)
            t += 0.02
            await asyncio.sleep(max(0, t - time.perf_counter()))
        silence = rtc.AudioFrame(bytes(chunk), 16000, 1, chunk // 2)
        for _ in range(10):
            sst.push_frame(silence)
            await asyncio.sleep(0.02)
        flush_at = time.perf_counter()
        sst.flush()
        for _ in range(40):
            sst.push_frame(silence)
            await asyncio.sleep(0.02)
        sst.end_input()
        await asyncio.wait_for(reader, 10)
        for at, ev in events:
            if ev.type == agents_stt.SpeechEventType.FINAL_TRANSCRIPT:
                print(f"STT stream final {1000 * (at - flush_at):+.0f} ms after the flush: {ev.alternatives[0].text!r}")
            elif ev.type in (agents_stt.SpeechEventType.START_OF_SPEECH, agents_stt.SpeechEventType.END_OF_SPEECH,
                             agents_stt.SpeechEventType.RECOGNITION_USAGE):
                print(f"  {ev.type.value}" + (f" {ev.recognition_usage.audio_duration:.1f} s"
                                               if ev.recognition_usage else ""))

        t = time.perf_counter()
        ev = await stt.recognize(frames16)
        print(f"STT recognize ({1000 * (time.perf_counter() - t):.0f} ms): {ev.alternatives[0].text!r}")

        t = time.perf_counter()
        chunks = [f async for f in tts.synthesize("Das ist ein kurzer Test.")]
        print(f"TTS synthesize: {sum(c.frame.duration for c in chunks):.2f} s of audio in "
              f"{1000 * (time.perf_counter() - t):.0f} ms")
        await tts.aclose()
        await stt.aclose()


if __name__ == "__main__":
    asyncio.run(main())
