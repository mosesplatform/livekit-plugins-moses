# Changelog

## 0.1.0

- `moses.STT`: streaming speech-to-text over `wss://moses-ai.com/stt/realtime` (partial and final transcripts,
  start/end of speech, usage), flushed by the agent's turn handling for a fast final; `recognize()` over the
  file endpoint.
- `moses.TTS`: streaming text-to-speech over `wss://moses-ai.com/tts/realtime` with pooled, warmed-up
  connections; `synthesize()` over `POST /tts/v1/audio/speech`.
- Tested with LiveKit Agents 1.9.0.
