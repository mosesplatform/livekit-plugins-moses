# Changelog

## 0.3.0

- `moses.STT(diarization=True, max_speakers=None)`: speaker labels, an add-on billed on top of STT. Each final
  transcript carries `speaker_id` (`S1`, `S2`, ...) and `metadata["turns"]`; the STT declares
  `capabilities.diarization`; streams keep each speaker's speech time in `speakers`; `recognize()` sets the main
  speaker in `speaker_id` and all of them in `metadata["speakers"]`.
- Tested with LiveKit Agents 1.9.2.

## 0.2.0

- `moses.STT(ai_detection=True)`: AI speech detection, an add-on billed on top of STT. The STT emits
  `"ai_speech"` with each verdict (`ai`, `real` or `uncertain`; about every 12 s of speech when streaming);
  streams keep them in `ai_speech_blocks` and the whole stream's in `ai_speech`; `recognize()` results carry it
  in `alternatives[0].metadata["ai_speech"]`.

## 0.1.0

- `moses.STT`: streaming speech-to-text over `wss://moses-ai.com/stt/realtime` (partial and final transcripts,
  start/end of speech, usage), flushed by the agent's turn handling for a fast final; `recognize()` over the
  file endpoint.
- `moses.TTS`: streaming text-to-speech over `wss://moses-ai.com/tts/realtime` with pooled, warmed-up
  connections; `synthesize()` over `POST /tts/v1/audio/speech`.
- Tested with LiveKit Agents 1.9.0.
