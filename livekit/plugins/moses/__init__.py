# Copyright 2026 Moses AI
# SPDX-License-Identifier: Apache-2.0

"""Moses plugin for LiveKit Agents: realtime speech-to-text (25 European languages) and text-to-speech.

See https://moses-ai.com/tts_stt/livekit.html for more information.
"""

from livekit.agents import Plugin

from .log import logger
from .stt import STT, SpeechStream
from .tts import TTS, ChunkedStream, SynthesizeStream
from .version import __version__

__all__ = ["STT", "SpeechStream", "TTS", "ChunkedStream", "SynthesizeStream", "__version__"]


class MosesPlugin(Plugin):
    def __init__(self) -> None:
        super().__init__(__name__, __version__, __package__, logger)


Plugin.register_plugin(MosesPlugin())

_module = dir()
NOT_IN_ALL = [m for m in _module if m not in __all__]

__pdoc__ = {}

for n in NOT_IN_ALL:
    __pdoc__[n] = False
