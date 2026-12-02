# Copyright 2026 Moses AI
# SPDX-License-Identifier: Apache-2.0

"""A voice agent with Moses speech-to-text and text-to-speech.

    pip install "livekit-plugins-moses" "livekit-agents[openai,silero]~=1.9" python-dotenv
    cp env.example .env                  # MOSES_API_KEY, OPENAI_API_KEY (+ LIVEKIT_* for dev/start)
    python examples/agent.py console     # talk to it in the terminal, no LiveKit server needed
    python examples/agent.py dev         # or join a LiveKit room

Set MOSES_LANGUAGE (e.g. de) and MOSES_VOICE (e.g. german/juergen) to talk in another language.
"""

import os

from dotenv import load_dotenv
from livekit.agents import Agent, AgentServer, AgentSession, JobContext, cli

from livekit.plugins import moses, openai, silero

load_dotenv()

LANGUAGE = os.getenv("MOSES_LANGUAGE", "en")


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="You are a helpful assistant in a voice conversation. Your answers are spoken, so keep "
            "them short and avoid emojis, lists or other formatting. Answer in the language the user speaks.",
        )

    async def on_enter(self) -> None:
        self.session.generate_reply(instructions="Greet the user briefly and offer your help.")


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=moses.STT(language=LANGUAGE),
        llm=openai.LLM(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini")),
        tts=moses.TTS(voice=os.getenv("MOSES_VOICE", "alba"), language=LANGUAGE),
    )
    await session.start(agent=Assistant(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
