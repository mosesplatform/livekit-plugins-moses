# Copyright 2026 Moses AI
# SPDX-License-Identifier: Apache-2.0

"""Shared constants for the Moses LiveKit plugin."""

from __future__ import annotations

import os

from livekit.agents import __version__ as agents_version

from .version import __version__

DEFAULT_BASE_URL = "https://moses-ai.com"

STT_LANGUAGES = frozenset(
    "bg cs da de el en es et fi fr hr hu it lt lv mt nl pl pt ro ru sk sl sv uk".split()
)
TTS_LANGUAGES = frozenset("en fr de it pt es nl".split())

#: WebSocket close codes after which reconnecting cannot help.
PERMANENT_CLOSE_CODES = {
    4400: "bad configuration",
    4401: "invalid API key",
    4402: "no credit left: top up at moses-ai.com/console",
    4403: "key not allowed (scope, allowed websites or blocked)",
}
#: Close codes worth reconnecting for at once (worker lost, no capacity, session too long).
RETRY_CLOSE_CODES = {1012, 1013, 4408}


def client_name() -> str:
    return f"livekit-plugins-moses/{__version__} livekit-agents/{agents_version}"


def resolve_api_key(api_key: str | None) -> str:
    key = api_key or os.environ.get("MOSES_API_KEY")
    if not key:
        raise ValueError("Moses API key is required: pass api_key or set MOSES_API_KEY")
    return key


def headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "User-Agent": client_name(), "X-Moses-Client": client_name()}


def ws_url(base_url: str, path: str) -> str:
    return base_url.rstrip("/").replace("https://", "wss://", 1).replace("http://", "ws://", 1) + path


def base_code(language: str | None) -> str | None:
    if not language:
        return None
    return str(language).split("-")[0].split("_")[0].lower()
