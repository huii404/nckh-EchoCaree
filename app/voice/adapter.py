"""Browser speech adapter contract placeholder for Vietnamese TTS/STT."""
from __future__ import annotations


def speech_capabilities() -> dict[str, bool]:
    """Capabilities are detected by the dashboard; server speech is not configured yet."""
    return {"server_tts": False, "server_stt": False}
