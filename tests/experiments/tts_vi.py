"""Vietnamese Neural TTS helper using edge-tts with streaming support for low latency."""
from __future__ import annotations

from collections.abc import AsyncIterator
import io
import edge_tts

DEFAULT_VI_VOICE = "vi-VN-HoaiMyNeural"
AVAILABLE_VI_VOICES = {
    "female": "vi-VN-HoaiMyNeural",
    "male": "vi-VN-NamMinhNeural",
}


async def stream_vietnamese_mp3(text: str, voice: str = DEFAULT_VI_VOICE, rate: str = "+5%") -> AsyncIterator[bytes]:
    """Yield MP3 audio chunks as soon as Edge Neural TTS generates them."""
    clean = text.strip()
    if not clean:
        return
    communicate = edge_tts.Communicate(clean, voice=voice, rate=rate)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            yield chunk["data"]


async def synthesize_vietnamese_mp3(text: str, voice: str = DEFAULT_VI_VOICE, rate: str = "+5%") -> bytes:
    """Synthesize Vietnamese text into full MP3 bytes."""
    buffer = io.BytesIO()
    async for data in stream_vietnamese_mp3(text, voice=voice, rate=rate):
        buffer.write(data)
    return buffer.getvalue()
