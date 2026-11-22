"""Phân hệ Giao tiếp Giọng nói (STT PhoWhisper CT2 / faster-whisper & TTS)."""

from .stt_engine import VoiceSTTEngine
from .tts_engine import VoiceTTSEngine

__all__ = ["VoiceSTTEngine", "VoiceTTSEngine"]
