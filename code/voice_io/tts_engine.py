"""
Bộ tổng hợp giọng nói phát âm tiếng Việt (TTS Engine).
Hỗ trợ phát âm thanh phản hồi thân thiện cho người khiếm thị.
Có cơ chế fallback in console và sẵn sàng kết nối edge-tts / pyttsx3 / piper.
"""

from typing import Optional


class VoiceTTSEngine:
    def __init__(self, voice_name: str = "vi-VN-HoaiMyNeural"):
        self.voice_name = voice_name

    def speak(self, text: str, priority: str = "NORMAL") -> str:
        """
        Phát câu nói hướng dẫn người khiếm thị.
        priority: NORMAL, ALERT, EMERGENCY
        """
        prefix = {
            "NORMAL": "[Trợ lý Giọng nói]",
            "ALERT": "[CẢNH BÁO GIỌNG NÓI]",
            "EMERGENCY": "[BÁO ĐỘNG KHẨN CẤP]",
        }.get(priority, "[Trợ lý]")

        output = f"{prefix} \"{text}\""
        print(output)
        return output
