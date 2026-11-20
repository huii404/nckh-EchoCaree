"""
Phát giọng nói phản hồi (Text-to-Speech) và còi báo động tại chỗ.
"""


class VoiceTTSEngine:
    """Khung sườn phát âm thanh ra loa máy tính/điện thoại."""

    def __init__(self, lang: str = "vi", rate: int = 160):
        self.lang = lang
        self.rate = rate
        # TODO: Tích hợp engine TTS offline/online giấy phép mở (ví dụ: pyttsx3 / edge-tts / hệ thống OS)

    def speak(self, text: str) -> str:
        """Đọc to câu chỉ dẫn, tên thuốc hoặc hồ sơ y tế số."""
        print(f"[TTS -> Speaker] {text}")
        return text

    def play_emergency_siren(self, medical_summary: str) -> None:
        """Phát còi báo động và đọc to hồ sơ y tế cấp cứu cho người xung quanh."""
        print("[SIREN] !!! CẢNH BÁO KHẨN CẤP !!!")
        self.speak(medical_summary)
