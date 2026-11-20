"""
Nhận diện giọng nói tiếng Việt (Speech-to-Text) và bắt từ khóa khẩn cấp SOS.
Khung sườn tích hợp: SYSTRAN/faster-whisper (MIT, hỗ trợ int8 CPU).
"""

from typing import Dict, Any, Optional


class VoiceSTTEngine:
    """Adapter khung sườn cho faster-whisper."""

    SOS_KEYWORDS = ["cứu tôi", "cấp cứu", "giúp tôi", "sos", "tôi bị ngã"]
    SAFE_KEYWORDS = ["tôi ổn", "không sao", "hủy cảnh báo", "ổn rồi"]

    def __init__(self, model_size: str = "small", device: str = "cpu", compute_type: str = "int8"):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.model = None
        # TODO: Khởi tạo faster_whisper.WhisperModel(model_size, device=device, compute_type=compute_type)
        # Tham khảo repo: https://github.com/SYSTRAN/faster-whisper

    def transcribe_audio(self, audio_path_or_buffer: Any) -> str:
        """Chuyển âm thanh từ mic/file thành văn bản tiếng Việt."""
        if self.model is None:
            # Chế độ khung sườn (mock)
            return str(audio_path_or_buffer) if isinstance(audio_path_or_buffer, str) else ""
        # TODO: segments, _ = self.model.transcribe(audio_path_or_buffer, language="vi")
        return ""

    def classify_intent(self, transcript: str) -> Dict[str, Any]:
        """Phân loại nhanh ý định: SOS, SAFE_CONFIRM, MEDICINE, NAVIGATION."""
        lower = transcript.strip().lower()
        if any(kw in lower for kw in self.SOS_KEYWORDS):
            return {"intent": "SOS_TRIGGER", "text": transcript}
        if any(kw in lower for kw in self.SAFE_KEYWORDS):
            return {"intent": "SOS_CANCEL", "text": transcript}
        if any(kw in lower for kw in ["thuốc", "uống", "hạn dùng", "đơn thuốc"]):
            return {"intent": "MEDICINE_CHECK", "text": transcript}
        return {"intent": "NAVIGATION", "text": transcript}
