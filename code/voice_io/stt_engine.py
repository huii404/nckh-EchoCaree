"""
Bộ nhận dạng giọng nói và phát hiện từ khóa khẩn cấp (STT & Keyword Spotter).
Tương thích với kiến trúc SYSTRAN/faster-whisper (MIT License).
Hỗ trợ phân loại ý định (Intent Classification) cho người khiếm thị:
- Cứu nạn khẩn cấp (EMERGENCY)
- Hủy báo động an toàn (CANCEL_SOS)
- Định hướng tìm đường (NAVIGATE)
- Kiểm tra thuốc (CHECK_MEDICINE)
- Hỏi chỉ số sức khỏe (CHECK_VITALS)
"""

import re
from typing import Dict, Any, Optional


class VoiceSTTEngine:
    def __init__(self, model_size: str = "base"):
        self.model_size = model_size
        # Từ khóa khẩn cấp nguy hiểm (không dùng 'giúp tôi' chung chung để tránh nhầm với 'đọc giúp tôi')
        self.emergency_keywords = [
            r"cứu\s*tôi", r"cấp\s*cứu", r"cứu\s*với", r"tôi\s*bị\s*ngã",
            r"khó\s*thở", r"đau\s*tim", r"chảy\s*máu", r"help", r"nguy\s*hiểm"
        ]
        # Từ khóa hủy báo động
        self.safe_keywords = [
            r"tôi\s*an\s*toàn", r"tôi\s*ổn", r"không\s*sao", r"hủy\s*báo\s*động",
            r"báo\s*nhầm", r"an\s*toàn\s*rồi"
        ]

    def transcribe_audio_text(self, text_input: str) -> Dict[str, Any]:
        """
        Phân tích văn bản nhận diện được (hoặc giả lập STT từ âm thanh).
        Trả về Intent và mức độ khẩn cấp.
        """
        clean_text = text_input.strip().lower()

        # 1. Kiểm tra từ khóa an toàn (hủy SOS)
        if any(re.search(kw, clean_text) for kw in self.safe_keywords):
            return {
                "intent": "CANCEL_SOS",
                "raw_text": text_input,
                "is_emergency": False,
                "confidence": 0.95,
            }

        # 2. Kiểm tra từ khóa cấp cứu
        if any(re.search(kw, clean_text) for kw in self.emergency_keywords):
            return {
                "intent": "EMERGENCY_TRIGGER",
                "raw_text": text_input,
                "is_emergency": True,
                "confidence": 0.98,
            }

        # 3. Ý định tìm đường
        if any(kw in clean_text for kw in ["đường", "tìm", "cửa", "bàn", "ghế", "lối đi", "khoảng cách"]):
            return {
                "intent": "NAVIGATE",
                "raw_text": text_input,
                "target_object": self._extract_target_object(clean_text),
                "is_emergency": False,
                "confidence": 0.90,
            }

        # 4. Ý định kiểm tra thuốc
        if any(kw in clean_text for kw in ["thuốc", "đơn thuốc", "hạn dùng", "uống thuốc", "hộp"]):
            return {
                "intent": "CHECK_MEDICINE",
                "raw_text": text_input,
                "is_emergency": False,
                "confidence": 0.92,
            }

        # 5. Ý định kiểm tra sức khỏe
        if any(kw in clean_text for kw in ["nhịp tim", "huyết áp", "sinh tồn", "oxy", "spo2"]):
            return {
                "intent": "CHECK_VITALS",
                "raw_text": text_input,
                "is_emergency": False,
                "confidence": 0.90,
            }

        return {
            "intent": "UNKNOWN",
            "raw_text": text_input,
            "is_emergency": False,
            "confidence": 0.50,
        }

    def _extract_target_object(self, text: str) -> str:
        for obj in ["cửa chính", "bàn ăn", "ghế sofa", "tủ thuốc", "cửa sổ", "nhà vệ sinh"]:
            if obj in text:
                return obj
        return "lối đi phía trước"
