"""
Bộ máy OCR trích xuất thông tin hộp/vỉ/đơn thuốc tiếng Việt & tiếng Anh.
Khung sườn tích hợp: PaddlePaddle/PaddleOCR (Apache-2.0, chưa nạp model thật).
"""

import re
from typing import Dict, Any, List


class MedicineOCREngine:
    """Adapter khung sườn cho PaddleOCR + bóc tách trường thông tin thuốc."""

    def __init__(self, lang: str = "vi", use_angle_cls: bool = True):
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self.ocr = None
        # TODO: Khởi tạo PaddleOCR(use_angle_cls=use_angle_cls, lang=lang)
        # Tham khảo repo: https://github.com/PaddlePaddle/PaddleOCR
        self.exp_keywords = [r"\bhsd\b", r"\bexp\b", r"hạn\s*dùng", r"ngày\s*hết\s*hạn"]
        self.dosage_patterns = [
            r"(\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg))",
            r"(\d+\s*viên(?:\s*/\s*ngày)?)",
            r"(ngày\s+\d+\s+lần)",
        ]

    def extract_text_from_image(self, image_path_or_array: Any) -> Dict[str, Any]:
        """Chạy PaddleOCR trên ảnh hộp/đơn thuốc, trả về danh sách dòng và độ tin cậy."""
        if self.ocr is None:
            # Chế độ khung sườn (mock) khi chưa tải model PaddleOCR
            return {"lines": [], "avg_confidence": 0.0}

        # TODO: Gọi self.ocr.ocr(image_path_or_array, cls=self.use_angle_cls)
        return {"lines": [], "avg_confidence": 0.0}

    def parse_raw_text(self, raw_lines: List[str]) -> Dict[str, Any]:
        """Bóc tách tên thuốc, hàm lượng/liều dùng, hạn sử dụng từ text OCR."""
        full_text = " ".join(raw_lines)
        result: Dict[str, Any] = {
            "raw_text": full_text,
            "detected_name": None,
            "dosage": None,
            "expiry_date": None,
            "is_valid_format": False,
        }

        # Regex chặt hơn: khớp DD/MM/YYYY, DD/MM/YY hoặc MM/YYYY, MM/YY với biên từ rõ ràng
        date_pattern = (
            r"\b(?:(?:0?[1-9]|[12][0-9]|3[01])[/.-](?:0?[1-9]|1[0-2])[/.-](?:20\d{2}|\d{2})"
            r"|(?:0?[1-9]|1[0-2])[/.-](?:20\d{2}|\d{2}))\b"
        )
        for line in raw_lines:
            if any(re.search(kw, line.lower()) for kw in self.exp_keywords):
                match = re.search(date_pattern, line)
                if match:
                    result["expiry_date"] = match.group(0).strip()
                    break

        for pattern in self.dosage_patterns:
            match = re.search(pattern, full_text, re.IGNORECASE)
            if match:
                result["dosage"] = match.group(0).strip()
                break

        for line in raw_lines:
            clean = line.strip()
            if 3 <= len(clean) <= 40 and not any(
                kw in clean.lower() for kw in ["hsd", "exp", "nsx", "lô", "số lô"]
            ):
                result["detected_name"] = clean
                break

        result["is_valid_format"] = bool(result["detected_name"])
        return result
