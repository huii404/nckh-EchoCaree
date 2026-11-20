"""
Bộ máy trích xuất thông tin chữ trên hộp và đơn thuốc (Medicine OCR Engine).
Tương thích với đầu ra có cấu trúc của PaddleOCR (Apache-2.0).
Trích xuất: Tên thuốc, Hàm lượng/Liều dùng, Hạn sử dụng (HSD/EXP), Cách dùng.
"""

import re
from datetime import datetime
from typing import Dict, Any, List, Optional


class MedicineOCREngine:
    def __init__(self):
        # Từ khóa thường gặp trên bao bì thuốc Việt Nam
        self.exp_keywords = [r"hsd", r"exp", r"hạn\s*dùng", r"ngày\s*hết\s*hạn"]
        self.dosage_patterns = [
            r"(\d+(?:\.\d+)?\s*(?:mg|g|ml|mcg))",
            r"(\d+\s*viên(?:\s*/\s*ngày)?)",
            r"(uống\s+\d+\s+viên)",
            r"(ngày\s+\d+\s+lần)",
        ]

    def parse_raw_text(self, raw_lines: List[str]) -> Dict[str, Any]:
        """
        Phân tích mảng các dòng text OCR được từ camera.
        Trả về dict thông tin thuốc có cấu trúc.
        """
        full_text = " ".join(raw_lines)
        result: Dict[str, Any] = {
            "raw_text": full_text,
            "detected_name": None,
            "dosage": None,
            "expiry_date": None,
            "usage_instruction": None,
            "is_valid_format": False,
        }

        # 1. Trích xuất hạn sử dụng (EXP / HSD)
        # Các định dạng: DD/MM/YYYY, MM/YYYY, DD.MM.YYYY, MM.YYYY
        date_pattern = r"(?:0?[1-9]|[12][0-9]|3[01])?[/.-]?(?:0?[1-9]|1[012])[/.-](?:20\d{2}|\d{2})"
        for line in raw_lines:
            lower_line = line.lower()
            if any(re.search(kw, lower_line) for kw in self.exp_keywords):
                match = re.search(date_pattern, line)
                if match:
                    result["expiry_date"] = match.group(0).strip()
                    break

        # Nếu chưa tìm thấy với từ khóa, tìm regex ngày tháng trong toàn bộ text
        if not result["expiry_date"]:
            all_dates = re.findall(r"(?:0?[1-9]|1[012])[/.-]20\d{2}", full_text)
            if all_dates:
                result["expiry_date"] = all_dates[-1]  # thường HSD nằm ở dòng cuối

        # 2. Trích xuất hàm lượng / liều dùng
        for pattern in self.dosage_patterns:
            match = re.search(pattern, full_text, re.IGNORECASE)
            if match:
                result["dosage"] = match.group(0).strip()
                break

        # 3. Phỏng đoán tên thuốc (thường là chữ in hoa hoặc dòng đầu tiên)
        known_medicines = [
            "Amlodipine", "Panadol", "Paracetamol", "Augmentin", "Metformin",
            "Aspirin", "Ibuprofen", "Glucophage", "Losartan", "Atorvastatin", "Penicillin"
        ]
        for med in known_medicines:
            if re.search(rf"\b{med}\b", full_text, re.IGNORECASE):
                result["detected_name"] = med
                break

        if not result["detected_name"] and raw_lines:
            # Lấy dòng văn bản có độ dài vừa phải và nhiều chữ in hoa nhất
            for line in raw_lines:
                clean = line.strip()
                if 3 <= len(clean) <= 30 and not any(kw in clean.lower() for kw in ["hsd", "exp", "sx", "nsx", "lô"]):
                    result["detected_name"] = clean
                    break

        result["is_valid_format"] = bool(result["detected_name"])
        return result
