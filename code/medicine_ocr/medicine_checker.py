"""
Bộ kiểm tra an toàn thuốc (Medicine Safety & Prescription Checker).
Đối chiếu kết quả OCR thuốc với Hồ sơ y tế số (configs/medical_profile_sample.json):
1. Cảnh báo DỊ ỨNG THUỐC (nghiêm trọng nhất).
2. Cảnh báo THUỐC QUÁ HẠN SỬ DỤNG.
3. Nhắc nhở LIỀU DÙNG & LỊCH UỐNG THUỐC theo đơn bác sĩ.
"""

import re
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from .ocr_engine import MedicineOCREngine


class MedicineSafetyChecker:
    def __init__(self, profile_path: str):
        self.profile_path = Path(profile_path)
        self.profile_data = self._load_profile()
        self.ocr_engine = MedicineOCREngine()

    def _load_profile(self) -> Dict[str, Any]:
        if not self.profile_path.exists():
            return {}
        with open(self.profile_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def check_medicine_safety(self, raw_lines: list) -> Dict[str, Any]:
        """
        Đánh giá an toàn toàn diện một mẫu thuốc từ camera.
        """
        parsed = self.ocr_engine.parse_raw_text(raw_lines)
        med_name = parsed.get("detected_name") or "Không rõ tên"
        expiry_str = parsed.get("expiry_date")

        user_info = self.profile_data.get("user_profile", {})
        allergies = [a.lower() for a in user_info.get("allergies", [])]
        current_meds = user_info.get("current_medications", [])

        status = "SAFE"
        warnings = []
        speech_text = ""

        # 1. Kiểm tra dị ứng
        if any(med_name.lower() in allergy or allergy in med_name.lower() for allergy in allergies):
            status = "DANGER_ALLERGY"
            warnings.append(f"CẢNH BÁO DỊ ỨNG! Thuốc '{med_name}' nằm trong danh sách dị ứng của bạn.")
            speech_text = f"Cảnh báo nguy hiểm! Thuốc {med_name} nằm trong danh bạ dị ứng của bạn. Tuyệt đối không được uống!"
            return {
                "status": status,
                "medicine_name": med_name,
                "warnings": warnings,
                "voice_prompt": speech_text,
                "details": parsed,
            }

        # 2. Kiểm tra hạn sử dụng (nếu có thông tin năm)
        if expiry_str:
            try:
                # Giả lập kiểm tra năm quá hạn so với năm hiện tại
                parts = re.split(r"[/.-]", expiry_str)
                exp_year = int(parts[-1])
                if exp_year < 100:
                    exp_year += 2000
                current_year = datetime.now().year
                if exp_year < current_year:
                    status = "EXPIRED"
                    warnings.append(f"Thuốc '{med_name}' đã hết hạn sử dụng ({expiry_str}).")
                    speech_text = f"Cảnh báo! Thuốc {med_name} đã hết hạn sử dụng từ năm {exp_year}. Vui lòng không sử dụng."
                    return {
                        "status": status,
                        "medicine_name": med_name,
                        "warnings": warnings,
                        "voice_prompt": speech_text,
                        "details": parsed,
                    }
            except Exception:
                pass

        # 3. Đối chiếu đơn thuốc đang dùng
        prescribed_info = None
        for med in current_meds:
            if med.get("name", "").lower() in med_name.lower() or med_name.lower() in med.get("name", "").lower():
                prescribed_info = med
                break

        if prescribed_info:
            dosage = prescribed_info.get("dosage", "theo chỉ định")
            speech_text = f"Đã nhận diện thuốc {med_name}. Đây là thuốc trong đơn điều trị của bạn. Liều dùng: {dosage}."
        else:
            speech_text = f"Đã nhận diện thuốc {med_name}. Lưu ý: thuốc này không nằm trong danh sách đơn thuốc thường nhật của bạn."

        return {
            "status": status,
            "medicine_name": med_name,
            "prescribed": bool(prescribed_info),
            "warnings": warnings,
            "voice_prompt": speech_text,
            "details": parsed,
        }
