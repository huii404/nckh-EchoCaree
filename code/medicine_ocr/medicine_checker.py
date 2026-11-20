"""
Bộ kiểm tra an toàn thuốc theo kiến trúc Hybrid 3 lớp (note.txt Câu 6):
- Lớp 1: PaddleOCR đọc tên/hàm lượng/HSD + đối chiếu hồ sơ dị ứng & đơn thuốc.
- Lớp 2: ML phân loại hình ảnh bao bì/vỉ thuốc quen thuộc (khi chụp mờ/khuất chữ).
- Lớp 3: Fallback sang External Vision API khi độ tin cậy local thấp (chưa đủ data train).
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from .ocr_engine import MedicineOCREngine


class MedicineSafetyChecker:
    def __init__(
        self,
        profile_path: str,
        visual_model_path: Optional[str] = None,
        external_api_enabled: bool = False,
    ):
        self.profile_path = Path(profile_path)
        self.profile_data = self._load_profile()
        self.ocr_engine = MedicineOCREngine()
        self.visual_model_path = visual_model_path
        self.external_api_enabled = external_api_enabled

    def _load_profile(self) -> Dict[str, Any]:
        if not self.profile_path.exists():
            return {}
        return json.loads(self.profile_path.read_text(encoding="utf-8"))

    def predict_box_visual_ml(self, image: Any) -> Dict[str, Any]:
        """
        Lớp 2 (Khung sườn): Dự đoán loại hộp/vỉ thuốc bằng ML (MobileNet/EfficientNet/CLIP)
        được huấn luyện từ `train_data/raw/medicine_boxes/`.
        """
        # TODO: Nạp model phân loại bao bì thuốc hoặc tìm kiếm vector tương đồng
        return {"predicted_name": None, "confidence": 0.0}

    def fallback_external_vision_api(self, image: Any) -> Dict[str, Any]:
        """
        Lớp 3 (Khung sườn): Gọi External Vision API khi OCR + ML local không đủ độ tin cậy.
        Lưu ý: Không gửi kèm thông tin định danh cá nhân (PII) của bệnh nhân.
        """
        if not self.external_api_enabled:
            return {"predicted_name": None, "confidence": 0.0, "source": "disabled"}
        # TODO: Tích hợp External Multimodal Vision API qua biến môi trường trong .env
        return {"predicted_name": None, "confidence": 0.0, "source": "external_api_stub"}

    def evaluate_medicine(
        self,
        raw_lines: Optional[List[str]] = None,
        image: Any = None,
        ocr_confidence: float = 1.0,
    ) -> Dict[str, Any]:
        """Hợp nhất kết quả 3 lớp và đối chiếu an toàn (Dị ứng -> Hạn dùng -> Đơn thuốc)."""
        parsed = self.ocr_engine.parse_raw_text(raw_lines or [])
        source = "paddle_ocr"

        if not parsed["detected_name"] or ocr_confidence < 0.65:
            visual_res = self.predict_box_visual_ml(image)
            if visual_res["predicted_name"] and visual_res["confidence"] >= 0.75:
                parsed["detected_name"] = visual_res["predicted_name"]
                source = "local_visual_ml"
            else:
                api_res = self.fallback_external_vision_api(image)
                if api_res["predicted_name"]:
                    parsed["detected_name"] = api_res["predicted_name"]
                    source = api_res["source"]

        med_name = parsed.get("detected_name") or "Chưa nhận diện được tên thuốc"
        user_info = self.profile_data.get("user_profile", {})
        allergies = [a.lower() for a in user_info.get("allergies", [])]
        current_meds = user_info.get("current_medications", [])

        # 1. Kiểm tra dị ứng
        if any(med_name.lower() in al or al in med_name.lower() for al in allergies):
            return {
                "status": "DANGER_ALLERGY",
                "source": source,
                "medicine_name": med_name,
                "voice_prompt": f"Cảnh báo nguy hiểm! Thuốc {med_name} nằm trong danh sách dị ứng. Tuyệt đối không uống!",
                "details": parsed,
            }

        # 2. Kiểm tra hạn sử dụng cơ bản theo năm
        expiry_str = parsed.get("expiry_date")
        if expiry_str:
            parts = re.split(r"[/.-]", expiry_str)
            if parts and parts[-1].isdigit():
                exp_year = int(parts[-1])
                exp_year = exp_year + 2000 if exp_year < 100 else exp_year
                if exp_year < datetime.now().year:
                    return {
                        "status": "EXPIRED",
                        "source": source,
                        "medicine_name": med_name,
                        "voice_prompt": f"Cảnh báo! Thuốc {med_name} đã hết hạn ({expiry_str}). Không được sử dụng.",
                        "details": parsed,
                    }

        # 3. Đối chiếu đơn thuốc đang dùng
        matched_med = next(
            (
                m for m in current_meds
                if m.get("name", "").lower() in med_name.lower()
                or med_name.lower() in m.get("name", "").lower()
            ),
            None,
        )
        if matched_med:
            dosage = matched_med.get("dosage", "theo chỉ định bác sĩ")
            prompt = f"Đã nhận diện {med_name}. Đây là thuốc trong đơn của bạn. Liều dùng: {dosage}."
        else:
            prompt = f"Đã nhận diện {med_name}. Lưu ý: thuốc này không có trong danh sách đơn thường ngày."

        return {
            "status": "SAFE" if matched_med else "UNLISTED",
            "source": source,
            "medicine_name": med_name,
            "prescribed": bool(matched_med),
            "voice_prompt": prompt,
            "details": parsed,
        }
