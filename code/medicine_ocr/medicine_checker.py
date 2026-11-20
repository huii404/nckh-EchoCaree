"""
Bộ kiểm tra an toàn thuốc theo kiến trúc Hybrid 3 lớp (khung sườn):
- Lớp 1: PaddleOCR đọc tên/hàm lượng/HSD + đối chiếu hồ sơ dị ứng & đơn thuốc.
- Lớp 2: ML phân loại hình ảnh bao bì/vỉ thuốc quen thuộc (chưa nạp model thật).
- Lớp 3: Fallback sang External Vision API (chưa kết nối thật).

Nguyên tắc an toàn:
- Kiểm tra hạn dùng theo ĐẦY ĐỦ ngày/tháng/năm (không chỉ so sánh năm).
- Nếu không đọc được hạn dùng hoặc độ tin cậy OCR thấp -> trả `NEEDS_VERIFICATION`, KHÔNG tự kết luận `SAFE`.
"""

import calendar
import json
import re
from datetime import date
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

    @staticmethod
    def parse_expiry_date(expiry_str: Optional[str]) -> Optional[date]:
        """
        Phân tích chuỗi hạn sử dụng thành ngày thực (`datetime.date`).
        Hỗ trợ: DD/MM/YYYY, DD/MM/YY, MM/YYYY, MM/YY (dấu phân cách `/`, `-`, `.`).
        Với định dạng MM/YYYY, hạn dùng là ngày cuối cùng của tháng đó.
        """
        if not expiry_str:
            return None
        parts = [p for p in re.split(r"[/.-]", expiry_str.strip()) if p.isdigit()]
        try:
            if len(parts) == 3:
                day, month, year = int(parts[0]), int(parts[1]), int(parts[2])
                year = year + 2000 if year < 100 else year
                return date(year, month, day)
            if len(parts) == 2:
                month, year = int(parts[0]), int(parts[1])
                year = year + 2000 if year < 100 else year
                last_day = calendar.monthrange(year, month)[1]
                return date(year, month, last_day)
        except ValueError:
            return None
        return None

    def predict_box_visual_ml(self, image: Any) -> Dict[str, Any]:
        """Lớp 2 (Khung sườn): Dự đoán loại hộp/vỉ thuốc bằng ML local (chưa nạp model)."""
        # TODO: Nạp model phân loại bao bì thuốc từ `train_data/raw/medicine_boxes/`
        return {"predicted_name": None, "confidence": 0.0}

    def fallback_external_vision_api(self, image: Any) -> Dict[str, Any]:
        """Lớp 3 (Khung sườn): Gọi External Vision API khi OCR + ML local không đủ độ tin cậy."""
        if not self.external_api_enabled:
            return {"predicted_name": None, "confidence": 0.0, "source": "disabled"}
        # TODO: Tích hợp External Multimodal Vision API qua biến môi trường trong .env
        return {"predicted_name": None, "confidence": 0.0, "source": "external_api_stub"}

    def evaluate_medicine(
        self,
        raw_lines: Optional[List[str]] = None,
        image: Any = None,
        ocr_confidence: float = 1.0,
        today: Optional[date] = None,
    ) -> Dict[str, Any]:
        """Hợp nhất kết quả 3 lớp và đối chiếu an toàn (Dị ứng -> Hạn dùng -> Xác minh OCR -> Đơn thuốc)."""
        check_date = today or date.today()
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

        med_name = parsed.get("detected_name")
        if not med_name:
            return {
                "status": "NEEDS_VERIFICATION",
                "source": source,
                "medicine_name": "Không rõ tên thuốc",
                "prescribed": False,
                "voice_prompt": "Không đọc rõ tên thuốc. Vui lòng chụp lại rõ hơn hoặc nhờ người thân kiểm tra.",
                "details": parsed,
            }

        user_info = self.profile_data.get("user_profile", {})
        allergies = [a.lower() for a in user_info.get("allergies", [])]
        current_meds = user_info.get("current_medications", [])

        # 1. Kiểm tra dị ứng (luôn ưu tiên cao nhất)
        if any(med_name.lower() in al or al in med_name.lower() for al in allergies):
            return {
                "status": "DANGER_ALLERGY",
                "source": source,
                "medicine_name": med_name,
                "prescribed": False,
                "voice_prompt": f"Cảnh báo nguy hiểm! Thuốc {med_name} nằm trong danh sách dị ứng. Tuyệt đối không uống!",
                "details": parsed,
            }

        # 2. Kiểm tra hạn sử dụng theo ngày/tháng/năm đầy đủ
        expiry_str = parsed.get("expiry_date")
        exp_date = self.parse_expiry_date(expiry_str)
        if exp_date is not None and exp_date < check_date:
            return {
                "status": "EXPIRED",
                "source": source,
                "medicine_name": med_name,
                "prescribed": False,
                "voice_prompt": f"Cảnh báo! Thuốc {med_name} đã hết hạn ({expiry_str}). Không được sử dụng.",
                "details": parsed,
            }

        # 3. Nếu OCR mơ hồ hoặc không đọc được hạn dùng hợp lệ -> yêu cầu xác minh, không báo SAFE
        if ocr_confidence < 0.65 or exp_date is None:
            reason = "chưa đọc được hạn sử dụng hợp lệ" if exp_date is None else "độ rõ hình ảnh thấp"
            return {
                "status": "NEEDS_VERIFICATION",
                "source": source,
                "medicine_name": med_name,
                "prescribed": False,
                "voice_prompt": f"Đã đọc tên {med_name} nhưng {reason}. Vui lòng chụp lại hoặc hỏi người thân xác minh trước khi uống.",
                "details": parsed,
            }

        # 4. Đối chiếu đơn thuốc đang dùng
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
            prompt = f"Đã nhận diện {med_name} (HSD {expiry_str}). Thuốc nằm trong đơn. Liều dùng: {dosage}."
        else:
            prompt = f"Đã nhận diện {med_name} (HSD {expiry_str}). Lưu ý: thuốc này không nằm trong đơn thường ngày."

        return {
            "status": "SAFE" if matched_med else "UNLISTED",
            "source": source,
            "medicine_name": med_name,
            "prescribed": bool(matched_med),
            "voice_prompt": prompt,
            "details": parsed,
        }
