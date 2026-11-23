"""
Bộ kiểm tra an toàn thuốc theo kiến trúc Hybrid 3 lớp:
- Lớp 1: PaddleOCR đọc tên/hàm lượng/HSD + đối chiếu hồ sơ dị ứng & đơn thuốc.
- Lớp 2: ML phân loại hình ảnh bao bì/vỉ thuốc quen thuộc (`models/medicine_box_classifier.pth`).
- Lớp 3: Fallback sang External Vision API qua cấu hình `.env` khi độ tin cậy local thấp.

Nguyên tắc an toàn:
- Kiểm tra hạn dùng theo ĐẦY ĐỦ ngày/tháng/năm (không chỉ so sánh năm).
- Nếu không đọc được hạn dùng hoặc độ tin cậy OCR thấp -> trả `NEEDS_VERIFICATION`, KHÔNG tự kết luận `SAFE`.
"""

from __future__ import annotations

import base64
import calendar
import hashlib
import json
import os
import re
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import requests
import torch
from dotenv import load_dotenv
from PIL import Image
from torchvision import transforms

from .ocr_engine import MedicineOCREngine, normalize_vi_ascii, prepare_image_bgr
from .train_medicine_classifier import NORM_MEAN, NORM_STD, build_medicine_model
from .vaipe_dataset import find_vaipe_match

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_VISUAL_MODEL_PATH = BASE_DIR / "models" / "medicine_box_classifier.pth"
DEFAULT_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your_vision_api_key_here",
    "changeme",
    "placeholder",
}


def _is_valid_api_key(key: str) -> bool:
    cleaned = key.strip()
    if not cleaned:
        return False
    lowered = cleaned.lower()
    if lowered in _PLACEHOLDER_KEYS or lowered.startswith("your_"):
        return False
    return True


def _redact_secret(text: str, secret: Optional[str]) -> str:
    if not text:
        return ""
    redacted = str(text)
    if secret and len(secret) >= 4:
        redacted = redacted.replace(secret, "***REDACTED***")
    redacted = re.sub(r"([?&]key=)[^&\s]+", r"\1***REDACTED***", redacted)
    return redacted


def _image_to_jpeg_base64(image: Any) -> Optional[str]:
    bgr = prepare_image_bgr(image, max_side=800)
    if bgr is None:
        return None
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _extract_json_payload(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


class MedicineSafetyChecker:
    def __init__(
        self,
        profile_path: str,
        visual_model_path: Optional[str] = None,
        external_api_enabled: Optional[bool] = None,
        gemini_model: Optional[str] = None,
    ):
        load_dotenv(override=False)
        self.profile_path = Path(profile_path)
        self.profile_data = self._load_profile()
        self.ocr_engine = MedicineOCREngine()
        self.visual_model_path = Path(visual_model_path) if visual_model_path else DEFAULT_VISUAL_MODEL_PATH
        self._explicit_visual_model = visual_model_path is not None
        self.gemini_model = str(gemini_model or os.getenv("GEMINI_MODEL") or "gemini-2.0-flash").strip()

        if external_api_enabled is not None:
            self.external_api_enabled = bool(external_api_enabled)
        else:
            self.external_api_enabled = os.getenv("VISION_FALLBACK_ENABLED", "false").strip().lower() in (
                "1",
                "true",
                "yes",
            )

        self._visual_model: Optional[torch.nn.Module] = None
        self._visual_classes: List[str] = []
        self._visual_transform: Any = None
        self._visual_load_attempted = False
        self._eval_cache: Dict[str, Dict[str, Any]] = {}

    def _hash_frame(self, image: Any) -> Optional[str]:
        try:
            arr = prepare_image_bgr(image, max_side=256)
            if arr is None:
                return None
            return hashlib.md5(arr.tobytes()).hexdigest()
        except Exception:
            return None

    def _load_profile(self) -> Dict[str, Any]:
        if not self.profile_path.exists():
            return {}
        return json.loads(self.profile_path.read_text(encoding="utf-8"))

    def _ensure_visual_model(self) -> Optional[torch.nn.Module]:
        if self._visual_load_attempted:
            return self._visual_model
        self._visual_load_attempted = True
        if not self.visual_model_path.exists():
            return None
        try:
            ckpt = torch.load(str(self.visual_model_path), map_location="cpu", weights_only=False)
            class_names = list(ckpt["class_names"])
            arch = str(ckpt.get("arch", "mobile_lite_dw"))
            input_size = tuple(ckpt.get("input_size", [128, 128]))
            norm_mean = ckpt.get("norm_mean", NORM_MEAN)
            norm_std = ckpt.get("norm_std", NORM_STD)

            model = build_medicine_model(arch=arch, num_classes=len(class_names))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            self._visual_model = model
            self._visual_classes = class_names
            self._visual_transform = transforms.Compose(
                [
                    transforms.Resize((int(input_size[0]), int(input_size[1]))),
                    transforms.ToTensor(),
                    transforms.Normalize(norm_mean, norm_std),
                ]
            )
        except Exception:
            self._visual_model = None
            self._visual_classes = []
            self._visual_transform = None
        return self._visual_model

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
        """Lớp 2: Dự đoán loại hộp/vỉ thuốc bằng mô hình PyTorch local."""
        if image is None:
            return {"predicted_name": None, "confidence": 0.0}

        bgr = prepare_image_bgr(image, max_side=512)
        if bgr is None or float(np.std(bgr)) < 2.0:
            return {"predicted_name": None, "confidence": 0.0}

        model = self._ensure_visual_model()
        if model is None or self._visual_transform is None or not self._visual_classes:
            return {"predicted_name": None, "confidence": 0.0}

        try:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb, mode="RGB")
            tensor = self._visual_transform(pil_img).unsqueeze(0)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=1)[0]
                conf, idx = torch.max(probs, dim=0)

            c_val = float(conf.item())
            min_thresh = min(0.35, 1.0 / max(1, len(self._visual_classes)) + 0.1) if len(self._visual_classes) > 2 else 0.0
            if c_val < min_thresh:
                return {"predicted_name": None, "confidence": 0.0}

            return {
                "predicted_name": self._visual_classes[int(idx.item())],
                "confidence": round(c_val, 4),
            }
        except Exception:
            return {"predicted_name": None, "confidence": 0.0}

    def fallback_external_vision_api(self, image: Any) -> Dict[str, Any]:
        """Lớp 3: Gọi External Vision API qua biến môi trường .env khi OCR + ML local không đủ độ tin cậy."""
        if not self.external_api_enabled:
            return {"predicted_name": None, "confidence": 0.0, "source": "disabled"}

        provider = os.getenv("VISION_API_PROVIDER", "disabled").strip().lower()
        if provider in ("", "disabled", "none"):
            return {"predicted_name": None, "confidence": 0.0, "source": "disabled"}

        if provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            api_url = os.getenv("VISION_API_URL", DEFAULT_GEMINI_URL).strip() or DEFAULT_GEMINI_URL
            if "gemini-2.0-flash" in api_url and self.gemini_model and self.gemini_model != "gemini-2.0-flash":
                api_url = api_url.replace("gemini-2.0-flash", self.gemini_model)
        elif provider == "openai_compatible":
            api_key = os.getenv("VISION_API_KEY", "").strip()
            api_url = os.getenv("VISION_API_URL", "").strip()
        else:
            return {"predicted_name": None, "confidence": 0.0, "source": "unconfigured"}

        if not _is_valid_api_key(api_key) or not api_url:
            return {"predicted_name": None, "confidence": 0.0, "source": "unconfigured"}

        # Loại bỏ query key nếu URL cấu hình sai chuẩn để tránh lộ key trong URL
        api_url = re.sub(r"([?&])key=[^&]*", "", api_url)
        api_url = re.sub(r"\?&", "?", api_url)
        api_url = re.sub(r"&&+", "&", api_url)
        api_url = api_url.rstrip("?&")

        b64_jpeg = _image_to_jpeg_base64(image)
        if b64_jpeg is None:
            return {"predicted_name": None, "confidence": 0.0, "source": "invalid_image"}

        prompt_text = (
            "Read this medicine package image and return ONLY valid JSON with keys: "
            '{"medicine_name": string|null, "dosage": string|null, '
            '"expiry_date": "DD/MM/YYYY or MM/YYYY or null", "confidence": float 0..1}.'
        )

        try:
            if provider == "gemini":
                headers = {"x-goog-api-key": api_key, "Content-Type": "application/json"}
                payload = {
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt_text},
                                {"inline_data": {"mime_type": "image/jpeg", "data": b64_jpeg}},
                            ]
                        }
                    ]
                }
            else:
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                payload = {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt_text},
                                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_jpeg}"}},
                            ],
                        }
                    ],
                    "temperature": 0.0,
                }

            resp = requests.post(api_url, headers=headers, json=payload, timeout=8.0)
            resp.raise_for_status()
            body = resp.json()

            extracted_text = ""
            if isinstance(body, dict) and "candidates" in body:
                parts = body["candidates"][0]["content"]["parts"]
                extracted_text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
            elif isinstance(body, dict) and "choices" in body:
                extracted_text = str(body["choices"][0]["message"]["content"])
            elif isinstance(body, dict):
                extracted_text = json.dumps(body)

            data = _extract_json_payload(extracted_text)
            pred_name = data.get("medicine_name") or data.get("predicted_name")
            if not pred_name or not str(pred_name).strip():
                return {"predicted_name": None, "confidence": 0.0, "source": "external_api_error"}

            try:
                conf = float(data.get("confidence", 0.85))
            except (TypeError, ValueError):
                conf = 0.85
            conf = max(0.0, min(1.0, conf))

            return {
                "predicted_name": str(pred_name).strip(),
                "confidence": round(conf, 4),
                "expiry_date": data.get("expiry_date"),
                "dosage": data.get("dosage"),
                "source": f"external_api:{provider}",
            }
        except Exception as exc:
            _ = _redact_secret(str(exc), api_key)
            return {"predicted_name": None, "confidence": 0.0, "source": "external_api_error"}

    def evaluate_medicine(
        self,
        raw_lines: Optional[List[str]] = None,
        image: Any = None,
        ocr_confidence: float = 1.0,
        today: Optional[date] = None,
    ) -> Dict[str, Any]:
        """Hợp nhất kết quả 3 lớp và đối chiếu an toàn (Dị ứng -> Hạn dùng -> Xác minh OCR -> Đơn thuốc)."""
        check_date = today or date.today()
        img_hash = None
        if raw_lines is None and image is not None:
            img_hash = self._hash_frame(image)
            if img_hash and img_hash in self._eval_cache:
                return json.loads(json.dumps(self._eval_cache[img_hash]))

            ocr_res = self.ocr_engine.extract_text_from_image(image)
            raw_lines = ocr_res.get("lines", [])
            ocr_confidence = float(ocr_res.get("avg_confidence", 0.0))

        parsed = self.ocr_engine.parse_raw_text(raw_lines or [])
        source = "paddle_ocr"
        effective_confidence = float(ocr_confidence)

        if not parsed["detected_name"] or ocr_confidence < 0.65:
            # Ưu tiên Lớp 2: Mô hình thị giác local nhận diện bao bì hộp/vỉ thuốc trước
            visual_res = self.predict_box_visual_ml(image)
            if visual_res.get("predicted_name") and float(visual_res.get("confidence", 0.0)) >= 0.60:
                parsed["detected_name"] = visual_res["predicted_name"]
                parsed["visual_confidence"] = visual_res["confidence"]
                source = "local_visual_ml"
                effective_confidence = max(effective_confidence, float(visual_res["confidence"]))
            elif self.external_api_enabled:
                # Lớp 3: Fallback sang External Vision API khi Lớp 2 không khớp hoặc không đủ tin cậy
                api_res = self.fallback_external_vision_api(image)
                if api_res and api_res.get("predicted_name"):
                    parsed["detected_name"] = api_res["predicted_name"]
                    parsed["api_confidence"] = api_res.get("confidence", 0.0)
                    if api_res.get("expiry_date"):
                        parsed["expiry_date"] = api_res["expiry_date"]
                    if api_res.get("dosage"):
                        parsed["dosage"] = api_res["dosage"]
                    effective_confidence = max(effective_confidence, float(api_res.get("confidence", 0.0)))
                    source = api_res["source"]
                elif api_res and api_res.get("source") == "external_api_error":
                    source = "external_api_error"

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
        allergies = [normalize_vi_ascii(a) for a in user_info.get("allergies", []) if str(a).strip()]
        current_meds = user_info.get("current_medications", [])
        med_norm = normalize_vi_ascii(med_name)

        # Đối chiếu taxonomy VAIPE để nhận diện hoạt chất & biệt dược chuẩn Việt Nam
        vaipe_match = find_vaipe_match(med_name)
        if not vaipe_match and raw_lines:
            for line in raw_lines:
                vm = find_vaipe_match(line)
                if vm:
                    vaipe_match = vm
                    break

        aliases = [med_norm]
        if vaipe_match:
            _, v_info = vaipe_match
            if v_info.get("display_name"):
                med_name = v_info.get("display_name")
            disp = normalize_vi_ascii(v_info.get("display_name", ""))
            act = normalize_vi_ascii(v_info.get("active_ingredient", ""))
            if disp and disp not in aliases:
                aliases.append(disp)
            if act and act not in aliases:
                aliases.append(act)
            for b in v_info.get("brand_names", []):
                bn = normalize_vi_ascii(b)
                if bn and bn not in aliases:
                    aliases.append(bn)

        # 1. Kiểm tra dị ứng (luôn ưu tiên cao nhất trong phân cấp an toàn)
        is_allergic = False
        for al in allergies:
            if not al:
                continue
            for alias in aliases:
                if not alias:
                    continue
                if al in alias or alias in al:
                    is_allergic = True
                    break
            if is_allergic:
                break

        if is_allergic:
            res = {
                "status": "DANGER_ALLERGY",
                "source": source,
                "medicine_name": med_name,
                "prescribed": False,
                "voice_prompt": f"Cảnh báo nguy hiểm! Thuốc {med_name} nằm trong danh sách dị ứng. Tuyệt đối không uống!",
                "details": parsed,
            }
            if img_hash:
                self._eval_cache[img_hash] = res
            return res

        # 2. Kiểm tra hạn sử dụng theo ngày/tháng/năm đầy đủ
        expiry_str = parsed.get("expiry_date")
        exp_date = self.parse_expiry_date(expiry_str)
        if exp_date is not None and exp_date < check_date:
            res = {
                "status": "EXPIRED",
                "source": source,
                "medicine_name": med_name,
                "prescribed": False,
                "voice_prompt": f"Cảnh báo! Thuốc {med_name} đã hết hạn ({expiry_str}). Không được sử dụng.",
                "details": parsed,
            }
            if img_hash:
                self._eval_cache[img_hash] = res
            return res

        # 3. Nếu không đọc được hạn dùng hợp lệ hoặc độ tin cậy thấp -> yêu cầu xác minh, KHÔNG báo SAFE
        if exp_date is None or effective_confidence < 0.65:
            reason = "chưa đọc được hạn sử dụng hợp lệ" if exp_date is None else "độ rõ hình ảnh thấp"
            res = {
                "status": "NEEDS_VERIFICATION",
                "source": source,
                "medicine_name": med_name,
                "prescribed": False,
                "voice_prompt": f"Đã đọc tên {med_name} nhưng {reason}. Vui lòng chụp lại hoặc hỏi người thân xác minh trước khi uống.",
                "details": parsed,
            }
            if img_hash:
                self._eval_cache[img_hash] = res
            return res

        # 4. Đối chiếu đơn thuốc đang dùng (qua tên và danh sách biệt dược VAIPE)
        matched_med = None
        for m in current_meds:
            m_norm = normalize_vi_ascii(m.get("name", ""))
            if not m_norm:
                continue
            if any(m_norm in alias or alias in m_norm for alias in aliases if alias):
                matched_med = m
                break

        if matched_med:
            dosage = matched_med.get("dosage", "theo chỉ định bác sĩ")
            prompt = f"Đã nhận diện {med_name} (HSD {expiry_str}). Thuốc nằm trong đơn. Liều dùng: {dosage}."
        else:
            prompt = f"Đã nhận diện {med_name} (HSD {expiry_str}). Lưu ý: thuốc này không nằm trong đơn thường ngày."

        res = {
            "status": "SAFE" if matched_med else "UNLISTED",
            "source": source,
            "medicine_name": med_name,
            "prescribed": bool(matched_med),
            "voice_prompt": prompt,
            "details": parsed,
        }
        if img_hash:
            self._eval_cache[img_hash] = res
        return res
