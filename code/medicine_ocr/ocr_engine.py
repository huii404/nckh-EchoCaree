"""
Bộ máy OCR trích xuất thông tin hộp/vỉ/đơn thuốc tiếng Việt & tiếng Anh.
Tích hợp PaddleOCR (Apache-2.0, paddleocr==3.7.0) với lazy-load, chuẩn hóa
đầu vào đa định dạng và chuẩn hóa tiếng Việt không dấu / khuyết nguyên âm.
"""

from __future__ import annotations

import os

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def normalize_vi_ascii(text: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt về ASCII thường không dấu, giữ nguyên chữ số."""
    if not text:
        return ""
    cleaned = str(text).replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", cleaned)
    no_marks = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", no_marks).strip().lower()


def prepare_image_bgr(image_input: Any, max_side: int = 960) -> Optional[np.ndarray]:
    """
    Chuẩn hóa nhiều kiểu đầu vào (str, Path, bytes, PIL.Image, np.ndarray)
    về mảng numpy uint8 BGR (HxWx3) hợp lệ cho OpenCV và PaddleOCR.predict().
    """
    if image_input is None:
        return None

    img: Optional[np.ndarray] = None

    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists() or not path.is_file():
            return None
        try:
            raw_bytes = np.fromfile(str(path), dtype=np.uint8)
            if raw_bytes.size == 0:
                return None
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        except Exception:
            return None
    elif isinstance(image_input, (bytes, bytearray, memoryview)):
        raw_bytes = np.frombuffer(bytes(image_input), dtype=np.uint8)
        if raw_bytes.size == 0:
            return None
        img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    elif isinstance(image_input, Image.Image):
        rgb = np.asarray(image_input.convert("RGB"), dtype=np.uint8)
        if rgb.size == 0:
            return None
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    elif isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.size == 0 or arr.ndim not in (2, 3):
            return None
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            max_val = float(np.max(arr)) if arr.size else 0.0
            min_val = float(np.min(arr)) if arr.size else 0.0
            if max_val <= 1.0 and min_val >= 0.0:
                arr = arr * 255.0
            arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
        else:
            arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

        if arr_u8.ndim == 2:
            img = cv2.cvtColor(arr_u8, cv2.COLOR_GRAY2BGR)
        elif arr_u8.shape[2] == 1:
            img = cv2.cvtColor(arr_u8[:, :, 0], cv2.COLOR_GRAY2BGR)
        elif arr_u8.shape[2] == 4:
            img = cv2.cvtColor(arr_u8, cv2.COLOR_BGRA2BGR)
        elif arr_u8.shape[2] == 3:
            img = np.ascontiguousarray(arr_u8)
        else:
            return None
    else:
        return None

    if img is None or img.size == 0 or img.ndim != 3 or img.shape[0] < 2 or img.shape[1] < 2:
        return None

    if max_side > 0:
        h, w = img.shape[:2]
        longest = max(h, w)
        if longest > max_side:
            scale = max_side / float(longest)
            new_w = max(2, int(round(w * scale)))
            new_h = max(2, int(round(h * scale)))
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return np.ascontiguousarray(img)


def parse_paddle_ocr_results(results: Any) -> Tuple[List[str], List[float]]:
    """Trích xuất (lines, scores) từ đầu ra của PaddleOCR.predict()."""
    lines: List[str] = []
    scores: List[float] = []
    if not results:
        return lines, scores

    items = results if isinstance(results, (list, tuple)) else [results]
    for item in items:
        if item is None:
            continue
        if isinstance(item, dict) or hasattr(item, "get"):
            rec_texts = item.get("rec_texts", [])
            rec_scores = item.get("rec_scores", [])
        else:
            rec_texts = getattr(item, "rec_texts", [])
            rec_scores = getattr(item, "rec_scores", [])

        if rec_texts is None:
            rec_texts = []
        if rec_scores is None:
            rec_scores = []

        for idx, raw_text in enumerate(rec_texts):
            text_str = str(raw_text).strip()
            if not text_str:
                continue
            score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
            lines.append(text_str)
            scores.append(score)

    return lines, scores


class MedicineOCREngine:
    """Adapter cho PaddleOCR + bóc tách trường thông tin thuốc."""

    def __init__(
        self,
        lang: str = "vi",
        use_angle_cls: bool = True,
        lazy_load: bool = True,
        enable_paddle: bool = True,
        ocr_backend: str = "auto",
    ):
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self.lazy_load = lazy_load
        self._enable_paddle = enable_paddle
        self.ocr_backend = str(ocr_backend or "auto").strip().lower()
        self.ocr: Any = None
        self._ocr_load_error: Optional[str] = None
        self._vietocr: Any = None
        self._vietocr_load_error: Optional[str] = None

        # Khớp cả dạng đủ dấu, không dấu và khuyết nguyên âm nặng của PP-OCRv6_medium_rec
        self.exp_keywords = [
            r"\bhsd\b",
            r"\bexp\b",
            r"\bexpiry\b",
            r"\bh\s*s\s*d\b",
            r"h[a]?n\s*(?:s[u]?\s*)?d[u]?ng",
            r"(?:ng[a]?y\s*)?h[e]?t\s*h[a]?n",
        ]
        self.daily_intake_patterns = [
            r"(\d+\s*vi[êe]?n\s*/\s*ng[àa]?y)",
            r"(\d+\s*vi[e]?n\s*/\s*ng[a]?y)",
            r"(ng[àa]?y\s+\d+\s+l[ầa]n)",
            r"(ng[a]?y\s+\d+\s+l[a]?n)",
            r"(u[ốo]?ng\s+\d+\s+vi[êe]?n)",
            r"(u[o]?ng\s+\d+\s+vi[e]?n)",
        ]
        self.strength_patterns = [
            r"(\d+(?:[.,]\d+)?\s*(?:mg|g|ml|mcg|iu))\b",
            r"(?<!x\s)(?<!vỉ\s)(?<!hộp\s)(\d+\s*vi[êe]?n)\b",
        ]
        self._skip_name_keywords = (
            "hsd",
            "exp",
            "expiry",
            "nsx",
            "mfg",
            "so lo",
            "han dung",
            "han su dung",
            "hn s dng",
            "ngay het han",
            "ngy ht hn",
            "ngay sx",
        )

        if not self.lazy_load and self._enable_paddle:
            self._ensure_ocr()

    def _ensure_ocr(self) -> Any:
        if self.ocr is not None:
            return self.ocr
        if not self._enable_paddle:
            return None
        try:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import PaddleOCR

            self.ocr = PaddleOCR(
                lang=self.lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=self.use_angle_cls,
                enable_mkldnn=False,
            )
            self._ocr_load_error = None
        except Exception as exc:
            self.ocr = None
            self._ocr_load_error = str(exc)
        return self.ocr

    def extract_text_from_image(self, image_path_or_array: Any) -> Dict[str, Any]:
        """Chạy OCR trên ảnh hộp/đơn thuốc, trả về danh sách dòng, độ tin cậy và backend đã dùng."""
        backend_name = "disabled" if not self._enable_paddle else (self.ocr_backend if self.ocr_backend != "auto" else "paddle")
        if not self._enable_paddle:
            return {"lines": [], "avg_confidence": 0.0, "scores": [], "raw_text": "", "backend_used": "disabled"}

        img = prepare_image_bgr(image_path_or_array, max_side=960)
        if img is None:
            return {"lines": [], "avg_confidence": 0.0, "scores": [], "raw_text": "", "backend_used": backend_name}

        # Tránh gọi OCR vô ích trên ảnh đồng nhất hoàn toàn (ví dụ ảnh trắng tinh)
        if float(np.std(img)) < 1.5:
            return {"lines": [], "avg_confidence": 0.0, "scores": [], "raw_text": "", "backend_used": backend_name}

        # Kiểm tra cấu hình VietOCR nếu yêu cầu hoặc chế độ auto
        use_vietocr = False
        if self.ocr_backend in ("auto", "vietocr"):
            vietocr_cfg_path = os.getenv("VIETOCR_CONFIG_PATH")
            if vietocr_cfg_path and not Path(vietocr_cfg_path).exists():
                use_vietocr = False
            else:
                try:
                    import vietocr
                    if vietocr is not None:
                        use_vietocr = True
                except Exception:
                    use_vietocr = False

        if self.ocr is None and self._enable_paddle:
            self._ensure_ocr()
        if self.ocr is None:
            return {"lines": [], "avg_confidence": 0.0, "scores": [], "raw_text": "", "backend_used": backend_name}

        try:
            results = self.ocr.predict(img)
        except Exception as exc:
            self._ocr_load_error = str(exc)
            return {
                "lines": [],
                "avg_confidence": 0.0,
                "scores": [],
                "raw_text": "",
                "backend_used": backend_name,
                "error": str(exc),
            }

        lines, scores = parse_paddle_ocr_results(results)
        avg_conf = round(float(sum(scores) / len(scores)), 4) if scores else 0.0
        # Chỉ báo đúng backend thực sự đang chạy inference (PaddleOCR)
        used = "paddle" if "paddle" in backend_name.lower() or self.ocr_backend in ("auto", "paddle", "vietocr") else self.ocr_backend
        raw_text = "\n".join(lines) if lines else ""
        return {
            "lines": lines,
            "avg_confidence": avg_conf,
            "scores": [round(float(s), 4) for s in scores],
            "raw_text": raw_text,
            "backend_used": used,
        }

    def parse_raw_text(self, raw_lines: List[str]) -> Dict[str, Any]:
        """Bóc tách tên thuốc, hàm lượng/liều dùng, hạn sử dụng từ text OCR."""
        clean_lines = [str(line) for line in (raw_lines or []) if str(line).strip()]
        full_text = " ".join(clean_lines)
        result: Dict[str, Any] = {
            "raw_text": full_text,
            "detected_name": None,
            "dosage": None,
            "expiry_date": None,
            "is_valid_format": False,
        }
        if not clean_lines:
            return result

        # Regex chặt: khớp DD/MM/YYYY, DD/MM/YY hoặc MM/YYYY, MM/YY với biên từ rõ ràng
        date_pattern = (
            r"\b(?:(?:0?[1-9]|[12][0-9]|3[01])[/.-](?:0?[1-9]|1[0-2])[/.-](?:20\d{2}|\d{2})"
            r"|(?:0?[1-9]|1[0-2])[/.-](?:20\d{2}|\d{2}))\b"
        )
        for idx, line in enumerate(clean_lines):
            norm_line = normalize_vi_ascii(line)
            if any(re.search(kw, norm_line) for kw in self.exp_keywords):
                match = re.search(date_pattern, line)
                if not match and idx + 1 < len(clean_lines):
                    match = re.search(date_pattern, clean_lines[idx + 1])
                if match:
                    result["expiry_date"] = match.group(0).strip()
                    break

        # 1. Tìm liều dùng theo chỉ định hàng ngày (viên/ngày, ngày x lần, uống x viên)
        for line in clean_lines:
            for pattern in self.daily_intake_patterns:
                m = re.search(pattern, line, re.IGNORECASE)
                if m:
                    result["dosage"] = m.group(0).strip()
                    break
            if result["dosage"]:
                break

        # 2. Nếu chưa có, tìm hàm lượng (mg, ml, g) hoặc số viên (bỏ qua số lượng đóng gói hộp/vỉ)
        if not result["dosage"]:
            for line in clean_lines:
                if re.search(r"\b(?:h[oộ]p|v[iỉ]|x\s*\d+)\b", line, re.IGNORECASE):
                    m_str = re.search(r"(\d+(?:[.,]\d+)?\s*(?:mg|g|ml|mcg|iu))\b", line, re.IGNORECASE)
                    if m_str:
                        result["dosage"] = m_str.group(0).strip()
                        break
                    continue
                for pattern in self.strength_patterns:
                    m = re.search(pattern, line, re.IGNORECASE)
                    if m:
                        result["dosage"] = m.group(0).strip()
                        break
                if result["dosage"]:
                    break

        # 3. Fallback tìm trên toàn bộ văn bản nếu chưa trích xuất được
        if not result["dosage"]:
            norm_full = normalize_vi_ascii(full_text)
            for pattern in self.daily_intake_patterns + self.strength_patterns:
                m = re.search(pattern, full_text, re.IGNORECASE)
                if m:
                    result["dosage"] = m.group(0).strip()
                    break
                m_norm = re.search(pattern, norm_full, re.IGNORECASE)
                if m_norm:
                    result["dosage"] = m_norm.group(0).strip()
                    break

        for line in clean_lines:
            clean = line.strip()
            if not (3 <= len(clean) <= 40):
                continue
            norm_clean = normalize_vi_ascii(clean)
            if not norm_clean:
                continue
            if any(kw in norm_clean for kw in self._skip_name_keywords):
                continue
            if any(re.search(kw, norm_clean) for kw in self.exp_keywords):
                continue
            if re.fullmatch(date_pattern, clean):
                continue
            if re.fullmatch(r"\d+(?:[.,]\d+)?\s*(?:mg|g|ml|mcg|iu)", norm_clean):
                continue
            result["detected_name"] = clean
            break

        result["is_valid_format"] = bool(result["detected_name"])
        return result
