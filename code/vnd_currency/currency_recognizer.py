"""
Nhận diện mệnh giá tiền polymer Việt Nam (10.000 - 500.000 VNĐ):
- Thị giác: MobileNetV3-Small (GroupNorm) phân loại hình ảnh tờ tiền.
- Kiểm chứng chéo: PaddleOCR (chế độ nhanh) đọc chữ số mệnh giá (`10.000`..`500.000`).
- Quy tắc an toàn: từ chối khi ảnh trống/lỗi, độ tin cậy thấp hoặc xung đột CNN vs OCR.
"""

from __future__ import annotations

import hashlib
import json
import os

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from medicine_ocr.ocr_engine import parse_paddle_ocr_results, prepare_image_bgr
from medicine_ocr.train_medicine_classifier import NORM_MEAN, NORM_STD
from .train_currency import DEFAULT_MODEL_PATH, build_currency_model

VALID_VND_DENOMINATIONS = {1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000}
_DENOM_DIGIT_PATTERN = re.compile(r"(?<!\d)(500|200|100|50|20|10|5|2|1)[.,\s]?000(?!\d)")


def format_vnd(amount: int) -> str:
    return f"{int(amount):,}".replace(",", ".")


def parse_vnd_digits_from_lines(lines: List[str], scores: Optional[List[float]] = None) -> Tuple[Optional[int], float]:
    """Trích xuất mệnh giá VNĐ hợp lệ từ danh sách dòng text OCR."""
    best_denom: Optional[int] = None
    best_score = 0.0
    for idx, line in enumerate(lines or []):
        line_score = float(scores[idx]) if scores and idx < len(scores) else 0.90
        for match in _DENOM_DIGIT_PATTERN.finditer(str(line)):
            candidate = int(match.group(1)) * 1000
            if candidate in VALID_VND_DENOMINATIONS:
                if best_denom is None or line_score > best_score:
                    best_denom = candidate
                    best_score = line_score
    return best_denom, round(best_score, 4)


class VNDCurrencyRecognizer:
    """Bộ nhận diện mệnh giá tiền VNĐ kết hợp CNN thị giác + kiểm chứng chữ số OCR."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        ocr_engine: Any = None,
        confidence_threshold: float = 0.65,
        enable_ocr: bool = True,
    ):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.confidence_threshold = float(confidence_threshold)
        self.enable_ocr = bool(enable_ocr)

        if ocr_engine is not None:
            self._ocr_engine = ocr_engine
        elif self.enable_ocr:
            from medicine_ocr.ocr_engine import MedicineOCREngine
            self._ocr_engine = MedicineOCREngine(ocr_backend="auto")
        else:
            self._ocr_engine = None
        self.ocr_engine = self._ocr_engine

        self._model: Optional[torch.nn.Module] = None
        self._class_names: List[str] = []
        self._transform: Any = None
        self._load_attempted = False
        self._paddle_ocr: Any = None
        self._ocr_load_attempted = False
        self._predict_cache: Dict[str, Dict[str, Any]] = {}

    def _hash_frame(self, bgr: np.ndarray) -> Optional[str]:
        try:
            arr = cv2.resize(bgr, (128, 64))
            return hashlib.md5(arr.tobytes()).hexdigest()
        except Exception:
            return None

    def _ensure_model(self) -> Optional[torch.nn.Module]:
        if self._load_attempted:
            return self._model
        self._load_attempted = True
        if not self.model_path.exists():
            return None
        try:
            ckpt = torch.load(str(self.model_path), map_location="cpu", weights_only=False)
            class_names = [str(c) for c in ckpt["class_names"]]
            arch = str(ckpt.get("arch", "mobilenet_v3_small_gn"))
            input_size = tuple(ckpt.get("input_size", [112, 224]))
            norm_mean = ckpt.get("norm_mean", NORM_MEAN)
            norm_std = ckpt.get("norm_std", NORM_STD)

            model = build_currency_model(arch=arch, num_classes=len(class_names))
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            self._model = model
            self._class_names = class_names
            self._transform = transforms.Compose(
                [
                    transforms.Resize((int(input_size[0]), int(input_size[1]))),
                    transforms.ToTensor(),
                    transforms.Normalize(norm_mean, norm_std),
                ]
            )
        except Exception:
            self._model = None
            self._class_names = []
            self._transform = None
        return self._model

    def _ensure_paddle_ocr(self) -> Any:
        if self.ocr_engine is not None:
            return self.ocr_engine
        if not self.enable_ocr:
            return None
        if self._ocr_load_attempted:
            return self._paddle_ocr
        self._ocr_load_attempted = True
        try:
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import PaddleOCR

            self._paddle_ocr = PaddleOCR(
                lang="vi",
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False,
            )
        except Exception:
            self._paddle_ocr = None
        return self._paddle_ocr

    def _run_ocr_digits(self, bgr: np.ndarray) -> Tuple[Optional[int], float]:
        if not self.enable_ocr:
            return None, 0.0

        ocr_img = prepare_image_bgr(bgr, max_side=480)
        if ocr_img is None:
            return None, 0.0

        engine = self._ocr_engine or self.ocr_engine
        if engine is None:
            engine = self._ensure_paddle_ocr()
        if engine is None:
            return None, 0.0

        lines: List[str] = []
        scores: List[float] = []
        try:
            if hasattr(engine, "extract_text_from_image"):
                res = engine.extract_text_from_image(ocr_img)
                lines = list(res.get("lines", []))
                raw_scores = res.get("scores")
                if raw_scores is not None:
                    scores = [float(s) for s in raw_scores]
                else:
                    avg = float(res.get("avg_confidence", 0.0))
                    scores = [avg] * len(lines)
            elif hasattr(engine, "predict"):
                res = engine.predict(ocr_img)
                lines, scores = parse_paddle_ocr_results(res)
        except Exception:
            return None, 0.0

        return parse_vnd_digits_from_lines(lines, scores)

    def predict_fast_visual(self, bgr: np.ndarray) -> Tuple[Optional[int], float, float]:
        """Chạy nhanh CNN (~3ms) không gọi OCR để sàng lọc sơ bộ xem vùng ảnh có giống tờ tiền không."""
        if bgr is None or bgr.size == 0 or float(np.std(bgr)) < 2.0:
            return None, 0.0, 0.0
        model = self._ensure_model()
        if model is None or self._transform is None or not self._class_names:
            return None, 0.0, 0.0
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tensor = self._transform(Image.fromarray(rgb, mode="RGB")).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
            top2_vals, top2_idxs = torch.topk(probs, k=min(2, len(self._class_names)))
            conf = float(top2_vals[0].item())
            margin = conf - (float(top2_vals[1].item()) if len(top2_vals) > 1 else 0.0)
            denom = int(self._class_names[int(top2_idxs[0].item())])
        return denom, conf, margin

    def predict(self, image: Any) -> Dict[str, Any]:
        """Nhận diện một tờ tiền VNĐ, kiểm tra chéo chữ số OCR và trả về giọng đọc."""
        t0 = time.perf_counter()
        bgr = prepare_image_bgr(image, max_side=640)
        if bgr is None or float(np.std(bgr)) < 2.0:
            return {
                "denomination_vnd": None,
                "confidence": 0.0,
                "ocr_digits": None,
                "agreement": False,
                "voice_prompt": "Không nhận diện được tờ tiền. Vui lòng giữ camera ổn định và đủ sáng.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        img_hash = self._hash_frame(bgr)
        if img_hash and img_hash in self._predict_cache:
            res = json.loads(json.dumps(self._predict_cache[img_hash]))
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return res

        model = self._ensure_model()
        if model is None or self._transform is None or not self._class_names:
            return {
                "denomination_vnd": None,
                "confidence": 0.0,
                "ocr_digits": None,
                "agreement": False,
                "voice_prompt": "Chưa tải được mô hình nhận diện tiền VNĐ.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb, mode="RGB")
        tensor = self._transform(pil_img).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
            top2_vals, top2_idxs = torch.topk(probs, k=min(2, len(self._class_names)))
            conf_t = top2_vals[0]
            idx_t = top2_idxs[0]
            top2_prob = float(top2_vals[1].item()) if len(top2_vals) > 1 else 0.0

        cnn_denom = int(self._class_names[int(idx_t.item())])
        cnn_conf = float(conf_t.item())
        margin = cnn_conf - top2_prob

        ocr_denom, ocr_conf = self._run_ocr_digits(bgr)

        # Nếu ảnh từ webcam/điện thoại có nền xung quanh làm CNN chưa tự tin (< 0.85) hoặc chưa thấy số,
        # thử crop vùng trung tâm 65% để loại bỏ nền phòng và chạy lại CNN + OCR.
        if (cnn_conf < 0.85 or ocr_denom is None) and bgr.shape[0] >= 120 and bgr.shape[1] >= 120:
            ch, cw = bgr.shape[:2]
            cy1, cy2 = int(ch * 0.175), int(ch * 0.825)
            cx1, cx2 = int(cw * 0.175), int(cw * 0.825)
            center_bgr = bgr[cy1:cy2, cx1:cx2]
            c_rgb = cv2.cvtColor(center_bgr, cv2.COLOR_BGR2RGB)
            c_tensor = self._transform(Image.fromarray(c_rgb, mode="RGB")).unsqueeze(0)
            with torch.no_grad():
                c_probs = torch.softmax(model(c_tensor), dim=1)[0]
                c_top2, c_idx2 = torch.topk(c_probs, k=min(2, len(self._class_names)))
                c_denom = int(self._class_names[int(c_idx2[0].item())])
                c_conf = float(c_top2[0].item())
                c_margin = c_conf - (float(c_top2[1].item()) if len(c_top2) > 1 else 0.0)
            c_ocr_denom, c_ocr_conf = self._run_ocr_digits(center_bgr)
            if ocr_denom is None and c_ocr_denom is not None:
                ocr_denom, ocr_conf = c_ocr_denom, c_ocr_conf
            # Nếu center crop cho kết quả tự tin hơn hoặc khớp với OCR -> ưu tiên center crop
            if (c_ocr_denom == c_denom and c_conf >= 0.50) or (c_conf > cnn_conf and c_margin > margin):
                cnn_denom, cnn_conf, margin = c_denom, c_conf, c_margin

        # 1. Xung đột giữa CNN và chữ số OCR tin cậy cao -> từ chối an toàn
        if ocr_denom is not None and ocr_denom != cnn_denom and ocr_conf >= 0.80:
            return {
                "denomination_vnd": None,
                "confidence": round(cnn_conf, 4),
                "ocr_digits": ocr_denom,
                "agreement": False,
                "voice_prompt": "Hình ảnh và chữ số mệnh giá không khớp, vui lòng quét lại tờ tiền.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 2. Khi bật OCR nhưng không đọc được chữ số mệnh giá nào (dễ xảy ra khi camera quay nhầm mặt người/tường/đồ vật),
        # yêu cầu độ tự tin CNN rất cao (>= 0.90) và khoảng cách top1-top2 rõ rệt (>= 0.40) mới chấp nhận.
        if self.enable_ocr and ocr_denom is None:
            if cnn_conf < 0.90 or margin < 0.40:
                return {
                    "denomination_vnd": None,
                    "confidence": round(cnn_conf, 4),
                    "ocr_digits": None,
                    "agreement": False,
                    "voice_prompt": "Chưa đọc được chữ số mệnh giá trên tờ tiền, vui lòng đưa tờ tiền lại gần và đủ sáng hơn.",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }

        # 3. Độ tin cậy thấp (trừ khi CNN >= 0.50 và OCR đồng thuận rất chắc >= 0.90)
        ocr_confirmed = ocr_denom == cnn_denom and ocr_conf >= 0.90 and cnn_conf >= 0.50
        if cnn_conf < self.confidence_threshold and not ocr_confirmed:
            return {
                "denomination_vnd": None,
                "confidence": round(cnn_conf, 4),
                "ocr_digits": ocr_denom,
                "agreement": False,
                "voice_prompt": "Độ tin cậy thấp, vui lòng đưa tờ tiền lại gần và đủ sáng hơn.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 3. Hợp nhất kết quả
        if ocr_denom == cnn_denom:
            final_conf = min(0.99, 0.5 * cnn_conf + 0.5 * ocr_conf)
            agreement = True
        else:
            final_conf = cnn_conf
            agreement = False

        result = {
            "denomination_vnd": cnn_denom,
            "confidence": round(final_conf, 4),
            "ocr_digits": ocr_denom,
            "agreement": agreement,
            "voice_prompt": f"Tờ tiền {format_vnd(cnn_denom)} đồng.",
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if img_hash:
            if len(self._predict_cache) >= 64:
                self._predict_cache.pop(next(iter(self._predict_cache)))
            self._predict_cache[img_hash] = result
        return result

    def sum_notes(self, images_or_results: List[Any]) -> Dict[str, Any]:
        """Cộng tổng giá trị nhiều tờ tiền (nhận ảnh trực tiếp hoặc dict kết quả từ predict())."""
        results: List[Dict[str, Any]] = []
        denominations: List[int] = []
        rejected_count = 0

        for item in images_or_results or []:
            if isinstance(item, (int, float)):
                val = int(item)
                if val in VALID_VND_DENOMINATIONS:
                    denominations.append(val)
                else:
                    rejected_count += 1
                continue
            elif isinstance(item, dict) and "denomination_vnd" in item:
                res = item
            else:
                res = self.predict(item)
            results.append(res)
            denom = res.get("denomination_vnd")
            if denom is not None and int(denom) in VALID_VND_DENOMINATIONS:
                denominations.append(int(denom))
            else:
                rejected_count += 1

        total_vnd = sum(denominations)
        recognized_count = len(denominations)
        if recognized_count == 0:
            prompt = "Chưa nhận diện được tờ tiền hợp lệ nào. Vui lòng quét lại."
        else:
            prompt = f"Tổng cộng {recognized_count} tờ tiền là {format_vnd(total_vnd)} đồng."
            if rejected_count > 0:
                prompt += f" Có {rejected_count} tờ chưa rõ cần quét lại."

        return {
            "total_vnd": total_vnd,
            "denominations": denominations,
            "recognized_count": recognized_count,
            "rejected_count": rejected_count,
            "results": results,
            "voice_prompt": prompt,
        }
