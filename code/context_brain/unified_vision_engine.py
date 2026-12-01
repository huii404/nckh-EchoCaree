"""
Bộ máy Thị giác AI Hợp nhất (Unified Vision Engine):
1. Người & Vật cản: YOLOv8s Open Images v7 (models/yolov8s-oiv7.pt).
2. Tiền VNĐ: MobileNetV3 (models/vnd_currency_mobilenet.pth) + kiểm tra hình học chống Background Bias.
3. Thuốc & Vỉ thuốc: MedicineSafetyChecker (models/medicine_box_classifier.pth) + BlisterPackDetector.
4. Bộ lọc làm mượt theo thời gian (Temporal Stabilization) & Tìm kiếm đồ vật bằng giọng nói (Pinning + Anchor).
"""

from __future__ import annotations

from collections import deque
import logging
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = REPO_ROOT / "models"
CONFIGS_DIR = REPO_ROOT / "configs"

YOLO_MODEL_PATH = MODELS_DIR / "yolov8s-oiv7.pt"
CURRENCY_YOLO_PATH = MODELS_DIR / "vnd_currency_yolo.pt"
CURRENCY_MODEL_PATH = MODELS_DIR / "vnd_currency_mobilenet.pth"
MEDICINE_MODEL_PATH = MODELS_DIR / "medicine_box_classifier.pth"

# Temporal obstacle association settings. At the phone worker's 0.20 s cadence,
# two hits confirm a normal obstacle in about 0.20 s; danger alerts bypass this.
OBSTACLE_MATCH_IOU = 0.30
OBSTACLE_CONFIRM_HITS = 2
OBSTACLE_CONFIRM_WINDOW_S = 0.40
OBSTACLE_TRACK_MAX_AGE_S = 0.35
OBSTACLE_BBOX_OLD_WEIGHT = 0.35
DETECTION_CONFIRM_WINDOW_S = 0.60
DETECTION_MATCH_IOU = 0.30
DETECTION_HOLD_MAX_AGE_S = 0.50

DENOM_STR_MAP: Dict[str, int] = {
    "1k": 1000,
    "2k": 2000,
    "5k": 5000,
    "10k": 10000,
    "20k": 20000,
    "50k": 50000,
    "100k": 100000,
    "200k": 200000,
    "500k": 500000,
    "1000": 1000,
    "2000": 2000,
    "5000": 5000,
    "10000": 10000,
    "20000": 20000,
    "50000": 50000,
    "100000": 100000,
    "200000": 200000,
    "500000": 500000,
}

logger = logging.getLogger(__name__)

LABEL_VI: Dict[str, str] = {
    "person": "Người",
    "man": "Người (Nam)",
    "woman": "Người (Nữ)",
    "boy": "Cậu bé",
    "girl": "Cô bé",
    "human face": "Khuôn mặt",
    "human head": "Đầu người",
    "human hand": "Bàn tay",
    "human arm": "Cánh tay",
    "chair": "Ghế ngồi",
    "table": "Bàn",
    "coffee table": "Bàn trà",
    "dining table": "Bàn ăn",
    "kitchen & dining room table": "Bàn ăn",
    "desk": "Bàn làm việc",
    "door": "Cửa đi",
    "stairs": "Cầu thang (Nguy hiểm)",
    "bottle": "Chai/Lọ",
    "cup": "Cốc/Ly nước",
    "mug": "Cốc/Ly nước",
    "box": "Hộp",
    "cell phone": "Điện thoại",
    "mobile phone": "Điện thoại",
    "telephone": "Điện thoại",
    "backpack": "Ba lô",
    "handbag": "Túi xách",
    "laptop": "Laptop (Máy tính)",
    "computer keyboard": "Bàn phím máy tính",
    "computer mouse": "Chuột máy tính",
    "pen": "Cây bút",
    "pencil": "Bút chì",
    "office supplies": "Văn phòng phẩm",
    "television": "Tivi",
    "computer monitor": "Màn hình máy tính",
    "bed": "Giường",
    "pillow": "Gối",
    "cushion": "Gối tựa",
    "couch": "Ghế sofa",
    "sofa": "Ghế sofa",
    "sofa bed": "Ghế giường",
    "bedding": "Chăn ga gối",
    "blanket": "Chăn",
    "curtain": "Rèm cửa",
    "window": "Cửa sổ",
    "cabinetry": "Tủ",
    "closet": "Tủ quần áo",
    "wardrobe": "Tủ quần áo",
    "shelf": "Kệ",
    "bookcase": "Kệ sách",
    "chest of drawers": "Tủ ngăn kéo",
    "nightstand": "Tủ đầu giường",
    "mirror": "Gương",
    "lamp": "Đèn",
    "wall clock": "Đồng hồ treo tường",
    "clock": "Đồng hồ",
    "book": "Quyển sách",
    "luggage and bags": "Túi hành lý",
    "suitcase": "Va li",
    "refrigerator": "Tủ lạnh",
    "microwave oven": "Lò vi sóng",
    "sink": "Bồn rửa",
    "toilet": "Bồn cầu",
    "towel": "Khăn",
    "clothing": "Quần áo",
    "shirt": "Áo",
    "pants": "Quần",
    "footwear": "Giày dép",
    "shoe": "Giày",
    "glasses": "Kính mắt",
    "hat": "Mũ",
    "watch": "Đồng hồ đeo tay",
    "houseplant": "Cây cảnh",
    "potted plant": "Chậu cây",
    "flowerpot": "Chậu cây",
    "picture frame": "Khung ảnh",
    "trash can": "Thùng rác",
    "waste container": "Thùng rác",
    "fan": "Quạt",
    "ceiling fan": "Quạt trần",
    "power plugs and sockets": "Ổ cắm điện",
    "headphones": "Tai nghe",
    "tablet computer": "Máy tính bảng",
    "stool": "Ghế đẩu",
    "bench": "Ghế dài",
    "handrail": "Tay vịn",
    "home appliance": "Thiết bị gia dụng",
    "furniture": "Đồ nội thất",
}

_REAL_HEIGHTS_M: Dict[str, float] = {
    "person": 1.65,
    "man": 1.70,
    "woman": 1.60,
    "boy": 1.35,
    "girl": 1.35,
    "door": 2.00,
    "stairs": 1.50,
    "chair": 0.85,
    "table": 0.75,
    "desk": 0.75,
    "coffee table": 0.45,
    "dining table": 0.75,
    "laptop": 0.25,
    "computer monitor": 0.40,
    "television": 0.60,
    "computer keyboard": 0.06,
    "computer mouse": 0.04,
    "cup": 0.12,
    "mug": 0.12,
    "bottle": 0.22,
    "pen": 0.14,
    "pencil": 0.14,
    "cell phone": 0.15,
    "mobile phone": 0.15,
}

_NAV_OBSTACLE_LABELS = (
    "person",
    "man",
    "woman",
    "boy",
    "girl",
    "stairs",
    "door",
    "chair",
    "table",
    "desk",
    "coffee table",
    "dining table",
)


class UnifiedVisionEngine:
    """Bộ tích hợp 3 Model AI: Người/Vật cản, Tiền VNĐ, Thuốc y tế + Voice Search."""

    def __init__(
        self,
        use_gpu: bool = True,
        load_models: bool = True,
        currency_recognizer: Any = None,
        medicine_checker: Any = None,
        blister_detector: Any = None,
        yolo_model: Any = None,
        yolo_currency: Any = None,
    ):
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        self.yolo_model = yolo_model
        self.yolo_currency = yolo_currency
        self.currency_recognizer = currency_recognizer
        self.medicine_checker = medicine_checker
        self.blister_detector = blister_detector

        if load_models:
            if self.yolo_model is None:
                self._init_yolo_model()
            self._init_currency_model()
            if self.medicine_checker is None or self.blister_detector is None:
                self._init_medicine_model()

        self._det_history: Dict[str, deque] = {
            "currency": deque(maxlen=5),
            "medicine": deque(maxlen=5),
        }
        self._last_confirmed: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._obstacle_tracks: Dict[int, Dict[str, Any]] = {}
        self._next_obstacle_track_id = 1

        self._last_search_query: Optional[str] = None
        self._pinned_box: Optional[List[int]] = None
        self._search_anchor: Optional[Dict[str, Any]] = None
        self._search_candidate: Optional[Dict[str, Any]] = None
        self._search_pin_ts: Optional[float] = None
        self._search_session_id: Optional[int] = None

    def _init_yolo_model(self) -> None:
        if not YOLO_MODEL_PATH.exists():
            logger.warning("Không tìm thấy YOLO model: %s", YOLO_MODEL_PATH)
            return
        try:
            from ultralytics import YOLO

            self.yolo_model = YOLO(str(YOLO_MODEL_PATH))
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            self.yolo_model.predict(dummy, verbose=False)
        except Exception as exc:
            logger.warning("Không thể nạp YOLOv8: %s", exc)

    def _init_currency_model(self) -> None:
        if self.yolo_currency is None and CURRENCY_YOLO_PATH.exists():
            try:
                from ultralytics import YOLO

                self.yolo_currency = YOLO(str(CURRENCY_YOLO_PATH))
                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                self.yolo_currency.predict(dummy, verbose=False)
                logger.info("Đã nạp YOLO Currency Model riêng biệt: %s", CURRENCY_YOLO_PATH)
            except Exception as exc:
                logger.warning("Không thể nạp YOLO Currency: %s", exc)

        if self.currency_recognizer is None:
            try:
                from vnd_currency.currency_recognizer import VNDCurrencyRecognizer

                self.currency_recognizer = VNDCurrencyRecognizer(
                    model_path=str(CURRENCY_MODEL_PATH) if CURRENCY_MODEL_PATH.exists() else None,
                    confidence_threshold=0.65,
                    enable_ocr=False,
                )
            except Exception as exc:
                logger.warning("Không thể nạp Model Tiền VNĐ dự phòng: %s", exc)

    def _init_medicine_model(self) -> None:
        try:
            from medicine_ocr.blister_detector import BlisterPackDetector
            from medicine_ocr.medicine_checker import MedicineSafetyChecker

            default_cfg = CONFIGS_DIR / "medical_profile_default.json"
            cfg_path = str(default_cfg) if default_cfg.exists() else None

            if self.blister_detector is None:
                self.blister_detector = BlisterPackDetector(min_pills=4)
            if self.medicine_checker is None:
                self.medicine_checker = MedicineSafetyChecker(
                    profile_path=cfg_path,
                    visual_model_path=str(MEDICINE_MODEL_PATH) if MEDICINE_MODEL_PATH.exists() else None,
                )
        except Exception as exc:
            logger.warning("Không thể nạp Model Thuốc: %s", exc)

    def detect_person_and_obstacles(
        self, frame_bgr: np.ndarray, conf_threshold: float = 0.35
    ) -> List[Dict[str, Any]]:
        """Quét Người & Vật cản bằng YOLOv8s Open Images v7."""
        if self.yolo_model is None or frame_bgr is None or frame_bgr.size == 0:
            return []

        h, w = frame_bgr.shape[:2]
        results = self.yolo_model.predict(
            source=frame_bgr,
            conf=conf_threshold,
            imgsz=352,
            verbose=False,
            device=0 if self.device.type == "cuda" else "cpu",
        )
        if not results:
            return []

        r = results[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return []

        detections: List[Dict[str, Any]] = []
        for box in boxes:
            cls_id = int(box.cls[0].item())
            raw_label = r.names.get(cls_id, f"class_{cls_id}").lower()
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()

            ref_h = _REAL_HEIGHTS_M.get(raw_label, 0.50)
            rel_h = (y2 - y1) / float(max(1, h))
            est_distance_m = round(max(0.3, min(6.0, ref_h / max(0.05, rel_h * 0.93))), 1)

            # Chia khung hình thành 5 vùng để phản hồi hướng ổn định và cụ thể hơn.
            cx = (x1 + x2) / (2.0 * max(1, w))
            if cx < 0.20:
                direction_vi = "ngoài cùng bên trái"
            elif cx < 0.40:
                direction_vi = "bên trái"
            elif cx <= 0.60:
                direction_vi = "ngay phía trước"
            elif cx <= 0.80:
                direction_vi = "bên phải"
            else:
                direction_vi = "ngoài cùng bên phải"

            vi_name = LABEL_VI.get(raw_label, "Vật cản")
            is_human = any(k in raw_label for k in ("person", "man", "woman", "face"))
            is_nav_obstacle = any(k in raw_label for k in _NAV_OBSTACLE_LABELS)
            is_danger = ("stairs" in raw_label) or (is_nav_obstacle and est_distance_m <= 1.2)
            color = "#ef4444" if is_danger else ("#3b82f6" if is_human else "#10b981")

            detections.append(
                {
                    "type": "OBSTACLE",
                    "label": raw_label,
                    "label_vi": vi_name,
                    "confidence": round(conf, 2),
                    "bbox": [x1, y1, x2, y2],
                    "distance_m": est_distance_m,
                    "distance_status": "ESTIMATED_BBOX",
                    "distance_method": "bbox_height_heuristic",
                    "direction": direction_vi,
                    "is_danger": is_danger,
                    "color": color,
                    "is_human": is_human,
                }
            )

        return detections

    def detect_currency(
        self, frame_bgr: np.ndarray, is_forced: bool = False
    ) -> Optional[Dict[str, Any]]:
        """Quét Tiền VNĐ: Ưu tiên mô hình YOLO Currency chuyên biệt, dự phòng bằng đa vùng ROI."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        h, w = frame_bgr.shape[:2]

        # 1. Quét bằng mô hình YOLO Currency chuyên biệt
        if self.yolo_currency is not None:
            try:
                conf_thresh = 0.18 if is_forced else 0.22
                results = self.yolo_currency.predict(
                    source=frame_bgr,
                    conf=conf_thresh,
                    imgsz=384,
                    verbose=False,
                    device=0 if self.device.type == "cuda" else "cpu",
                )
                if results and len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
                    r = results[0]
                    best_cand = None
                    best_conf = 0.0
                    for box in r.boxes:
                        cls_id = int(box.cls[0].item())
                        cls_name = r.names.get(cls_id, "").lower().strip()
                        denom = DENOM_STR_MAP.get(cls_name)
                        conf = float(box.conf[0].item())
                        if denom is not None and conf > best_conf:
                            best_conf = conf
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int).tolist()
                            best_box = [max(0, x1), max(0, y1), min(w, x2), min(h, y2)]
                            dist_m = self._estimate_bbox_distance_m(best_box, h, ref_h_m=0.076)
                            cx = (best_box[0] + best_box[2]) / (2.0 * max(1, w))
                            dir_vi = "bên trái" if cx < 0.35 else ("bên phải" if cx > 0.65 else "ngay phía trước")
                            best_cand = {
                                "type": "CURRENCY",
                                "denomination": denom,
                                "text_vi": f"Tiền {denom:,} VNĐ".replace(",", "."),
                                "confidence": round(conf, 2),
                                "margin": round(conf, 2),
                                "color": "#f59e0b",
                                "bbox": best_box,
                                "distance_m": dist_m,
                                "direction": dir_vi,
                                "quadrant": "center",
                            }
                    if best_cand is not None:
                        return best_cand
            except Exception as exc:
                logger.debug("Lỗi khi chạy YOLO currency: %s", exc)

        # 2. Cơ chế dự phòng: Quét đa vùng ROI + kiểm tra hình học
        if self.currency_recognizer is None:
            return None
        candidates = [
            (
                "center",
                frame_bgr[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)],
                [int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)],
            ),
            ("bottom_left", frame_bgr[int(h * 0.45) : h, 0 : int(w * 0.50)], [0, int(h * 0.45), int(w * 0.50), h]),
            ("bottom_right", frame_bgr[int(h * 0.45) : h, int(w * 0.50) : w], [int(w * 0.50), int(h * 0.45), w, h]),
            ("top_left", frame_bgr[0 : int(h * 0.55), 0 : int(w * 0.50)], [0, 0, int(w * 0.50), int(h * 0.55)]),
            ("top_right", frame_bgr[0 : int(h * 0.55), int(w * 0.50) : w], [int(w * 0.50), 0, w, int(h * 0.55)]),
        ]

        min_conf = 0.55 if is_forced else 0.90
        min_margin = 0.25 if is_forced else 0.60

        best_cand = None
        best_score = 0.0

        for name, crop, bbox in candidates:
            if crop is None or crop.size == 0 or float(np.std(crop)) < 25.0:
                continue

            denom, conf, margin = self.currency_recognizer.predict_fast_visual(crop)
            if denom is None or conf < min_conf or margin < min_margin:
                continue

            score = conf * 0.7 + margin * 0.3
            if score <= best_score:
                continue

            final_bbox = bbox
            valid_geom = is_forced
            try:
                ch, cw = crop.shape[:2]
                cgray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                cedged = cv2.Canny(cgray, 35, 140)
                ckern = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
                cclosed = cv2.morphologyEx(cedged, cv2.MORPH_CLOSE, ckern)
                ccnts, _ = cv2.findContours(cclosed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cc in ccnts:
                    ca = cv2.contourArea(cc)
                    if (cw * ch * 0.05) < ca < (cw * ch * 0.80):
                        cbx, cby, cbw, cbh = cv2.boundingRect(cc)
                        aspect = max(cbw, cbh) / float(max(1, min(cbw, cbh)))
                        rect_ratio = ca / float(max(1, cbw * cbh))
                        if 1.5 <= aspect <= 2.6 and rect_ratio >= 0.62:
                            final_bbox = [bbox[0] + cbx, bbox[1] + cby, bbox[0] + cbx + cbw, bbox[1] + cby + cbh]
                            valid_geom = True
                            break
            except Exception:
                pass

            if not valid_geom:
                continue

            best_score = score
            best_cand = {
                "type": "CURRENCY",
                "denomination": denom,
                "text_vi": f"Tiền {denom:,} VNĐ".replace(",", "."),
                "confidence": round(conf, 2),
                "margin": round(margin, 2),
                "color": "#f59e0b",
                "bbox": final_bbox,
                "quadrant": name,
                "distance_m": self._estimate_bbox_distance_m(final_bbox, h, ref_h_m=0.076),
                "direction": ("bên trái" if (final_bbox[0] + final_bbox[2]) / (2.0 * max(1, w)) < 0.35 else ("bên phải" if (final_bbox[0] + final_bbox[2]) / (2.0 * max(1, w)) > 0.65 else "ngay phía trước")),
            }
            if name == "center" and conf >= 0.85:
                break

        return best_cand

    def detect_medicine(
        self,
        frame_bgr: np.ndarray,
        is_forced: bool = False,
        has_screen_obstacle: bool = False,
        avoid_bboxes: Optional[List[List[int]]] = None,
        candidate_box_rois: Optional[List[List[int]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Quét Vỉ thuốc (BlisterPackDetector + Foil HSV) và Hộp thuốc qua Visual CNN theo ROI."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        h, w = frame_bgr.shape[:2]
        avoid_boxes = avoid_bboxes or []

        def _overlaps_avoid(box: List[int]) -> bool:
            bx1, by1, bx2, by2 = box
            for ax1, ay1, ax2, ay2 in avoid_boxes:
                ix1, iy1 = max(bx1, ax1), max(by1, ay1)
                ix2, iy2 = min(bx2, ax2), min(by2, ay2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    b_area = max(1, (bx2 - bx1) * (by2 - by1))
                    if inter / b_area > 0.25:
                        return True
            return False

        if self.blister_detector:
            blister_boxes = self.blister_detector.find_blister_candidates(frame_bgr)
            if blister_boxes:
                bb = blister_boxes[0]
                bx1, by1, bx2, by2 = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
                cand_box = [bx1, by1, bx2, by2]
                box_area = (bx2 - bx1) * (by2 - by1)
                max_area = (w * h) * (0.65 if is_forced else 0.35)
                if (bx2 - bx1) >= 35 and (by2 - by1) >= 35 and box_area <= max_area and not _overlaps_avoid(cand_box):
                    blister_label = "Vỉ thuốc y tế"
                    blister_conf = 0.92
                    if self.medicine_checker and hasattr(self.medicine_checker, "predict_box_visual_ml"):
                        bcrop = frame_bgr[max(0, by1) : min(h, by2), max(0, bx1) : min(w, bx2)]
                        if bcrop.size > 0:
                            bres = self.medicine_checker.predict_box_visual_ml(bcrop)
                            if bres and bres.get("predicted_name") and bres.get("confidence", 0.0) >= 0.60:
                                blister_label = f"Vỉ thuốc: {bres['predicted_name']}"
                                blister_conf = round(float(bres["confidence"]), 2)
                    return {
                        "type": "MEDICINE_BLISTER",
                        "label_vi": blister_label,
                        "confidence": blister_conf,
                        "color": "#a855f7",
                        "bbox": cand_box,
                    }

        try:
            hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
            m1 = cv2.inRange(hsv, np.array([0, 55, 50]), np.array([14, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([165, 55, 50]), np.array([180, 255, 255]))
            mask_foil = cv2.morphologyEx(m1 | m2, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
            cnts, _ = cv2.findContours(mask_foil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                if (w * h * 0.004) < area < (w * h * 0.20):
                    rx, ry, rbw, rbh = cv2.boundingRect(c)
                    cand_box = [rx, ry, rx + rbw, ry + rbh]
                    if _overlaps_avoid(cand_box):
                        continue
                    aspect = float(max(rbw, rbh)) / max(1, min(rbw, rbh))
                    if aspect < 2.6:
                        rcrop = frame_bgr[ry : ry + rbh, rx : rx + rbw]
                        rgray = cv2.cvtColor(rcrop, cv2.COLOR_BGR2GRAY)
                        _, rth = cv2.threshold(rgray, 175, 255, cv2.THRESH_BINARY)
                        p_cnts, _ = cv2.findContours(rth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        pills = [pc for pc in p_cnts if 15 < cv2.contourArea(pc) < (rbw * rbh * 0.20)]
                        if 4 <= len(pills) <= 24:
                            return {
                                "type": "MEDICINE_BLISTER",
                                "label_vi": f"Vỉ thuốc ({len(pills)} viên)",
                                "confidence": 0.94,
                                "color": "#a855f7",
                                "bbox": cand_box,
                            }
        except Exception:
            pass

        if has_screen_obstacle and not is_forced:
            return None

        if self.medicine_checker and hasattr(self.medicine_checker, "predict_box_visual_ml"):
            rois_to_check = list(candidate_box_rois or [])
            if is_forced and not rois_to_check:
                rois_to_check = [[int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)]]
            min_conf = 0.65 if is_forced else 0.82
            for rx1, ry1, rx2, ry2 in rois_to_check:
                crop = frame_bgr[max(0, ry1) : min(h, ry2), max(0, rx1) : min(w, rx2)]
                if crop.size == 0:
                    continue
                res = self.medicine_checker.predict_box_visual_ml(crop)
                if res and res.get("predicted_name") and res.get("confidence", 0.0) >= min_conf:
                    return {
                        "type": "MEDICINE_BOX",
                        "label_vi": f"Hộp thuốc: {res['predicted_name']}",
                        "confidence": round(res.get("confidence", 0.0), 2),
                        "color": "#ec4899",
                        "bbox": [rx1, ry1, rx2, ry2],
                    }

        return None

    def _stabilize_detection(
        self, candidate: Optional[Dict[str, Any]], tag: str
    ) -> Optional[Dict[str, Any]]:
        """Confirm same candidate/ROI; do not let a different class inherit old votes."""
        now = time.monotonic()
        history = self._det_history[tag]
        while history and now - history[0][0] > DETECTION_CONFIRM_WINDOW_S:
            history.popleft()

        confirmed = self._last_confirmed.get(tag)
        if candidate is None:
            if confirmed and now - confirmed[0] <= DETECTION_HOLD_MAX_AGE_S:
                return confirmed[1]
            self._last_confirmed.pop(tag, None)
            return None

        candidate_key = self._detection_candidate_key(candidate, tag)
        candidate_bbox = candidate.get("bbox")
        history.append((now, candidate_key, candidate_bbox))
        matching_hits = sum(
            1 for _, key, bbox in history
            if key == candidate_key and self._candidate_boxes_match(candidate_bbox, bbox)
        )

        confirmed_is_same = bool(
            confirmed
            and self._detection_candidate_key(confirmed[1], tag) == candidate_key
            and self._candidate_boxes_match(candidate_bbox, confirmed[1].get("bbox"))
        )
        if confirmed and not confirmed_is_same:
            # A changed denomination/name/ROI invalidates the old held result immediately.
            self._last_confirmed.pop(tag, None)

        if matching_hits >= 2 or (confirmed_is_same and now - confirmed[0] <= DETECTION_HOLD_MAX_AGE_S):
            self._last_confirmed[tag] = (now, candidate)
            return candidate
        return None

    @staticmethod
    def _detection_candidate_key(candidate: Dict[str, Any], tag: str) -> Tuple[str, str]:
        kind = str(candidate.get("type") or "").strip().lower()
        if tag == "currency":
            identity = candidate.get("denomination", candidate.get("text_vi", ""))
        elif kind == "medicine_blister":
            identity = kind
        else:
            identity = candidate.get("medicine_name") or candidate.get("label_vi") or candidate.get("label") or kind
        return kind, str(identity).strip().lower()

    def _candidate_boxes_match(self, first: Any, second: Any) -> bool:
        if not isinstance(first, (list, tuple)) or not isinstance(second, (list, tuple)):
            return first is None and second is None
        if len(first) != 4 or len(second) != 4:
            return False
        return self._box_iou([float(v) for v in first], [float(v) for v in second]) >= DETECTION_MATCH_IOU

    def _stabilize_obstacles(
        self, detections: List[Dict[str, Any]], now: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Associate same-class boxes across frames; emit critical hazards immediately."""
        timestamp = time.monotonic() if now is None else float(now)
        self._obstacle_tracks = {
            track_id: track
            for track_id, track in self._obstacle_tracks.items()
            if timestamp - track["last_seen"] <= OBSTACLE_TRACK_MAX_AGE_S
        }

        visible: List[Dict[str, Any]] = []
        for detection in detections:
            if detection.get("is_danger"):
                immediate = dict(detection)
                if isinstance(immediate.get("bbox"), (list, tuple)):
                    immediate["bbox"] = list(immediate["bbox"])
                immediate["temporal_status"] = "IMMEDIATE_DANGER"
                visible.append(immediate)

        unmatched = set(self._obstacle_tracks)
        for detection in detections:
            if detection.get("is_danger"):
                continue
            raw_bbox = detection.get("bbox")
            if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                continue
            bbox = [float(value) for value in raw_bbox]
            label = str(detection.get("label") or "").strip().lower()

            best_id: Optional[int] = None
            best_iou = OBSTACLE_MATCH_IOU
            for track_id in unmatched:
                track = self._obstacle_tracks[track_id]
                if track["label"] != label:
                    continue
                overlap = self._box_iou(track["bbox"], bbox)
                if overlap >= best_iou:
                    best_id, best_iou = track_id, overlap

            if best_id is None:
                best_id = self._next_obstacle_track_id
                self._next_obstacle_track_id += 1
                track = {
                    "track_id": best_id,
                    "label": label,
                    "bbox": bbox,
                    "last_seen": timestamp,
                    "hits": deque(),
                    "confirmed": False,
                    "detection": {},
                }
                self._obstacle_tracks[best_id] = track
            else:
                track = self._obstacle_tracks[best_id]
                unmatched.discard(best_id)
                old_weight = OBSTACLE_BBOX_OLD_WEIGHT
                track["bbox"] = [
                    old_weight * old + (1.0 - old_weight) * current
                    for old, current in zip(track["bbox"], bbox)
                ]
                track["last_seen"] = timestamp

            hits = track["hits"]
            while hits and timestamp - hits[0] > OBSTACLE_CONFIRM_WINDOW_S:
                hits.popleft()
            hits.append(timestamp)
            track["confirmed"] = track["confirmed"] or len(hits) >= OBSTACLE_CONFIRM_HITS
            track["detection"] = dict(detection)

        for track in self._obstacle_tracks.values():
            age = max(0.0, timestamp - track["last_seen"])
            if not track["confirmed"] or age > OBSTACLE_TRACK_MAX_AGE_S:
                continue
            item = dict(track["detection"])
            item["bbox"] = [int(round(value)) for value in track["bbox"]]
            item["temporal_track_id"] = track["track_id"]
            item["stale_age_ms"] = int(round(age * 1000.0))
            item["temporal_status"] = "CONFIRMED" if age == 0 else "HELD"
            visible.append(item)

        return visible

    def process_frame_auto(
        self, frame_bgr: np.ndarray, forced_mode: Optional[str] = None
    ) -> Dict[str, Any]:
        """Xử lý toàn diện 1 khung hình camera (Auto hoặc Forced Mode)."""
        t0 = time.perf_counter()
        f_mode = (forced_mode or "auto").lower()
        result: Dict[str, Any] = {
            "mode": f_mode,
            "boxes": [],
            "primary_announcement": "Lối đi thông thoáng",
            "danger_proximity": False,
            "latency_ms": 0.0,
        }

        if frame_bgr is None or frame_bgr.size == 0:
            return result

        if "curr" in f_mode or "tiền" in f_mode or "money" in f_mode:
            curr = self.detect_currency(frame_bgr, is_forced=True)
            if curr:
                result["boxes"].append(curr)
                result["primary_announcement"] = (
                    f"Phát hiện {curr['text_vi']} (Độ tin cậy {int(curr['confidence'] * 100)}%)"
                )
            else:
                result["primary_announcement"] = "Đang quét tiền... Giữ tờ tiền phẳng trước camera"
        elif "med" in f_mode or "thuốc" in f_mode:
            med = self.detect_medicine(frame_bgr, is_forced=True)
            if med:
                result["boxes"].append(med)
                result["primary_announcement"] = f"Phát hiện {med['label_vi']}"
            else:
                result["primary_announcement"] = "Đang quét thuốc... Giơ vỉ hoặc hộp thuốc trước camera"
        else:
            raw_obstacles = self.detect_person_and_obstacles(frame_bgr)
            obstacles = self._stabilize_obstacles(raw_obstacles)
            result["boxes"].extend(obstacles)
            result["_raw_obstacles"] = raw_obstacles

            has_screen = any(
                k in o.get("label", "") for o in raw_obstacles for k in ("laptop", "monitor", "television")
            )
            avoid_boxes = [
                o["bbox"]
                for o in raw_obstacles
                if any(
                    k in o.get("label", "")
                    for k in ("keyboard", "laptop", "monitor", "mouse", "human face", "human head")
                )
            ]
            box_rois = [
                o["bbox"]
                for o in raw_obstacles
                if any(k in o.get("label", "") for k in ("box", "package", "bottle"))
            ]

            med = self._stabilize_detection(
                self.detect_medicine(
                    frame_bgr,
                    is_forced=False,
                    has_screen_obstacle=has_screen,
                    avoid_bboxes=avoid_boxes,
                    candidate_box_rois=box_rois,
                ),
                "medicine",
            )
            if med:
                result["boxes"].append(med)

            curr = self._stabilize_detection(self.detect_currency(frame_bgr, is_forced=False), "currency")
            if curr:
                result["boxes"].append(curr)

            # Không phụ thuộc thứ tự boxes từ model: chọn mối nguy gần nhất để cảnh báo.
            danger_obstacles = sorted(
                (o for o in obstacles if o.get("is_danger")),
                key=lambda o: float(o.get("distance_m", 6.0)),
            )
            if danger_obstacles:
                d0 = danger_obstacles[0]
                result["danger_proximity"] = True
                result["danger_item"] = {
                    "label_vi": d0.get("label_vi", "Vật cản"),
                    "distance_m": d0.get("distance_m", 0.8),
                    "direction": d0.get("direction", "ngay phía trước"),
                }
                result["primary_announcement"] = (
                    f"CẢNH BÁO: {d0.get('label_vi', 'Vật cản')} {d0.get('direction', 'ngay phía trước')}, khoảng cách ước tính {d0.get('distance_m')} mét!"
                )
            elif curr:
                result["currency_detected"] = curr
                result["primary_announcement"] = f"Phát hiện {curr['text_vi']}, cách {curr.get('distance_m', 0.5)} mét"
            elif med:
                result["primary_announcement"] = f"Phát hiện {med['label_vi']} phía trước"
            else:
                humans = sorted(
                    (o for o in obstacles if o.get("is_human")),
                    key=lambda o: float(o.get("distance_m", 6.0)),
                )
                doors = sorted(
                    (o for o in obstacles if "door" in o.get("label", "")),
                    key=lambda o: float(o.get("distance_m", 6.0)),
                )
                if humans:
                    h0 = humans[0]
                    result["primary_announcement"] = f"Có {h0['label_vi']} phía trước, khoảng cách ước tính {h0['distance_m']}m"
                elif doors:
                    result["primary_announcement"] = f"Có cửa đi phía trước, khoảng cách ước tính {doors[0]['distance_m']}m"
                elif obstacles:
                    o0 = min(obstacles, key=lambda o: float(o.get("distance_m", 6.0)))
                    result["primary_announcement"] = f"Vật cản {o0['label_vi']}, khoảng cách ước tính {o0['distance_m']}m"
                elif raw_obstacles:
                    result["primary_announcement"] = "Đang xác minh vật cản phía trước"

        result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return result

    @staticmethod
    def _box_iou(a: List[int], b: List[int]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / float(area_a + area_b - inter)

    @staticmethod
    def _estimate_bbox_distance_m(bbox: List[int], frame_h: int, ref_h_m: float = 0.50) -> float:
        """Ước lượng khoảng cách Pinhole gần đúng từ chiều cao bbox và chiều cao tham chiếu."""
        if not bbox or len(bbox) < 4:
            return 1.5
        rel_h = max(0.05, (bbox[3] - bbox[1]) / float(max(1, frame_h)) * 0.93)
        return round(max(0.3, min(6.0, ref_h_m / rel_h)), 1)

    def reset_search_state(self) -> None:
        """Đặt lại trạng thái ghim đối tượng và neo mốc tìm kiếm."""
        self._last_search_query = None
        self._pinned_box = None
        self._search_anchor = None
        self._search_candidate = None
        self._search_pin_ts = None
        self._search_session_id = None

    def search_target_object(
        self,
        frame_bgr: np.ndarray,
        target_query: str,
        precomputed_obstacles: Optional[List[Dict[str, Any]]] = None,
        search_session_id: Optional[int] = None,
        camera_heading_deg: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Tìm vật/người bằng truy vấn tiếng Việt, giữ pinning và gợi ý khi mất dấu."""
        t0 = time.perf_counter()
        if search_session_id is not None and search_session_id != self._search_session_id:
            self.reset_search_state()
            self._search_session_id = search_session_id
        q = (target_query or "").lower().strip()
        q = re.sub(
            r"^(?:(?:echo\s*(?:care|ơi)?|trợ\s*lý\s*(?:ơi)?|tìm\s*kiếm|tìm\s*giúp|tìm\s*giùm|tìm\s*cho\s*(?:tôi|mình)|tìm|kiếm\s*giúp|kiếm\s*giùm|kiếm|xem|hỏi|chỉ\s*đường\s*tới|dẫn\s*đường\s*tới|có\s*thấy)\s+|cái\s+|chiếc\s+)+",
            "",
            q,
        ).strip()
        q = re.sub(r"\s+(?:ở\s*đâu(?:\s*rồi)?|đâu\s*rồi|giúp\s*tôi|cho\s*tôi|với|nhé|nha|không)$", "", q).strip()
        display_query = "người" if any(k in q for k in ("người", "person", "people", "human", "man", "woman")) else q

        if q != self._last_search_query:
            self._last_search_query = q
            self._pinned_box = None
            self._search_anchor = None
            self._search_candidate = None
            self._search_pin_ts = None

        now = time.monotonic()
        if self._search_pin_ts is not None and now - self._search_pin_ts > 2.0:
            self._pinned_box = None
            self._search_pin_ts = None
        h, w = frame_bgr.shape[:2]
        found_item = None

        if any(k in q for k in ("tiền", "tờ tiền", "tiền mặt", "money", "vnd")):
            curr = self.detect_currency(frame_bgr, is_forced=True)
            if curr:
                found_item = {
                    "label": "vnd_currency",
                    "label_vi": curr["text_vi"],
                    "bbox": curr["bbox"],
                    "confidence": curr["confidence"],
                    "distance_m": self._estimate_bbox_distance_m(curr["bbox"], h, ref_h_m=0.08),
                }
        elif any(k in q for k in ("thuốc", "vỉ thuốc", "hộp thuốc", "viên thuốc", "vỉ", "med")):
            med = self.detect_medicine(frame_bgr, is_forced=True)
            if med:
                found_item = {
                    "label": "medicine",
                    "label_vi": med["label_vi"],
                    "bbox": med["bbox"],
                    "confidence": med["confidence"],
                    "distance_m": self._estimate_bbox_distance_m(med["bbox"], h, ref_h_m=0.10),
                }

        if not found_item:
            if precomputed_obstacles is not None:
                obstacles = [o for o in precomputed_obstacles if o.get("confidence", 0.0) >= 0.26]
            else:
                obstacles = self.detect_person_and_obstacles(frame_bgr, conf_threshold=0.26)

            keyword_map = [
                (("laptop", "máy tính xách tay", "máy tính"), ["laptop"]),
                (("điện thoại", "phone", "di động", "máy điện thoại"), ["mobile phone", "cell phone", "telephone"]),
                (("màn hình", "tivi", "ti vi", "tv"), ["computer monitor", "tv", "television"]),
                (("chuột",), ["computer mouse", "mouse"]),
                (("bàn phím",), ["computer keyboard", "keyboard"]),
                (("bút", "viết", "cây bút"), ["pen", "pencil", "office supplies"]),
                (("sách", "quyển sách", "cuốn sách", "vở"), ["book"]),
                (("kính", "mắt kính", "kính mắt"), ["glasses", "sunglasses"]),
                (("chìa khóa", "khóa"), ["key", "keys"]),
                (("túi", "ba lô", "balo", "cặp"), ["backpack", "handbag", "bag", "suitcase"]),
                (("chai nước", "bình nước", "chai"), ["bottle", "water bottle"]),
                (("cốc", "ly"), ["cup", "mug", "coffee cup"]),
                (("ghế",), ["chair", "couch", "sofa"]),
                (("giường",), ["bed"]),
                (("bàn",), ["desk", "table", "coffee table", "dining table"]),
                (("cửa",), ["door"]),
                (("người", "person", "people", "human", "man", "woman"), ["person", "man", "woman", "human face"]),
            ]
            target_keywords = [q]
            for keys, mapped in keyword_map:
                if any(k in q for k in keys):
                    target_keywords = mapped
                    break

            matched = [
                obs
                for obs in obstacles
                if any(
                    kw in obs.get("label", "").lower() or kw in obs.get("label_vi", "").lower()
                    for kw in target_keywords
                )
            ]

            if matched:
                if self._pinned_box is not None:
                    associated = [(self._box_iou(self._pinned_box, m["bbox"]), m) for m in matched]
                    overlap, candidate = max(associated, key=lambda item: item[0])
                    # Không âm thầm chuyển ghim sang vật cùng loại khi vật cũ mất dấu.
                    if overlap >= 0.20:
                        found_item = candidate
                else:
                    if "trái" in q:
                        matched.sort(key=lambda x: (x["bbox"][0] + x["bbox"][2]) / 2.0)
                    elif "phải" in q:
                        matched.sort(key=lambda x: -(x["bbox"][0] + x["bbox"][2]) / 2.0)
                    elif "giữa" in q:
                        matched.sort(key=lambda x: abs(((x["bbox"][0] + x["bbox"][2]) / (2.0 * w)) - 0.5))
                    else:
                        matched.sort(key=lambda x: -x.get("confidence", 0.0))
                    found_item = matched[0]

        if found_item and self._pinned_box is not None and self._box_iou(self._pinned_box, found_item["bbox"]) < 0.20:
            found_item = None

        if found_item:
            bx = found_item["bbox"]
            confidence = found_item.get("confidence")
            confidence = float(confidence) if isinstance(confidence, (int, float)) and not isinstance(confidence, bool) and math.isfinite(confidence) else 0.0
            previous = self._search_candidate
            same_candidate = bool(previous and now - previous["ts"] <= 1.5
                                  and previous["label"] == found_item.get("label")
                                  and self._box_iou(previous["bbox"], bx) >= 0.20)
            hits = previous["hits"] + 1 if same_candidate and confidence >= 0.45 else (1 if confidence >= 0.45 else 0)
            self._search_candidate = {"bbox": list(bx), "label": found_item.get("label"), "hits": hits, "ts": now}
            xc = (bx[0] + bx[2]) / (2.0 * max(1, w))
            yc = (bx[1] + bx[3]) / (2.0 * max(1, h))
            name_vi = found_item.get("label_vi") or q
            if hits < 2:
                return {
                    "status": "UNCERTAIN", "target_query": q, "found_item": found_item,
                    "direction": "scanning", "direction_vi": "chưa chắc chắn", "distance_m": None,
                    "arrived": False, "earcon": None,
                    "speech_text": f"Có thể thấy {name_vi}, chưa chắc chắn. Hãy giữ camera yên để kiểm tra.",
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            self._pinned_box = list(bx)
            self._search_pin_ts = now
            self._search_anchor = {
                "xc": xc, "yc": yc, "name_vi": name_vi, "ts": now,
                "heading_deg": camera_heading_deg,
            }
            if xc < 0.35:
                direction, dir_vi, earcon = "left", "bên trái khung hình", "TURN_LEFT"
            elif xc > 0.65:
                direction, dir_vi, earcon = "right", "bên phải khung hình", "TURN_RIGHT"
            else:
                direction, dir_vi, earcon = "straight", "giữa khung hình", "OBJECT_FOUND"
            return {
                "status": "FOUND", "target_query": q, "found_item": found_item,
                "direction": direction, "direction_vi": dir_vi, "distance_m": None,
                "arrived": False, "earcon": earcon,
                "speech_text": f"Đã tìm thấy {name_vi} ở {dir_vi}. Hãy kiểm tra khi an toàn.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        self._search_candidate = None
        recovery_text = f"Chưa tìm thấy {display_query}. Hãy lia nhẹ camera xung quanh phòng."
        recovery_dir = "scanning"
        if self._search_anchor and (time.monotonic() - self._search_anchor["ts"]) <= 8.0:
            axc, ayc = self._search_anchor["xc"], self._search_anchor["yc"]
            previous_heading = self._search_anchor.get("heading_deg")
            if (
                isinstance(previous_heading, (int, float))
                and isinstance(camera_heading_deg, (int, float))
                and math.isfinite(previous_heading)
                and math.isfinite(camera_heading_deg)
            ):
                # Compass headings increase clockwise; reverse the recent camera turn to re-find the pinned object.
                delta = ((camera_heading_deg - previous_heading + 180.0) % 360.0) - 180.0
                if 12.0 <= abs(delta) <= 120.0:
                    recovery_dir = "left" if delta > 0 else "right"
                    opposite = "trái" if delta > 0 else "phải"
                    recovery_text = f"Camera vừa quay sang {'phải' if delta > 0 else 'trái'}; quay chậm sang {opposite} để tìm lại {q}."
            if recovery_dir == "scanning" and axc < 0.28:
                recovery_dir = "left"
                recovery_text = f"Trước đó có thể thấy {q} phía trái khung hình. Hãy quay camera chậm và kiểm tra lại"
            elif recovery_dir == "scanning" and axc > 0.72:
                recovery_dir = "right"
                recovery_text = f"Trước đó có thể thấy {q} phía phải khung hình. Hãy quay camera chậm và kiểm tra lại"
            elif recovery_dir == "scanning" and ayc < 0.25:
                recovery_text = f"Trước đó có thể thấy {q} phía trên khung hình. Hãy kiểm tra lại"
            elif recovery_dir == "scanning" and ayc > 0.75:
                recovery_text = f"Trước đó có thể thấy {q} phía dưới khung hình. Hãy kiểm tra lại"

        return {
            "status": "NOT_FOUND",
            "target_query": q,
            "found_item": None,
            "direction": recovery_dir,
            "direction_vi": "chưa thấy",
            "distance_m": None,
            "arrived": False,
            "earcon": "TURN_LEFT" if recovery_dir == "left" else "TURN_RIGHT" if recovery_dir == "right" else None,
            "speech_text": recovery_text,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
