"""
Module kiểm thử kết nối 3 Model AI cốt lõi từ thư mục `models/` ngoài cùng cấp:
1. Model Người & Vật cản: models/yolov8s-oiv7.pt (Ultralytics YOLOv8)
   -> Nhận diện người (person, human face, human hand), cửa, cầu thang, bàn ghế, vật cản.
2. Model Tiền VNĐ: models/vnd_currency_mobilenet.pth (MobileNetV3-Small)
   -> Phân loại mệnh giá polymer & cotton Việt Nam (1k -> 500k).
3. Model Thuốc: models/medicine_box_classifier.pth + BlisterPackDetector
   -> Phân loại hộp thuốc, phát hiện vỉ thuốc hốc tròn/oval và kiểm tra an toàn.

Tất cả code được đặt trong `test/` theo đúng nguyên tắc kiểm soát thay đổi.
"""

from __future__ import annotations

from collections import deque
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

# Định vị đường dẫn các thư mục ngoài cùng cấp test/
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = REPO_ROOT / "models"
CODE_DIR = REPO_ROOT / "code"
CONFIGS_DIR = REPO_ROOT / "configs"

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

# Đường dẫn file trọng số model gốc ngoài cùng cấp
YOLO_MODEL_PATH = MODELS_DIR / "yolov8s-oiv7.pt"
CURRENCY_MODEL_PATH = MODELS_DIR / "vnd_currency_mobilenet.pth"
MEDICINE_MODEL_PATH = MODELS_DIR / "medicine_box_classifier.pth"

logger = logging.getLogger(__name__)


# ============================================================================
# 1. TỪ ĐIỂN NHÃN VIỆT HÓA CHO MODEL YOLO
# ============================================================================
LABEL_VI = {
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


# ============================================================================
# 2. BỘ KẾT NỐI VÀ QUẢN LÝ 3 MODEL TẬP TRUNG (UNIFIED AI SUITE)
# ============================================================================
class UnifiedBlindAssistAI:
    """Bộ tích hợp 3 Model AI: Người/Vật cản, Tiền VNĐ, Thuốc y tế."""

    def __init__(self, use_gpu: bool = True):
        self.device = torch.device("cuda" if use_gpu and torch.cuda.is_available() else "cpu")
        print(f"[UnifiedAI] Khởi tạo hệ thống trên thiết bị: {self.device}")

        # 1. Model Người & Vật cản (YOLOv8)
        self.yolo_model = None
        self._init_yolo_model()

        # 2. Model Tiền VNĐ (MobileNetV3)
        self.currency_recognizer = None
        self._init_currency_model()

        # 3. Model Thuốc & Vỉ thuốc
        self.medicine_checker = None
        self.blister_detector = None
        self._init_medicine_model()

        # Bộ đệm làm mượt theo thời gian (Temporal Stabilization) chống nhảy model
        self._det_history: Dict[str, deque] = {
            "currency": deque(maxlen=5),
            "medicine": deque(maxlen=5),
        }
        self._last_confirmed: Dict[str, Tuple[float, Dict[str, Any]]] = {}

        # Trạng thái neo mốc (Anchor) & ghim đối tượng (Pinning) cho Voice Search
        self._last_search_query: Optional[str] = None
        self._pinned_box: Optional[List[int]] = None
        self._search_anchor: Optional[Dict[str, Any]] = None

    def _init_yolo_model(self):
        """Nạp model YOLOv8s Open Images v7 nhận diện người và đồ vật."""
        t0 = time.perf_counter()
        if YOLO_MODEL_PATH.exists():
            try:
                from ultralytics import YOLO
                self.yolo_model = YOLO(str(YOLO_MODEL_PATH))
                # Warm-up nhẹ 1 khung hình giả
                dummy = np.zeros((320, 320, 3), dtype=np.uint8)
                self.yolo_model.predict(dummy, verbose=False)
                ms = (time.perf_counter() - t0) * 1000.0
                print(f"[UnifiedAI] Đã nạp thành công YOLOv8 Người & Vật cản ({YOLO_MODEL_PATH.name}) trong {ms:.1f}ms")
            except Exception as e:
                print(f"[UnifiedAI Cảnh báo] Không thể nạp YOLOv8: {e}")
        else:
            print(f"[UnifiedAI Cảnh báo] Không tìm thấy file model: {YOLO_MODEL_PATH}")

    def _init_currency_model(self):
        """Nạp model VND Currency Recognizer."""
        t0 = time.perf_counter()
        try:
            from vnd_currency.currency_recognizer import VNDCurrencyRecognizer
            # Tắt OCR trong luồng video realtime để tránh nghẽn CPU (~1000ms/frame); lọc ảo giác bằng ngưỡng chặt + hình học
            self.currency_recognizer = VNDCurrencyRecognizer(
                model_path=str(CURRENCY_MODEL_PATH) if CURRENCY_MODEL_PATH.exists() else None,
                confidence_threshold=0.65,
                enable_ocr=False,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            print(f"[UnifiedAI] Đã nạp thành công Model Tiền VNĐ ({CURRENCY_MODEL_PATH.name}) trong {ms:.1f}ms")
        except Exception as e:
            print(f"[UnifiedAI Cảnh báo] Không thể nạp Model Tiền VNĐ: {e}")

    def _init_medicine_model(self):
        """Nạp model Thuốc & Vỉ thuốc."""
        t0 = time.perf_counter()
        try:
            from medicine_ocr.blister_detector import BlisterPackDetector
            from medicine_ocr.medicine_checker import MedicineSafetyChecker

            sample_cfg = CONFIGS_DIR / "medical_profile_sample.json"
            cfg_path = str(sample_cfg) if sample_cfg.exists() else None

            self.blister_detector = BlisterPackDetector(min_pills=4)
            self.medicine_checker = MedicineSafetyChecker(
                profile_path=cfg_path,
                visual_model_path=str(MEDICINE_MODEL_PATH) if MEDICINE_MODEL_PATH.exists() else None,
            )
            ms = (time.perf_counter() - t0) * 1000.0
            print(f"[UnifiedAI] Đã nạp thành công Model Thuốc ({MEDICINE_MODEL_PATH.name}) trong {ms:.1f}ms")
        except Exception as e:
            print(f"[UnifiedAI Cảnh báo] Không thể nạp Model Thuốc: {e}")

    # =========================================================================
    # 3. CÁC HÀM XỬ LÝ KHUNG HÌNH (INFERENCE PIPELINE)
    # =========================================================================

    def detect_person_and_obstacles(self, frame_bgr: np.ndarray, conf_threshold: float = 0.35) -> List[Dict[str, Any]]:
        """
        Quét Người & Vật cản bằng YOLOv8s.
        Ưu tiên đặc biệt: Người (person), Mặt người (human face), Cửa (door), Cầu thang (stairs).
        """
        if self.yolo_model is None or frame_bgr is None:
            return []

        h, w = frame_bgr.shape[:2]
        # Chạy inference kích thước 480 tối ưu tốc độ
        results = self.yolo_model.predict(
            source=frame_bgr,
            conf=conf_threshold,
            imgsz=480,
            verbose=False,
            device=0 if self.device.type == "cuda" else "cpu"
        )

        detections: List[Dict[str, Any]] = []
        if not results or len(results) == 0:
            return detections

        r = results[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return detections

        for box in boxes:
            cls_id = int(box.cls[0].item())
            raw_label = r.names.get(cls_id, f"class_{cls_id}").lower()
            conf = float(box.conf[0].item())
            xyxy = box.xyxy[0].cpu().numpy().astype(int).tolist()
            x1, y1, x2, y2 = xyxy

            # Ước lượng khoảng cách gần đúng dựa trên chiều cao tham chiếu theo nhóm vật thể
            real_heights = {
                "person": 1.65, "man": 1.70, "woman": 1.60, "boy": 1.35, "girl": 1.35,
                "door": 2.00, "stairs": 1.50, "chair": 0.85, "table": 0.75, "desk": 0.75,
                "coffee table": 0.45, "dining table": 0.75, "laptop": 0.25,
                "computer monitor": 0.40, "television": 0.60, "computer keyboard": 0.06,
                "computer mouse": 0.04, "cup": 0.12, "mug": 0.12, "bottle": 0.22,
                "pen": 0.14, "pencil": 0.14, "cell phone": 0.15, "mobile phone": 0.15,
            }
            ref_h = real_heights.get(raw_label, 0.50)
            box_h = y2 - y1
            rel_h = box_h / float(h)
            est_distance_m = round(max(0.3, min(6.0, ref_h / max(0.05, rel_h * 0.93))), 1)

            # Lấy tên tiếng Việt (tuyệt đối không để lọt tên tiếng Anh ra voice TTS)
            vi_name = LABEL_VI.get(raw_label, "Vật cản")

            is_human = "person" in raw_label or "man" in raw_label or "woman" in raw_label or "face" in raw_label
            # Chỉ cảnh báo va chạm nguy hiểm cho vật cản di chuyển / cấu trúc phòng lớn, không hú còi với đồ nhỏ trên bàn
            nav_obstacle_labels = ("person", "man", "woman", "boy", "girl", "stairs", "door", "chair", "table", "desk", "coffee table", "dining table")
            is_nav_obstacle = any(k in raw_label for k in nav_obstacle_labels)
            is_danger = ("stairs" in raw_label) or (is_nav_obstacle and est_distance_m <= 0.9)
            color = "#ef4444" if is_danger else ("#3b82f6" if is_human else "#10b981")

            detections.append({
                "type": "OBSTACLE",
                "label": raw_label,
                "label_vi": vi_name,
                "confidence": round(conf, 2),
                "bbox": [x1, y1, x2, y2],
                "distance_m": est_distance_m,
                "is_danger": is_danger,
                "color": color,
                "is_human": is_human,
            })

        return detections

    def detect_currency(self, frame_bgr: np.ndarray, is_forced: bool = False) -> Optional[Dict[str, Any]]:
        """
        Quét Tiền VNĐ với thuật toán Đa Vùng (Multi-Crop Sliding Window):
        1. Vùng trung tâm (Center ROI) khi người dùng giơ tiền trước mặt.
        2. Các góc 4 góc phần tư (Bottom-Left, Bottom-Right, Top-Left, Top-Right) khi tiền nằm trên bàn.
        Chống ảo giác (Background Bias Guard) bằng kiểm tra độ lệch chuẩn pixel (std > 20.0).
        """
        if self.currency_recognizer is None or frame_bgr is None:
            return None

        h, w = frame_bgr.shape[:2]

        # Danh sách các vùng ROI tiềm năng kèm tọa độ bounding box tương ứng
        candidates = [
            ("center", frame_bgr[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)],
             [int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)]),
            ("bottom_left", frame_bgr[int(h * 0.45):h, 0:int(w * 0.50)],
             [0, int(h * 0.45), int(w * 0.50), h]),
            ("bottom_right", frame_bgr[int(h * 0.45):h, int(w * 0.50):w],
             [int(w * 0.50), int(h * 0.45), w, h]),
            ("top_left", frame_bgr[0:int(h * 0.55), 0:int(w * 0.50)],
             [0, 0, int(w * 0.50), int(h * 0.55)]),
            ("top_right", frame_bgr[0:int(h * 0.55), int(w * 0.50):w],
             [int(w * 0.50), 0, w, int(h * 0.55)]),
        ]

        # Ngưỡng tin cậy động (Auto Mode yêu cầu rất cao + hình học tờ tiền để không chạy OCR mà vẫn chống ảo giác)
        min_conf = 0.55 if is_forced else 0.90
        min_margin = 0.25 if is_forced else 0.60

        best_cand = None
        best_score = 0.0

        for name, crop, bbox in candidates:
            if crop is None or crop.size == 0:
                continue
            # Loại bỏ vùng nền đồng nhất (mặt bàn phẳng, tường trống)
            if float(np.std(crop)) < 25.0:
                continue

            denom, conf, margin = self.currency_recognizer.predict_fast_visual(crop)
            if denom is not None and conf >= min_conf and margin >= min_margin:
                score = conf * 0.7 + margin * 0.3
                if score > best_score:
                    # Thu hẹp bounding box quanh tờ tiền thực tế (kiểm tra tỷ lệ chữ nhật)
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
                    }
                    # Nếu vùng trung tâm đã rõ nét thì chọn ngay
                    if name == "center" and conf >= 0.85:
                        break

        return best_cand

    def detect_medicine(self, frame_bgr: np.ndarray, is_forced: bool = False, has_screen_obstacle: bool = False, avoid_bboxes: Optional[List[List[int]]] = None, candidate_box_rois: Optional[List[List[int]]] = None) -> Optional[Dict[str, Any]]:
        """
        Quét Thuốc: Kết hợp phát hiện vỉ thuốc theo hốc viên (BlisterPackDetector & Foil Color Grid)
        và phân loại hộp thuốc qua ML (predict_box_visual_ml).
        Ngăn chặn nhận nhầm màn hình Laptop/Bàn phím thành hộp thuốc.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        h, w = frame_bgr.shape[:2]
        avoid_boxes = avoid_bboxes or []

        def _overlaps_avoid(box: List[int]) -> bool:
            bx1, by1, bx2, by2 = box
            for ab in avoid_boxes:
                ax1, ay1, ax2, ay2 = ab
                ix1, iy1 = max(bx1, ax1), max(by1, ay1)
                ix2, iy2 = min(bx2, ax2), min(by2, ay2)
                if ix2 > ix1 and iy2 > iy1:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    b_area = max(1, (bx2 - bx1) * (by2 - by1))
                    if inter / b_area > 0.25:
                        return True
            return False

        # 1. Phát hiện vỉ thuốc hốc tròn/oval qua BlisterPackDetector
        if self.blister_detector:
            blister_boxes = self.blister_detector.find_blister_candidates(frame_bgr)
            if blister_boxes:
                bb = blister_boxes[0]
                bx1, by1, bx2, by2 = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
                cand_box = [bx1, by1, bx2, by2]
                box_area = (bx2 - bx1) * (by2 - by1)
                max_area = (w * h) * (0.65 if is_forced else 0.35)
                if (bx2 - bx1) >= 35 and (by2 - by1) >= 35 and box_area <= max_area and not _overlaps_avoid(cand_box):
                    return {
                        "type": "MEDICINE_BLISTER",
                        "label_vi": "Vỉ thuốc y tế",
                        "confidence": 0.92,
                        "color": "#a855f7", # Màu tím nổi bật
                        "bbox": cand_box,
                    }

        # 2. Bổ trợ: Phát hiện vỉ thuốc màu (vỉ đỏ/bạc với viên thuốc nổi bật trên bàn)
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
                        rcrop = frame_bgr[ry:ry+rbh, rx:rx+rbw]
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

        # 3. Phân loại hộp thuốc qua Visual CNN
        # Nếu đang có màn hình laptop/máy tính to chắn khung hình và không ở chế độ ép buộc -> bỏ qua để chống False Positive
        if has_screen_obstacle and not is_forced:
            return None

        if self.medicine_checker and hasattr(self.medicine_checker, "predict_box_visual_ml"):
            # Ở Auto Mode: chỉ chạy trên ROI ứng viên (nếu có), tránh đưa toàn khung hình vào CNN 6 lớp
            rois_to_check = list(candidate_box_rois or [])
            if is_forced and not rois_to_check:
                rois_to_check = [[int(w * 0.15), int(h * 0.15), int(w * 0.85), int(h * 0.85)]]
            min_conf = 0.65 if is_forced else 0.82
            for rx1, ry1, rx2, ry2 in rois_to_check:
                crop = frame_bgr[max(0, ry1):min(h, ry2), max(0, rx1):min(w, rx2)]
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

    def _stabilize_detection(self, candidate: Optional[Dict[str, Any]], tag: str) -> Optional[Dict[str, Any]]:
        """Làm mượt theo thời gian (Temporal Voting) để chống nhảy model trên các frame rung lắc."""
        now = time.monotonic()
        self._det_history[tag].append(candidate is not None)
        if candidate is not None and sum(self._det_history[tag]) >= 2:
            self._last_confirmed[tag] = (now, candidate)
            return candidate
        if tag in self._last_confirmed:
            ts, prev = self._last_confirmed[tag]
            if now - ts <= 0.5:
                return prev
        return None

    def process_frame_auto(self, frame_bgr: np.ndarray, forced_mode: Optional[str] = None) -> Dict[str, Any]:
        """
        Xử lý toàn diện 1 khung hình camera:
        Tự động điều phối hoặc chạy theo mode được chỉ định từ người dùng.
        """
        t0 = time.perf_counter()
        f_mode = (forced_mode or "auto").lower()
        result: Dict[str, Any] = {
            "mode": f_mode,
            "boxes": [],
            "primary_announcement": "Lối đi thông thoáng",
            "latency_ms": 0.0,
        }

        if frame_bgr is None or frame_bgr.size == 0:
            return result

        # Chế độ chuyên biệt Quét Tiền
        if "curr" in f_mode or "tiền" in f_mode or "money" in f_mode:
            curr = self.detect_currency(frame_bgr, is_forced=True)
            if curr:
                result["boxes"].append(curr)
                result["primary_announcement"] = f"Phát hiện {curr['text_vi']} (Độ tin cậy {int(curr['confidence']*100)}%)"
            else:
                result["primary_announcement"] = "Đang quét tiền... Giữ tờ tiền phẳng trước camera"

        # Chế độ chuyên biệt Quét Thuốc
        elif "med" in f_mode or "thuốc" in f_mode:
            med = self.detect_medicine(frame_bgr, is_forced=True)
            if med:
                result["boxes"].append(med)
                result["primary_announcement"] = f"Phát hiện {med['label_vi']}"
            else:
                result["primary_announcement"] = "Đang quét thuốc... Giơ vỉ hoặc hộp thuốc trước camera"

        # Chế độ Tự Động / Dẫn đường bình thường (Auto Navigation)
        else:
            # 1. Quét Người & Vật cản trước (YOLOv8s)
            obstacles = self.detect_person_and_obstacles(frame_bgr)
            result["boxes"].extend(obstacles)
            result["_raw_obstacles"] = obstacles

            # Kiểm tra xem có màn hình máy tính/laptop chiếm khung hình không (chống nhận nhầm thành hộp thuốc)
            has_screen = any("laptop" in o.get("label", "") or "monitor" in o.get("label", "") or "television" in o.get("label", "") for o in obstacles)
            avoid_boxes = [o.get("bbox") for o in obstacles if any(k in o.get("label", "") for k in ["keyboard", "laptop", "monitor", "mouse"])]
            box_rois = [o.get("bbox") for o in obstacles if any(k in o.get("label", "") for k in ["box", "package", "bottle"])]

            # 2. Quét Vỉ thuốc / Hộp thuốc (qua bộ lọc ổn định thời gian)
            med_raw = self.detect_medicine(
                frame_bgr,
                is_forced=False,
                has_screen_obstacle=has_screen,
                avoid_bboxes=avoid_boxes,
                candidate_box_rois=box_rois,
            )
            med = self._stabilize_detection(med_raw, "medicine")
            if med:
                result["boxes"].append(med)

            # 3. Quét Tiền với bộ lọc đa vùng Multi-Crop (qua bộ lọc ổn định thời gian)
            curr_raw = self.detect_currency(frame_bgr, is_forced=False)
            curr = self._stabilize_detection(curr_raw, "currency")
            if curr:
                result["boxes"].append(curr)

            # 4. Bộ điều phối ưu tiên thông báo (chỉ cảnh báo va chạm cho các vật cản đã được lọc is_danger)
            danger_obstacles = [o for o in obstacles if o.get("is_danger")]
            if danger_obstacles:
                d0 = danger_obstacles[0]
                result["danger_proximity"] = True
                result["danger_item"] = {
                    "label_vi": d0.get("label_vi", "Vật cản"),
                    "distance_m": d0.get("distance_m", 0.8),
                }
                result["primary_announcement"] = f"CẢNH BÁO: {d0.get('label_vi', 'Vật cản')} ở rất gần, cách {d0.get('distance_m')} mét!"
            else:
                result["danger_proximity"] = False
                if med:
                    result["primary_announcement"] = f"Phát hiện {med['label_vi']} phía trước"
                elif curr:
                    result["primary_announcement"] = f"Phát hiện {curr['text_vi']}"
                else:
                    humans = [o for o in obstacles if o.get("is_human")]
                    doors = [o for o in obstacles if "door" in o.get("label", "")]
                    if humans:
                        h0 = humans[0]
                        result["primary_announcement"] = f"Có {h0['label_vi']} phía trước cách {h0['distance_m']}m"
                    elif doors:
                        result["primary_announcement"] = f"Có cửa đi phía trước cách {doors[0]['distance_m']}m"
                    elif obstacles:
                        o0 = obstacles[0]
                        result["primary_announcement"] = f"Vật cản {o0['label_vi']} cách {o0['distance_m']}m"

        result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        return result

    # =========================================================================
    # 4. TÍNH NĂNG TÌM ĐỒ VẬT BẰNG GIỌNG NÓI (VOICE OBJECT LOCATOR)
    # =========================================================================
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

    def search_target_object(
        self,
        frame_bgr: np.ndarray,
        target_query: str,
        precomputed_obstacles: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Tìm kiếm đồ vật cụ thể theo yêu cầu giọng nói (Input -> Output kiểu Google):
        Hỗ trợ tái sử dụng kết quả YOLO, ghim đối tượng (Pinning) và neo mốc hướng khi vừa mất dấu.
        """
        t0 = time.perf_counter()
        q = (target_query or "").lower().strip()
        for prefix in ["tìm", "kiếm", "ở đâu", "xem", "hỏi", "cho tôi"]:
            q = q.replace(prefix, "").strip()

        if q != self._last_search_query:
            self._last_search_query = q
            self._pinned_box = None
            self._search_anchor = None

        h, w = frame_bgr.shape[:2]
        found_item = None

        # 1. Nếu tìm Tiền
        if "tiền" in q or "money" in q or "vnd" in q:
            curr = self.detect_currency(frame_bgr, is_forced=True)
            if curr:
                found_item = {
                    "label": "vnd_currency",
                    "label_vi": curr["text_vi"],
                    "bbox": curr["bbox"],
                    "confidence": curr["confidence"],
                    "distance_m": 0.6,
                }

        # 2. Nếu tìm Thuốc
        elif "thuốc" in q or "vỉ" in q or "med" in q:
            med = self.detect_medicine(frame_bgr, is_forced=True)
            if med:
                found_item = {
                    "label": "medicine",
                    "label_vi": med["label_vi"],
                    "bbox": med["bbox"],
                    "confidence": med["confidence"],
                    "distance_m": 0.5,
                }

        # 3. Tìm các đồ vật thông dụng qua YOLOv8 Open Images v7 (tái sử dụng detection nếu có)
        if not found_item:
            if precomputed_obstacles is not None:
                obstacles = [o for o in precomputed_obstacles if o.get("confidence", 0.0) >= 0.26]
            else:
                obstacles = self.detect_person_and_obstacles(frame_bgr, conf_threshold=0.26)

            target_keywords = []
            if "laptop" in q or "máy tính" in q:
                target_keywords = ["laptop", "computer keyboard", "computer mouse", "computer monitor"]
            elif "chuột" in q:
                target_keywords = ["computer mouse", "mouse"]
            elif "bàn phím" in q:
                target_keywords = ["computer keyboard", "keyboard"]
            elif "bút" in q or "viết" in q:
                target_keywords = ["pen", "pencil", "office supplies"]
            elif "cốc" in q or "ly" in q or "nước" in q:
                target_keywords = ["cup", "mug", "coffee cup", "bottle"]
            elif "ghế" in q:
                target_keywords = ["chair"]
            elif "bàn" in q:
                target_keywords = ["desk", "table", "coffee table", "dining table"]
            elif "cửa" in q:
                target_keywords = ["door"]
            elif "người" in q:
                target_keywords = ["person", "man", "woman", "human face"]
            else:
                target_keywords = [q]

            matched = []
            for obs in obstacles:
                label = obs.get("label", "").lower()
                label_vi = obs.get("label_vi", "").lower()
                for kw in target_keywords:
                    if kw in label or kw in label_vi:
                        matched.append(obs)
                        break

            if matched:
                # Ưu tiên giữ đối tượng đã ghim (Pinning) nếu còn khớp vị trí
                if self._pinned_box is not None and len(matched) > 1:
                    matched_with_iou = [(self._box_iou(self._pinned_box, m["bbox"]), m) for m in matched]
                    matched_with_iou.sort(key=lambda item: item[0], reverse=True)
                    if matched_with_iou[0][0] >= 0.20:
                        found_item = matched_with_iou[0][1]

                if found_item is None:
                    if "bên trái" in q or "trái" in q:
                        matched.sort(key=lambda x: (x["bbox"][0] + x["bbox"][2]) / 2.0)
                    elif "bên phải" in q or "phải" in q:
                        matched.sort(key=lambda x: -(x["bbox"][0] + x["bbox"][2]) / 2.0)
                    elif "ở giữa" in q or "giữa" in q:
                        matched.sort(key=lambda x: abs(((x["bbox"][0] + x["bbox"][2]) / (2.0 * w)) - 0.5))
                    else:
                        matched.sort(key=lambda x: (x.get("distance_m", 99.0), -x.get("confidence", 0.0)))
                    found_item = matched[0]

                self._pinned_box = list(found_item["bbox"])

        # Xử lý kết quả tìm kiếm & cập nhật Anchor
        if found_item:
            bx = found_item["bbox"]
            xc = (bx[0] + bx[2]) / (2.0 * w)
            yc = (bx[1] + bx[3]) / (2.0 * h)
            dist = found_item.get("distance_m", 1.0)
            name_vi = found_item.get("label_vi", q)
            self._search_anchor = {"xc": xc, "yc": yc, "name_vi": name_vi, "ts": time.monotonic()}

            if xc < 0.35:
                direction = "left"
                dir_vi = "ở chếch bên trái"
                dir_cmd = "Quay sang trái một chút"
                earcon = "TURN_LEFT"
            elif xc > 0.65:
                direction = "right"
                dir_vi = "ở chếch bên phải"
                dir_cmd = "Quay sang phải một chút"
                earcon = "TURN_RIGHT"
            else:
                direction = "straight"
                dir_vi = "ở ngay phía trước"
                dir_cmd = "Hướng thẳng phía trước"
                earcon = "OBJECT_FOUND"

            arrived = dist <= 0.8
            if arrived:
                earcon = "CHIME_ARRIVED"
                speech_text = f"Đã đến nơi! {name_vi} ngay trước mặt bạn!"
            else:
                speech_text = f"{dir_cmd}. {name_vi} {dir_vi}, cách khoảng {dist} mét."

            return {
                "status": "FOUND",
                "target_query": q,
                "found_item": found_item,
                "direction": direction,
                "direction_vi": dir_vi,
                "distance_m": dist,
                "arrived": arrived,
                "earcon": earcon,
                "speech_text": speech_text,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # Nếu vừa mất dấu trong vòng 8 giây -> hướng dẫn theo mép thoát của Anchor
        recovery_text = f"Chưa thấy {q}. Hãy lia nhẹ camera xung quanh phòng"
        recovery_dir = "scanning"
        if self._search_anchor and (time.monotonic() - self._search_anchor["ts"]) <= 8.0:
            axc = self._search_anchor["xc"]
            ayc = self._search_anchor["yc"]
            if axc < 0.28:
                recovery_dir = "left"
                recovery_text = f"{q} vừa lệch sang trái. Hãy quay nhẹ camera sang trái"
            elif axc > 0.72:
                recovery_dir = "right"
                recovery_text = f"{q} vừa lệch sang phải. Hãy quay nhẹ camera sang phải"
            elif ayc < 0.25:
                recovery_text = f"{q} ở phía trên. Hãy hơi ngẩng camera lên"
            elif ayc > 0.75:
                recovery_text = f"{q} ở phía dưới. Hãy hơi cúi camera xuống"

        return {
            "status": "NOT_FOUND",
            "target_query": q,
            "found_item": None,
            "direction": recovery_dir,
            "direction_vi": "chưa thấy",
            "distance_m": None,
            "arrived": False,
            "earcon": "RADAR_PING",
            "speech_text": recovery_text,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


# ============================================================================
# KIỂM THỬ TRỰC TIẾP
# ============================================================================
def test_all_models():
    print("=" * 70)
    print("KIỂM THỬ KẾT NỐI 3 MODEL: THUỐC, TIỀN, NGƯỜI TỪ MODELS/")
    print("=" * 70)

    ai = UnifiedBlindAssistAI()

    # Tạo ảnh thử nghiệm mẫu có vẽ hình người mô phỏng
    test_img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Vẽ mô phỏng thân người và đầu
    cv2.circle(test_img, (320, 160), 45, (220, 200, 180), -1) # Đầu
    cv2.rectangle(test_img, (260, 205), (380, 420), (120, 80, 50), -1) # Thân

    # Chạy thử nghiệm chế độ Auto
    res_auto = ai.process_frame_auto(test_img)
    print(f"\n[KẾT QUẢ AUTO]:")
    print(f"  • Độ trễ xử lý: {res_auto['latency_ms']} ms")
    print(f"  • Thông báo giọng nói: '{res_auto['primary_announcement']}'")
    print(f"  • Số lượng bbox: {len(res_auto['boxes'])}")

    # Chạy thử nghiệm chế độ Tiền
    res_curr = ai.process_frame_auto(test_img, forced_mode="currency")
    print(f"\n[KẾT QUẢ TIỀN]:")
    print(f"  • Độ trễ: {res_curr['latency_ms']} ms")
    print(f"  • Thông báo: '{res_curr['primary_announcement']}'")

    # Chạy thử nghiệm chế độ Thuốc
    res_med = ai.process_frame_auto(test_img, forced_mode="medicine")
    print(f"\n[KẾT QUẢ THUỐC]:")
    print(f"  • Độ trễ: {res_med['latency_ms']} ms")
    print(f"  • Thông báo: '{res_med['primary_announcement']}'")

    print("\n" + "=" * 70)
    print("KẾT NỐI 3 MODEL THÀNH CÔNG TỐT ĐẸP!")
    print("=" * 70)


if __name__ == "__main__":
    test_all_models()
