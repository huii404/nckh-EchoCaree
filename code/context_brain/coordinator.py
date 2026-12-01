"""
Bộ não điều phối theo ngữ cảnh (Context-Aware State Machine & Orchestrator).
Giải quyết triệt để vấn đề:
1. Nhận diện chủ động liên tục (Active Continuous Perception) - không bắt người dùng bấm nút thủ công.
2. Điều phối tầng bậc (Cascade Execution) chống xung đột tài nguyên đa luồng giữa PyTorch, PaddleOCR và MediaPipe.
3. Thu thập và cung cấp luồng Telemetry thời gian thực (FPS, Latency Breakdown, Bounding Boxes, Brain State).
"""

import enum
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class BrainState(str, enum.Enum):
    IDLE = "IDLE"
    NAV_OBSTACLES = "NAV_OBSTACLES"
    MEDICINE_SCAN = "MEDICINE_SCAN"
    CURRENCY_SCAN = "CURRENCY_SCAN"
    EMERGENCY_SOS = "EMERGENCY_SOS"


_LABEL_VI = {
    "person": "Người",
    "man": "Người",
    "woman": "Người",
    "boy": "Người",
    "girl": "Người",
    "human face": "Khuôn mặt",
    "human head": "Đầu người",
    "human body": "Người",
    "human hand": "Bàn tay",
    "human arm": "Cánh tay",
    "chair": "Ghế",
    "table": "Bàn",
    "coffee table": "Bàn trà",
    "dining table": "Bàn ăn",
    "kitchen & dining room table": "Bàn ăn",
    "desk": "Bàn làm việc",
    "door": "Cửa",
    "bottle": "Chai/Lọ",
    "cup": "Cốc/Ly",
    "box": "Hộp",
    "cell phone": "Điện thoại",
    "mobile phone": "Điện thoại",
    "telephone": "Điện thoại",
    "tablet computer": "Máy tính bảng",
    "laptop": "Laptop",
    "tv": "Tivi/Màn hình",
    "couch": "Ghế sofa",
    "sofa": "Ghế sofa",
    "bed": "Giường",
    "backpack": "Ba lô",
    "handbag": "Túi xách",
    "book": "Sách",
    "clock": "Đồng hồ",
    "potted plant": "Chậu cây",
    "refrigerator": "Tủ lạnh",
    "stairs": "Cầu thang",
}


def _to_vi_label(label: Optional[str]) -> str:
    if not label:
        return "Vật thể"
    key = str(label).strip().lower().replace("_", " ")
    return _LABEL_VI.get(key, str(label))


_BODY_ONLY_LABELS = {
    "person", "man", "woman", "boy", "girl",
    "human_body", "human body", "human_head", "human head", "human_arm", "human arm",
    "clothing", "shirt", "jacket", "coat", "outerwear", "top",
}
_FACE_LABELS = {"human_face", "human face"}


def _filter_face_only_objects(objects: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Nếu đã nhận diện được Khuôn mặt (`human_face`), ẩn các khung toàn thân trùng lặp (`person`, `man`, `human_head`...)."""
    if not objects:
        return []
    has_face = any(
        str(o.get("label") or "").strip().lower() in _FACE_LABELS
        or str(o.get("raw_label") or "").strip().lower() in _FACE_LABELS
        for o in objects
    )
    if not has_face:
        return objects
    filtered = [
        o for o in objects
        if str(o.get("label") or "").strip().lower() not in _BODY_ONLY_LABELS
        and str(o.get("raw_label") or "").strip().lower() not in _BODY_ONLY_LABELS
    ]
    return filtered or objects


def _has_medicine_confirmation(result: Dict[str, Any]) -> bool:
    """Auto chỉ commit nhánh thuốc khi có nguồn phân loại hoặc tên thuốc được nhận diện."""
    source = str(result.get("source") or "").strip().lower()
    if source == "local_visual_ml" or source.startswith("external_api:"):
        return True

    medicine_name = result.get("medicine_name")
    if not medicine_name or str(medicine_name).strip().lower() in {
        "không rõ tên thuốc", "thuốc y tế"
    }:
        return False

    try:
        from medicine_ocr.vaipe_dataset import find_vaipe_match

        return find_vaipe_match(str(medicine_name)) is not None
    except Exception:
        logger.debug("Không tra được danh mục thuốc; không xác nhận tự động.", exc_info=True)
        return False


class ContextAwareCoordinator:
    """
    Master Brain State Machine phân luồng tuần tự và chống xung đột tài nguyên.
    Đóng vai trò như 'Bộ não' của người khiếm thị: liên tục nhìn, phân tích ngữ cảnh,
    quyết định module nào cần kích hoạt mà không làm treo hệ thống.
    """

    def __init__(self, pipeline: Any = None):
        self.pipeline = pipeline
        self.current_state = BrainState.NAV_OBSTACLES
        self._lock = threading.Lock()
        self._emergency_event = threading.Event()
        self._emergency_generation = 0

        # Quản lý Telemetry FPS & Latency
        self._frame_count = 0
        self._fps_start_time = time.perf_counter()
        self._current_fps = 0.0

    def set_emergency_mode(self, enabled: bool = True) -> None:
        """Đặt trạng thái khẩn cấp SOS - ngắt các tác vụ thị giác nặng để bảo toàn CPU."""
        # Avoid blocking the event loop on a lock held while a model is running.
        if enabled:
            if not self._emergency_event.is_set():
                self._emergency_generation += 1
            self._emergency_event.set()
            self.current_state = BrainState.EMERGENCY_SOS
        else:
            self._emergency_event.clear()
            self.current_state = BrainState.NAV_OBSTACLES

    def emergency_generation(self) -> int:
        """Generation changes whenever SOS starts; workers use it to drop stale frames."""
        return self._emergency_generation

    def _update_fps(self) -> float:
        """Tính toán FPS thực tế dựa trên các khung hình đã qua xử lý."""
        now = time.perf_counter()
        self._frame_count += 1
        elapsed = now - self._fps_start_time
        if elapsed >= 1.0:
            self._current_fps = round(self._frame_count / elapsed, 1)
            self._frame_count = 0
            self._fps_start_time = now
        return self._current_fps

    def _fast_scene_gatekeeper(self, frame_bgr: np.ndarray) -> Tuple[BrainState, Dict[str, Any]]:
        """
        Tầng 1 (Gatekeeper siêu nhẹ ~5ms - 15ms):
        Phân tích nhanh đặc trưng thị giác để xác định ngữ cảnh trước khi gọi các model nặng.
        Tránh gọi PaddleOCR hoặc Depth song song gây nghẽn CPU/GPU.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return BrainState.IDLE, {"confidence": 0.0, "reason": "empty_frame"}

        h, w = frame_bgr.shape[:2]

        # 1. Trích xuất vùng trọng tâm trung tâm (Center ROI) - nơi người khiếm thị thường đưa vật thể lại gần
        crop_y1, crop_y2 = int(h * 0.15), int(h * 0.85)
        crop_x1, crop_x2 = int(w * 0.15), int(w * 0.85)
        center_roi = frame_bgr[crop_y1:crop_y2, crop_x1:crop_x2]

        # Chuyển đổi sang ảnh xám (Grayscale) để tính mật độ cạnh
        gray = cv2.cvtColor(center_roi, cv2.COLOR_BGR2GRAY)

        # 2. Kiểm tra mật độ cạnh (Edge Density) - đặc trưng của văn bản in (hộp thuốc/đơn thuốc)
        edges = cv2.Canny(gray, 80, 200)
        edge_density = float(np.count_nonzero(edges)) / float(edges.size)

        # Đánh giá ngữ cảnh ưu tiên:
        # Không dùng hàm màu HSV để đoán tiền vì rất dễ nhận nhầm mặt người/áo/tường thành tiền.
        # Thay vào đó, tiền và vật thể sẽ được nhận diện bằng model thật (YOLOv8 + MobileNet + PaddleOCR).
        if edge_density > 0.095:
            return BrainState.MEDICINE_SCAN, {
                "confidence": min(0.95, edge_density * 8),
                "reason": "high_text_edge_density",
                "edge_density": round(edge_density, 3),
            }

        # Mặc định là quan sát không gian, phát hiện vật cản & đo độ sâu
        return BrainState.NAV_OBSTACLES, {
            "confidence": 0.90,
            "reason": "spatial_navigation",
            "edge_density": round(edge_density, 3),
        }

    def process_continuous_frame(
        self,
        frame_bgr: np.ndarray,
        forced_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Hàm trung tâm nhận diện chủ động liên tục (Active Continuous Perception).
        Thực thi phân tầng (Cascade):
        Gatekeeper -> Branching Chuyên biệt -> Đóng gói Telemetry.
        """
        t_start = time.perf_counter()
        fps = self._update_fps()
        emergency_generation = self._emergency_generation

        def emergency_response() -> Dict[str, Any]:
            return {
                "status": "SOS_ACTIVE",
                "brain_state": BrainState.EMERGENCY_SOS.value,
                "target_detected": "Báo động SOS khẩn cấp",
                "voice_prompt": "Hệ thống đang trong chế độ cấp cứu SOS. Giữ bình tĩnh.",
                "telemetry": {
                    "fps": fps,
                    "latency_ms": 0.1,
                    "breakdown": {"gatekeeper_ms": 0.0, "vision_ms": 0.0, "depth_ms": 0.0, "ocr_ms": 0.0, "total_ms": 0.1},
                    "cpu_contention_guarded": True,
                },
                "overlay": {"boxes": [], "primary_alert": "SOS_ACTIVE"},
                "details": {},
            }

        if self._emergency_event.is_set() or self.current_state == BrainState.EMERGENCY_SOS:
            return emergency_response()

        if frame_bgr is None or frame_bgr.size == 0:
            return {
                "status": "ERROR",
                "brain_state": BrainState.IDLE.value,
                "target_detected": None,
                "voice_prompt": "Không nhận được hình ảnh từ camera.",
                "telemetry": {
                    "fps": fps,
                    "latency_ms": 0.1,
                    "breakdown": {"gatekeeper_ms": 0.0, "vision_ms": 0.0, "depth_ms": 0.0, "ocr_ms": 0.0, "total_ms": 0.1},
                    "cpu_contention_guarded": True,
                },
                "overlay": {"boxes": [], "primary_alert": "NO_FRAME"},
                "details": {},
            }

        t_gate_start = time.perf_counter()
        if forced_mode:
            f_norm = forced_mode.lower()
            if "med" in f_norm or "thuốc" in f_norm:
                target_state = BrainState.MEDICINE_SCAN
                gate_meta = {"confidence": 1.0, "reason": "forced_mode"}
            elif "curr" in f_norm or "tiền" in f_norm or "vnd" in f_norm:
                target_state = BrainState.CURRENCY_SCAN
                gate_meta = {"confidence": 1.0, "reason": "forced_mode"}
            else:
                target_state = BrainState.NAV_OBSTACLES
                gate_meta = {"confidence": 1.0, "reason": "forced_mode"}
        else:
            target_state, gate_meta = self._fast_scene_gatekeeper(frame_bgr)

        t_gate_end = time.perf_counter()
        gatekeeper_ms = round((t_gate_end - t_gate_start) * 1000.0, 2)

        vision_ms = 0.0
        depth_ms = 0.0
        ocr_ms = 0.0
        details: Dict[str, Any] = {}
        unconfirmed_medicine_result: Optional[Dict[str, Any]] = None
        errors: List[str] = []
        target_detected: Optional[str] = None
        voice_prompt = "Lối đi an toàn."
        overlay_boxes: List[Dict[str, Any]] = []

        # =========================================================================
        # TẦNG 2: THỰC THI CHUYÊN BIỆT THEO NGỮ CẢNH (TRÁNH TRANH CHẤP TÀI NGUYÊN)
        # =========================================================================
        with self._lock:
            # SOS may be raised after the optimistic check above. Recheck
            # under the same lock used by set_emergency_mode before inference.
            if self._emergency_event.is_set() or self.current_state == BrainState.EMERGENCY_SOS:
                return emergency_response()
            self.current_state = target_state
            frame_h, frame_w = frame_bgr.shape[:2]
            drift_detector = getattr(self.pipeline, "drift_detector", None)
            pre_objects: List[Dict[str, Any]] = []

            # Ở chế độ tự động (Auto), chạy model nhận diện vật thể thật (YOLOv8) một lần trước
            if not forced_mode and drift_detector is not None:
                t_vis_pre = time.perf_counter()
                try:
                    raw_objects = drift_detector.detect_objects(frame_bgr)
                except Exception as exc:
                    logger.warning("Lỗi drift_detector.detect_objects: %s", exc)
                    errors.append(f"detector_error: {exc}")
                    raw_objects = []
                pre_objects = _filter_face_only_objects(raw_objects)
                vision_ms = round((time.perf_counter() - t_vis_pre) * 1000.0, 2)

                # Thu thập vùng khuôn mặt người thật & bàn tay để chống nhận nhầm mặt người thành tiền/thuốc
                face_boxes: List[Tuple[int, int, int, int]] = []
                hand_boxes: List[Tuple[int, int, int, int]] = []
                for o in raw_objects:
                    rl = str(o.get("raw_label") or o.get("label") or "").strip().lower().replace("_", " ")
                    bb = [int(v) for v in o.get("bbox", [0, 0, 0, 0])]
                    if len(bb) == 4 and bb[2] > bb[0] and bb[3] > bb[1]:
                        if rl in ("human face", "human head"):
                            face_boxes.append((bb[0], bb[1], bb[2], bb[3]))
                        elif rl == "human hand":
                            hand_boxes.append((bb[0], bb[1], bb[2], bb[3]))

                def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
                    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
                    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
                    if ix2 <= ix1 or iy2 <= iy1:
                        return 0.0
                    inter = float((ix2 - ix1) * (iy2 - iy1))
                    aa = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
                    ab = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
                    return inter / (aa + ab - inter)

                # Chuyên gia Tiền VNĐ: CHỈ quét quanh bàn tay cầm vật hoặc điện thoại (KHÔNG quét mù lên khuôn mặt người)
                rec = getattr(self.pipeline, "currency_recognizer", None)
                if rec is not None and hasattr(rec, "predict_fast_visual"):
                    candidate_rois: List[Tuple[int, int, int, int]] = []
                    for o in raw_objects:
                        rl = str(o.get("raw_label") or o.get("label") or "").strip().lower().replace("_", " ")
                        if rl in ("mobile phone", "cell phone", "tablet computer", "telephone", "human hand"):
                            bx1, by1, bx2, by2 = [int(v) for v in o.get("bbox", [0, 0, frame_w, frame_h])]
                            pad_x = int((bx2 - bx1) * 0.25) if rl == "human hand" else 0
                            pad_y = int((by2 - by1) * 0.25) if rl == "human hand" else 0
                            cand = (
                                max(0, bx1 - pad_x), max(0, by1 - pad_y),
                                min(frame_w, bx2 + pad_x), min(frame_h, by2 + pad_y),
                            )
                            if not any(_box_iou(cand, fb) > 0.35 for fb in face_boxes):
                                candidate_rois.append(cand)

                    for rx1, ry1, rx2, ry2 in candidate_rois:
                        if rx2 - rx1 < 40 or ry2 - ry1 < 40:
                            continue
                        roi_crop = frame_bgr[ry1:ry2, rx1:rx2]
                        try:
                            f_denom, f_conf, f_margin = rec.predict_fast_visual(roi_crop)
                            if f_denom is not None and f_conf >= 0.82 and f_margin >= 0.35:
                                cur_res = rec.predict(roi_crop)
                                # Ở chế độ Auto: yêu cầu OCR xác nhận chữ số mệnh giá HOẶC độ tin cậy CNN rất cao (>= 0.94) trên ROI tay cầm
                                ocr_ok = cur_res.get("ocr_digits") == cur_res.get("denomination_vnd") and cur_res.get("ocr_digits") is not None
                                if cur_res.get("denomination_vnd") and (ocr_ok or float(cur_res.get("confidence") or 0.0) >= 0.94):
                                    target_state = BrainState.CURRENCY_SCAN
                                    self.current_state = target_state
                                    details = dict(cur_res)
                                    denom = cur_res["denomination_vnd"]
                                    target_detected = f"{denom:,} VNĐ"
                                    voice_prompt = f"Phát hiện tờ tiền {denom:,} đồng."
                                    overlay_boxes.append({
                                        "x": round(rx1 / max(1, frame_w), 4),
                                        "y": round(ry1 / max(1, frame_h), 4),
                                        "w": round((rx2 - rx1) / max(1, frame_w), 4),
                                        "h": round((ry2 - ry1) / max(1, frame_h), 4),
                                        "label": f"{denom:,} đ ({int((cur_res.get('confidence') or 0)*100)}%)",
                                        "color": "#f59e0b",
                                        "status": "CONFIRMED",
                                    })
                                    break
                        except Exception as exc:
                            logger.warning("Lỗi nhận diện tiền trên ROI: %s", exc)
                            errors.append(f"currency_roi_error: {exc}")

                # Chuyên gia Vỉ thuốc & Hộp thuốc Việt Nam (chỉ chạy trên ROI có cấu trúc hốc viên thuốc thực sự)
                med_checker = getattr(self.pipeline, "medicine_checker", None)
                if med_checker is not None and target_state != BrainState.CURRENCY_SCAN:
                    blister_det = getattr(self.pipeline, "blister_detector", None)
                    if blister_det is None:
                        from medicine_ocr.blister_detector import BlisterPackDetector
                        blister_det = BlisterPackDetector()

                    b_candidates = blister_det.find_blister_candidates(
                        frame_bgr, hand_boxes=hand_boxes, face_boxes=face_boxes
                    )
                    for bx1, by1, bx2, by2 in b_candidates:
                        if bx2 - bx1 < 50 or by2 - by1 < 40:
                            continue
                        b_crop = frame_bgr[by1:by2, bx1:bx2]
                        try:
                            b_pred = med_checker.predict_box_visual_ml(b_crop)
                            b_name = b_pred.get("predicted_name")
                            b_conf = float(b_pred.get("confidence", 0.0))
                            if b_name and b_conf >= 0.72:
                                target_state = BrainState.MEDICINE_SCAN
                                self.current_state = target_state
                                brand_hint = " (Panadol/Hapacol)" if "paracetamol" in b_name.lower() else ""
                                target_detected = f"Vỉ thuốc: {b_name}{brand_hint}"
                                voice_prompt = f"Phát hiện vỉ thuốc {b_name}{brand_hint}. Giữ camera ổn định để kiểm tra."
                                details = {
                                    "status": "DETECTED",
                                    "medicine_name": f"{b_name}{brand_hint}",
                                    "visual_confidence": b_conf,
                                    "roi": [bx1, by1, bx2, by2],
                                }
                                overlay_boxes.append({
                                    "x": round(bx1 / max(1, frame_w), 4),
                                    "y": round(by1 / max(1, frame_h), 4),
                                    "w": round((bx2 - bx1) / max(1, frame_w), 4),
                                    "h": round((by2 - by1) / max(1, frame_h), 4),
                                    "label": f"Vỉ thuốc: {b_name}{brand_hint} ({int(b_conf*100)}%)",
                                    "color": "#10b981",
                                    "status": "CONFIRMED",
                                })
                                break
                        except Exception as exc:
                            logger.warning("Lỗi nhận diện vỉ thuốc: %s", exc)
                            errors.append(f"blister_error: {exc}")

                # Nếu Gatekeeper đoán MEDICINE_SCAN từ edge_density nhưng có mặt người và KHÔNG có vỉ thuốc -> trả về NAV_OBSTACLES
                if target_state == BrainState.MEDICINE_SCAN and not details.get("visual_confidence") and face_boxes:
                    target_state = BrainState.NAV_OBSTACLES
                    self.current_state = target_state

            # 1. NHẬN DIỆN THUỐC & ĐƠN THUỐC (Khi chọn mode Thuốc hoặc chưa có kết quả từ Blister detector)
            if target_state == BrainState.MEDICINE_SCAN and not details.get("visual_confidence"):
                t_ocr_start = time.perf_counter()
                med_checker = getattr(self.pipeline, "medicine_checker", None)
                if med_checker is not None:
                    try:
                        res = med_checker.evaluate_medicine(image=frame_bgr)
                        med_name = res.get("medicine_name")
                        ocr_lines = res.get("ocr_lines") or res.get("raw_lines") or []
                        medicine_confirmed = _has_medicine_confirmation(res)
                        # OCR chữ thường chỉ là candidate; không được tự nâng thành state thuốc.
                        if not forced_mode and not medicine_confirmed:
                            if med_name or ocr_lines:
                                unconfirmed_medicine_result = dict(res)
                            target_state = BrainState.NAV_OBSTACLES
                            self.current_state = target_state
                        else:
                            details = dict(res)
                            target_detected = med_name or "Thuốc y tế"
                            voice_prompt = res.get("voice_prompt") or f"Phát hiện {target_detected}."
                            is_safe = res.get("status") == "SAFE"
                            if med_name:
                                overlay_boxes.append({
                                    "x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6,
                                    "label": f"Vùng quét thuốc: {target_detected}",
                                    "color": "#10b981" if is_safe else "#ef4444",
                                    "status": res.get("status", "UNKNOWN"),
                                    "is_scan_zone": True,
                                })
                    except Exception as e:
                        logger.warning("Lỗi evaluate_medicine: %s", e)
                        errors.append(f"medicine_error: {e}")
                        if not forced_mode:
                            target_state = BrainState.NAV_OBSTACLES
                            self.current_state = target_state
                            unconfirmed_medicine_result = {"status": "OCR_ERROR", "error": str(e)}
                        else:
                            details = {"error": str(e)}
                            voice_prompt = "Không đọc rõ nhãn thuốc. Vui lòng căn giữa camera."
                elif not forced_mode:
                    target_state = BrainState.NAV_OBSTACLES
                    self.current_state = target_state
                    unconfirmed_medicine_result = {"status": "CHECKER_UNAVAILABLE"}
                ocr_ms = round((time.perf_counter() - t_ocr_start) * 1000.0, 2)

            # 2. NHẬN DIỆN TIỀN POLYMER VNĐ (Khi chọn chế độ Tiền hoặc chưa được xử lý ở bước phone_crop)
            if target_state == BrainState.CURRENCY_SCAN and not details.get("denomination_vnd"):
                t_cur_start = time.perf_counter()
                rec = getattr(self.pipeline, "currency_recognizer", None)
                if rec is not None:
                    try:
                        res = rec.predict(frame_bgr)
                        details = dict(res)
                        denom = res.get("denomination_vnd")
                        if denom:
                            target_detected = f"{denom:,} VNĐ"
                            voice_prompt = f"Phát hiện tờ tiền {denom:,} đồng."
                            overlay_boxes.append({
                                "x": 0.15, "y": 0.25, "w": 0.7, "h": 0.5,
                                "label": f"{denom:,} đ ({int((res.get('confidence') or 0)*100)}%)",
                                "color": "#f59e0b",
                                "status": "CONFIRMED",
                                "is_scan_zone": True,
                            })
                        else:
                            voice_prompt = res.get("voice_prompt") or "Không rõ mệnh giá tiền."
                    except Exception as e:
                        logger.warning("Lỗi nhận diện tiền: %s", e)
                        errors.append(f"currency_error: {e}")
                        details = {"error": str(e)}
                        voice_prompt = "Chưa nhận diện được tờ tiền."
                vision_ms = round((time.perf_counter() - t_cur_start) * 1000.0, 2)

            # 3. QUAN SÁT VẬT CẢN & ĐO ĐỘ SÂU KHOẢNG CÁCH (MẶC ĐỊNH)
            if target_state == BrainState.NAV_OBSTACLES:
                depth_estimator = getattr(self.pipeline, "depth_estimator", None)
                if pre_objects or (not forced_mode and drift_detector is not None):
                    objects = pre_objects
                else:
                    t_vis_start = time.perf_counter()
                    objects = []
                    if drift_detector is not None:
                        try:
                            objects = _filter_face_only_objects(drift_detector.detect_objects(frame_bgr))
                        except Exception as exc:
                            logger.warning("Lỗi detect_objects: %s", exc)
                            errors.append(f"detector_error: {exc}")
                            objects = []
                    vision_ms = round((time.perf_counter() - t_vis_start) * 1000.0, 2)

                t_dep_start = time.perf_counter()
                dmap = None
                min_dist = None
                depth_is_fallback = False
                # Chỉ chạy mô hình đo độ sâu khi có vật thể cần đo khoảng cách (tránh tốn ~700ms trên khung hình trống)
                if depth_estimator is not None and objects:
                    try:
                        dmap = depth_estimator.predict_depth_map(frame_bgr)
                        depth_is_fallback = bool(getattr(depth_estimator, "last_depth_is_fallback", False))
                        if dmap is not None and not depth_is_fallback:
                            min_dist = depth_estimator.estimate_min_distance_m(dmap)
                    except Exception as exc:
                        logger.warning("Lỗi depth_estimator: %s", exc)
                        errors.append(f"depth_error: {exc}")
                        depth_is_fallback = True
                elif depth_estimator is None:
                    depth_is_fallback = True

                for obj in objects:
                    if dmap is not None and depth_estimator is not None and not depth_is_fallback:
                        try:
                            obj["distance_m"] = depth_estimator.estimate_object_distance_m(
                                dmap, obj["bbox"], use_pinhole_hybrid=True, label=obj.get("label")
                            )
                        except Exception:
                            pass
                    distance = obj.get("distance_m")
                    if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not np.isfinite(distance) or distance <= 0:
                        obj["distance_m"] = None
                    else:
                        obj["distance_m"] = float(distance)
                    obj["distance_status"] = "ESTIMATED" if obj["distance_m"] is not None else "UNKNOWN"
                    obj["distance_method"] = (
                        "depth_model_hybrid" if dmap is not None and not depth_is_fallback
                        else "bbox_height_heuristic"
                    ) if obj["distance_m"] is not None else None

                    label_vi = _to_vi_label(obj.get("label"))
                    obj["label_vi"] = label_vi

                    # Chuẩn hóa bbox (drift_detector trả về pixel (x1, y1, x2, y2)) về [0..1]
                    dist = obj.get("distance_m")
                    col = "#6b7280" if dist is None else ("#ef4444" if dist < 1.0 else ("#f59e0b" if dist < 2.0 else "#10b981"))
                    raw_bbox = obj.get("bbox", [0, 0, 0, 0])
                    if len(raw_bbox) == 4:
                        b0, b1, b2, b3 = [float(v) for v in raw_bbox]
                        if max(b0, b1, b2, b3) > 1.0:
                            nx = max(0.0, min(1.0, b0 / max(1, frame_w)))
                            ny = max(0.0, min(1.0, b1 / max(1, frame_h)))
                            nw = max(0.02, min(1.0 - nx, (b2 - b0) / max(1, frame_w)))
                            nh = max(0.02, min(1.0 - ny, (b3 - b1) / max(1, frame_h)))
                        else:
                            # Fallback nếu đã ở dạng [ymin, xmin, ymax, xmax] normalized
                            nx, ny, nw, nh = b1, b0, max(0.02, b3 - b1), max(0.02, b2 - b0)
                    else:
                        nx, ny, nw, nh = 0.2, 0.2, 0.5, 0.5

                    direction = obj.get("direction", "Giữa")
                    overlay_boxes.append({
                        "x": round(nx, 4),
                        "y": round(ny, 4),
                        "w": round(nw, 4),
                        "h": round(nh, 4),
                        "label": f"{label_vi} ({direction}): ~{dist:.1f}m (ước tính)" if dist is not None else f"{label_vi} ({direction}): chưa rõ khoảng cách",
                        "color": col,
                        "distance_m": dist,
                        "distance_status": obj["distance_status"],
                        "distance_method": obj["distance_method"],
                    })

                depth_ms = round((time.perf_counter() - t_dep_start) * 1000.0, 2)

                if min_dist is None or not (isinstance(min_dist, (int, float)) and not isinstance(min_dist, bool) and np.isfinite(min_dist) and min_dist > 0):
                    valid_dists = [o["distance_m"] for o in objects if o.get("distance_m") is not None]
                    min_dist = min(valid_dists) if valid_dists else None

                measured_objects = [obj for obj in objects if obj.get("distance_m") is not None]
                if measured_objects:
                    closest = min(measured_objects, key=lambda x: x["distance_m"])
                    c_label_vi = closest.get("label_vi") or _to_vi_label(closest.get("label"))
                    c_dir = closest.get("direction", "phía trước")
                    c_dist = float(closest["distance_m"])
                    target_detected = f"{c_label_vi} ({c_dir} - khoảng {c_dist:.1f}m, ước tính)"
                    if c_dist < 1.2:
                        voice_prompt = f"Cảnh báo: {c_label_vi} ở {c_dir}; khoảng cách ước tính khoảng {c_dist:.1f} mét."
                    else:
                        voice_prompt = f"Phát hiện {c_label_vi} ở {c_dir}; khoảng cách ước tính khoảng {c_dist:.1f} mét."
                elif objects:
                    closest = objects[0]
                    c_label_vi = closest.get("label_vi") or _to_vi_label(closest.get("label"))
                    c_dir = closest.get("direction", "phía trước")
                    target_detected = f"{c_label_vi} ({c_dir} - chưa rõ khoảng cách)"
                    voice_prompt = f"Phát hiện {c_label_vi} ở {c_dir}; chưa ước lượng được khoảng cách."
                else:
                    voice_prompt = "Không ghi nhận được vật cản; chưa thể kết luận lối đi an toàn."

                details = {
                    "objects": objects,
                    "min_distance_m": round(float(min_dist), 3) if min_dist else None,
                    "depth_status": "FALLBACK_UNAVAILABLE" if depth_is_fallback else ("UNKNOWN" if min_dist is None and objects else "ESTIMATED"),
                    "distance_note": "Khoảng cách chỉ là ước tính thị giác; không thay thế cảm biến đo cự ly.",
                }
                if unconfirmed_medicine_result is not None:
                    details["medicine_candidate"] = unconfirmed_medicine_result
                    target_detected = "Văn bản chưa xác nhận là thuốc"
                    voice_prompt = "Đã thấy văn bản nhưng chưa xác nhận được đây là thuốc."

        t_total_end = time.perf_counter()
        total_ms = round((t_total_end - t_start) * 1000.0, 2)

        telemetry = {
            "fps": fps,
            "latency_ms": total_ms,
            "breakdown": {
                "gatekeeper_ms": gatekeeper_ms,
                "vision_ms": vision_ms,
                "depth_ms": depth_ms,
                "ocr_ms": ocr_ms,
                "total_ms": total_ms,
            },
            "cpu_contention_guarded": True,
        }

        if self._emergency_event.is_set() or self._emergency_generation != emergency_generation:
            return emergency_response()

        return {
            "status": "OK" if not errors else "PARTIAL_ERROR",
            "requested_mode": forced_mode or "auto",
            "selected_mode": target_state.value,
            "brain_state": target_state.value,
            "target_detected": target_detected,
            "voice_prompt": voice_prompt,
            "errors": errors,
            "telemetry": telemetry,
            "overlay": {
                "boxes": overlay_boxes,
                "primary_alert": voice_prompt,
                "gate_reason": gate_meta.get("reason"),
            },
            "details": details,
        }
