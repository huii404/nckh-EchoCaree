"""
Bộ não điều phối theo ngữ cảnh (Context-Aware State Machine & Orchestrator).
Giải quyết triệt để vấn đề:
1. Nhận diện chủ động liên tục (Active Continuous Perception) - không bắt người dùng bấm nút thủ công.
2. Điều phối tầng bậc (Cascade Execution) chống xung đột tài nguyên đa luồng giữa PyTorch, PaddleOCR và MediaPipe.
3. Thu thập và cung cấp luồng Telemetry thời gian thực (FPS, Latency Breakdown, Bounding Boxes, Brain State).
"""

import enum
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


class BrainState(str, enum.Enum):
    IDLE = "IDLE"
    NAV_OBSTACLES = "NAV_OBSTACLES"
    MEDICINE_SCAN = "MEDICINE_SCAN"
    CURRENCY_SCAN = "CURRENCY_SCAN"
    EMERGENCY_SOS = "EMERGENCY_SOS"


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
        self._is_processing = False

        # Quản lý Telemetry FPS & Latency
        self._frame_count = 0
        self._fps_start_time = time.perf_counter()
        self._current_fps = 0.0
        self._last_process_time = 0.0

        # Lịch sử trạng thái
        self._state_history: List[Dict[str, Any]] = []

    def set_emergency_mode(self, enabled: bool = True) -> None:
        """Đặt trạng thái khẩn cấp SOS - ngắt các tác vụ thị giác nặng để bảo toàn CPU."""
        with self._lock:
            if enabled:
                self.current_state = BrainState.EMERGENCY_SOS
            else:
                self.current_state = BrainState.NAV_OBSTACLES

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

        # Chuyển đổi không gian màu HSV & Grayscale
        gray = cv2.cvtColor(center_roi, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(center_roi, cv2.COLOR_BGR2HSV)

        # 2. Kiểm tra mật độ cạnh (Edge Density) - đặc trưng của văn bản in (hộp thuốc/đơn thuốc)
        edges = cv2.Canny(gray, 80, 200)
        edge_density = float(np.count_nonzero(edges)) / float(edges.size)

        # 3. Kiểm tra dải màu polymer VNĐ (Xanh dương 500k, hồng đỏ 200k, xanh lá 100k, vàng 20k/50k)
        # Hue: Xanh lá (35-85), Xanh dương (90-135), Đỏ/Hồng (160-180 & 0-10)
        h_channel = hsv[:, :, 0]
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]
        color_mask = (s_channel > 50) & (v_channel > 40)
        color_ratio = float(np.count_nonzero(color_mask)) / float(s_channel.size)

        # 4. Tỷ lệ kích thước vùng màu (Bounding box ratio tương đương 2:1 của tiền giấy)
        contours, _ = cv2.findContours((color_mask.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        is_cur_aspect = False
        for c in contours:
            cw, ch = cv2.boundingRect(c)[2:]
            if ch > 0:
                aspect = max(cw / ch, ch / cw)
                if 1.6 <= aspect <= 2.4 and (cw * ch) > (center_roi.shape[0] * center_roi.shape[1] * 0.12):
                    is_cur_aspect = True
                    break

        # Đánh giá ngữ cảnh ưu tiên:
        # A. Nếu người dùng đưa tờ tiền vào khung hình
        if is_cur_aspect and color_ratio > 0.15:
            return BrainState.CURRENCY_SCAN, {
                "confidence": 0.85,
                "reason": "aspect_and_color_match_polymer",
                "color_ratio": round(color_ratio, 3),
            }

        # B. Nếu mật độ văn bản/cạnh cao ở vùng giữa (đưa hộp thuốc, vỉ thuốc hoặc nhãn đơn vào)
        if edge_density > 0.055:
            return BrainState.MEDICINE_SCAN, {
                "confidence": min(0.95, edge_density * 10),
                "reason": "high_text_edge_density",
                "edge_density": round(edge_density, 3),
            }

        # C. Mặc định là quan sát không gian, phát hiện vật cản & đo độ sâu
        return BrainState.NAV_OBSTACLES, {
            "confidence": 0.90,
            "reason": "spatial_navigation",
            "edge_density": round(edge_density, 3),
            "color_ratio": round(color_ratio, 3),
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

        if self.current_state == BrainState.EMERGENCY_SOS:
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

        self.current_state = target_state

        vision_ms = 0.0
        depth_ms = 0.0
        ocr_ms = 0.0
        details: Dict[str, Any] = {}
        target_detected: Optional[str] = None
        voice_prompt = "Lối đi an toàn."
        overlay_boxes: List[Dict[str, Any]] = []

        # =========================================================================
        # TẦNG 2: THỰC THI CHUYÊN BIỆT THEO NGỮ CẢNH (TRÁNH TRANH CHẤP TÀI NGUYÊN)
        # =========================================================================
        with self._lock:
            # 1. NHẬN DIỆN THUỐC & ĐƠN THUỐC
            if target_state == BrainState.MEDICINE_SCAN:
                t_ocr_start = time.perf_counter()
                med_checker = getattr(self.pipeline, "medicine_checker", None)
                if med_checker is not None:
                    try:
                        res = med_checker.evaluate_medicine(image=frame_bgr)
                        details = dict(res)
                        target_detected = res.get("medicine_name") or "Thuốc y tế"
                        voice_prompt = res.get("voice_prompt") or f"Phát hiện {target_detected}."
                        is_safe = res.get("status") == "SAFE"
                        overlay_boxes.append({
                            "x": 0.2, "y": 0.2, "w": 0.6, "h": 0.6,
                            "label": target_detected,
                            "color": "#10b981" if is_safe else "#ef4444",
                            "status": res.get("status", "UNKNOWN"),
                        })
                    except Exception as e:
                        details = {"error": str(e)}
                        voice_prompt = "Không đọc rõ nhãn thuốc. Vui lòng căn giữa camera."
                ocr_ms = round((time.perf_counter() - t_ocr_start) * 1000.0, 2)

            # 2. NHẬN DIỆN TIỀN POLYMER VNĐ
            elif target_state == BrainState.CURRENCY_SCAN:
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
                            })
                        else:
                            voice_prompt = res.get("voice_prompt") or "Không rõ mệnh giá tiền."
                    except Exception as e:
                        details = {"error": str(e)}
                        voice_prompt = "Chưa nhận diện được tờ tiền."
                vision_ms = round((time.perf_counter() - t_cur_start) * 1000.0, 2)

            # 3. QUAN SÁT VẬT CẢN & ĐO ĐỘ SÂU KHOẢNG CÁCH (MẶC ĐỊNH)
            else:
                t_vis_start = time.perf_counter()
                drift_detector = getattr(self.pipeline, "drift_detector", None)
                depth_estimator = getattr(self.pipeline, "depth_estimator", None)

                objects = []
                if drift_detector is not None:
                    try:
                        objects = drift_detector.detect_objects(frame_bgr)
                    except Exception:
                        objects = []
                vision_ms = round((time.perf_counter() - t_vis_start) * 1000.0, 2)

                t_dep_start = time.perf_counter()
                dmap = None
                min_dist = None
                if depth_estimator is not None:
                    try:
                        dmap = depth_estimator.predict_depth_map(frame_bgr)
                        if dmap is not None:
                            min_dist = depth_estimator.estimate_min_distance_m(dmap)
                    except Exception:
                        pass

                for obj in objects:
                    if dmap is not None and depth_estimator is not None:
                        try:
                            obj["distance_m"] = depth_estimator.estimate_object_distance_m(
                                dmap, obj["bbox"], use_pinhole_hybrid=True, label=obj.get("label")
                            )
                        except Exception:
                            pass
                    if "distance_m" not in obj or obj["distance_m"] is None:
                        obj["distance_m"] = 2.0

                    # Thêm vào overlay
                    dist = obj.get("distance_m", 2.0)
                    col = "#ef4444" if dist < 1.0 else ("#f59e0b" if dist < 2.0 else "#10b981")
                    # bbox: [ymin, xmin, ymax, xmax] normalized
                    ymin, xmin, ymax, xmax = obj.get("bbox", [0.2, 0.2, 0.5, 0.5])
                    overlay_boxes.append({
                        "x": float(xmin),
                        "y": float(ymin),
                        "w": float(xmax - xmin),
                        "h": float(ymax - ymin),
                        "label": f"{obj.get('label', 'Vật cản')}: {dist:.1f}m",
                        "color": col,
                        "distance_m": dist,
                    })

                depth_ms = round((time.perf_counter() - t_dep_start) * 1000.0, 2)

                if min_dist is None or not (isinstance(min_dist, (int, float)) and min_dist > 0):
                    valid_dists = [o["distance_m"] for o in objects if o.get("distance_m")]
                    min_dist = min(valid_dists) if valid_dists else 2.5

                if objects:
                    closest = min(objects, key=lambda x: x.get("distance_m", 999.0))
                    target_detected = f"{closest.get('label', 'Vật cản')} ({closest.get('distance_m', 2.0):.1f}m)"
                    if closest.get("distance_m", 999.0) < 1.2:
                        voice_prompt = f"Cảnh báo: {closest.get('label', 'vật cản')} cách {closest.get('distance_m'):.1f} mét."
                    else:
                        voice_prompt = f"Phát hiện {closest.get('label', 'vật thể')} phía trước."
                else:
                    voice_prompt = "Lối đi thông thoáng, an toàn."

                details = {
                    "objects": objects,
                    "min_distance_m": round(float(min_dist), 3) if min_dist else None,
                }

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

        return {
            "status": "OK",
            "brain_state": target_state.value,
            "target_detected": target_detected,
            "voice_prompt": voice_prompt,
            "telemetry": telemetry,
            "overlay": {
                "boxes": overlay_boxes,
                "primary_alert": voice_prompt,
                "gate_reason": gate_meta.get("reason"),
            },
            "details": details,
        }
