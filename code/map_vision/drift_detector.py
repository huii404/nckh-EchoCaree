"""
Phát hiện sai lệch bản đồ (Map Drift Detection) khi đồ vật trong nhà bị xê dịch
so với sơ đồ thiết lập ban đầu.
Khung sườn tích hợp: google-ai-edge/mediapipe (Apache-2.0) Object Detector.
"""

import json
from pathlib import Path
from typing import Optional, Dict, Any, List


class MapDriftDetector:
    """Adapter khung sườn cho MediaPipe Object Detector + so sánh sai lệch bản đồ."""

    def __init__(self, reference_map_path: str, model_path: Optional[str] = None):
        self.reference_map_path = Path(reference_map_path)
        self.model_path = model_path
        self.detector = None
        self.reference_objects = self._load_reference_objects()
        # TODO: Khởi tạo mediapipe.tasks.python.vision.ObjectDetector từ model_path (.tflite)
        # Tham khảo repo: https://github.com/google-ai-edge/mediapipe

    def _load_reference_objects(self) -> List[Dict[str, Any]]:
        if not self.reference_map_path.exists():
            return []
        data = json.loads(self.reference_map_path.read_text(encoding="utf-8"))
        return data.get("movable_objects", [])

    def detect_objects(self, current_frame: Optional[Any]) -> List[Dict[str, Any]]:
        """Nhận diện đồ vật trong khung hình hiện tại bằng MediaPipe."""
        if current_frame is None or self.detector is None:
            return []
        # TODO: Chạy MediaPipe ObjectDetector và trả về list {label, bbox, direction, score}
        return []

    def check_drift(
        self,
        current_frame: Optional[Any] = None,
        detected_objects: Optional[List[Dict[str, Any]]] = None,
        drift_threshold_m: float = 0.5,
    ) -> Dict[str, Any]:
        """So sánh vị trí đồ vật hiện tại với bản đồ tham chiếu."""
        if current_frame is None and not detected_objects:
            return {
                "has_drift": False,
                "drifted_items": [],
                "message": "Chưa có khung hình mới, giữ nguyên bản đồ tham chiếu.",
            }

        objects = detected_objects if detected_objects is not None else self.detect_objects(current_frame)
        drifted_items = []

        # TODO: Đối chiếu tọa độ thực (từ Localizer + DepthEstimator) với self.reference_objects
        for obs in objects:
            if obs.get("offset_m", 0.0) >= drift_threshold_m:
                drifted_items.append(obs.get("label", "đồ vật"))

        if drifted_items:
            joined = ", ".join(drifted_items)
            return {
                "has_drift": True,
                "drifted_items": drifted_items,
                "message": f"Phát hiện xê dịch vị trí: {joined}. Hãy di chuyển chậm lại.",
            }

        return {
            "has_drift": False,
            "drifted_items": [],
            "message": "Vị trí đồ vật khớp với bản đồ gốc.",
        }


def check_map_drift(reference_map_path: str, current_frame: Optional[Any] = None) -> Dict[str, Any]:
    """Hàm tiện ích tương thích ngược với pipeline cũ."""
    detector = MapDriftDetector(reference_map_path=reference_map_path)
    return detector.check_drift(current_frame=current_frame)
