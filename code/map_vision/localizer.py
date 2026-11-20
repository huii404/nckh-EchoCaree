"""
Định vị vị trí tương đối của người dùng trong nhà dựa trên bản đồ tham chiếu
(Indoor Landmark-based Localization).

Giải quyết bài toán (note.txt Câu 5):
Camera AI nhận diện >= 2 đồ vật cố định (landmark) có trong map + đo khoảng cách mét
-> suy ra tọa độ ước lượng (x, y) của người dùng so với sơ đồ phòng.
"""

import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple


class IndoorLandmarkLocalizer:
    """Định vị người dùng trong phòng bằng giao điểm khoảng cách tới các mốc cố định."""

    def __init__(self, reference_map_path: str):
        self.map_path = Path(reference_map_path)
        self.landmarks: Dict[str, Tuple[float, float]] = {}
        self._load_reference_map()

    def _load_reference_map(self) -> None:
        if not self.map_path.exists():
            return
        data = json.loads(self.map_path.read_text(encoding="utf-8"))
        for obj in data.get("static_landmarks", []):
            name = obj.get("label", "").lower()
            pos = obj.get("position_m", [0.0, 0.0])
            if name and len(pos) == 2:
                self.landmarks[name] = (float(pos[0]), float(pos[1]))

    def estimate_user_position(
        self, observations: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """
        observations: danh sách vật thể nhận diện được từ camera, ví dụ:
            [{"label": "door", "distance_m": 2.5, "angle_deg": -10.0}, ...]
        Trả về tọa độ ước lượng (x_m, y_m) và độ tin cậy.
        """
        matched = [
            obs for obs in observations
            if obs.get("label", "").lower() in self.landmarks
            and obs.get("distance_m", 0) > 0
        ]
        if not matched:
            return None

        # Khung sườn: Nếu chỉ thấy 1 mốc, ước lượng dựa trên góc lệch và khoảng cách
        if len(matched) == 1:
            obs = matched[0]
            lx, ly = self.landmarks[obs["label"].lower()]
            rad = math.radians(obs.get("angle_deg", 0.0))
            est_x = round(lx - obs["distance_m"] * math.sin(rad), 2)
            est_y = round(ly - obs["distance_m"] * math.cos(rad), 2)
            return {
                "x_m": est_x,
                "y_m": est_y,
                "matched_landmarks": [obs["label"]],
                "confidence": "low",
            }

        # TODO: Khi có >= 2 mốc cố định, giải bài toán tối ưu bình phương tối thiểu
        # (Least-Squares Trilateration) hoặc kết hợp Visual Odometry / ARCore / AprilTag.
        xs, ys = [], []
        for obs in matched:
            lx, ly = self.landmarks[obs["label"].lower()]
            rad = math.radians(obs.get("angle_deg", 0.0))
            xs.append(lx - obs["distance_m"] * math.sin(rad))
            ys.append(ly - obs["distance_m"] * math.cos(rad))

        return {
            "x_m": round(sum(xs) / len(xs), 2),
            "y_m": round(sum(ys) / len(ys), 2),
            "matched_landmarks": [o["label"] for o in matched],
            "confidence": "medium" if len(matched) == 2 else "high",
        }
