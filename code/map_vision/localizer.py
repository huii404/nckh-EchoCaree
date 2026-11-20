"""
Ước lượng vị trí tương đối của người dùng trong nhà dựa trên mốc cố định
(Indoor Landmark-based Localization — phiên bản khung demo).

Lưu ý kỹ thuật:
- Phiên bản hiện tại mới tính trung bình vector ước lượng độc lập từ từng mốc và đo độ phân tán (spread_m)
  để kiểm tra độ nhất quán, CHƯA phải giải hệ phương trình Trilateration đầy đủ.
"""

import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple


class IndoorLandmarkLocalizer:
    """Ước lượng sơ bộ vị trí người dùng trong phòng từ các mốc cố định có trong map."""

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
        observations: [{"label": "door", "distance_m": 2.5, "angle_deg": -10.0}, ...]
        Trả về tọa độ ước lượng kèm độ phân tán (`spread_m`) để đánh giá độ tin cậy.
        """
        matched = [
            obs for obs in observations
            if obs.get("label", "").lower() in self.landmarks
            and obs.get("distance_m", 0) > 0
        ]
        if not matched:
            return None

        estimates: List[Tuple[float, float]] = []
        for obs in matched:
            lx, ly = self.landmarks[obs["label"].lower()]
            rad = math.radians(obs.get("angle_deg", 0.0))
            estimates.append((lx - obs["distance_m"] * math.sin(rad), ly - obs["distance_m"] * math.cos(rad)))

        avg_x = sum(p[0] for p in estimates) / len(estimates)
        avg_y = sum(p[1] for p in estimates) / len(estimates)

        # Kiểm tra độ phân tán giữa các ước lượng độc lập (nếu lệch > 1.0m thì độ tin cậy thấp)
        spread_m = max(math.hypot(px - avg_x, py - avg_y) for px, py in estimates)
        if len(matched) == 1 or spread_m > 1.0:
            confidence = "low"
        else:
            confidence = "medium"

        # TODO: Thay bằng giải bài toán Least-Squares Trilateration + kiểm tra đồng tuyến mốc
        return {
            "x_m": round(avg_x, 2),
            "y_m": round(avg_y, 2),
            "spread_m": round(spread_m, 2),
            "matched_landmarks": [o["label"] for o in matched],
            "confidence": confidence,
            "method": "landmark_vector_average_demo",
        }
