"""
Bộ nạp và xử lý bản đồ không gian trong nhà (Indoor Map Loader).
Đọc file cấu trúc JSON chứa kích thước phòng và các vật mốc tham chiếu.
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional


class IndoorMapLoader:
    def __init__(self, map_path: str):
        self.map_path = Path(map_path)
        self.map_data: Dict[str, Any] = {}
        self.landmarks: List[Dict[str, Any]] = []
        self.load_map()

    def load_map(self) -> Dict[str, Any]:
        """Đọc và phân tích cấu trúc file bản đồ JSON."""
        if not self.map_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file bản đồ tại: {self.map_path}")

        with open(self.map_path, "r", encoding="utf-8") as f:
            self.map_data = json.load(f)

        self.landmarks = self.map_data.get("landmarks", [])
        return self.map_data

    def get_landmark_by_id(self, landmark_id: str) -> Optional[Dict[str, Any]]:
        """Tìm vật mốc theo định danh ID."""
        for lm in self.landmarks:
            if lm.get("id") == landmark_id:
                return lm
        return None

    def find_nearest_landmark(self, x: float, y: float) -> Optional[Dict[str, Any]]:
        """Tìm vật mốc gần nhất với tọa độ hiện tại của người dùng."""
        if not self.landmarks:
            return None

        nearest = None
        min_dist = float("inf")
        for lm in self.landmarks:
            pos = lm.get("position", {})
            lx, ly = pos.get("x", 0.0), pos.get("y", 0.0)
            dist = ((x - lx) ** 2 + (y - ly) ** 2) ** 0.5
            if dist < min_dist:
                min_dist = dist
                nearest = lm
        return nearest

    def get_fixed_references(self) -> List[Dict[str, Any]]:
        """Lấy danh sách các vật thể cố định dùng làm mốc hiệu chuẩn (cửa, cột, tường)."""
        return [lm for lm in self.landmarks if lm.get("is_fixed_reference", False)]
