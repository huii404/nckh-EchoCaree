"""
Phát hiện sai lệch bản đồ (Map Drift Detection) khi đồ vật trong nhà bị xê dịch
hoặc có chướng ngại vật mới xuất hiện so với sơ đồ thiết lập ban đầu.
"""

from pathlib import Path
from typing import Optional, Dict, Any, List
from .map_loader import IndoorMapLoader


class MapDriftDetector:
    def __init__(self, map_path: str, drift_threshold_meters: float = 0.5):
        self.map_loader = IndoorMapLoader(map_path)
        self.drift_threshold = drift_threshold_meters

    def detect_drift(
        self,
        detected_objects: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        So sánh danh sách đồ vật nhận diện được từ camera với bản đồ gốc.
        detected_objects dạng: [{"id": "dining_table", "name": "Bàn ăn", "distance": 2.1, "coords": (2.8, 2.1)}]
        """
        if not detected_objects:
            return {
                "has_drift": False,
                "message": "Không phát hiện xê dịch, đường đi theo bản đồ gốc an toàn.",
                "drift_details": [],
            }

        drift_details = []
        for det in detected_objects:
            obj_id = det.get("id")
            ref_lm = self.map_loader.get_landmark_by_id(obj_id)

            if ref_lm:
                ref_pos = ref_lm.get("position", {})
                ref_x, ref_y = ref_pos.get("x", 0.0), ref_pos.get("y", 0.0)
                curr_coords = det.get("coords", (ref_x, ref_y))
                curr_x, curr_y = curr_coords[0], curr_coords[1]

                delta = ((curr_x - ref_x) ** 2 + (curr_y - ref_y) ** 2) ** 0.5
                if delta >= self.drift_threshold:
                    drift_details.append({
                        "id": obj_id,
                        "name": ref_lm.get("name", obj_id),
                        "delta_meters": round(delta, 2),
                        "warning": f"{ref_lm.get('name')} đã bị xê dịch {delta:.1f} mét so với vị trí gốc.",
                    })
            else:
                # Đồ vật lạ không có trong bản đồ gốc
                drift_details.append({
                    "id": obj_id,
                    "name": det.get("name", "Vật cản mới"),
                    "delta_meters": det.get("distance", 1.0),
                    "warning": f"Có vật cản mới xuất hiện: {det.get('name')} cách {det.get('distance', 1.0):.1f} mét.",
                })

        if drift_details:
            msg = "; ".join([d["warning"] for d in drift_details])
            return {
                "has_drift": True,
                "message": f"Cảnh báo sai lệch bản đồ: {msg}",
                "drift_details": drift_details,
            }

        return {
            "has_drift": False,
            "message": "Các vật mốc trùng khớp với bản đồ thiết lập ban đầu.",
            "drift_details": [],
        }


def check_map_drift(reference_map_path: str, current_frame: Optional[Any] = None) -> Dict[str, Any]:
    """Hàm wrapper tương thích ngược với main_pipeline cũ."""
    detector = MapDriftDetector(reference_map_path)
    return detector.detect_drift(detected_objects=None)
