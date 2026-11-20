"""
Phát hiện sai lệch bản đồ (Map Drift Detection) khi đồ vật trong nhà bị xê dịch
so với sơ đồ thiết lập ban đầu.
"""

from typing import Optional, Dict, Any


def check_map_drift(reference_map_path: str, current_frame: Optional[Any] = None) -> Dict[str, Any]:
    """
    So sánh frame/bản đồ hiện tại với bản đồ gốc.
    Trả về dict gồm trạng thái sai lệch và thông điệp chỉ dẫn cho người khiếm thị.
    """
    if current_frame is None:
        return {
            "has_drift": False,
            "message": "Chưa có khung hình mới, giữ nguyên bản đồ tham chiếu.",
        }

    # TODO: Tích hợp MediaPipe Object Detector (Apache-2.0) để đối chiếu tọa độ đồ vật
    return {
        "has_drift": False,
        "message": "Vị trí đồ vật khớp với bản đồ gốc.",
    }
