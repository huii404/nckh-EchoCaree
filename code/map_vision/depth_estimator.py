"""
Ước lượng khoảng cách (đơn vị: mét) từ ảnh Camera đơn.
Khung sườn tích hợp: DepthAnything/Depth-Anything-V2 (Apache-2.0, bản Metric Indoor Small).
"""

from statistics import median
from typing import Tuple, Optional, Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # Cho phép chạy khung sườn ngay cả khi chưa cài numpy


class MetricDepthEstimator:
    """
    Adapter khung sườn cho Depth-Anything-V2-Small (Metric Depth Indoor).
    Quy trình: Frame -> Depth Map (mét) -> Cắt vùng lõi 30–40% bbox -> Trung vị (Median)
               -> Hiệu chuẩn Pinhole (nếu có vật mốc chuẩn).
    """

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cpu"):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = None
        # TODO: Nạp model Depth-Anything-V2 Metric Indoor từ checkpoint_path (.pth / .onnx)
        # Tham khảo repo: https://github.com/DepthAnything/Depth-Anything-V2

    def predict_depth_map(self, frame_bgr: Any) -> Any:
        """Trả về bản đồ độ sâu (H, W) đơn vị mét."""
        if np is None:
            return [[2.0]]

        if frame_bgr is None:
            return np.full((480, 640), 2.0, dtype=np.float32)

        if self.model is None:
            # Chế độ khung sườn (mock): trả về ma trận giả lập 2.0m để test pipeline
            h, w = frame_bgr.shape[:2]
            return np.full((h, w), 2.0, dtype=np.float32)

        # TODO: Chạy inference thực tế với Depth-Anything-V2
        raise NotImplementedError("Chưa nạp trọng số Depth-Anything-V2.")

    def estimate_object_distance_m(
        self,
        depth_map: Any,
        bbox: Tuple[int, int, int, int],
        core_ratio: float = 0.35,
        pinhole_scale: float = 1.0,
    ) -> float:
        """
        Tính khoảng cách (mét) tới vật thể trong bbox (x1, y1, x2, y2).
        Chỉ lấy vùng lõi (core_ratio ~ 30–40%) ở tâm bbox để tránh nhiễu nền phía sau.
        """
        if np is None or not hasattr(depth_map, "shape"):
            flat = [v for row in depth_map for v in row] if depth_map else [0.0]
            raw_distance = float(median(flat)) * pinhole_scale
            return round(raw_distance * 2) / 2.0

        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        half_w = max(1, int((x2 - x1) * core_ratio / 2.0))
        half_h = max(1, int((y2 - y1) * core_ratio / 2.0))

        h, w = depth_map.shape[:2]
        rx1, rx2 = max(0, int(cx - half_w)), min(w, int(cx + half_w))
        ry1, ry2 = max(0, int(cy - half_h)), min(h, int(cy + half_h))

        core_patch = depth_map[ry1:ry2, rx1:rx2]
        if core_patch.size == 0:
            return 0.0

        raw_distance = float(np.median(core_patch)) * pinhole_scale
        # Làm tròn bước 0.5m để đọc TTS tự nhiên cho người khiếm thị
        return round(raw_distance * 2) / 2.0
