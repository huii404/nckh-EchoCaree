"""
Ước lượng khoảng cách vật thể theo mét từ Camera đơn & Bản đồ độ sâu.
Kết hợp Bounding Box của vật thể và ma trận Monocular Metric Depth (Depth-Anything-V2).
Áp dụng kỹ thuật:
1. Cắt lõi tâm 30% - 40% bbox để chống viền dính tường phía sau.
2. Lấy trung vị (median) khoảng cách tính bằng mét.
3. Hiệu chuẩn tam giác đồng dạng Pinhole với vật thể mốc có kích thước chuẩn.
4. Xác định hướng ngang (trái / giữa / phải) và sinh câu chỉ dẫn giọng nói thân thiện.
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple


class MetricDepthEstimator:
    def __init__(self, focal_length_px: float = 800.0):
        """
        focal_length_px: Tiêu cự camera quy đổi sang pixel (chuẩn smartphone ~800px với 1080p).
        """
        self.focal_length_px = focal_length_px

    def extract_core_depth_meters(
        self,
        depth_map: np.ndarray,
        bbox: Tuple[int, int, int, int],
        core_ratio: float = 0.35,
    ) -> float:
        """
        Cắt vùng lõi tâm 30%-40% của Bounding Box và lấy giá trị trung vị (mét).
        bbox: (x1, y1, x2, y2)
        """
        h_img, w_img = depth_map.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        # Tọa độ tâm
        cx = x1 + bw / 2.0
        cy = y1 + bh / 2.0

        # Kích thước vùng lõi tâm
        crop_w = max(2, int(bw * core_ratio))
        crop_h = max(2, int(bh * core_ratio))

        rx1 = max(0, int(cx - crop_w / 2.0))
        rx2 = min(w_img, int(cx + crop_w / 2.0))
        ry1 = max(0, int(cy - crop_h / 2.0))
        ry2 = min(h_img, int(cy + crop_h / 2.0))

        core_patch = depth_map[ry1:ry2, rx1:rx2]
        if core_patch.size == 0:
            return float(depth_map[int(cy), int(cx)])

        # Lấy giá trị trung vị (median) để loại bỏ nhiễu biên
        median_dist = float(np.median(core_patch))
        return round(median_dist, 2)

    def calibrate_with_pinhole(
        self,
        depth_measured: float,
        bbox_width_px: int,
        real_width_meters: float,
    ) -> float:
        """
        Hiệu chuẩn lai bằng công thức Pinhole Camera:
        D_pinhole = (W_thật * Focal_length) / W_pixel
        Trả về khoảng cách đã được hiệu chuẩn.
        """
        if bbox_width_px <= 0:
            return depth_measured
        pinhole_dist = (real_width_meters * self.focal_length_px) / float(bbox_width_px)
        # Kết hợp tỉ trọng: 70% Metric Depth + 30% Pinhole chuẩn
        calibrated = 0.7 * depth_measured + 0.3 * pinhole_dist
        return round(calibrated, 2)

    def determine_direction(self, bbox: Tuple[int, int, int, int], image_width: int) -> str:
        """
        Xác định hướng ngang tương đối của vật thể so với người khiếm thị:
        - Lệch trái (< 35% chiều rộng ảnh)
        - Chính giữa (35% - 65%)
        - Lệch phải (> 65%)
        """
        x1, _, x2, _ = bbox
        cx = (x1 + x2) / 2.0
        ratio = cx / float(max(1, image_width))

        if ratio < 0.35:
            return "hơi lệch bên trái"
        elif ratio > 0.65:
            return "hơi lệch bên phải"
        else:
            return "ngay chính diện"

    def generate_voice_guidance(
        self,
        object_name: str,
        distance_meters: float,
        direction: str,
    ) -> str:
        """
        Tạo câu nói thân thiện, làm tròn đến 0.5 mét để người khiếm thị dễ ước lượng bước chân.
        """
        # Làm tròn về bước 0.5m
        rounded_dist = round(distance_meters * 2.0) / 2.0
        if rounded_dist < 0.8:
            return f"Cảnh báo gần! {direction.capitalize()} có {object_name}, cách khoảng {rounded_dist:.1f} mét."
        return f"Phía trước {rounded_dist:.1f} mét {direction} có {object_name}."
