"""
Bộ phát hiện vùng vỉ thuốc (Blister Pack Detector) dựa trên cấu trúc hình học lưới hốc viên thuốc.
Nguyên tắc:
- KHÔNG dùng màu sắc làm điều kiện chính (hoạt động với vỉ đỏ, xanh, trắng, bạc...).
- KHÔNG cắt khung cố định mù quáng lên mặt người.
- Tìm các cụm >= 4 hốc/viên thuốc có kích thước đồng đều và nằm sát nhau thành lưới ->
  tạo bounding box ôm sát đúng vỉ thuốc.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np


def _iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(1, (ax2 - ax1) * (ay2 - ay1)))
    area_b = float(max(1, (bx2 - bx1) * (by2 - by1)))
    return inter / (area_a + area_b - inter)


class BlisterPackDetector:
    """Phát hiện vùng vỉ thuốc thực sự bằng phân cụm lưới hốc viên thuốc (không phụ thuộc màu)."""

    def __init__(self, min_pills: int = 4):
        self.min_pills = min_pills

    def _find_pill_clusters(self, frame_bgr: np.ndarray) -> List[Tuple[int, Tuple[int, int, int, int]]]:
        """
        Tìm các blob dạng viên/hốc thuốc (sáng hoặc tối cục bộ) và gom cụm theo khoảng cách không gian
        + độ đồng đều kích thước. Trả về list[(pill_count, (x1, y1, x2, y2))].
        """
        h, w = frame_bgr.shape[:2]
        total_area = float(h * w)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Kiểm tra cả hốc sáng trên nền tối (vd: viên trắng trên vỉ đỏ/xanh) và hốc tối trên nền sáng
        masks = [
            cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, -8),
            cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 8),
        ]

        results: List[Tuple[int, Tuple[int, int, int, int]]] = []
        for mask in masks:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            blobs: List[Tuple[float, float, float, int, int, int, int]] = []
            for c in contours:
                area = cv2.contourArea(c)
                if area < total_area * 0.0012 or area > total_area * 0.05:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                if bw < 8 or bh < 6:
                    continue
                aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))
                if aspect > 3.2:
                    continue
                extent = area / float(max(1, bw * bh))
                if extent < 0.52:
                    continue
                cx, cy = x + bw * 0.5, y + bh * 0.5
                blobs.append((cx, cy, area, x, y, x + bw, y + bh))

            if len(blobs) < self.min_pills:
                continue

            # Gom cụm các viên có kích thước tương đồng và nằm gần nhau (dạng lưới vỉ thuốc)
            visited = [False] * len(blobs)
            for i in range(len(blobs)):
                if visited[i]:
                    continue
                cluster = [i]
                visited[i] = True
                queue = [i]
                while queue:
                    cur = queue.pop()
                    cx1, cy1, a1, x1, y1, x2, y2 = blobs[cur]
                    size1 = max(x2 - x1, y2 - y1)
                    max_dist = max(size1 * 3.0, 28.0)
                    for j in range(len(blobs)):
                        if visited[j]:
                            continue
                        cx2, cy2, a2, _, _, _, _ = blobs[j]
                        if not (0.48 * a1 <= a2 <= 2.1 * a1):
                            continue
                        dist = ((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5
                        if dist <= max_dist:
                            visited[j] = True
                            cluster.append(j)
                            queue.append(j)

                if len(cluster) >= self.min_pills:
                    xs1 = [blobs[k][3] for k in cluster]
                    ys1 = [blobs[k][4] for k in cluster]
                    xs2 = [blobs[k][5] for k in cluster]
                    ys2 = [blobs[k][6] for k in cluster]
                    bx1, by1, bx2, by2 = min(xs1), min(ys1), max(xs2), max(ys2)
                    bw, bh = bx2 - bx1, by2 - by1
                    aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))
                    # Lưới vỉ thuốc phải là hình chữ nhật gọn (tỷ lệ 1.05..4.0) và không chiếm > 70% toàn khung
                    if 1.05 <= aspect <= 4.0 and (bw * bh) <= total_area * 0.70 and bw >= 50 and bh >= 35:
                        pad_x = int(bw * 0.14)
                        pad_y = int(bh * 0.18)
                        box = (
                            max(0, bx1 - pad_x),
                            max(0, by1 - pad_y),
                            min(w, bx2 + pad_x),
                            min(h, by2 + pad_y),
                        )
                        results.append((len(cluster), box))

        results.sort(key=lambda item: item[0], reverse=True)
        return results

    def find_blister_candidates(
        self,
        frame_bgr: np.ndarray,
        hand_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
        face_boxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> List[Tuple[int, int, int, int]]:
        """Trả về tối đa 3 bounding box ôm sát vỉ thuốc thực sự (đã lọc trùng)."""
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        clusters = self._find_pill_clusters(frame_bgr)
        hand_boxes = hand_boxes or []
        face_boxes = face_boxes or []
        candidates: List[Tuple[bool, int, Tuple[int, int, int, int]]] = []
        for pill_count, box in clusters:
            if any(_iou(box, face) >= 0.15 for face in face_boxes):
                continue
            overlaps_hand = any(_iou(box, hand) >= 0.05 for hand in hand_boxes)
            candidates.append((overlaps_hand, pill_count, box))

        # Prefer boxes associated with a hand, then larger pill clusters.
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        unique_boxes: List[Tuple[int, int, int, int]] = []
        for _, _, box in candidates:
            if any(_iou(box, ub) > 0.55 for ub in unique_boxes):
                continue
            unique_boxes.append(box)
            if len(unique_boxes) >= 3:
                break
        return unique_boxes
