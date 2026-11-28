"""
Cảnh báo rung (Haptic) & âm thanh bíp tăng dần theo khoảng cách vật cản.
Ngưỡng mặc định:
- CRITICAL: 0 < distance_m < 1.0m (rung liên hồi + bíp nhanh, tần số cao)
- WARNING:  1.0m <= distance_m < 1.5m (rung cảnh báo + bíp vừa)
- SAFE:     distance_m >= 1.5m (không cảnh báo)
- UNKNOWN:  None, bool, NaN, inf, hoặc <= 0.0m (không cảnh báo giả)
"""

import math
import unicodedata
from typing import Any, Dict, List, Optional


_DIRECTION_ALIASES = {
    "trái": "Trái",
    "trai": "Trái",
    "left": "Trái",
    "hơi lệch bên trái": "Trái",
    "phải": "Phải",
    "phai": "Phải",
    "right": "Phải",
    "hơi lệch bên phải": "Phải",
    "giữa": "Giữa",
    "giua": "Giữa",
    "center": "Giữa",
    "centre": "Giữa",
    "ngay chính diện": "Giữa",
    "trước": "Giữa",
    "truoc": "Giữa",
}

_LABEL_VI = {
    "chair": "ghế",
    "bench": "ghế băng",
    "stool": "ghế đẩu",
    "dining_table": "bàn",
    "dining table": "bàn",
    "table": "bàn",
    "coffee_table": "bàn",
    "coffee table": "bàn",
    "desk": "bàn",
    "kitchen_&_dining_room_table": "bàn",
    "kitchen & dining room table": "bàn",
    "sofa": "ghế sofa",
    "couch": "ghế sofa",
    "studio_couch": "ghế sofa",
    "studio couch": "ghế sofa",
    "sofa_bed": "ghế sofa",
    "sofa bed": "ghế sofa",
    "loveseat": "ghế sofa",
    "door": "cửa",
    "stairs": "cầu thang",
    "staircase": "cầu thang",
    "stairway": "cầu thang",
    "stair": "cầu thang",
    "fan": "quạt",
    "mechanical_fan": "quạt",
    "mechanical fan": "quạt",
    "ceiling_fan": "quạt trần",
    "ceiling fan": "quạt trần",
    "wardrobe": "tủ quần áo",
    "closet": "tủ quần áo",
    "cabinet": "tủ",
    "cabinetry": "tủ",
    "cupboard": "tủ",
    "bathroom_cabinet": "tủ",
    "filing_cabinet": "tủ",
    "filing cabinet": "tủ",
    "chest_of_drawers": "tủ",
    "chest of drawers": "tủ",
    "nightstand": "tủ",
    "bookcase": "kệ sách",
    "shelf": "kệ",
    "slippers": "dép",
    "slipper": "dép",
    "sandal": "dép",
    "sandals": "dép",
    "footwear": "giày dép",
    "shoe": "giày",
    "shoes": "giày dép",
    "boot": "giày",
    "person": "người",
    "man": "người",
    "woman": "người",
    "boy": "người",
    "girl": "người",
    "bed": "giường",
    "infant_bed": "giường",
    "tv": "tivi",
    "television": "tivi",
    "potted_plant": "chậu cây",
    "potted plant": "chậu cây",
    "houseplant": "chậu cây",
    "flowerpot": "chậu cây",
    "plant": "cây cảnh",
    "bottle": "chai",
    "cup": "cốc",
    "coffee_cup": "cốc",
    "coffee cup": "cốc",
    "mug": "cốc",
    "backpack": "ba lô",
    "luggage_and_bags": "ba lô",
    "luggage and bags": "ba lô",
    "suitcase": "vali",
    "clock": "đồng hồ",
    "wall_clock": "đồng hồ",
    "wall clock": "đồng hồ",
    "alarm_clock": "đồng hồ",
    "alarm clock": "đồng hồ",
    "digital_clock": "đồng hồ",
    "digital clock": "đồng hồ",
    "refrigerator": "tủ lạnh",
    "laptop": "máy tính xách tay",
    "bicycle": "xe đạp",
    "motorcycle": "xe máy",
}


def _normalize_direction(direction: Optional[str]) -> str:
    if not direction or not isinstance(direction, str):
        return "Giữa"
    key = direction.strip().lower()
    return _DIRECTION_ALIASES.get(key, "Giữa")


def _format_object_name(label: Optional[str]) -> str:
    if not label or not isinstance(label, str):
        return "vật cản"
    nfc = unicodedata.normalize("NFC", label)
    cleaned = " ".join(nfc.strip().lower().split())
    if not cleaned:
        return "vật cản"
    if cleaned in _LABEL_VI:
        return _LABEL_VI[cleaned]
    underscored = cleaned.replace("-", "_").replace(" ", "_")
    return _LABEL_VI.get(underscored, nfc.strip())


def _direction_phrase(norm_dir: str) -> str:
    if norm_dir == "Trái":
        return "bên trái"
    if norm_dir == "Phải":
        return "bên phải"
    return "trước"


def _parse_valid_distance(distance_m: Any) -> Optional[float]:
    if distance_m is None or isinstance(distance_m, bool):
        return None
    if not isinstance(distance_m, (int, float)):
        return None
    val = float(distance_m)
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


class HapticProximityAlert:
    """Sinh tín hiệu rung (ms), nhịp bíp (ms/Hz) và lời nhắc tiếng Việt theo khoảng cách."""

    def __init__(self, critical_m: float = 1.0, warning_m: float = 1.5):
        if (
            isinstance(critical_m, bool)
            or isinstance(warning_m, bool)
            or not isinstance(critical_m, (int, float))
            or not isinstance(warning_m, (int, float))
            or not math.isfinite(float(critical_m))
            or not math.isfinite(float(warning_m))
        ):
            raise ValueError("Ngưỡng cảnh báo phải là số hữu hạn.")
        if critical_m <= 0.0:
            raise ValueError("critical_m phải > 0.0")
        if warning_m < critical_m:
            raise ValueError("warning_m phải >= critical_m")
        self.critical_m = float(critical_m)
        self.warning_m = float(warning_m)

    def evaluate(
        self,
        distance_m: Optional[float],
        label: Optional[str] = None,
        direction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Đánh giá mức cảnh báo rung & âm thanh cho một vật cản."""
        norm_dir = _normalize_direction(direction)
        valid_dist = _parse_valid_distance(distance_m)

        if valid_dist is None:
            return {
                "level": "UNKNOWN",
                "should_alert": False,
                "distance_m": None,
                "label": label,
                "direction": norm_dir,
                "vibration_pattern_ms": [],
                "beep_interval_ms": None,
                "beep_freq_hz": 0,
                "voice_prompt": "",
            }

        obj_text = _format_object_name(label)
        dir_text = _direction_phrase(norm_dir)

        if valid_dist < self.critical_m:
            ratio = valid_dist / self.critical_m
            beep_interval_ms = int(round(max(120, min(280, 120 + 160 * ratio))))
            beep_freq_hz = int(round(max(1100, min(1400, 1400 - 300 * ratio))))
            return {
                "level": "CRITICAL",
                "should_alert": True,
                "distance_m": round(valid_dist, 3),
                "label": label,
                "direction": norm_dir,
                "vibration_pattern_ms": [250, 80, 250, 80, 250],
                "beep_interval_ms": beep_interval_ms,
                "beep_freq_hz": beep_freq_hz,
                "voice_prompt": f"Cảnh báo gần! Phía {dir_text} có {obj_text} cách {valid_dist:.1f} mét.",
            }

        if valid_dist < self.warning_m:
            span = max(self.warning_m - self.critical_m, 1e-6)
            ratio = (valid_dist - self.critical_m) / span
            beep_interval_ms = int(round(350 + 300 * ratio))
            beep_freq_hz = int(round(900 - 150 * ratio))
            return {
                "level": "WARNING",
                "should_alert": True,
                "distance_m": round(valid_dist, 3),
                "label": label,
                "direction": norm_dir,
                "vibration_pattern_ms": [150, 200, 150],
                "beep_interval_ms": beep_interval_ms,
                "beep_freq_hz": beep_freq_hz,
                "voice_prompt": f"Chú ý: phía {dir_text} có {obj_text} cách {valid_dist:.1f} mét.",
            }

        return {
            "level": "SAFE",
            "should_alert": False,
            "distance_m": round(valid_dist, 3),
            "label": label,
            "direction": norm_dir,
            "vibration_pattern_ms": [],
            "beep_interval_ms": None,
            "beep_freq_hz": 0,
            "voice_prompt": "",
        }

    def evaluate_obstacle(
        self,
        distance_m: Optional[float],
        label: Optional[str] = None,
        direction: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Alias cho `evaluate()`."""
        return self.evaluate(distance_m=distance_m, label=label, direction=direction)

    def evaluate_obstacles(self, obstacles: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
        """Chọn vật cản gần nhất hợp lệ trong danh sách để kích hoạt cảnh báo ưu tiên."""
        if not obstacles:
            return self.evaluate(None)

        nearest: Optional[Dict[str, Any]] = None
        nearest_dist: Optional[float] = None
        for obs in obstacles:
            if not isinstance(obs, dict):
                continue
            cand = obs.get("raw_distance_m")
            if cand is None:
                cand = obs.get("distance_m")
            d = _parse_valid_distance(cand)
            if d is None:
                continue
            if nearest_dist is None or d < nearest_dist:
                nearest_dist = d
                nearest = obs

        if nearest is None or nearest_dist is None:
            return self.evaluate(None)

        return self.evaluate(
            distance_m=nearest_dist,
            label=nearest.get("label"),
            direction=nearest.get("direction"),
        )


def evaluate_haptic_alert(
    distance_m: Optional[float],
    label: Optional[str] = None,
    direction: Optional[str] = None,
    critical_m: float = 1.0,
    warning_m: float = 1.5,
) -> Dict[str, Any]:
    """Hàm tiện ích đánh giá cảnh báo rung & âm thanh cho một khoảng cách."""
    engine = HapticProximityAlert(critical_m=critical_m, warning_m=warning_m)
    return engine.evaluate(distance_m=distance_m, label=label, direction=direction)
