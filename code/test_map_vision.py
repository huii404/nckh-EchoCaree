"""
Bộ kiểm thử đơn vị, tích hợp & benchmark cho Milestone 2 (`code/map_vision/`).
Chạy tự động qua:
    python -m unittest discover -s code -p "test_*.py" -v
"""

import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import cv2
import numpy as np

CODE_DIR = Path(__file__).resolve().parent
BASE_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from main_pipeline import BlindAssistPipeline
from map_vision import (
    HapticProximityAlert,
    IndoorLandmarkLocalizer,
    MapDriftDetector,
    MetricDepthEstimator,
    check_map_drift,
    evaluate_haptic_alert,
)
from map_vision.drift_detector import _canonical_label, _to_contiguous_rgb_uint8

DEFAULT_MAP_PATH = BASE_DIR / "configs" / "indoor_map_sample.json"
DEFAULT_CONFIG_PATH = BASE_DIR / "configs" / "medical_profile_sample.json"
DEFAULT_INDOOR_DATASET_DIR = BASE_DIR / "train_data" / "raw" / "indoor_maps"


def _draw_room_backdrop(width: int = 640, height: int = 480) -> np.ndarray:
    img = np.full((height, width, 3), 220, dtype=np.uint8)
    horizon = int(height * 0.60)
    for y in range(horizon):
        v = 210 - y // 12
        img[y, :] = (v, v + 2, v + 8)
    for y in range(horizon, height):
        dy = y - horizon
        img[y, :] = (max(60, 145 - dy // 5), max(70, 160 - dy // 5), max(80, 175 - dy // 5))
    cv2.line(img, (0, horizon), (width, horizon), (140, 135, 130), 2)
    return img


def _draw_wall_clock(img: np.ndarray, cx: int, cy: int, radius: int = 42) -> None:
    cv2.circle(img, (cx, cy), radius, (40, 40, 40), -1)
    cv2.circle(img, (cx, cy), max(4, radius - 6), (250, 250, 250), -1)
    for a in range(0, 360, 30):
        px = int(cx + (radius - 14) * math.sin(math.radians(a)))
        py = int(cy - (radius - 14) * math.cos(math.radians(a)))
        cv2.circle(img, (px, py), 2, (20, 20, 20), -1)
    cv2.line(img, (cx, cy), (cx, cy - int(radius * 0.68)), (20, 20, 20), 3)
    cv2.line(img, (cx, cy), (cx + int(radius * 0.48), cy + 8), (20, 20, 20), 2)


def _draw_slatted_chair(img: np.ndarray, cx: int, cy: int) -> None:
    cv2.ellipse(img, (cx, cy + 115), (70, 18), 0, 0, 360, (115, 120, 125), -1)
    cv2.rectangle(img, (cx - 48, cy - 95), (cx - 38, cy + 20), (35, 55, 95), -1)
    cv2.rectangle(img, (cx + 38, cy - 95), (cx + 48, cy + 20), (35, 55, 95), -1)
    cv2.rectangle(img, (cx - 48, cy - 95), (cx + 48, cy - 70), (50, 78, 128), -1)
    for sx in (-20, 0, 20):
        cv2.rectangle(img, (cx + sx - 5, cy - 70), (cx + sx + 5, cy + 10), (45, 70, 118), -1)
    cv2.fillPoly(
        img,
        [np.array([[cx - 48, cy + 10], [cx + 48, cy + 10], [cx + 64, cy + 38], [cx - 64, cy + 38]])],
        (58, 88, 140),
    )
    cv2.rectangle(img, (cx - 64, cy + 38), (cx + 64, cy + 50), (38, 60, 102), -1)
    for lx in (cx - 56, cx - 38, cx + 38, cx + 56):
        cv2.rectangle(img, (lx - 4, cy + 48), (lx + 4, cy + 120), (32, 50, 88), -1)


def _draw_corridor_depth_scene(near_obstacle: bool = True) -> np.ndarray:
    img = np.full((480, 640, 3), 230, dtype=np.uint8)
    for y in range(180):
        c = int(245 - y * 0.45)
        img[y, :] = (c, c, c)
    for y in range(280, 480):
        c = int(100 + (y - 280) * 0.55)
        img[y, :] = (c - 15, c, c + 15)
    # Tường hai bên tạo chiều sâu phối cảnh
    cv2.fillPoly(img, [np.array([[0, 0], [240, 170], [240, 285], [0, 440]])], (195, 195, 200))
    cv2.fillPoly(img, [np.array([[640, 0], [400, 170], [400, 285], [640, 440]])], (195, 195, 200))
    for y in (80, 140, 210, 340):
        cv2.line(img, (0, y), (240, 170 + (y * 115) // 480), (145, 145, 150), 2)
        cv2.line(img, (640, y), (400, 170 + (y * 115) // 480), (145, 145, 150), 2)
    # Tường cuối & cửa ở xa
    cv2.rectangle(img, (240, 170), (400, 285), (150, 150, 155), -1)
    cv2.rectangle(img, (295, 195), (345, 285), (75, 55, 45), -1)
    if near_obstacle:
        # Vật cản lớn ở tiền cảnh gần (góc dưới-trái, không chồng lấp vùng cửa ở xa)
        cv2.rectangle(img, (40, 250), (230, 460), (45, 75, 130), -1)
        cv2.rectangle(img, (40, 250), (230, 275), (80, 115, 170), -1)
    return cv2.GaussianBlur(img, (3, 3), 0.6)


def ensure_indoor_benchmark_dataset(dataset_dir: Optional[str] = None) -> Path:
    """
    Tạo bộ ảnh & kịch bản kiểm thử nội thất tất định dưới `train_data/raw/indoor_maps/`
    nếu chưa tồn tại (do `train_data/raw/*` được gitignore).
    """
    root = Path(dataset_dir) if dataset_dir is not None else DEFAULT_INDOOR_DATASET_DIR
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"

    scene_specs = [
        ("scene_left_clock.png", "clock", 110, 120, "Trái", 0.25, 3.8),
        ("scene_center_clock.png", "clock", 320, 120, "Giữa", 0.25, 3.8),
        ("scene_right_clock.png", "clock", 530, 120, "Phải", 0.25, 3.8),
        ("scene_right_chair.png", "chair", 500, 250, "Phải", 0.22, 2.2),
    ]

    scenes_meta: List[Dict[str, Any]] = []
    for fname, label, cx, cy, direction, rec_thresh, ref_dist in scene_specs:
        img = _draw_room_backdrop(640, 480)
        if label == "clock":
            _draw_wall_clock(img, cx, cy, radius=42)
            bbox_hint = [cx - 44, cy - 44, cx + 44, cy + 44]
        else:
            _draw_slatted_chair(img, cx, cy)
            bbox_hint = [cx - 65, cy - 95, cx + 65, cy + 120]
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        cv2.imwrite(str(root / fname), img)
        scenes_meta.append(
            {
                "filename": fname,
                "expected_label": label,
                "expected_direction": direction,
                "score_threshold": rec_thresh,
                "bbox_hint": bbox_hint,
                "reference_distance_m": ref_dist,
            }
        )

    corridor_path = root / "scene_corridor_chair.png"
    cv2.imwrite(str(corridor_path), _draw_corridor_depth_scene(near_obstacle=True))

    manifest = {
        "version": "1.0",
        "scenes": scenes_meta,
        "corridor_depth_scene": {
            "filename": "scene_corridor_chair.png",
            "near_bbox": [50, 260, 220, 450],
            "far_bbox": [285, 185, 355, 275],
        },
        "localization_cases": [
            {
                "name": "three_landmarks_exact",
                "observations": [
                    {"label": "door", "distance_m": 2.5},
                    {"label": "dining_table", "distance_m": math.hypot(2.5 - 4.0, 3.5 - 3.0)},
                    {"label": "sofa", "distance_m": math.hypot(2.5 - 1.0, 3.5 - 2.5)},
                ],
                "ground_truth": [2.5, 3.5],
            },
            {
                "name": "three_landmarks_noisy",
                "observations": [
                    {"label": "door", "distance_m": 2.58},
                    {"label": "dining table", "distance_m": math.hypot(2.5 - 4.0, 3.5 - 3.0) - 0.06},
                    {"label": "couch", "distance_m": math.hypot(2.5 - 1.0, 3.5 - 2.5) + 0.05},
                ],
                "ground_truth": [2.5, 3.5],
            },
            {
                "name": "two_landmarks_disambiguated",
                "observations": [
                    {"label": "door", "distance_m": 2.5, "angle_deg": 0.0},
                    {"label": "dining_table", "distance_m": 1.5, "angle_deg": 45.0},
                ],
                "ground_truth": [2.586, 3.501],
            },
        ],
        "drift_cases": [
            {
                "name": "stationary_chair",
                "user_position": {"x_m": 2.5, "y_m": 3.0},
                "user_heading_deg": 90.0,
                "detected_objects": [{"label": "chair", "distance_m": 1.0, "angle_deg": 0.0}],
                "expected_has_drift": False,
            },
            {
                "name": "moved_chair_vietnamese_alias",
                "user_position": {"x_m": 2.5, "y_m": 3.0},
                "user_heading_deg": 90.0,
                "detected_objects": [{"label": "ghế", "distance_m": 2.2, "angle_deg": 0.0}],
                "expected_has_drift": True,
            },
            {
                "name": "static_landmark_ignored",
                "user_position": {"x_m": 2.5, "y_m": 3.5},
                "user_heading_deg": 0.0,
                "detected_objects": [
                    {"label": "door", "distance_m": 2.5, "angle_deg": 0.0},
                    {"label": "couch", "distance_m": 1.8, "angle_deg": -120.0},
                ],
                "expected_has_drift": False,
            },
            {
                "name": "moved_fan",
                "user_position": {"x_m": 1.8, "y_m": 2.5},
                "user_heading_deg": 0.0,
                "detected_objects": [{"label": "quạt", "distance_m": 2.6, "angle_deg": 0.0}],
                "expected_has_drift": True,
            },
        ],
        "haptic_cases": [
            {"distance_m": 0.45, "expected_level": "CRITICAL", "expected_alert": True},
            {"distance_m": 0.99, "expected_level": "CRITICAL", "expected_alert": True},
            {"distance_m": 1.00, "expected_level": "WARNING", "expected_alert": True},
            {"distance_m": 1.35, "expected_level": "WARNING", "expected_alert": True},
            {"distance_m": 1.50, "expected_level": "SAFE", "expected_alert": False},
            {"distance_m": 2.80, "expected_level": "SAFE", "expected_alert": False},
            {"distance_m": 0.0, "expected_level": "UNKNOWN", "expected_alert": False},
            {"distance_m": None, "expected_level": "UNKNOWN", "expected_alert": False},
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return root


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def run_map_vision_benchmark(dataset_dir: Optional[str] = None) -> Dict[str, Any]:
    """
    Chạy đánh giá thực nghiệm offline cho toàn bộ 4 module `code/map_vision/`:
    Precision, Recall, F1-Score, Depth MAE (m), Localization RMSE (m) & độ trễ CPU (ms).
    """
    root = ensure_indoor_benchmark_dataset(dataset_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))

    # 1. Object Detection (YOLOv8-OIV7 / MediaPipe fallback)
    det_tp = det_fp = det_fn = 0
    dir_correct = 0
    det_latencies: List[float] = []
    detectors_by_thresh: Dict[float, MapDriftDetector] = {}

    # 2. Metric Depth (Depth-Anything-V2-Metric-Indoor-Small-hf)
    depth_estimator = MetricDepthEstimator(local_files_only=True)
    depth_estimator.ensure_loaded(strict=False)
    depth_errors: List[float] = []
    depth_latencies: List[float] = []
    pinhole_calibrated = False

    for scene in manifest["scenes"]:
        img = cv2.imread(str(root / scene["filename"]))
        thresh = float(scene.get("score_threshold", 0.35))
        if thresh not in detectors_by_thresh:
            detectors_by_thresh[thresh] = MapDriftDetector(
                reference_map_path=str(DEFAULT_MAP_PATH),
                score_threshold=thresh,
            )
        detector = detectors_by_thresh[thresh]

        t0 = time.perf_counter()
        preds = detector.detect_objects(img)
        det_latencies.append((time.perf_counter() - t0) * 1000.0)

        exp_label = scene["expected_label"]
        exp_dir = scene["expected_direction"]
        matched_pred = next((p for p in preds if p["label"] == exp_label), None)
        if matched_pred is not None:
            det_tp += 1
            if matched_pred["direction"] == exp_dir:
                dir_correct += 1
            det_fp += max(0, len(preds) - 1)
        else:
            det_fn += 1
            det_fp += len(preds)

        t1 = time.perf_counter()
        dmap = depth_estimator.predict_depth_map(img)
        depth_latencies.append((time.perf_counter() - t1) * 1000.0)

        bbox = tuple(matched_pred["bbox"]) if matched_pred is not None else tuple(scene["bbox_hint"])
        raw_d = depth_estimator.estimate_object_distance_raw_m(dmap, bbox, core_ratio=0.35, pinhole_scale=1.0)
        if not pinhole_calibrated and raw_d > 0.0:
            # Hiệu chuẩn tỷ lệ một lần từ cảnh đầu tiên (mô phỏng vật mốc chuẩn)
            depth_estimator.pinhole_scale = max(0.5, min(2.0, scene["reference_distance_m"] / raw_d))
            pinhole_calibrated = True
        cal_d = depth_estimator.estimate_object_distance_raw_m(dmap, bbox, core_ratio=0.35)
        depth_errors.append(abs(cal_d - float(scene["reference_distance_m"])))

    # Corridor near vs far ordering check
    corridor_spec = manifest["corridor_depth_scene"]
    corridor_img = cv2.imread(str(root / corridor_spec["filename"]))
    t1 = time.perf_counter()
    corridor_dmap = depth_estimator.predict_depth_map(corridor_img)
    depth_latencies.append((time.perf_counter() - t1) * 1000.0)
    near_d = depth_estimator.estimate_object_distance_raw_m(corridor_dmap, tuple(corridor_spec["near_bbox"]))
    far_d = depth_estimator.estimate_object_distance_raw_m(corridor_dmap, tuple(corridor_spec["far_bbox"]))

    # 3. Localization (IndoorLandmarkLocalizer)
    localizer = IndoorLandmarkLocalizer(reference_map_path=str(DEFAULT_MAP_PATH))
    loc_sq_errors: List[float] = []
    loc_latencies: List[float] = []
    for case in manifest["localization_cases"]:
        t0 = time.perf_counter()
        res = localizer.estimate_user_position(case["observations"])
        loc_latencies.append((time.perf_counter() - t0) * 1000.0)
        if res is not None:
            gx, gy = case["ground_truth"]
            err = math.hypot(res["x_m"] - gx, res["y_m"] - gy)
            loc_sq_errors.append(err ** 2)

    # 4. World-Coord Map Drift
    drift_detector = MapDriftDetector(reference_map_path=str(DEFAULT_MAP_PATH))
    drift_tp = drift_fp = drift_fn = 0
    drift_latencies: List[float] = []
    for case in manifest["drift_cases"]:
        t0 = time.perf_counter()
        res = drift_detector.check_drift(
            detected_objects=case["detected_objects"],
            user_position=case["user_position"],
            user_heading_deg=case["user_heading_deg"],
        )
        drift_latencies.append((time.perf_counter() - t0) * 1000.0)
        pred_b = bool(res["has_drift"])
        exp_b = bool(case["expected_has_drift"])
        if pred_b and exp_b:
            drift_tp += 1
        elif pred_b and not exp_b:
            drift_fp += 1
        elif not pred_b and exp_b:
            drift_fn += 1

    # 5. Haptic Proximity Alert
    haptic = HapticProximityAlert(critical_m=1.0, warning_m=1.5)
    hap_tp = hap_fp = hap_fn = hap_tier_ok = 0
    hap_latencies: List[float] = []
    for case in manifest["haptic_cases"]:
        t0 = time.perf_counter()
        res = haptic.evaluate(case["distance_m"], label="chair", direction="Giữa")
        hap_latencies.append((time.perf_counter() - t0) * 1000.0)
        if res["level"] == case["expected_level"]:
            hap_tier_ok += 1
        pred_b = bool(res["should_alert"])
        exp_b = bool(case["expected_alert"])
        if pred_b and exp_b:
            hap_tp += 1
        elif pred_b and not exp_b:
            hap_fp += 1
        elif not pred_b and exp_b:
            hap_fn += 1

    det_prf = _prf(det_tp, det_fp, det_fn)
    drift_prf = _prf(drift_tp, drift_fp, drift_fn)
    hap_prf = _prf(hap_tp, hap_fp, hap_fn)

    det_ms = round(sum(det_latencies) / max(1, len(det_latencies)), 2)
    depth_ms = round(sum(depth_latencies) / max(1, len(depth_latencies)), 2)
    loc_ms = round(sum(loc_latencies) / max(1, len(loc_latencies)), 3)
    drift_ms = round(sum(drift_latencies) / max(1, len(drift_latencies)), 3)
    hap_ms = round(sum(hap_latencies) / max(1, len(hap_latencies)), 3)

    depth_mae = round(sum(depth_errors) / max(1, len(depth_errors)), 3)
    loc_rmse = round(math.sqrt(sum(loc_sq_errors) / max(1, len(loc_sq_errors))), 4)

    return {
        "dataset_dir": str(root),
        "detection": {
            **det_prf,
            "direction_accuracy": round(dir_correct / max(1, len(manifest["scenes"])), 4),
            "avg_latency_ms": det_ms,
        },
        "depth": {
            "model_loaded": depth_estimator.model is not None,
            "mae_m": depth_mae,
            "corridor_near_m": round(near_d, 3),
            "corridor_far_m": round(far_d, 3),
            "near_lt_far": near_d < far_d,
            "avg_latency_ms": depth_ms,
        },
        "localization": {
            "rmse_m": loc_rmse,
            "avg_latency_ms": loc_ms,
        },
        "drift": {
            **drift_prf,
            "avg_latency_ms": drift_ms,
        },
        "haptic": {
            **hap_prf,
            "tier_accuracy": round(hap_tier_ok / max(1, len(manifest["haptic_cases"])), 4),
            "avg_latency_ms": hap_ms,
        },
        "summary_rows": [
            {
                "module": "map_vision.object_detector",
                **det_prf,
                "metric_note": f"dir_acc={round(dir_correct / max(1, len(manifest['scenes'])), 2)}",
                "latency_ms": det_ms,
            },
            {
                "module": "map_vision.depth_estimator",
                "precision": None,
                "recall": None,
                "f1_score": None,
                "metric_note": f"MAE={depth_mae}m",
                "latency_ms": depth_ms,
            },
            {
                "module": "map_vision.localizer",
                "precision": None,
                "recall": None,
                "f1_score": None,
                "metric_note": f"RMSE={loc_rmse}m",
                "latency_ms": loc_ms,
            },
            {
                "module": "map_vision.drift_detector",
                **drift_prf,
                "metric_note": "world_coord_drift",
                "latency_ms": drift_ms,
            },
            {
                "module": "map_vision.haptic_alert",
                **hap_prf,
                "metric_note": f"tier_acc={round(hap_tier_ok / max(1, len(manifest['haptic_cases'])), 2)}",
                "latency_ms": hap_ms,
            },
        ],
    }


class TestPackageExportsAndSanitization(unittest.TestCase):
    def test_package_exports(self):
        self.assertIsNotNone(MapDriftDetector)
        self.assertIsNotNone(check_map_drift)
        self.assertIsNotNone(MetricDepthEstimator)
        self.assertIsNotNone(IndoorLandmarkLocalizer)
        self.assertIsNotNone(HapticProximityAlert)
        self.assertIsNotNone(evaluate_haptic_alert)

    def test_to_contiguous_rgb_uint8_sanitizes_all_formats(self):
        rgb = np.zeros((20, 30, 3), dtype=np.uint8)
        rgb[:, :, 0] = 200  # R
        rgb[:, :, 2] = 50   # B

        # Non-contiguous BGR slice
        bgr_slice = rgb[:, :, ::-1]
        self.assertFalse(bgr_slice.flags["C_CONTIGUOUS"])
        out_from_bgr = _to_contiguous_rgb_uint8(bgr_slice, assume_bgr=True)
        self.assertTrue(out_from_bgr.flags["C_CONTIGUOUS"])
        self.assertEqual(out_from_bgr.dtype, np.uint8)
        self.assertEqual(out_from_bgr.shape, (20, 30, 3))
        self.assertTrue(np.array_equal(out_from_bgr, rgb))

        # Grayscale 2D and 3D (H, W, 1)
        gray_2d = np.full((10, 12), 128, dtype=np.uint8)
        gray_3d = np.full((10, 12, 1), 128, dtype=np.uint8)
        for g in (gray_2d, gray_3d):
            out = _to_contiguous_rgb_uint8(g)
            self.assertEqual(out.shape, (10, 12, 3))
            self.assertEqual(int(out[0, 0, 0]), 128)
            self.assertEqual(int(out[0, 0, 2]), 128)

        # BGRA 4-channel
        bgra = np.zeros((8, 9, 4), dtype=np.uint8)
        bgra[:, :, 0] = 10   # B
        bgra[:, :, 2] = 220  # R
        bgra[:, :, 3] = 255
        out_bgra = _to_contiguous_rgb_uint8(bgra, assume_bgr=True)
        self.assertEqual(out_bgra.shape, (8, 9, 3))
        self.assertEqual(tuple(out_bgra[0, 0]), (220, 0, 10))

        # Float [0, 1] and 1x1
        flt = np.array([[[0.0, 0.5, 1.0]]], dtype=np.float32)
        out_flt = _to_contiguous_rgb_uint8(flt, assume_bgr=False)
        self.assertEqual(out_flt.shape, (1, 1, 3))
        self.assertEqual(out_flt.dtype, np.uint8)
        self.assertEqual(tuple(out_flt[0, 0]), (0, 128, 255))

        # Invalid/empty
        self.assertIsNone(_to_contiguous_rgb_uint8(None))
        self.assertIsNone(_to_contiguous_rgb_uint8(np.empty((0, 0, 3), dtype=np.uint8)))

    def test_label_normalization_aliases(self):
        self.assertEqual(_canonical_label("dining table"), "dining_table")
        self.assertEqual(_canonical_label("Bàn ăn"), "dining_table")
        self.assertEqual(_canonical_label("couch"), "sofa")
        self.assertEqual(_canonical_label("Ghế"), "chair")
        self.assertEqual(_canonical_label("quạt"), "fan")
        self.assertEqual(_canonical_label("Cửa"), "door")


class TestHapticAlert(unittest.TestCase):
    def test_tiers_and_escalation(self):
        engine = HapticProximityAlert(critical_m=1.0, warning_m=1.5)

        crit_close = engine.evaluate(0.4, label="chair", direction="Trái")
        crit_edge = engine.evaluate(0.99, label="chair", direction="Trái")
        warn_edge = engine.evaluate(1.0, label="chair", direction="Phải")
        warn_mid = engine.evaluate(1.3, label="dining table", direction="center")
        safe_edge = engine.evaluate(1.5, label="sofa", direction="Giữa")

        self.assertEqual(crit_close["level"], "CRITICAL")
        self.assertEqual(crit_edge["level"], "CRITICAL")
        self.assertTrue(crit_close["should_alert"])
        self.assertEqual(warn_edge["level"], "WARNING")
        self.assertEqual(warn_mid["level"], "WARNING")
        self.assertTrue(warn_edge["should_alert"])
        self.assertEqual(safe_edge["level"], "SAFE")
        self.assertFalse(safe_edge["should_alert"])
        self.assertEqual(safe_edge["vibration_pattern_ms"], [])

        # Escalating intensity: closer -> shorter beep interval & higher frequency
        self.assertLess(crit_close["beep_interval_ms"], crit_edge["beep_interval_ms"])
        self.assertGreater(crit_close["beep_freq_hz"], crit_edge["beep_freq_hz"])
        self.assertLess(crit_edge["beep_interval_ms"], warn_edge["beep_interval_ms"])
        self.assertGreater(crit_edge["beep_freq_hz"], warn_edge["beep_freq_hz"])

    def test_invalid_distances_return_unknown_without_false_alert(self):
        for bad in (None, 0.0, -0.5, float("nan"), float("inf"), True, False, "1.0"):
            res = evaluate_haptic_alert(bad, label="chair", direction="Giữa")
            self.assertEqual(res["level"], "UNKNOWN", f"Failed on {bad!r}")
            self.assertFalse(res["should_alert"])
            self.assertIsNone(res["beep_interval_ms"])
            self.assertEqual(res["beep_freq_hz"], 0)

    def test_evaluate_obstacles_picks_nearest_valid(self):
        engine = HapticProximityAlert()
        res = engine.evaluate_obstacles(
            [
                {"label": "wall", "distance_m": 0.0, "direction": "Giữa"},
                {"label": "sofa", "distance_m": 2.4, "direction": "Trái"},
                {"label": "chair", "distance_m": 0.75, "direction": "Phải"},
            ]
        )
        self.assertEqual(res["level"], "CRITICAL")
        self.assertEqual(res["label"], "chair")
        self.assertEqual(res["direction"], "Phải")
        self.assertAlmostEqual(res["distance_m"], 0.75, places=3)


class TestIndoorLandmarkLocalizer(unittest.TestCase):
    def setUp(self):
        self.localizer = IndoorLandmarkLocalizer(reference_map_path=str(DEFAULT_MAP_PATH))

    def test_three_non_collinear_landmarks_trilateration(self):
        true_x, true_y = 2.3, 3.8
        obs = [
            {"label": "door", "distance_m": math.hypot(true_x - 2.5, true_y - 6.0)},
            {"label": "dining table", "distance_m": math.hypot(true_x - 4.0, true_y - 3.0)},
            {"label": "couch", "distance_m": math.hypot(true_x - 1.0, true_y - 2.5)},
        ]
        res = self.localizer.estimate_user_position(obs)
        self.assertIsNotNone(res)
        self.assertEqual(res["method"], "least_squares_trilateration")
        self.assertEqual(res["confidence"], "high")
        self.assertLess(math.hypot(res["x_m"] - true_x, res["y_m"] - true_y), 0.02)
        self.assertEqual(len(res["matched_landmarks"]), 3)

    def test_two_landmarks_disambiguation_and_heading_invariance(self):
        # Backward-compat main_pipeline.py case -> C1=(2.59, 3.50), not mirror C2=(4.45, 4.43)
        obs = [
            {"label": "door", "distance_m": 2.5, "angle_deg": 0.0},
            {"label": "dining_table", "distance_m": 1.5, "angle_deg": 45.0},
        ]
        res = self.localizer.estimate_user_position(obs)
        self.assertIsNotNone(res)
        self.assertEqual(res["method"], "circle_intersection_least_squares")
        self.assertAlmostEqual(res["x_m"], 2.59, delta=0.05)
        self.assertAlmostEqual(res["y_m"], 3.50, delta=0.05)

        # Heading-invariant: user rotated +90 deg sees both bearings shifted by -90 deg
        obs_rotated = [
            {"label": "door", "distance_m": 2.5, "angle_deg": -90.0},
            {"label": "dining_table", "distance_m": 1.5, "angle_deg": -45.0},
        ]
        res_rot = self.localizer.estimate_user_position(obs_rotated)
        self.assertAlmostEqual(res_rot["x_m"], res["x_m"], delta=0.05)
        self.assertAlmostEqual(res_rot["y_m"], res["y_m"], delta=0.05)

        # Prior position disambiguation without angle_deg
        res_prior = self.localizer.estimate_user_position(
            [{"label": "door", "distance_m": 2.5}, {"label": "dining_table", "distance_m": 1.5}],
            prior_position=(4.4, 4.4),
        )
        self.assertAlmostEqual(res_prior["x_m"], 4.45, delta=0.05)
        self.assertAlmostEqual(res_prior["y_m"], 4.43, delta=0.05)

    def test_collinear_landmarks_and_fallbacks_never_raise(self):
        with tempfile.TemporaryDirectory() as tmp:
            collinear_map = Path(tmp) / "collinear_map.json"
            collinear_map.write_text(
                json.dumps(
                    {
                        "room_size_m": {"width": 6.0, "length": 6.0},
                        "static_landmarks": [
                            {"label": "door", "position_m": [1.0, 2.0]},
                            {"label": "dining_table", "position_m": [3.0, 2.0]},
                            {"label": "sofa", "position_m": [5.0, 2.0]},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loc = IndoorLandmarkLocalizer(str(collinear_map))
            res = loc.estimate_user_position(
                [
                    {"label": "door", "distance_m": 1.5, "angle_deg": -45.0},
                    {"label": "dining_table", "distance_m": 1.2, "angle_deg": 0.0},
                    {"label": "sofa", "distance_m": 2.0, "angle_deg": 45.0},
                ]
            )
            self.assertIsNotNone(res)
            self.assertEqual(res["method"], "collinear_fallback")
            self.assertEqual(res["confidence"], "low")

        # Single landmark & duplicate deduplication
        res_one = self.localizer.estimate_user_position(
            [
                {"label": "door", "distance_m": 2.0, "angle_deg": 0.0, "score": 0.5},
                {"label": "cửa", "distance_m": 2.5, "angle_deg": 0.0, "score": 0.9},
            ]
        )
        self.assertIsNotNone(res_one)
        self.assertEqual(res_one["method"], "single_landmark_fallback")
        self.assertEqual(res_one["confidence"], "low")
        self.assertEqual(len(res_one["matched_landmarks"]), 1)
        self.assertAlmostEqual(res_one["y_m"], 3.5, places=2)

        # Invalid distances & empty
        self.assertIsNone(self.localizer.estimate_user_position([]))
        self.assertIsNone(
            self.localizer.estimate_user_position(
                [
                    {"label": "door", "distance_m": -1.0},
                    {"label": "sofa", "distance_m": float("nan")},
                    {"label": "dining_table", "distance_m": True},
                ]
            )
        )


class TestMapDriftDetector(unittest.TestCase):
    def test_mediapipe_real_detection_and_image_sanitization(self):
        detector = MapDriftDetector(
            reference_map_path=str(DEFAULT_MAP_PATH),
            score_threshold=0.35,
            backend="mediapipe",
        )
        self.assertIsNotNone(detector.detector, "MediaPipe efficientdet_lite0.tflite phải được nạp")
        self.assertEqual(detector.active_backend, "mediapipe")

        # Tạo cảnh đồng hồ treo tường ở Trái và Phải
        img_left = _draw_room_backdrop(640, 480)
        _draw_wall_clock(img_left, 110, 120, radius=42)
        img_left = cv2.GaussianBlur(img_left, (3, 3), 0.6)

        dets = detector.detect_objects(img_left)
        self.assertTrue(len(dets) >= 1)
        self.assertEqual(dets[0]["label"], "clock")
        self.assertEqual(dets[0]["direction"], "Trái")
        self.assertEqual(len(dets[0]["bbox"]), 4)
        self.assertGreaterEqual(dets[0]["score"], 0.35)

        # Kiểm tra không crash / không lỗi stride trên non-contiguous, grayscale, BGRA, float, 1x1, None
        self.assertEqual(detector.detect_objects(None), [])
        self.assertEqual(detector.detect_objects(np.zeros((1, 1, 3), dtype=np.uint8)), [])
        self.assertEqual(detector.detect_objects(np.zeros((64, 64), dtype=np.uint8)), [])
        self.assertEqual(detector.detect_objects(np.zeros((64, 64, 4), dtype=np.uint8)), [])
        self.assertEqual(detector.detect_objects(np.full((64, 64, 3), 0.5, dtype=np.float32)), [])
        rgb_left = np.ascontiguousarray(img_left[:, :, ::-1])
        non_contig_bgr = rgb_left[:, :, ::-1]
        self.assertFalse(non_contig_bgr.flags["C_CONTIGUOUS"])
        dets_nc = detector.detect_objects(non_contig_bgr)
        self.assertTrue(len(dets_nc) >= 1 and dets_nc[0]["label"] == "clock")

        # Kiểm tra chair detection ở score_threshold=0.22
        chair_det = MapDriftDetector(
            reference_map_path=str(DEFAULT_MAP_PATH),
            score_threshold=0.22,
            backend="mediapipe",
        )
        img_chair = _draw_room_backdrop(640, 480)
        _draw_slatted_chair(img_chair, 500, 250)
        img_chair = cv2.GaussianBlur(img_chair, (3, 3), 0.6)
        chair_res = chair_det.detect_objects(img_chair)
        self.assertTrue(any(d["label"] == "chair" and d["direction"] == "Phải" for d in chair_res))
        detector.close()
        chair_det.close()

    def test_missing_model_degrades_safely(self):
        detector = MapDriftDetector(
            reference_map_path=str(DEFAULT_MAP_PATH),
            model_path="models/nonexistent_model.tflite",
        )
        self.assertIsNone(detector.detector)
        self.assertEqual(detector.detect_objects(np.zeros((100, 100, 3), dtype=np.uint8)), [])

    def test_world_coord_drift_and_backward_compat(self):
        detector = MapDriftDetector(reference_map_path=str(DEFAULT_MAP_PATH))

        # Empty input contract
        empty_res = detector.check_drift()
        self.assertFalse(empty_res["has_drift"])
        self.assertEqual(empty_res["drifted_items"], [])
        self.assertEqual(empty_res["message"], "Chưa có khung hình mới, giữ nguyên bản đồ tham chiếu.")

        # Legacy offset_m & check_map_drift
        legacy_drift = detector.check_drift(detected_objects=[{"label": "chair", "offset_m": 0.75}])
        self.assertTrue(legacy_drift["has_drift"])
        self.assertEqual(legacy_drift["drifted_items"], ["chair"])
        legacy_fn = check_map_drift(str(DEFAULT_MAP_PATH), current_frame=None)
        self.assertFalse(legacy_fn["has_drift"])

        # Stationary chair [3.5, 3.0]: user at (2.5, 3.0) heading +90 deg sees chair 1.0m ahead
        no_drift = detector.check_drift(
            detected_objects=[{"label": "chair", "distance_m": 1.0, "angle_deg": 0.0}],
            user_position={"x_m": 2.5, "y_m": 3.0},
            user_heading_deg=90.0,
        )
        self.assertFalse(no_drift["has_drift"])

        # Moved chair ("ghế" alias) at 2.2m ahead -> (4.7, 3.0), offset 1.2m >= 0.5m
        has_drift = detector.check_drift(
            detected_objects=[{"label": "ghế", "distance_m": 2.2, "angle_deg": 0.0}],
            user_position=(2.5, 3.0),
            user_heading_deg=90.0,
        )
        self.assertTrue(has_drift["has_drift"])
        self.assertEqual(has_drift["drifted_items"], ["ghế"])
        self.assertEqual(len(has_drift["drift_details"]), 1)
        self.assertAlmostEqual(has_drift["drift_details"][0]["offset_m"], 1.2, places=2)

        # Static landmarks (door, dining table, couch) must NOT trigger movable-object drift
        static_res = detector.check_drift(
            detected_objects=[
                {"label": "door", "distance_m": 4.0, "angle_deg": 0.0},
                {"label": "couch", "distance_m": 3.0, "angle_deg": -45.0},
                {"label": "dining table", "distance_m": 2.0, "angle_deg": 30.0},
            ],
            user_position=(2.5, 3.5),
            user_heading_deg=0.0,
        )
        self.assertFalse(static_res["has_drift"])


class TestMetricDepthEstimator(unittest.TestCase):
    def test_lazy_init_mock_and_real_inference_edge_cases(self):
        est = MetricDepthEstimator(local_files_only=True)
        # Lazy init: model chưa nạp ngay lúc __init__ để server/tests import nhanh
        self.assertIsNone(est.model)

        # None -> mock 2.0m
        none_depth = est.predict_depth_map(None)
        self.assertEqual(none_depth.shape, (480, 640))
        self.assertAlmostEqual(float(none_depth[0, 0]), 2.0, places=4)

        # Explicit mock mode
        mock_est = MetricDepthEstimator(use_mock=True)
        mock_d = mock_est.predict_depth_map(np.zeros((100, 120, 3), dtype=np.uint8))
        self.assertEqual(mock_d.shape, (100, 120))
        self.assertAlmostEqual(float(np.median(mock_d)), 2.0, places=4)

        # Real Depth-Anything-V2-Metric-Indoor-Small-hf offline pass
        corridor = _draw_corridor_depth_scene(near_obstacle=True)
        dmap = est.predict_depth_map(corridor)
        self.assertIsNotNone(est.model)
        self.assertEqual(dmap.shape, (480, 640))
        self.assertEqual(dmap.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(dmap)))
        self.assertGreater(float(np.max(dmap)), 0.5)

        # Near foreground obstacle vs far corridor door/wall
        near_d = est.estimate_object_distance_raw_m(dmap, (50, 260, 220, 450), core_ratio=0.35)
        far_d = est.estimate_object_distance_raw_m(dmap, (285, 185, 355, 275), core_ratio=0.35)
        self.assertLess(near_d, far_d)

        # Edge-case image formats: grayscale, BGRA, 1x1, non-contiguous
        for edge in (
            np.full((60, 80), 120, dtype=np.uint8),
            np.full((60, 80, 4), 120, dtype=np.uint8),
            np.full((1, 1, 3), 120, dtype=np.uint8),
            corridor[:120, :160, ::-1],
        ):
            out_d = est.predict_depth_map(edge)
            self.assertEqual(out_d.shape, edge.shape[:2])
            self.assertEqual(out_d.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(out_d)))

    def test_core_crop_pinhole_calibration_and_min_distance(self):
        est = MetricDepthEstimator(use_mock=True, focal_length_px=750.0)
        # Depth map 100x100: nền 10.0m ở rìa, lõi 35% của bbox (0,0,100,100) là 1.4m
        dmap = np.full((100, 100), 10.0, dtype=np.float32)
        dmap[32:68, 32:68] = 1.4

        raw_d = est.estimate_object_distance_raw_m(dmap, (0, 0, 100, 100), core_ratio=0.35)
        rounded_d = est.estimate_object_distance_m(dmap, (0, 0, 100, 100), core_ratio=0.35)
        self.assertAlmostEqual(raw_d, 1.4, places=3)
        self.assertAlmostEqual(rounded_d, 1.5, places=3)

        # Empty / out-of-bounds bbox -> 0.0
        self.assertEqual(est.estimate_object_distance_m(dmap, (200, 200, 250, 250)), 0.0)

        # Pinhole auto-calibration: door width 0.85m, bbox width 250px -> d_pinhole = 0.85*750/250 = 2.55m
        scale = est.calibrate_pinhole_scale(
            measured_distance_m=2.0,
            bbox=(100, 50, 350, 450),
            reference_real_width_m=0.85,
        )
        self.assertAlmostEqual(scale, 1.275, places=3)
        self.assertAlmostEqual(est.pinhole_scale, 1.275, places=3)

        # Full-frame min distance ignores extreme outer border outliers
        full_d = np.full((100, 100), 4.0, dtype=np.float32)
        full_d[0:5, 0:5] = 0.2   # Outlier rìa khung hình (ngoài ROI trung tâm)
        full_d[40:60, 40:60] = 0.9
        min_d = est.estimate_min_distance_m(full_d, pinhole_scale=1.0)
        self.assertAlmostEqual(min_d, 0.9, delta=0.05)


class TestMapVisionIntegrationAndBenchmark(unittest.TestCase):
    def test_blind_assist_pipeline_backward_compat(self):
        pipeline = BlindAssistPipeline(
            config_path=str(DEFAULT_CONFIG_PATH),
            map_path=str(DEFAULT_MAP_PATH),
            caregiver_endpoint="http://127.0.0.1:8000/api/v1/caregiver/alerts",
        )
        msg = pipeline.handle_voice_navigation(
            "Tìm đường ra cửa",
            observations=[
                {"label": "door", "distance_m": 2.5, "angle_deg": 0.0},
                {"label": "dining_table", "distance_m": 1.5, "angle_deg": 45.0},
            ],
        )
        self.assertIn("(2.59m, 3.5m)", msg)
        self.assertIn("Lối đi an toàn", msg)

    def test_benchmark_helper_runs_end_to_end(self):
        report = run_map_vision_benchmark()
        self.assertGreaterEqual(report["detection"]["f1_score"], 0.75)
        self.assertGreaterEqual(report["detection"]["direction_accuracy"], 0.75)
        self.assertTrue(report["depth"]["model_loaded"])
        self.assertTrue(report["depth"]["near_lt_far"])
        self.assertLess(report["localization"]["rmse_m"], 0.2)
        self.assertEqual(report["drift"]["f1_score"], 1.0)
        self.assertEqual(report["haptic"]["f1_score"], 1.0)
        self.assertEqual(len(report["summary_rows"]), 5)


class TestVNIndoorLabelsAndDepthRefs(unittest.TestCase):
    def test_oiv7_and_vietnamese_indoor_label_aliases(self):
        expected = {
            "Door": "door",
            "Stairs": "stairs",
            "Ceiling fan": "ceiling_fan",
            "Mechanical fan": "fan",
            "Cabinetry": "cabinet",
            "Wardrobe": "wardrobe",
            "Sandal": "slippers",
            "Footwear": "slippers",
            "Coffee table": "dining_table",
            "Sofa bed": "sofa",
            "Wall clock": "clock",
            "Man": "person",
            "cầu thang": "stairs",
            "tủ quần áo": "wardrobe",
            "dép": "slippers",
            "quạt trần": "ceiling_fan",
        }
        for raw, canon in expected.items():
            self.assertEqual(_canonical_label(raw), canon, f"Failed alias for {raw!r}")

    def test_haptic_vietnamese_indoor_prompts(self):
        engine = HapticProximityAlert(critical_m=1.0, warning_m=1.5)
        cases = [
            ("stairs", "cầu thang"),
            ("wardrobe", "tủ quần áo"),
            ("cabinet", "tủ"),
            ("slippers", "dép"),
            ("ceiling_fan", "quạt trần"),
            ("Wall clock", "đồng hồ"),
        ]
        for label, expected_vi in cases:
            res = engine.evaluate(0.7, label=label, direction="Giữa")
            self.assertEqual(res["level"], "CRITICAL")
            self.assertIn(expected_vi, res["voice_prompt"])

    def test_depth_pinhole_reference_dimensions_for_vn_objects(self):
        est = MetricDepthEstimator(use_mock=True, focal_length_px=750.0)
        for label in ("stairs", "ceiling_fan", "wardrobe", "cabinet", "slippers", "clock", "refrigerator"):
            dist = est._compute_pinhole_distance(bbox=(100, 100, 300, 300), label=label)
            self.assertIsNotNone(dist, f"Missing pinhole ref dimension for {label}")
            self.assertGreater(dist, 0.0)


class TestYOLOv8OIV7AndFallback(unittest.TestCase):
    def test_yolov8_oiv7_auto_backend_schema_and_sanitization(self):
        detector = MapDriftDetector(
            reference_map_path=str(DEFAULT_MAP_PATH),
            score_threshold=0.25,
            max_results=5,
            backend="auto",
        )
        self.assertIsNotNone(detector.detector)
        self.assertEqual(detector.active_backend, "yolo_oiv7")

        ensure_indoor_benchmark_dataset()
        img_left = cv2.imread(str(DEFAULT_INDOOR_DATASET_DIR / "scene_left_clock.png"))
        dets = detector.detect_objects(img_left)
        self.assertGreaterEqual(len(dets), 1)
        self.assertEqual(dets[0]["label"], "clock")
        self.assertEqual(dets[0]["direction"], "Trái")
        self.assertIn("raw_label", dets[0])
        self.assertIn("angle_deg", dets[0])
        self.assertEqual(len(dets[0]["bbox"]), 4)
        self.assertGreaterEqual(dets[0]["score"], 0.25)

        # Kiểm tra thứ tự giảm dần theo score và BGR vs RGB parity
        scores = [d["score"] for d in dets]
        self.assertEqual(scores, sorted(scores, reverse=True))
        rgb_left = np.ascontiguousarray(img_left[:, :, ::-1])
        dets_rgb = detector.detect_objects(rgb_left, color_space="RGB")
        self.assertGreaterEqual(len(dets_rgb), 1)
        self.assertEqual(dets_rgb[0]["label"], "clock")
        self.assertAlmostEqual(dets_rgb[0]["score"], dets[0]["score"], places=3)

        # Kiểm tra chair detection với YOLOv8-OIV7
        img_chair = cv2.imread(str(DEFAULT_INDOOR_DATASET_DIR / "scene_right_chair.png"))
        chair_dets = detector.detect_objects(img_chair)
        self.assertTrue(any(d["label"] == "chair" and d["direction"] == "Phải" for d in chair_dets))

        # Edge cases an toàn
        self.assertEqual(detector.detect_objects(None), [])
        self.assertEqual(detector.detect_objects(np.zeros((1, 1, 3), dtype=np.uint8)), [])
        self.assertEqual(detector.detect_objects(np.zeros((64, 64), dtype=np.uint8)), [])
        self.assertEqual(detector.detect_objects(np.zeros((64, 64, 4), dtype=np.uint8)), [])
        self.assertEqual(detector.detect_objects(np.full((64, 64, 3), 0.5, dtype=np.float32)), [])

    def test_backend_routing_and_automatic_mediapipe_fallback(self):
        # 1. Explicit .tflite path routes strictly to MediaPipe
        mp_explicit = MapDriftDetector(
            reference_map_path=str(DEFAULT_MAP_PATH),
            model_path=str(BASE_DIR / "models" / "efficientdet_lite0.tflite"),
        )
        self.assertEqual(mp_explicit.active_backend, "mediapipe")
        mp_explicit.close()

        # 2. DETECTOR_BACKEND=mediapipe env var routes to MediaPipe
        with patch.dict(os.environ, {"DETECTOR_BACKEND": "mediapipe"}, clear=False):
            mp_env = MapDriftDetector(reference_map_path=str(DEFAULT_MAP_PATH), backend="auto")
            self.assertEqual(mp_env.active_backend, "mediapipe")
            mp_env.close()

        # 3. YOLO failure under backend="auto" falls back cleanly to MediaPipe
        with patch("map_vision.drift_detector.YOLO", side_effect=RuntimeError("offline")):
            fb_detector = MapDriftDetector(
                reference_map_path=str(DEFAULT_MAP_PATH),
                score_threshold=0.35,
                backend="auto",
            )
            self.assertIsNotNone(fb_detector.detector)
            self.assertEqual(fb_detector.active_backend, "mediapipe")
            ensure_indoor_benchmark_dataset()
            img_left = cv2.imread(str(DEFAULT_INDOOR_DATASET_DIR / "scene_left_clock.png"))
            fb_dets = fb_detector.detect_objects(img_left)
            self.assertTrue(any(d["label"] == "clock" and d["direction"] == "Trái" for d in fb_dets))
            fb_detector.close()

            # 4. Explicit backend="yolo_oiv7" does NOT silently fall back
            strict_yolo = MapDriftDetector(
                reference_map_path=str(DEFAULT_MAP_PATH),
                backend="yolo_oiv7",
            )
            self.assertIsNone(strict_yolo.detector)
            self.assertIsNone(strict_yolo.active_backend)
            self.assertEqual(strict_yolo.detect_objects(img_left), [])


class TestIteration2GuardsAndHardening(unittest.TestCase):
    def test_score_threshold_and_max_results_sanitization(self):
        ensure_indoor_benchmark_dataset()
        img_chair = cv2.imread(str(DEFAULT_INDOOR_DATASET_DIR / "scene_right_chair.png"))

        # score_threshold clamping & non-finite/None fallback across YOLO and MediaPipe
        for bad_thresh, expected in (
            (-0.5, 0.0),
            (1.5, 1.0),
            (float("nan"), 0.35),
            (float("inf"), 0.35),
            (float("-inf"), 0.35),
            (None, 0.35),
            ("not_a_number", 0.35),
            (True, 0.35),
        ):
            det_auto = MapDriftDetector(
                reference_map_path=str(DEFAULT_MAP_PATH),
                score_threshold=bad_thresh,
                max_results=5,
                backend="auto",
            )
            self.assertAlmostEqual(det_auto.score_threshold, expected, places=6)
            dets = det_auto.detect_objects(img_chair)
            self.assertIsInstance(dets, list)
            det_auto.close()

        # max_results <= 0 -> stored as 0, returns [] cleanly on both YOLO and MediaPipe
        for bad_max in (0, -1, -5):
            det_yolo = MapDriftDetector(
                reference_map_path=str(DEFAULT_MAP_PATH),
                max_results=bad_max,
                backend="auto",
            )
            self.assertEqual(det_yolo.max_results, 0)
            self.assertIsNotNone(det_yolo.detector)
            self.assertEqual(det_yolo.detect_objects(img_chair), [])
            det_yolo.close()

            det_mp = MapDriftDetector(
                reference_map_path=str(DEFAULT_MAP_PATH),
                max_results=bad_max,
                backend="mediapipe",
            )
            try:
                self.assertEqual(det_mp.max_results, 0)
                self.assertIsNotNone(det_mp.detector)
                self.assertEqual(det_mp.detect_objects(img_chair), [])
            finally:
                det_mp.close()

        # Non-numeric / None / NaN max_results falls back to 10
        for fallback_max in (None, "invalid", float("nan"), float("inf"), True):
            det_fb = MapDriftDetector(
                reference_map_path=str(DEFAULT_MAP_PATH),
                max_results=fallback_max,
                backend="auto",
            )
            self.assertEqual(det_fb.max_results, 10)
            det_fb.close()

    def test_color_space_none_and_check_drift_none_args(self):
        ensure_indoor_benchmark_dataset()
        img_clock = cv2.imread(str(DEFAULT_INDOOR_DATASET_DIR / "scene_right_clock.png"))

        det = MapDriftDetector(
            reference_map_path=str(DEFAULT_MAP_PATH),
            score_threshold=0.25,
            color_space=None,
            backend="auto",
        )
        self.assertEqual(det.color_space, "BGR")
        dets_empty_cs = det.detect_objects(img_clock, color_space="")
        self.assertTrue(len(dets_empty_cs) >= 1)
        dets_none_cs = det.detect_objects(img_clock, color_space=None)
        self.assertTrue(len(dets_none_cs) >= 1)

        # check_drift with None/non-finite user_heading_deg & drift_threshold_m must not raise TypeError
        res_heading_none = det.check_drift(
            detected_objects=[{"label": "chair", "distance_m": 1.0}],
            user_position=(2.5, 3.0),
            user_heading_deg=None,
        )
        self.assertIsInstance(res_heading_none, dict)
        self.assertIn("has_drift", res_heading_none)

        res_thresh_none = det.check_drift(
            detected_objects=[{"label": "chair", "offset_m": 1.0}],
            drift_threshold_m=None,
        )
        self.assertTrue(res_thresh_none["has_drift"])

        res_thresh_zero = det.check_drift(
            detected_objects=[{"label": "chair", "offset_m": 0.5}],
            drift_threshold_m=0.0,
        )
        self.assertFalse(res_thresh_zero["has_drift"])  # fallback threshold 0.75 > 0.5
        det.close()

    def test_depth_1d_guard_post_calibration_scale_and_thread_safe_load(self):
        est = MetricDepthEstimator(use_mock=True, focal_length_px=750.0)

        # 1D / None / empty depth_map must return 0.0 without ValueError
        self.assertEqual(est.estimate_object_distance_raw_m(np.array([1.0, 2.0, 3.0]), (0, 0, 2, 2)), 0.0)
        self.assertEqual(est.estimate_object_distance_raw_m(None, (0, 0, 2, 2)), 0.0)
        self.assertEqual(est.estimate_object_distance_raw_m(np.empty((0, 0), dtype=np.float32), (0, 0, 2, 2)), 0.0)
        self.assertEqual(est.estimate_min_distance_m(np.array([1.0, 2.0])), 0.0)

        # Post-calibration pinhole_scale must take effect by default in estimate_object_distance_m()
        cal_scale = est.calibrate_pinhole_scale(
            measured_distance_m=2.0,
            bbox=(100, 100, 300, 300),
            label="door",
        )
        self.assertGreater(cal_scale, 1.0)
        dmap = np.full((480, 640), 2.0, dtype=np.float32)
        raw_d = est.estimate_object_distance_raw_m(dmap, (100, 100, 300, 300))
        rounded_d = est.estimate_object_distance_m(dmap, (100, 100, 300, 300))
        exact_d = est.estimate_object_distance_m(dmap, (100, 100, 300, 300), round_to_half_m=False)
        self.assertAlmostEqual(exact_d, raw_d, places=5)
        self.assertAlmostEqual(rounded_d, round(raw_d * 2.0) / 2.0, places=5)
        self.assertNotAlmostEqual(rounded_d, 2.0, places=2)

        # Concurrent ensure_loaded() must synchronize via _model_lock
        conc_est = MetricDepthEstimator(local_files_only=True)
        results: List[bool] = []
        lock = threading.Lock()

        def _worker() -> None:
            ok = conc_est.ensure_loaded(strict=False)
            with lock:
                results.append(ok)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(results, [True, True, True, True])

    def test_nfd_canonical_haptic_labels_yolo_world_routing_and_relative_tflite(self):
        # NFD Vietnamese string -> NFC -> canonical label
        self.assertEqual(_canonical_label("ghe\u0302\u0301"), "chair")
        self.assertEqual(_canonical_label("cu\u031b\u0309a"), "door")

        # Aligned _LABEL_VI entries in haptic_alert
        haptic = HapticProximityAlert(critical_m=1.0, warning_m=1.5)
        for lbl, expected_vi in (
            ("bench", "ghế"),
            ("stool", "ghế"),
            ("shoe", "giày"),
            ("shoes", "giày"),
            ("boot", "giày"),
            ("man", "người"),
            ("woman", "người"),
            ("boy", "người"),
            ("girl", "người"),
            ("filing_cabinet", "tủ"),
            ("plant", "cây"),
            ("flowerpot", "chậu cây"),
            ("coffee_cup", "cốc"),
            ("mug", "cốc"),
            ("luggage_and_bags", "ba lô"),
        ):
            res = haptic.evaluate(0.6, label=lbl, direction="Giữa")
            self.assertIn(expected_vi, res["voice_prompt"], f"Missing VI translation for {lbl}")

        # YOLO_OIV7_MODEL_PATH must NOT shadow backend="yolo_world"
        with patch.dict(
            os.environ,
            {"YOLO_OIV7_MODEL_PATH": "models/yolov8s-oiv7.pt", "YOLO_WORLD_MODEL_PATH": ""},
            clear=False,
        ):
            det_world = MapDriftDetector(
                reference_map_path=str(DEFAULT_MAP_PATH),
                backend="yolo_world",
            )
            if not (BASE_DIR / "models" / "yolov8s-worldv2.pt").exists():
                self.assertIsNone(det_world.detector)
                self.assertIsNone(det_world.active_backend)

        # Explicit relative .tflite path resolves against BASE_DIR when CWD != BASE_DIR
        old_cwd = os.getcwd()
        try:
            os.chdir(str(CODE_DIR))
            det_rel = MapDriftDetector(
                reference_map_path=str(DEFAULT_MAP_PATH),
                model_path="models/efficientdet_lite0.tflite",
            )
            try:
                self.assertEqual(det_rel.active_backend, "mediapipe")
                self.assertIsNotNone(det_rel.detector)
            finally:
                det_rel.close()
        finally:
            os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main(verbosity=2)
