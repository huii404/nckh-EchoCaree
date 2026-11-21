"""Opaque-box E2E tests for Feature #1 (.env & configs) and Group 1 (Features #2–#5).

50 tests total:
- Feature #1: .env Secret Hygiene & Sample Config Loading (5 T1 + 5 T2)
- Feature #2: MediaPipe ObjectDetector & Map Drift (`drift_detector.py`) (5 T1 + 5 T2)
- Feature #3: Depth-Anything-V2-Small Metric Depth & Pinhole (`depth_estimator.py`) (5 T1 + 5 T2)
- Feature #4: Haptic / Escalating Beep Proximity Alert (`haptic_alert.py`) (5 T1 + 5 T2)
- Feature #5: Landmark Trilateration (`localizer.py`) (5 T1 + 5 T2)
"""

from __future__ import annotations

import importlib
import json
import math
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from dotenv import dotenv_values

from tests_e2e import CONFIGS_DIR, MODELS_DIR, REPO_ROOT, ensure_code_on_path
from tests_e2e.harness import (
    LiveServerContext,
    backup_and_restore_logs,
    env_var_context,
    make_composite_person_frame,
    make_synthetic_bgr_frame,
)

ensure_code_on_path()

from map_vision.depth_estimator import MetricDepthEstimator
from map_vision.drift_detector import MapDriftDetector
from map_vision.localizer import IndoorLandmarkLocalizer
from medicine_ocr.medicine_checker import MedicineSafetyChecker

INDOOR_MAP = CONFIGS_DIR / "indoor_map_sample.json"
MEDICAL_PROFILE = CONFIGS_DIR / "medical_profile_sample.json"
ENV_EXAMPLE = REPO_ROOT / ".env.example"
GITIGNORE_PATH = REPO_ROOT / ".gitignore"
TFLITE_MODEL = MODELS_DIR / "efficientdet_lite0.tflite"


def _load_haptic_callable():
    """Dynamically import `map_vision.haptic_alert` and resolve its public evaluation callables."""
    mod = importlib.import_module("map_vision.haptic_alert")

    inst = None
    for cls_name in (
        "HapticProximityAlert",
        "HapticAlert",
        "HapticAlertEngine",
        "ProximityAlert",
    ):
        cls = getattr(mod, cls_name, None)
        if isinstance(cls, type):
            inst = cls()
            break

    single_fn = None
    list_fn = None
    if inst is not None:
        for method_name in (
            "evaluate",
            "evaluate_obstacle",
            "evaluate_distance",
            "check_distance",
            "compute",
            "generate_alert",
            "alert_for_distance",
        ):
            meth = getattr(inst, method_name, None)
            if callable(meth):
                single_fn = meth
                break
        for list_name in ("evaluate_obstacles", "check_obstacles"):
            meth = getattr(inst, list_name, None)
            if callable(meth):
                list_fn = meth
                break
        if single_fn is None and callable(inst):
            single_fn = inst

    if single_fn is None:
        for fn_name in (
            "evaluate_haptic_alert",
            "compute_haptic_alert",
            "generate_haptic_alert",
            "check_proximity_alert",
            "get_alert_for_distance",
        ):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                single_fn = fn
                break

    if single_fn is None:
        raise AssertionError(
            "Module `map_vision.haptic_alert` loaded but exposes no recognized public alert callable."
        )
    return single_fn, (list_fn or single_fn)


def _is_haptic_active(alert: Dict[str, Any]) -> bool:
    for key in ("should_alert", "active", "triggered", "is_active"):
        if key in alert:
            return bool(alert[key])
    return False


def _call_haptic(fn_pair, value: Any) -> Dict[str, Any]:
    single_fn, list_fn = fn_pair if isinstance(fn_pair, tuple) else (fn_pair, fn_pair)
    if isinstance(value, list):
        dict_items = [{"distance_m": d} if not isinstance(d, dict) else d for d in value]
        for arg in (dict_items, value):
            for kw in ({"obstacles": arg}, {"distances": arg}, {}):
                try:
                    res = list_fn(**kw) if kw else list_fn(arg)
                    if isinstance(res, dict):
                        return res
                except TypeError:
                    continue
    else:
        for kw in ({"distance_m": value}, {"min_distance_m": value}, {}):
            try:
                res = single_fn(**kw) if kw else single_fn(value)
                if isinstance(res, dict):
                    return res
            except TypeError:
                continue
    raise AssertionError(f"Haptic callable {fn_pair} did not accept/return a dict for input {value!r}")


def _extract_urgency_score(alert: Dict[str, Any]) -> float:
    """Derive a comparable numeric urgency score from public vibration/beep fields."""
    if not _is_haptic_active(alert):
        return 0.0
    for key in ("beep_hz", "beep_freq_hz", "frequency_hz", "intensity", "urgency"):
        val = alert.get(key)
        if isinstance(val, (int, float)) and math.isfinite(val):
            return float(val)
    for key in ("beep_interval_ms", "interval_ms", "pulse_interval_ms"):
        val = alert.get(key)
        if isinstance(val, (int, float)) and val > 0:
            return 10000.0 / float(val)
    level = str(alert.get("level") or alert.get("tier") or alert.get("severity") or "").upper()
    if any(tok in level for tok in ("CRITICAL", "HIGH", "DANGER", "IMMEDIATE")):
        return 3.0
    if any(tok in level for tok in ("WARN", "MEDIUM", "CAUTION")):
        return 2.0
    return 1.0


class TestFeature01EnvAndConfigs(unittest.TestCase):
    """Feature #1: .env Secret Hygiene & Sample Config Loading (5 T1 + 5 T2)."""

    # --- Tier 1 ---
    def test_f01_t1_01_env_example_keys_and_no_live_secrets(self):
        self.assertTrue(ENV_EXAMPLE.exists(), ".env.example must exist")
        parsed = dotenv_values(ENV_EXAMPLE)
        expected_keys = {
            "WAYFINDER_ENV",
            "VISION_API_PROVIDER",
            "VISION_FALLBACK_ENABLED",
            "GEMINI_API_KEY",
            "VISION_API_URL",
            "VISION_API_KEY",
            "CAREGIVER_WEBHOOK_URL",
            "CAREGIVER_PUSH_TOKEN",
            "SOS_VERIFY_TIMEOUT_SEC",
            "MEDIAPIPE_MODEL_PATH",
            "DEPTH_MODEL_ID",
            "PYOD_MODEL_PATH",
            "WHISPER_MODEL_SIZE",
            "WHISPER_COMPUTE_TYPE",
            "API_HOST",
            "API_PORT",
        }
        self.assertTrue(expected_keys.issubset(set(parsed.keys())))
        raw = ENV_EXAMPLE.read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"AIza[0-9A-Za-z_-]{20,}", raw))
        self.assertIsNone(re.search(r"sk-[0-9A-Za-z]{20,}", raw))

    def test_f01_t1_02_gitignore_protects_secrets_models_and_raw_data(self):
        self.assertTrue(GITIGNORE_PATH.exists())
        lines = {ln.strip() for ln in GITIGNORE_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()}
        for required_pattern in (
            ".env",
            "!.env.example",
            "*.key",
            "configs/*.json",
            "!configs/*_sample.json",
            "models/*.tflite",
            "models/*.pkl",
            "train_data/raw/*",
        ):
            self.assertIn(required_pattern, lines)

    def test_f01_t1_03_indoor_map_sample_schema_valid(self):
        data = json.loads(INDOOR_MAP.read_text(encoding="utf-8"))
        self.assertIn("room_size_m", data)
        self.assertGreater(data["room_size_m"]["width"], 0)
        self.assertGreater(data["room_size_m"]["length"], 0)
        self.assertGreaterEqual(len(data["static_landmarks"]), 2)
        for lm in data["static_landmarks"]:
            self.assertIn("label", lm)
            self.assertEqual(len(lm["position_m"]), 2)
        self.assertGreaterEqual(len(data["movable_objects"]), 1)

    def test_f01_t1_04_medical_profile_sample_schema_valid(self):
        data = json.loads(MEDICAL_PROFILE.read_text(encoding="utf-8"))
        user = data["user_profile"]
        self.assertIn("full_name", user)
        self.assertIn("blood_type", user)
        self.assertIsInstance(user["allergies"], list)
        self.assertIsInstance(user["current_medications"], list)
        baseline = data["lifestyle_baseline"]
        self.assertIn("typical_wakeup_time", baseline)
        self.assertTrue(15 <= baseline["sos_verification_timeout_sec"] <= 30)
        self.assertGreaterEqual(len(data["emergency_contacts_priority"]), 1)

    def test_f01_t1_05_live_server_starts_without_env_and_exposes_no_secrets(self):
        with backup_and_restore_logs():
            with LiveServerContext(startup_timeout=60.0) as srv:
                with srv.http_client() as client:
                    h = client.get("/health")
                    self.assertEqual(h.status_code, 200)
                    self.assertEqual(h.json().get("status"), "ok")
                    dash = client.get("/api/v1/caregiver/dashboard")
                    self.assertEqual(dash.status_code, 200)
                    body_lower = dash.text.lower()
                    self.assertNotIn("gemini_api_key", body_lower)
                    self.assertNotIn("vision_api_key", body_lower)
                    self.assertNotIn("caregiver_push_token", body_lower)

    # --- Tier 2 ---
    def test_f01_t2_01_missing_config_paths_degrade_gracefully(self):
        missing = str(REPO_ROOT / "configs" / "nonexistent_999.json")
        det = MapDriftDetector(missing)
        loc = IndoorLandmarkLocalizer(missing)
        chk = MedicineSafetyChecker(missing)
        self.assertEqual(det.reference_objects, [])
        self.assertIsNone(loc.estimate_user_position([{"label": "door", "distance_m": 2.0}]))
        res = chk.evaluate_medicine(["Amlodipine 5mg", "HSD: 12/2028"])
        self.assertIn(res["status"], {"UNLISTED", "NEEDS_VERIFICATION"})

    def test_f01_t2_02_dotenv_values_on_missing_env_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_env = Path(tmp) / ".env"
            self.assertEqual(dotenv_values(missing_env), {})

    def test_f01_t2_03_dummy_env_secrets_never_leak_via_http_or_checker(self):
        sentinel_gemini = "E2E_DUMMY_GEMINI_KEY_XYZ987"
        sentinel_vision = "E2E_DUMMY_VISION_KEY_ABC654"
        sentinel_push = "E2E_DUMMY_PUSH_TOKEN_MNO321"
        with backup_and_restore_logs():
            with LiveServerContext(
                env_overrides={
                    "GEMINI_API_KEY": sentinel_gemini,
                    "VISION_API_KEY": sentinel_vision,
                    "CAREGIVER_PUSH_TOKEN": sentinel_push,
                },
                startup_timeout=60.0,
            ) as srv:
                srv.reset_demo()
                with srv.http_client() as client:
                    for ep in ("/health", "/api/v1/caregiver/dashboard", "/api/v1/logs/recent?limit=20"):
                        resp = client.get(ep)
                        self.assertEqual(resp.status_code, 200)
                        for secret in (sentinel_gemini, sentinel_vision, sentinel_push):
                            self.assertNotIn(secret, resp.text)

        with env_var_context(
            {
                "GEMINI_API_KEY": sentinel_gemini,
                "VISION_API_KEY": sentinel_vision,
                "VISION_FALLBACK_ENABLED": "false",
            }
        ):
            chk = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=False)
            res = chk.evaluate_medicine(raw_lines=[], image=None, ocr_confidence=0.1)
            serialized = json.dumps(res, ensure_ascii=False)
            self.assertNotIn(sentinel_gemini, serialized)
            self.assertNotIn(sentinel_vision, serialized)

    def test_f01_t2_04_mediapipe_tflite_asset_present_and_nonempty(self):
        parsed = dotenv_values(ENV_EXAMPLE)
        rel_model = parsed.get("MEDIAPIPE_MODEL_PATH", "models/efficientdet_lite0.tflite")
        asset = REPO_ROOT / rel_model
        self.assertTrue(asset.exists(), f"Missing model asset {asset}")
        self.assertGreaterEqual(asset.stat().st_size, 1_000_000)

    def test_f01_t2_05_git_ls_files_tracks_no_env_or_non_sample_configs(self):
        proc = subprocess.run(
            ["git", "ls-files"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
        self.assertNotIn(".env", tracked)
        for path in tracked:
            if path.startswith("configs/") and path.endswith(".json"):
                self.assertTrue(path.endswith("_sample.json"), f"Non-sample config tracked: {path}")


class TestFeature02MediaPipeDriftDetector(unittest.TestCase):
    """Feature #2: MediaPipe ObjectDetector & Map Drift (5 T1 + 5 T2)."""

    @classmethod
    def setUpClass(cls):
        cls.detector = MapDriftDetector(str(INDOOR_MAP), model_path=str(TFLITE_MODEL))

    # --- Tier 1 ---
    def test_f02_t1_01_mediapipe_detects_person_in_left_zone(self):
        frame = make_composite_person_frame(zone="left", width=960, height=480)
        detections = self.detector.detect_objects(frame)
        self.assertGreaterEqual(len(detections), 1, "Expected MediaPipe ObjectDetector detection in left zone")
        self.assertTrue(any(d.get("direction") == "Trái" for d in detections), f"Detections: {detections}")

    def test_f02_t1_02_mediapipe_detects_person_in_center_zone(self):
        frame = make_composite_person_frame(zone="center", width=960, height=480)
        detections = self.detector.detect_objects(frame)
        self.assertGreaterEqual(len(detections), 1, "Expected MediaPipe ObjectDetector detection in center zone")
        self.assertTrue(any(d.get("direction") == "Giữa" for d in detections), f"Detections: {detections}")

    def test_f02_t1_03_mediapipe_detects_person_in_right_zone(self):
        frame = make_composite_person_frame(zone="right", width=960, height=480)
        detections = self.detector.detect_objects(frame)
        self.assertGreaterEqual(len(detections), 1, "Expected MediaPipe ObjectDetector detection in right zone")
        self.assertTrue(any(d.get("direction") == "Phải" for d in detections), f"Detections: {detections}")

    def test_f02_t1_04_no_drift_when_objects_within_threshold(self):
        res = self.detector.check_drift(
            detected_objects=[
                {"label": "chair", "position_m": [3.6, 3.0], "offset_m": 0.1},
                {"label": "fan", "position_m": [1.9, 4.1], "offset_m": 0.14},
            ],
            drift_threshold_m=0.5,
        )
        self.assertFalse(res["has_drift"])
        self.assertEqual(res["drifted_items"], [])

    def test_f02_t1_05_positive_drift_triggers_vietnamese_warning(self):
        res = self.detector.check_drift(
            detected_objects=[
                {"label": "chair", "position_m": [4.3, 3.0], "offset_m": 0.8},
            ],
            drift_threshold_m=0.5,
        )
        self.assertTrue(res["has_drift"])
        self.assertIn("chair", res["drifted_items"])
        self.assertIn("xê dịch", res["message"].lower())

    # --- Tier 2 ---
    def test_f02_t2_01_drift_exact_threshold_boundary_0_50_vs_0_49(self):
        below = self.detector.check_drift(
            detected_objects=[{"label": "chair", "offset_m": 0.49}],
            drift_threshold_m=0.5,
        )
        exact = self.detector.check_drift(
            detected_objects=[{"label": "chair", "offset_m": 0.50}],
            drift_threshold_m=0.5,
        )
        self.assertFalse(below["has_drift"])
        self.assertTrue(exact["has_drift"])

    def test_f02_t2_02_none_and_empty_inputs_safe(self):
        self.assertEqual(self.detector.detect_objects(None), [])
        res_none = self.detector.check_drift(current_frame=None, detected_objects=None)
        res_empty = self.detector.check_drift(current_frame=None, detected_objects=[])
        self.assertFalse(res_none["has_drift"])
        self.assertFalse(res_empty["has_drift"])

    def test_f02_t2_03_blank_uniform_frame_returns_empty_without_crash(self):
        blank = make_synthetic_bgr_frame(width=640, height=480, bg_color=(245, 245, 245))
        detections = self.detector.detect_objects(blank)
        self.assertEqual(detections, [])
        res = self.detector.check_drift(current_frame=blank)
        self.assertFalse(res["has_drift"])

    def test_f02_t2_04_missing_reference_map_path_safe(self):
        det = MapDriftDetector(str(REPO_ROOT / "configs" / "missing_map_123.json"))
        self.assertEqual(det.reference_objects, [])
        res = det.check_drift(detected_objects=[{"label": "chair", "offset_m": 1.2}])
        self.assertTrue(res["has_drift"])

    def test_f02_t2_05_missing_tflite_path_fallback_safe(self):
        det = MapDriftDetector(str(INDOOR_MAP), model_path=str(MODELS_DIR / "does_not_exist.tflite"))
        frame = make_synthetic_bgr_frame(width=320, height=240)
        self.assertEqual(det.detect_objects(frame), [])


class TestFeature03MetricDepthEstimator(unittest.TestCase):
    """Feature #3: Depth-Anything-V2-Small Metric Depth & Pinhole Calibration (5 T1 + 5 T2)."""

    @classmethod
    def setUpClass(cls):
        cls.estimator = MetricDepthEstimator(device="cpu")

    # --- Tier 1 ---
    def test_f03_t1_01_predict_depth_map_real_scene_non_constant_positive(self):
        frame = make_composite_person_frame(zone="center", width=640, height=480)
        depth_map = np.asarray(self.estimator.predict_depth_map(frame), dtype=np.float32)
        self.assertEqual(depth_map.shape, (480, 640))
        self.assertTrue(np.all(np.isfinite(depth_map)))
        self.assertTrue(np.all(depth_map > 0.0))
        self.assertGreater(
            float(np.std(depth_map)),
            1e-3,
            "Expected real Depth-Anything-V2 non-constant depth variation on a textured scene.",
        )

    def test_f03_t1_02_core_crop_35pct_rejects_background_border(self):
        depth_map = np.full((200, 200), 8.0, dtype=np.float32)
        depth_map[80:120, 80:120] = 1.5
        dist = self.estimator.estimate_object_distance_m(depth_map, bbox=(50, 50, 150, 150), core_ratio=0.35)
        self.assertEqual(dist, 1.5)

    def test_f03_t1_03_half_meter_rounding_quantization(self):
        for raw_val, expected in ((1.74, 1.5), (1.76, 2.0), (1.24, 1.0), (1.26, 1.5)):
            dmap = np.full((100, 100), raw_val, dtype=np.float32)
            dist = self.estimator.estimate_object_distance_m(dmap, bbox=(10, 10, 90, 90))
            self.assertEqual(dist, expected)

    def test_f03_t1_04_pinhole_scale_calibration_factor(self):
        dmap = np.full((100, 100), 2.0, dtype=np.float32)
        self.assertEqual(
            self.estimator.estimate_object_distance_m(dmap, bbox=(10, 10, 90, 90), pinhole_scale=0.8),
            1.5,
        )
        self.assertEqual(
            self.estimator.estimate_object_distance_m(dmap, bbox=(10, 10, 90, 90), pinhole_scale=0.5),
            1.0,
        )

    def test_f03_t1_05_multi_resolution_depth_map_shapes(self):
        for h, w in ((240, 320), (480, 640), (720, 1280)):
            frame = make_synthetic_bgr_frame(width=w, height=h)
            dmap = np.asarray(self.estimator.predict_depth_map(frame), dtype=np.float32)
            self.assertEqual(dmap.shape, (h, w))
            self.assertTrue(np.all(np.isfinite(dmap)))

    # --- Tier 2 ---
    def test_f03_t2_01_none_frame_returns_valid_default_depth_map(self):
        dmap = np.asarray(self.estimator.predict_depth_map(None), dtype=np.float32)
        self.assertEqual(dmap.ndim, 2)
        self.assertGreater(dmap.size, 0)
        self.assertTrue(np.all(np.isfinite(dmap)))
        self.assertTrue(np.all(dmap > 0.0))

    def test_f03_t2_02_zero_area_and_inverted_bbox_return_zero(self):
        dmap = np.full((240, 320), 2.0, dtype=np.float32)
        self.assertEqual(self.estimator.estimate_object_distance_m(dmap, bbox=(100, 100, 100, 100)), 0.0)
        self.assertEqual(self.estimator.estimate_object_distance_m(dmap, bbox=(200, 200, 100, 100)), 0.0)

    def test_f03_t2_03_out_of_bounds_bbox_clamped_and_fully_oob_zero(self):
        dmap = np.full((480, 640), 1.5, dtype=np.float32)
        partial = self.estimator.estimate_object_distance_m(dmap, bbox=(50, 50, 1000, 1000))
        self.assertTrue(math.isfinite(partial) and partial > 0.0)
        fully_oob = self.estimator.estimate_object_distance_m(dmap, bbox=(800, 800, 900, 900))
        self.assertEqual(fully_oob, 0.0)

    def test_f03_t2_04_one_by_one_bbox_finite_non_nan(self):
        dmap = np.full((120, 120), 1.5, dtype=np.float32)
        dist = self.estimator.estimate_object_distance_m(dmap, bbox=(50, 50, 51, 51))
        self.assertTrue(math.isfinite(dist))
        self.assertGreaterEqual(dist, 0.0)

    def test_f03_t2_05_nan_inf_zero_pixels_do_not_propagate_nan(self):
        dmap = np.full((100, 100), 1.5, dtype=np.float32)
        dmap[40:60, 40:60] = np.nan
        dmap[42:48, 42:48] = np.inf
        dist = self.estimator.estimate_object_distance_m(dmap, bbox=(20, 20, 80, 80))
        self.assertTrue(math.isfinite(dist), f"Expected finite distance, got {dist}")
        self.assertGreaterEqual(dist, 0.0)


class TestFeature04HapticProximityAlert(unittest.TestCase):
    """Feature #4: Haptic / Escalating Beep Proximity Alert (5 T1 + 5 T2)."""

    # --- Tier 1 ---
    def test_f04_t1_01_critical_alert_under_1m(self):
        fn = _load_haptic_callable()
        res = _call_haptic(fn, 0.5)
        self.assertTrue(_is_haptic_active(res))
        self.assertGreater(_extract_urgency_score(res), 0.0)

    def test_f04_t1_02_warning_alert_between_1m_and_1_5m(self):
        fn = _load_haptic_callable()
        warn = _call_haptic(fn, 1.2)
        crit = _call_haptic(fn, 0.5)
        self.assertTrue(_is_haptic_active(warn))
        self.assertGreater(_extract_urgency_score(crit), _extract_urgency_score(warn))

    def test_f04_t1_03_safe_distance_at_or_above_1_5m_inactive(self):
        fn = _load_haptic_callable()
        for dist in (2.0, 4.0):
            res = _call_haptic(fn, dist)
            self.assertFalse(_is_haptic_active(res), f"Expected inactive at {dist}m, got {res}")

    def test_f04_t1_04_monotonic_escalation_as_obstacle_approaches(self):
        fn = _load_haptic_callable()
        scores = [_extract_urgency_score(_call_haptic(fn, d)) for d in (2.0, 1.4, 0.8, 0.4)]
        self.assertEqual(scores[0], 0.0)
        self.assertGreater(scores[1], scores[0])
        self.assertGreaterEqual(scores[2], scores[1])
        self.assertGreaterEqual(scores[3], scores[2])
        self.assertGreater(scores[3], scores[1])

    def test_f04_t1_05_obstacle_list_selects_closest_positive_distance(self):
        fn = _load_haptic_callable()
        res_list = _call_haptic(fn, [2.5, 1.3, 0.6])
        res_single = _call_haptic(fn, 0.6)
        self.assertTrue(_is_haptic_active(res_list))
        self.assertEqual(_extract_urgency_score(res_list), _extract_urgency_score(res_single))

    # --- Tier 2 ---
    def test_f04_t2_01_exact_threshold_boundaries_0_99_1_0_1_49_1_5(self):
        fn = _load_haptic_callable()
        r_099 = _call_haptic(fn, 0.99)
        r_100 = _call_haptic(fn, 1.00)
        r_149 = _call_haptic(fn, 1.49)
        r_150 = _call_haptic(fn, 1.50)
        self.assertTrue(_is_haptic_active(r_099))
        self.assertTrue(_is_haptic_active(r_100))
        self.assertTrue(_is_haptic_active(r_149))
        self.assertFalse(_is_haptic_active(r_150))
        self.assertGreater(_extract_urgency_score(r_099), _extract_urgency_score(r_100))

    def test_f04_t2_02_zero_and_negative_distances_no_false_critical(self):
        fn = _load_haptic_callable()
        for invalid_dist in (0.0, -1.0):
            res = _call_haptic(fn, invalid_dist)
            self.assertFalse(_is_haptic_active(res), f"Invalid distance {invalid_dist} must not false-trigger")

    def test_f04_t2_03_none_and_nan_distances_handled_safely(self):
        fn = _load_haptic_callable()
        for val in (None, float("nan")):
            res = _call_haptic(fn, val)
            self.assertFalse(_is_haptic_active(res))

    def test_f04_t2_04_empty_obstacle_list_inactive(self):
        fn = _load_haptic_callable()
        res = _call_haptic(fn, [])
        self.assertFalse(_is_haptic_active(res))

    def test_f04_t2_05_extreme_large_distance_safe(self):
        fn = _load_haptic_callable()
        res = _call_haptic(fn, 100.0)
        self.assertFalse(_is_haptic_active(res))


class TestFeature05LandmarkLocalizer(unittest.TestCase):
    """Feature #5: Landmark Trilateration (5 T1 + 5 T2)."""

    @classmethod
    def setUpClass(cls):
        cls.localizer = IndoorLandmarkLocalizer(str(INDOOR_MAP))

    # --- Tier 1 ---
    def test_f05_t1_01_two_landmarks_distance_based_trilateration(self):
        # True user position (2.5, 3.5) -> door(2.5,6.0)=2.5m, sofa(1.0,2.5)=1.803m
        # Passing angle_deg=0.0 exposes vector-average stubs that ignore circle intersection geometry.
        res = self.localizer.estimate_user_position(
            [
                {"label": "door", "distance_m": 2.5, "angle_deg": 0.0},
                {"label": "sofa", "distance_m": 1.803, "angle_deg": 0.0},
            ]
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertNotEqual(res.get("method"), "landmark_vector_average_demo")
        self.assertNotEqual(res.get("confidence"), "low")
        d_door = math.hypot(res["x_m"] - 2.5, res["y_m"] - 6.0)
        d_sofa = math.hypot(res["x_m"] - 1.0, res["y_m"] - 2.5)
        self.assertLessEqual(abs(d_door - 2.5), 0.35)
        self.assertLessEqual(abs(d_sofa - 1.803), 0.35)

    def test_f05_t1_02_three_landmarks_least_squares_with_noise(self):
        # True user position (2.5, 3.5); exact distances: door=2.5, sofa=1.803, dining_table=1.581
        res = self.localizer.estimate_user_position(
            [
                {"label": "door", "distance_m": 2.55, "angle_deg": 0.0},
                {"label": "sofa", "distance_m": 1.75, "angle_deg": 0.0},
                {"label": "dining_table", "distance_m": 1.62, "angle_deg": 0.0},
            ]
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertNotEqual(res.get("method"), "landmark_vector_average_demo")
        err = math.hypot(res["x_m"] - 2.5, res["y_m"] - 3.5)
        self.assertLessEqual(err, 0.30, f"Trilateration error {err} too large: {res}")

    def test_f05_t1_03_case_insensitive_landmark_labels(self):
        res = self.localizer.estimate_user_position(
            [
                {"label": "DOOR", "distance_m": 2.5, "angle_deg": 0.0},
                {"label": "Sofa", "distance_m": 1.803, "angle_deg": 0.0},
                {"label": "DINING_TABLE", "distance_m": 1.581, "angle_deg": 0.0},
            ]
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(len(res["matched_landmarks"]), 3)

    def test_f05_t1_04_ignores_movable_and_unknown_objects(self):
        res = self.localizer.estimate_user_position(
            [
                {"label": "chair", "distance_m": 1.2, "angle_deg": 0.0},
                {"label": "cat", "distance_m": 0.8, "angle_deg": 10.0},
                {"label": "door", "distance_m": 2.5, "angle_deg": 0.0},
            ]
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res["matched_landmarks"], ["door"])

    def test_f05_t1_05_single_landmark_fallback_low_confidence(self):
        res = self.localizer.estimate_user_position(
            [{"label": "door", "distance_m": 2.5, "angle_deg": 0.0}]
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res["confidence"], "low")
        self.assertAlmostEqual(res["x_m"], 2.5, delta=0.1)
        self.assertAlmostEqual(res["y_m"], 3.5, delta=0.1)

    # --- Tier 2 ---
    def test_f05_t2_01_empty_observations_returns_none(self):
        self.assertIsNone(self.localizer.estimate_user_position([]))

    def test_f05_t2_02_non_positive_distances_ignored_returns_none(self):
        res = self.localizer.estimate_user_position(
            [
                {"label": "door", "distance_m": 0.0, "angle_deg": 0.0},
                {"label": "sofa", "distance_m": -2.0, "angle_deg": 0.0},
            ]
        )
        self.assertIsNone(res)

    def test_f05_t2_03_collinear_landmarks_no_linalg_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            collinear_map = Path(tmp) / "collinear.json"
            collinear_map.write_text(
                json.dumps(
                    {
                        "static_landmarks": [
                            {"label": "a", "position_m": [0.0, 0.0]},
                            {"label": "b", "position_m": [2.0, 0.0]},
                            {"label": "c", "position_m": [4.0, 0.0]},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            loc = IndoorLandmarkLocalizer(str(collinear_map))
            res = loc.estimate_user_position(
                [
                    {"label": "a", "distance_m": 2.24, "angle_deg": 0.0},
                    {"label": "b", "distance_m": 1.0, "angle_deg": 0.0},
                    {"label": "c", "distance_m": 2.24, "angle_deg": 0.0},
                ]
            )
            self.assertIsNotNone(res)
            assert res is not None
            self.assertTrue(math.isfinite(res["x_m"]) and math.isfinite(res["y_m"]))

    def test_f05_t2_04_contradictory_distances_high_spread_low_confidence(self):
        # door(2.5, 6.0) and sofa(1.0, 2.5) are ~3.81m apart; distances 0.5m each cannot intersect
        res = self.localizer.estimate_user_position(
            [
                {"label": "door", "distance_m": 0.5, "angle_deg": 0.0},
                {"label": "sofa", "distance_m": 0.5, "angle_deg": 0.0},
            ]
        )
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res["confidence"], "low")
        self.assertGreater(res["spread_m"], 1.0)

    def test_f05_t2_05_missing_map_json_returns_none_gracefully(self):
        loc = IndoorLandmarkLocalizer(str(REPO_ROOT / "configs" / "missing_map_abc.json"))
        self.assertIsNone(loc.estimate_user_position([{"label": "door", "distance_m": 2.0}]))


if __name__ == "__main__":
    unittest.main()
