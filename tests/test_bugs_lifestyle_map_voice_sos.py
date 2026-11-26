"""R3 bug-reproduction tests for map_vision, lifestyle_tracker, voice_io, and sos_engine.

Each test executes the real production code in offline isolation (TemporaryDirectory,
mocked env/callbacks/stubs where required) and asserts the currently observed buggy
behavior while contrasting it with expected behavior.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import pickle
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lifestyle_tracker import benchmark_lifestyle
from lifestyle_tracker import train_lifestyle_pyod
from lifestyle_tracker.activity_monitor import LifestyleMonitor
from lifestyle_tracker.simulate_phone_sensors import (
    generate_fall_stillness_trace,
    generate_gentle_walking_trace,
    generate_noisy_standing_trace,
    generate_noisy_walking_trace,
    generate_running_stairs_trace,
)
from lifestyle_tracker.step_counter import PhoneSensorStepCounter
from map_vision import drift_detector as drift_mod
from map_vision import localizer as localizer_mod
from map_vision.depth_estimator import (
    DEFAULT_REFERENCE_WIDTHS_M,
    MetricDepthEstimator,
)
from map_vision.drift_detector import MapDriftDetector, _canonical_label
from map_vision.haptic_alert import HapticProximityAlert
from map_vision.localizer import IndoorLandmarkLocalizer
from map_vision.map_converter import parse_map_from_csv, validate_indoor_map
from sos_engine import smart_sos as smart_sos_mod
from sos_engine.notifier import CaregiverNotifier
from sos_engine.smart_sos import SmartSOSEngine
from voice_io.stt_engine import VoiceSTTEngine
from voice_io.tts_engine import PriorityLevel, VoiceTTSEngine


class _TensorStub:
    def __init__(self, arr: np.ndarray):
        self._arr = arr

    def detach(self) -> "_TensorStub":
        return self

    def cpu(self) -> "_TensorStub":
        return self

    def numpy(self) -> np.ndarray:
        return self._arr


class _ProcessorStub:
    def __init__(self, depth_arr: np.ndarray):
        self._depth_arr = depth_arr

    def __call__(self, **kwargs: Any) -> Dict[str, Any]:
        return {"pixel_values": kwargs.get("images")}

    def post_process_depth_estimation(
        self,
        outputs: Any,
        target_sizes: List[tuple],
    ) -> List[Dict[str, Any]]:
        return [{"predicted_depth": _TensorStub(self._depth_arr)}]


class _ModelStub:
    def __call__(self, **kwargs: Any) -> Dict[str, Any]:
        return {}


class _TorchStub:
    @staticmethod
    def inference_mode() -> Any:
        return contextlib.nullcontext()


class _DummyEstimator:
    """Minimal pickled estimator for testing unsafe bundle indexing."""

    def predict(self, x: Any) -> np.ndarray:
        return np.zeros(len(x), dtype=int)


class TestMapVisionBugs(unittest.TestCase):
    """Reproduces bugs in code/map_vision/* modules."""

    def test_depth_estimator_init_missing_last_depth_is_fallback(self) -> None:
        # Actual (buggy): MetricDepthEstimator.__init__ omits last_depth_is_fallback.
        # Expected: initialized to False (or bool) in __init__ before predict_depth_map().
        est = MetricDepthEstimator(use_mock=True)
        self.assertFalse(hasattr(est, "last_depth_is_fallback"))
        with self.assertRaises(AttributeError):
            _ = est.last_depth_is_fallback

        est.predict_depth_map(np.zeros((16, 16, 3), dtype=np.uint8))
        self.assertTrue(est.last_depth_is_fallback)

    def test_depth_estimator_calibrate_pinhole_focal_mismatch(self) -> None:
        # Actual (buggy): calibrate_pinhole_scale calls _compute_pinhole_distance without image_width,
        # forcing 750.0px even when hybrid estimation on w=480 used 0.88 * 480 = 422.4px.
        # Expected: consistent focal length so self-calibration returns ~1.0.
        est = MetricDepthEstimator(use_mock=True)
        bbox = (190, 100, 290, 260)
        d_hybrid = est._compute_pinhole_distance(bbox=bbox, label="door", image_width=480)
        self.assertIsNotNone(d_hybrid)
        assert d_hybrid is not None

        scale = est.calibrate_pinhole_scale(
            measured_distance_m=d_hybrid,
            bbox=bbox,
            label="door",
            min_scale=0.1,
            max_scale=5.0,
        )
        expected_mismatch_ratio = 750.0 / (0.88 * 480.0)
        self.assertAlmostEqual(scale, expected_mismatch_ratio, places=4)
        self.assertGreater(abs(scale - 1.0), 0.7)

    def test_depth_estimator_unclamped_percentile_raises(self) -> None:
        # Actual (buggy): estimate_min_distance_m passes percentile directly to np.percentile.
        # Expected: validate/clamp percentile to [0, 100] and reject NaN safely.
        est = MetricDepthEstimator(use_mock=True)
        depth_map = np.full((20, 20), 2.0, dtype=np.float32)

        with self.assertRaises(ValueError):
            est.estimate_min_distance_m(depth_map, percentile=150.0)
        with self.assertRaises(ValueError):
            est.estimate_min_distance_m(depth_map, percentile=float("nan"))

    def test_depth_estimator_np_resize_tiles_on_shape_mismatch(self) -> None:
        # Actual (buggy): predict_depth_map uses np.resize on shape mismatch, causing 1D periodic tiling.
        # Expected: spatial 2D interpolation (e.g. cv2.resize) preserving spatial corners.
        est = MetricDepthEstimator(use_mock=False)
        est.model = _ModelStub()
        est.processor = _ProcessorStub(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        est._torch = _TorchStub()

        depth_map = est.predict_depth_map(np.zeros((4, 4, 3), dtype=np.uint8))
        self.assertEqual(depth_map.shape, (4, 4))
        self.assertTrue(np.allclose(depth_map[0], [1.0, 2.0, 3.0, 4.0]))
        self.assertTrue(np.allclose(depth_map[1], [1.0, 2.0, 3.0, 4.0]))

    def test_depth_estimator_unreachable_table_desk_couch_keys(self) -> None:
        # Actual (buggy): _canonical_label maps table/desk -> dining_table and couch -> sofa,
        # making DEFAULT_REFERENCE_WIDTHS_M["desk"] (1.20m), ["table"], ["couch"] unreachable.
        # Expected: canonicalize consistently or honor desk=1.20m.
        self.assertEqual(DEFAULT_REFERENCE_WIDTHS_M["desk"], 1.20)
        self.assertEqual(_canonical_label("desk"), "dining_table")
        self.assertEqual(_canonical_label("table"), "dining_table")
        self.assertEqual(_canonical_label("couch"), "sofa")

        est = MetricDepthEstimator(use_mock=True)
        dist = est._compute_pinhole_distance(bbox=(0, 0, 100, 100), label="desk", focal_length_px=100.0)
        self.assertAlmostEqual(dist, 1.10, places=4)

    def test_localizer_non_dict_json_and_duplicate_landmarks(self) -> None:
        # Actual (buggy):
        # 1) Non-dict JSON list [1, 2, 3] crashes _load_reference_map with AttributeError.
        # 2) "table" and "desk" both canonicalize to "dining_table", overwriting earlier landmark.
        # Expected: graceful error for non-dict JSON and distinct landmark entries.
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad_map.json"
            bad_path.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(AttributeError):
                IndoorLandmarkLocalizer(str(bad_path))

            dup_path = Path(tmp) / "dup_map.json"
            dup_path.write_text(
                json.dumps(
                    {
                        "room_name": "Living",
                        "room_size_m": {"width": 6.0, "length": 6.0},
                        "static_landmarks": [
                            {"label": "table", "position_m": [1.0, 1.0]},
                            {"label": "desk", "position_m": [4.0, 4.0]},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loc = IndoorLandmarkLocalizer(str(dup_path))
            self.assertEqual(len(loc.landmarks), 1)
            self.assertEqual(loc.landmarks["dining_table"], (4.0, 4.0))

    def test_localizer_nan_prior_and_missing_np_collinearity(self) -> None:
        # Actual (buggy):
        # 1) NaN in prior_position turns penalty into NaN for both candidates -> confidence="low".
        # 2) When np is None with N>=3 collinear landmarks, collinearity check is skipped -> least_squares_trilateration.
        # Expected: ignore non-finite prior_position; detect collinearity even when np is None.
        with tempfile.TemporaryDirectory() as tmp:
            two_lm_path = Path(tmp) / "two_lm.json"
            two_lm_path.write_text(
                json.dumps(
                    {
                        "room_name": "TwoLM",
                        "room_size_m": {"width": 5.0, "length": 5.0},
                        "static_landmarks": [
                            {"label": "door", "position_m": [0.0, 3.0]},
                            {"label": "sofa", "position_m": [3.0, 0.0]},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loc2 = IndoorLandmarkLocalizer(str(two_lm_path))
            obs2 = [
                {"label": "door", "distance_m": 3.0, "angle_deg": 0.0},
                {"label": "sofa", "distance_m": 3.0, "angle_deg": 90.0},
            ]
            baseline = loc2.estimate_user_position(obs2, prior_position=None)
            with_nan_prior = loc2.estimate_user_position(obs2, prior_position=(float("nan"), 0.0))
            self.assertIsNotNone(baseline)
            self.assertIsNotNone(with_nan_prior)
            assert baseline is not None and with_nan_prior is not None
            self.assertEqual(baseline["confidence"], "medium")
            self.assertEqual(with_nan_prior["confidence"], "low")

            col_path = Path(tmp) / "collinear.json"
            col_path.write_text(
                json.dumps(
                    {
                        "room_name": "Collinear",
                        "room_size_m": {"width": 5.0, "length": 5.0},
                        "static_landmarks": [
                            {"label": "door", "position_m": [1.0, 1.0]},
                            {"label": "sofa", "position_m": [2.0, 2.0]},
                            {"label": "bed", "position_m": [3.0, 3.0]},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loc3 = IndoorLandmarkLocalizer(str(col_path))
            obs3 = [
                {"label": "door", "distance_m": 1.0},
                {"label": "sofa", "distance_m": 1.5},
                {"label": "bed", "distance_m": 2.0},
            ]
            with (
                patch.object(localizer_mod, "np", None),
                patch.object(localizer_mod, "scipy_least_squares", None),
            ):
                res3 = loc3.estimate_user_position(obs3)
            self.assertIsNotNone(res3)
            assert res3 is not None
            self.assertEqual(res3["method"], "least_squares_trilateration")

    def test_drift_detector_null_movables_non_dict_threshold_negative_offset_and_lock(self) -> None:
        # Actual (buggy):
        # 1) Non-dict JSON crashes _load_reference_objects with AttributeError.
        # 2) "movable_objects": null crashes check_drift with TypeError in _build_reference_lookup.
        # 3) drift_threshold_m default (0.5) disagrees with invalid fallback (0.75).
        # 4) Negative offset_m triggers early continue and skips world-coordinate check.
        # 5) MediaPipe detect() has no lock protecting concurrent access across threads.
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "non_dict.json"
            bad_path.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(AttributeError):
                MapDriftDetector(str(bad_path), model_path="nonexistent_missing.tflite")

            null_mov_path = Path(tmp) / "null_mov.json"
            null_mov_path.write_text(
                json.dumps(
                    {
                        "room_name": "NullMov",
                        "room_size_m": {"width": 5.0, "length": 5.0},
                        "static_landmarks": [{"label": "door", "position_m": [0.0, 2.5]}],
                        "movable_objects": None,
                    }
                ),
                encoding="utf-8",
            )
            det_null = MapDriftDetector(str(null_mov_path), model_path="nonexistent_missing.tflite")
            self.assertIsNone(det_null.reference_objects)
            with self.assertRaises(TypeError):
                det_null.check_drift(detected_objects=[{"label": "chair", "position_m": [1.0, 1.0]}])

            valid_path = Path(tmp) / "valid_map.json"
            valid_path.write_text(
                json.dumps(
                    {
                        "room_name": "Room",
                        "room_size_m": {"width": 6.0, "length": 6.0},
                        "static_landmarks": [{"label": "door", "position_m": [0.0, 3.0]}],
                        "movable_objects": [{"label": "chair", "position_m": [1.0, 1.0]}],
                    }
                ),
                encoding="utf-8",
            )
            det = MapDriftDetector(str(valid_path), model_path="nonexistent_missing.tflite")

            res_default = det.check_drift(detected_objects=[{"label": "chair", "offset_m": 0.6}])
            res_invalid_thresh = det.check_drift(
                detected_objects=[{"label": "chair", "offset_m": 0.6}],
                drift_threshold_m=0.0,
            )
            self.assertTrue(res_default["has_drift"])
            self.assertFalse(res_invalid_thresh["has_drift"])

            res_neg_offset = det.check_drift(
                detected_objects=[{"label": "chair", "offset_m": -1.0, "position_m": [4.5, 4.5]}]
            )
            self.assertFalse(res_neg_offset["has_drift"])

            # Concurrent MediaPipe detect() test
            counter_lock = threading.Lock()
            in_flight = 0
            max_concurrent = 0
            barrier = threading.Barrier(2)

            class _FakeMPDetections:
                detections: List[Any] = []

            class _FakeMPDetector:
                def detect(self, _mp_image: Any) -> _FakeMPDetections:
                    nonlocal in_flight, max_concurrent
                    with counter_lock:
                        in_flight += 1
                        if in_flight > max_concurrent:
                            max_concurrent = in_flight
                    time.sleep(0.03)
                    with counter_lock:
                        in_flight -= 1
                    return _FakeMPDetections()

            class _FakeImageFormat:
                SRGB = 1

            class _FakeMP:
                ImageFormat = _FakeImageFormat

                @staticmethod
                def Image(image_format: Any, data: Any) -> Any:
                    return (image_format, data)

            det.active_backend = "mediapipe"
            det.detector = _FakeMPDetector()
            frame = np.zeros((16, 16, 3), dtype=np.uint8)
            errors: List[Exception] = []

            def _worker() -> None:
                try:
                    barrier.wait(timeout=2.0)
                    det.detect_objects(frame)
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            with patch.object(drift_mod, "mp", _FakeMP):
                t1 = threading.Thread(target=_worker)
                t2 = threading.Thread(target=_worker)
                t1.start()
                t2.start()
                t1.join(timeout=2.0)
                t2.join(timeout=2.0)

            self.assertEqual(errors, [])
            self.assertGreaterEqual(max_concurrent, 2)

    def test_haptic_alert_nan_bool_thresholds_and_none_raw_distance(self) -> None:
        # Actual (buggy):
        # 1) NaN/Inf/bool thresholds pass __init__ without ValueError (NaN classifies 0.1m as SAFE).
        # 2) {"raw_distance_m": None, "distance_m": 0.5} drops the obstacle as UNKNOWN.
        # Expected: reject non-finite/bool thresholds; fall back to distance_m when raw_distance_m is None.
        alert_nan = HapticProximityAlert(critical_m=float("nan"), warning_m=float("nan"))
        self.assertEqual(alert_nan.evaluate(0.1)["level"], "SAFE")

        alert_inf = HapticProximityAlert(critical_m=float("inf"), warning_m=float("inf"))
        self.assertTrue(math.isinf(alert_inf.critical_m))

        alert_bool = HapticProximityAlert(critical_m=True, warning_m=True)  # type: ignore[arg-type]
        self.assertEqual(alert_bool.critical_m, 1.0)

        alert = HapticProximityAlert()
        res = alert.evaluate_obstacles([{"label": "chair", "raw_distance_m": None, "distance_m": 0.5}])
        self.assertEqual(res["level"], "UNKNOWN")

    def test_map_converter_nan_bool_unvalidated_movables_and_csv_room(self) -> None:
        # Actual (buggy):
        # 1) NaN/Inf/bool bypass validate_indoor_map for room_size_m and static_landmarks.
        # 2) movable_objects entries with non-numeric coordinates ["bad", None] pass validation.
        # 3) parse_map_from_csv silently keeps default width=5.0 and negative length=-5.0 on "ROOM,Test,abc,-5.0".
        # Expected: reject NaN/Inf/bool and invalid movable coords; fail/warn on invalid CSV room dimensions.
        bad_num_map = {
            "room_name": "Room",
            "room_size_m": {"width": float("nan"), "length": float("inf")},
            "static_landmarks": [{"label": "door", "position_m": [float("nan"), True]}],
        }
        valid_nan, errs_nan = validate_indoor_map(bad_num_map)
        self.assertTrue(valid_nan, msg=f"Unexpected errors: {errs_nan}")

        bad_mov_map = {
            "room_name": "Room",
            "room_size_m": {"width": 5.0, "length": 5.0},
            "static_landmarks": [{"label": "door", "position_m": [1.0, 1.0]}],
            "movable_objects": [{"label": "chair", "position_m": ["bad", None]}],
        }
        valid_mov, errs_mov = validate_indoor_map(bad_mov_map)
        self.assertTrue(valid_mov, msg=f"Unexpected errors: {errs_mov}")

        parsed = parse_map_from_csv("ROOM,Test,abc,-5.0\nLANDMARK,door,1.0,1.0")
        self.assertEqual(parsed["room_size_m"]["width"], 5.0)
        self.assertEqual(parsed["room_size_m"]["length"], -5.0)


class TestLifestyleTrackerBugs(unittest.TestCase):
    """Reproduces bugs in code/lifestyle_tracker/* modules."""

    def test_step_counter_nan_poison_backward_ts_and_repeated_impact(self) -> None:
        # Actual (buggy):
        # 1) NaN sample permanently poisons _filtered_mag so subsequent valid walking samples detect 0 steps.
        # 2) Backward timestamp resets state except _last_sample_ts, leaving dt=-5.0 (clamped 0.01 vs 0.1).
        # 3) Second impact after 1 still sample fails to reset _impact_candidate_ts -> fall_suspected=True in 0.2s.
        # Expected: reject non-finite samples; reset _last_sample_ts=None; reset _impact_candidate_ts on new impact.
        c_nan = PhoneSensorStepCounter()
        c_nan.process_sample(float("nan"), 0.0, 9.81, 0.0)
        self.assertTrue(math.isnan(c_nan._filtered_mag))
        for i in range(1, 15):
            ay = 9.81 + (3.0 if i % 2 == 1 else -1.5)
            res = c_nan.process_sample(0.0, ay, 0.0, float(i) * 0.25)
        self.assertEqual(c_nan.total_steps, 0)
        self.assertTrue(math.isnan(res["filtered_magnitude_ms2"]))

        def _trace_dt(counter: PhoneSensorStepCounter, ts: float) -> float:
            captured: List[float] = []
            prev = sys.gettrace()

            def _tracer(frame: Any, event: str, _arg: Any) -> Any:
                if frame.f_code is PhoneSensorStepCounter.process_sample.__code__:
                    if event == "line" and "dt" in frame.f_locals:
                        captured.append(float(frame.f_locals["dt"]))
                    return _tracer
                return None

            sys.settrace(_tracer)
            try:
                counter.process_sample(0.0, 12.0, 0.0, ts)
            finally:
                sys.settrace(prev)
            self.assertTrue(captured)
            return captured[0]

        c_back = PhoneSensorStepCounter(ema_alpha=0.45)
        c_back.process_sample(0.0, 9.81, 0.0, 10.0)
        dt_back = _trace_dt(c_back, 5.0)

        c_fresh = PhoneSensorStepCounter(ema_alpha=0.45)
        dt_fresh = _trace_dt(c_fresh, 5.0)

        self.assertAlmostEqual(dt_fresh, 0.1, places=6)
        self.assertAlmostEqual(dt_back, -5.0, places=6)

        c_fall = PhoneSensorStepCounter()
        c_fall.process_sample(0.0, 28.0, 0.0, 0.0)
        c_fall.process_sample(0.0, 9.81, 0.0, 0.2)
        c_fall.process_sample(0.0, 28.0, 0.0, 0.4)
        res_fall = c_fall.process_sample(0.0, 9.81, 0.0, 0.6)
        self.assertTrue(res_fall["fall_suspected"])

    def test_activity_monitor_time_parse_none_config_and_nan_guards(self) -> None:
        # Actual (buggy):
        # 1) _time_to_minutes crashes on "abc"/"0630" and wraps "25:99" silently to 159.
        # 2) None config values crash evaluate_daily_activity with TypeError.
        # 3) NaN/negative distance_km and NaN pyod_threshold propagate silently (score=999 -> normal).
        # Expected: strict HH:MM validation, default fallback for None config, finite non-negative guards.
        with self.assertRaises(ValueError):
            LifestyleMonitor._time_to_minutes("abc")
        with self.assertRaises(ValueError):
            LifestyleMonitor._time_to_minutes("0630")
        self.assertEqual(LifestyleMonitor._time_to_minutes("25:99"), 159)

        mon_none = LifestyleMonitor(
            {
                "max_daytime_inactivity_minutes": None,
                "wakeup_grace_minutes": None,
                "daily_distance_goal_km": None,
            }
        )
        with self.assertRaises(TypeError):
            mon_none.evaluate_daily_activity(1.0, 200, actual_wakeup_time="07:00")

        mon = LifestyleMonitor({})
        res_nan = mon.evaluate_daily_activity(float("nan"), 10)
        self.assertTrue(math.isnan(res_nan["goal_progress_pct"]))

        res_neg = mon.evaluate_daily_activity(-5.0, 10)
        self.assertEqual(res_neg["goal_progress_pct"], -250.0)

        class _HighScoreModel:
            def decision_function(self, _x: Any) -> List[float]:
                return [999.0]

        mon.pyod_model = _HighScoreModel()
        mon.pyod_threshold = float("nan")
        res_pyod = mon.evaluate_daily_activity(1.0, 10)
        self.assertFalse(res_pyod["pyod_anomaly"])
        self.assertEqual(res_pyod["pyod_status"], "normal")

    def test_simulate_phone_sensors_zero_hz_raises(self) -> None:
        # Actual (buggy): all 5 trace generators divide 1.0 / hz without checking hz > 0 -> ZeroDivisionError.
        # Expected: raise ValueError("hz must be > 0").
        generators = [
            lambda: generate_noisy_standing_trace(hz=0),
            lambda: generate_gentle_walking_trace(hz=0),
            lambda: generate_noisy_walking_trace(hz=0),
            lambda: generate_running_stairs_trace(hz=0),
            lambda: generate_fall_stillness_trace(hz=0),
        ]
        for idx, fn in enumerate(generators):
            with self.subTest(generator_index=idx):
                with self.assertRaises(ZeroDivisionError):
                    fn()

    def test_train_lifestyle_pyod_cv_only_skew_docstring_config_and_dtype(self) -> None:
        # Actual (buggy):
        # 1) cv_only compares in-sample untuned_iforest against out-of-fold CV tuned_iforest/tuned_lof.
        # 2) generate_30d_lifestyle_dataset docstring states 3 anomaly days while code produces 2.
        # 3) load_baseline_config raises raw JSONDecodeError / TypeError on malformed files.
        # 4) validate_lifestyle_dataframe keeps numeric strings as object dtype.
        # Expected: consistent CV baseline comparison, matching docs, safe config fallback, numeric dtype coercion.
        df_30 = train_lifestyle_pyod.generate_30d_lifestyle_dataset(output_csv_path=None, seed=42)
        self.assertIn("3 ngày bất thường", train_lifestyle_pyod.generate_30d_lifestyle_dataset.__doc__ or "")
        self.assertEqual(int(df_30["is_anomaly"].sum()), 2)

        df_small = pd.concat(
            [
                df_30[df_30["is_anomaly"] == 0].iloc[:12],
                df_30[df_30["is_anomaly"] == 1],
            ],
            ignore_index=True,
        )
        orig_iforest = train_lifestyle_pyod.IForest

        def _fast_iforest(*args: Any, **kwargs: Any) -> Any:
            kwargs["n_estimators"] = 5
            return orig_iforest(*args, **kwargs)

        with (
            patch.object(train_lifestyle_pyod, "IForest", side_effect=_fast_iforest),
            patch.object(train_lifestyle_pyod, "_measure_single_sample_latency_ms", return_value=0.01),
        ):
            res = train_lifestyle_pyod.train_and_tune_models(
                df_train=df_small,
                df_heldout=None,
                model_output_path=None,
                csv_output_path=None,
                seed=42,
                use_synthetic_heldout=False,
            )

        metrics = res["metrics"]
        self.assertEqual(metrics["evaluation_mode"], "cv_only")
        untuned = metrics["untuned_iforest"]
        tuned_if = metrics["tuned_iforest"]
        self.assertEqual(untuned["tp"] + untuned["fp"] + untuned["tn"] + untuned["fn"], len(df_small))
        self.assertIsNotNone(tuned_if["cv_metrics"])
        self.assertEqual(tuned_if["fpr"], tuned_if["cv_metrics"]["fpr"])

        with tempfile.TemporaryDirectory() as tmp:
            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text("{corrupt", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                train_lifestyle_pyod.load_baseline_config(bad_json)

            bad_type_json = Path(tmp) / "bad_type.json"
            bad_type_json.write_text(json.dumps({"lifestyle_baseline": 123}), encoding="utf-8")
            with self.assertRaises(TypeError):
                train_lifestyle_pyod.load_baseline_config(bad_type_json)

        str_df = df_small.head(7).copy()
        for col in ("distance_km", "steps", "max_inactive_min", "med_adherence_rate"):
            str_df[col] = str_df[col].astype(str)
        cleaned = train_lifestyle_pyod.validate_lifestyle_dataframe(str_df, source_name="string_test")
        self.assertFalse(pd.api.types.is_numeric_dtype(cleaned["distance_km"]))
        self.assertFalse(pd.api.types.is_numeric_dtype(cleaned["steps"]))

    def test_benchmark_lifestyle_coarse_step_metric_and_unsafe_bundle_index(self) -> None:
        # Actual (buggy):
        # 1) evaluate_step_and_fall scores 1 if total_steps > 0 else 0, giving F1=1.0 even when
        #    total_steps is 1 on every walking trace (step_count_mae > 10).
        # 2) evaluate_pyod_models indexes bundle.get("scaler") / bundle["pyod_model"], crashing on
        #    raw pickled estimator or dict missing "pyod_model".
        # Expected: count-tolerant step metric & safe bundle loading matching LifestyleMonitor.
        class _UndercountingStepCounter(PhoneSensorStepCounter):
            def process_batch(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
                res = super().process_batch(samples)
                if res["total_steps"] > 0:
                    res["total_steps"] = 1
                return res

        with patch.object(benchmark_lifestyle, "PhoneSensorStepCounter", _UndercountingStepCounter):
            sf_res = benchmark_lifestyle.evaluate_step_and_fall(seed=42)

        self.assertEqual(sf_res["step_detection"]["f1_score"], 1.0)
        self.assertGreater(sf_res["step_detection"]["step_count_mae"], 9.0)

        fake_train_ret = {
            "metrics": {
                "untuned_iforest": {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "fpr": 0.0, "latency_ms_per_sample": 0.0},
                "tuned_iforest": {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "fpr": 0.0, "latency_ms_per_sample": 0.0},
                "tuned_lof": {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "fpr": 0.0, "latency_ms_per_sample": 0.0},
                "selected_model": "iforest",
                "fpr_reduction_abs": 0.0,
                "fpr_reduction_rel_pct": 0.0,
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            raw_pkl = Path(tmp) / "raw_est.pkl"
            with raw_pkl.open("wb") as f:
                pickle.dump(_DummyEstimator(), f)

            missing_key_pkl = Path(tmp) / "missing_key.pkl"
            with missing_key_pkl.open("wb") as f:
                pickle.dump({"scaler": None}, f)

            with patch.object(benchmark_lifestyle, "train_and_tune_models", return_value=fake_train_ret):
                with self.assertRaises(AttributeError):
                    benchmark_lifestyle.evaluate_pyod_models(model_path=raw_pkl, seed=42)
                with self.assertRaises(KeyError):
                    benchmark_lifestyle.evaluate_pyod_models(model_path=missing_key_pkl, seed=42)


class TestVoiceAndSOSBugs(unittest.TestCase):
    """Reproduces bugs in code/voice_io/* and code/sos_engine/* modules."""

    def test_stt_engine_unaccented_asymmetry_and_latin1_encode_crash(self) -> None:
        # Actual (buggy):
        # 1) Unaccented "xem thuoc", "cam tien", "ra cua" classify as UNKNOWN while accented
        #    equivalents match MEDICINE_CHECK / CURRENCY_CHECK / NAVIGATION (note "dem tien" matches).
        # 2) _prepare_audio encodes str read from text buffer with latin1 -> UnicodeEncodeError on Vietnamese.
        # Expected: parity for unaccented keywords and safe UTF-8 / binary buffer validation.
        stt = VoiceSTTEngine(lazy_load=True)

        self.assertEqual(stt.classify_intent("xem thuốc")["intent"], "MEDICINE_CHECK")
        self.assertEqual(stt.classify_intent("xem thuoc")["intent"], "UNKNOWN")

        self.assertEqual(stt.classify_intent("cầm tiền")["intent"], "CURRENCY_CHECK")
        self.assertEqual(stt.classify_intent("cam tien")["intent"], "UNKNOWN")
        self.assertEqual(stt.classify_intent("dem tien")["intent"], "CURRENCY_CHECK")

        self.assertEqual(stt.classify_intent("ra cửa")["intent"], "NAVIGATION")
        self.assertEqual(stt.classify_intent("ra cua")["intent"], "UNKNOWN")

        with self.assertRaises(UnicodeEncodeError):
            stt._prepare_audio(io.StringIO("xin chào tiếng Việt"))

    def test_tts_engine_missing_priority_queue_and_preemption(self) -> None:
        # Actual (buggy): INFO spoken immediately after CRITICAL executes unconditionally
        # and overwrites _last_spoken_text instead of queueing behind / respecting CRITICAL.
        # Expected: priority queue where lower-priority INFO does not preempt CRITICAL.
        tts = VoiceTTSEngine(enable_audio_output=False, quiet=True)
        tts.speak("Cấp cứu SOS!", priority=PriorityLevel.CRITICAL)
        tts.speak("Tin thường", priority=PriorityLevel.INFO)

        history = tts.get_history()["spoken_history"]
        self.assertEqual(len(history), 2)
        self.assertEqual(history[1]["text"], "Tin thường")
        self.assertEqual(tts._last_spoken_text, "Tin thường")

    def test_smart_sos_downgrades_escalated_resets_expired_and_none_contacts(self) -> None:
        # Actual (buggy):
        # 1) start_verification(reset=False) downgrades ESCALATED back to VERIFYING.
        # 2) start_verification(reset=False) overwrites an expired VERIFYING session with a fresh countdown.
        # 3) escalate_sos crashes with TypeError when emergency_contacts_priority is None.
        # Expected: preserve ESCALATED / expired state when reset=False; guard None contacts.
        notifier = CaregiverNotifier(endpoint="", load_env=False, quiet=True)
        clock = [100.0]

        with patch.object(smart_sos_mod.time, "monotonic", side_effect=lambda: clock[0]):
            sos1 = SmartSOSEngine({}, notifier, verification_timeout_sec=1.0, enforce_timeout_bounds=False)
            sos1.start_verification("fall")
            esc = sos1.escalate_sos(force=True)
            self.assertEqual(esc["status"], "ESCALATED")
            downgraded = sos1.start_verification("dup", reset=False)
            self.assertEqual(downgraded["status"], "VERIFYING")

            sos2 = SmartSOSEngine({}, notifier, verification_timeout_sec=1.0, enforce_timeout_bounds=False)
            sos2.start_verification("fall")
            clock[0] = 105.0
            expired_state = sos2.get_state()
            self.assertIsNotNone(expired_state)
            assert expired_state is not None
            self.assertTrue(expired_state["is_expired"])

            reset_state = sos2.start_verification("dup2", reset=False)
            self.assertFalse(reset_state["is_expired"])
            self.assertEqual(reset_state["trigger_reason"], "dup2")

            sos3 = SmartSOSEngine(
                {"emergency_contacts_priority": None},
                notifier,
                verification_timeout_sec=1.0,
                enforce_timeout_bounds=False,
            )
            sos3.start_verification("fall")
            with self.assertRaises(TypeError):
                sos3.escalate_sos(force=True)

    def test_notifier_explicit_empty_endpoint_overridden_by_env(self) -> None:
        # Actual (buggy): passing endpoint="" falls back to CAREGIVER_WEBHOOK_URL env var.
        # Expected: explicit endpoint="" keeps HTTP webhook disabled (endpoint == "").
        with patch.dict(os.environ, {"CAREGIVER_WEBHOOK_URL": "http://example.invalid/hook"}):
            notifier = CaregiverNotifier(endpoint="", load_env=False, quiet=True)
            self.assertEqual(notifier.endpoint, "http://example.invalid/hook")


if __name__ == "__main__":
    unittest.main(verbosity=2)
