"""Opaque-box E2E tests for R1 Pretrained Model Upgrades & F14 Live Benchmarks.

90 tests total:
- F1  Indoor Object Detection Upgrade (YOLOv8-OIV7 + MediaPipe fallback + VN labels): 5 T1 + 5 T2
- F2  Metric Depth Core & VN Reference Dimensions / VI Labels: 5 T1 + 5 T2
- F3  Offline Vietnamese STT Upgrade (PhoWhisper CT2 + faster-whisper fallback): 5 T1 + 5 T2
- F4  Runtime Dependencies & Env Config (requirements.txt, .env.example, fallbacks): 5 T1 + 5 T2
- F5  Medicine & Prescription OCR Upgrade (PaddleOCR det + VietOCR + Paddle fallback): 5 T1 + 5 T2
- F6  VND Polymer Currency OCR Routing Upgrade (via MedicineOCREngine): 5 T1 + 5 T2
- F7  3-Layer Medicine Checker (Gemini 2.0/2.5 Flash, Layer 2 before Layer 3, VAIPE): 5 T1 + 5 T2
- F14 Real Evaluation Benchmark Runner (non-hardcoded live execution): 5 T1 + 5 T2
- Tier 3 Cross-Feature Pairwise Interactions: 6 tests
- Tier 4 Real-World Vietnamese Senior Care Journeys: 4 tests
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import os
import re
import subprocess
import tempfile
import unittest
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from tests_e2e import (
    CODE_DIR,
    CONFIGS_DIR,
    MODELS_DIR,
    REPO_ROOT,
    TRAIN_DATA_DIR,
    VENV_PYTHON,
    ensure_code_on_path,
)
from tests_e2e.harness import (
    LiveServerContext,
    MockWebhookServer,
    backup_and_restore_logs,
    env_var_context,
    make_composite_person_frame,
    make_synthetic_bgr_frame,
    make_synthetic_jpeg_bytes,
    make_synthetic_vnd_note,
    make_synthetic_wav_file,
)

ensure_code_on_path()

from evaluation import run_benchmarks as _unused_eval_fn  # ensure package loads
run_benchmarks = importlib.import_module("evaluation.run_benchmarks")
from map_vision.depth_estimator import (
    DEFAULT_REFERENCE_HEIGHTS_M,
    DEFAULT_REFERENCE_WIDTHS_M,
    MetricDepthEstimator,
)
from map_vision.drift_detector import MapDriftDetector
from map_vision.haptic_alert import HapticProximityAlert
from medicine_ocr.medicine_checker import MedicineSafetyChecker
from medicine_ocr.ocr_engine import MedicineOCREngine
from medicine_ocr.vaipe_dataset import find_vaipe_match
from vnd_currency.currency_recognizer import VALID_VND_DENOMINATIONS, VNDCurrencyRecognizer
from voice_io.stt_engine import VoiceSTTEngine
from voice_io.tts_engine import VoiceTTSEngine

MEDICAL_PROFILE = CONFIGS_DIR / "medical_profile_sample.json"
INDOOR_MAP = CONFIGS_DIR / "indoor_map_sample.json"
TFLITE_MODEL = MODELS_DIR / "efficientdet_lite0.tflite"


def _py_exe() -> str:
    return str(VENV_PYTHON if VENV_PYTHON.exists() else Path(os.sys.executable))


def _run_py_snippet(code: str, env_overrides: Optional[Dict[str, Optional[str]]] = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = v
    return subprocess.run(
        [_py_exe(), "-c", code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )


def _find_first_medicine_box_sample() -> Path:
    root = TRAIN_DATA_DIR / "raw" / "medicine_boxes"
    for sub in sorted(root.iterdir()):
        if sub.is_dir():
            for img in sorted(sub.iterdir()):
                if img.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                    return img
    raise FileNotFoundError(f"No sample image found under {root}")


# =============================================================================
# F1: Indoor Object Detection Upgrade (5 T1 + 5 T2)
# =============================================================================
class TestR1F01IndoorObjectDetectionUpgrade(unittest.TestCase):
    """F1: YOLOv8-OIV7 primary + MediaPipe fallback + expanded VN indoor aliases."""

    # --- Tier 1 ---
    def test_f01_t1_01_backend_auto_contract_and_detection(self):
        sig = inspect.signature(MapDriftDetector.__init__)
        self.assertIn("backend", sig.parameters, "PROJECT.md F1 contract requires `backend` parameter on MapDriftDetector")
        detector = MapDriftDetector(str(INDOOR_MAP), backend="auto")
        frame = make_composite_person_frame("center", width=640, height=480)
        detections = detector.detect_objects(frame)
        self.assertIsInstance(detections, list)
        self.assertGreaterEqual(len(detections), 1)
        first = detections[0]
        for key in ("label", "raw_label", "score", "bbox", "direction", "angle_deg"):
            self.assertIn(key, first)
        self.assertIn(first["direction"], ("Trái", "Giữa", "Phải"))

    def test_f01_t1_02_explicit_mediapipe_backend_left_center_right(self):
        sig = inspect.signature(MapDriftDetector.__init__)
        self.assertIn("backend", sig.parameters)
        detector = MapDriftDetector(str(INDOOR_MAP), model_path=str(TFLITE_MODEL), backend="mediapipe")
        for zone, expected_dir in (("left", "Trái"), ("center", "Giữa"), ("right", "Phải")):
            frame = make_composite_person_frame(zone, width=960, height=480)
            dets = detector.detect_objects(frame)
            self.assertGreaterEqual(len(dets), 1, f"Expected MediaPipe detection in zone={zone}")
            self.assertEqual(dets[0]["direction"], expected_dir)

    def test_f01_t1_03_vn_household_labels_and_aliases_supported(self):
        vn_map = {
            "static_landmarks": [
                {"label": "cửa", "position_m": [0.0, 3.0]},
                {"label": "cầu thang", "position_m": [2.0, 2.0]},
                {"label": "tủ", "position_m": [-1.5, 2.5]},
            ],
            "movable_objects": [
                {"label": "quạt", "position_m": [0.0, 1.0]},
                {"label": "dép", "position_m": [1.0, 1.0]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            map_path = Path(tmp) / "vn_map.json"
            map_path.write_text(json.dumps(vn_map, ensure_ascii=False), encoding="utf-8")
            detector = MapDriftDetector(str(map_path), model_path=str(TFLITE_MODEL))
            res = detector.check_drift(
                detected_objects=[
                    {"label": "door", "distance_m": 3.0, "angle_deg": 0.0},
                    {"label": "stairs", "distance_m": 2.8, "angle_deg": 45.0},
                    {"label": "cabinet", "distance_m": 2.9, "angle_deg": -31.0},
                    {"label": "fan", "distance_m": 1.0, "angle_deg": 0.0},
                    {"label": "slippers", "distance_m": 1.41, "angle_deg": 45.0},
                ],
                user_position={"x_m": 0.0, "y_m": 0.0},
            )
        self.assertIn("has_drift", res)
        self.assertFalse(res["has_drift"], f"VN household aliases should align cleanly without false drift: {res}")

    def test_f01_t1_04_movable_vn_furniture_drift_computed(self):
        vn_map = {
            "static_landmarks": [{"label": "cầu thang", "position_m": [0.0, 4.0]}],
            "movable_objects": [
                {"label": "quạt", "position_m": [0.0, 1.5]},
                {"label": "dép", "position_m": [1.0, 1.0]},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            map_path = Path(tmp) / "vn_map.json"
            map_path.write_text(json.dumps(vn_map, ensure_ascii=False), encoding="utf-8")
            detector = MapDriftDetector(str(map_path), model_path=str(TFLITE_MODEL))
            res = detector.check_drift(
                detected_objects=[
                    {"label": "stairs", "distance_m": 5.5, "angle_deg": 0.0},
                    {"label": "fan", "distance_m": 3.0, "angle_deg": 0.0},
                    {"label": "slippers", "distance_m": 1.41, "angle_deg": 45.0},
                ],
                user_position={"x_m": 0.0, "y_m": 0.0},
            )
        self.assertTrue(res["has_drift"])
        drifted_labels = set(res.get("drifted_items", []))
        self.assertIn("fan", drifted_labels)
        self.assertNotIn("stairs", drifted_labels)

    def test_f01_t1_05_multi_object_scene_bbox_clamped_and_sorted(self):
        scene = TRAIN_DATA_DIR / "raw" / "indoor_maps" / "scene_corridor_chair.png"
        frame = cv2.imread(str(scene)) if scene.exists() else make_composite_person_frame("center")
        assert frame is not None
        h, w = frame.shape[:2]
        detector = MapDriftDetector(str(INDOOR_MAP), model_path=str(TFLITE_MODEL))
        dets = detector.detect_objects(frame)
        scores = [d["score"] for d in dets]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for d in dets:
            x1, y1, x2, y2 = d["bbox"]
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, w)
            self.assertLessEqual(y2, h)
            self.assertGreaterEqual(d["angle_deg"], -30.5)
            self.assertLessEqual(d["angle_deg"], 30.5)

    # --- Tier 2 ---
    def test_f01_t2_01_missing_explicit_tflite_path_returns_empty(self):
        detector = MapDriftDetector(str(INDOOR_MAP), model_path="models/nonexistent_detector_999.tflite")
        frame = make_composite_person_frame("center")
        self.assertIsNone(detector.detector)
        self.assertEqual(detector.detect_objects(frame), [])

    def test_f01_t2_02_missing_yolo_weights_auto_falls_back_to_mediapipe(self):
        sig = inspect.signature(MapDriftDetector.__init__)
        self.assertIn("backend", sig.parameters)
        with env_var_context({"YOLO_MODEL_PATH": "models/nonexistent_yolo_weights_999.pt"}):
            detector = MapDriftDetector(str(INDOOR_MAP), backend="auto")
            dets = detector.detect_objects(make_composite_person_frame("center"))
            self.assertIsInstance(dets, list)
            self.assertGreaterEqual(len(dets), 1)

    def test_f01_t2_03_corrupt_empty_and_tiny_frames_safe(self):
        detector = MapDriftDetector(str(INDOOR_MAP), model_path=str(TFLITE_MODEL))
        self.assertEqual(detector.detect_objects(None), [])  # type: ignore[arg-type]
        self.assertEqual(detector.detect_objects(np.empty((0, 0, 3), dtype=np.uint8)), [])
        tiny = np.zeros((1, 1, 3), dtype=np.uint8)
        self.assertIsInstance(detector.detect_objects(tiny), list)

    def test_f01_t2_04_unnormalized_vn_diacritics_and_whitespace_safe(self):
        vn_map = {
            "static_landmarks": [{"label": "Cầu Thang", "position_m": [0.0, 2.0]}],
            "movable_objects": [{"label": "Quạt", "position_m": [0.0, 1.0]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            map_path = Path(tmp) / "vn_map.json"
            map_path.write_text(json.dumps(vn_map, ensure_ascii=False), encoding="utf-8")
            detector = MapDriftDetector(str(map_path), model_path=str(TFLITE_MODEL))
            res = detector.check_drift(
                detected_objects=[
                    {"label": "  cầu   thang  ", "distance_m": 2.0, "angle_deg": 0.0},
                    {"label": "  QUẠT ", "distance_m": 1.0, "angle_deg": 0.0},
                    {"label": "vật_lạ_không_biết", "distance_m": 1.5, "angle_deg": 10.0},
                ],
                user_position={"x_m": 0.0, "y_m": 0.0},
            )
        self.assertFalse(res["has_drift"])

    def test_f01_t2_05_drift_threshold_boundary_49_vs_50cm(self):
        vn_map = {"movable_objects": [{"label": "quạt", "position_m": [0.0, 1.0]}]}
        with tempfile.TemporaryDirectory() as tmp:
            map_path = Path(tmp) / "vn_map.json"
            map_path.write_text(json.dumps(vn_map, ensure_ascii=False), encoding="utf-8")
            detector = MapDriftDetector(str(map_path), model_path=str(TFLITE_MODEL))
            under = detector.check_drift(
                detected_objects=[{"label": "fan", "distance_m": 1.49, "angle_deg": 0.0}],
                user_position={"x_m": 0.0, "y_m": 0.0},
            )
            over = detector.check_drift(
                detected_objects=[{"label": "fan", "distance_m": 1.51, "angle_deg": 0.0}],
                user_position={"x_m": 0.0, "y_m": 0.0},
            )
        self.assertFalse(under["has_drift"])
        self.assertTrue(over["has_drift"])


# =============================================================================
# F2: Metric Depth Core & VN Reference Dimensions / VI Labels (5 T1 + 5 T2)
# =============================================================================
class TestR1F02MetricDepthAndVNLabels(unittest.TestCase):
    """F2: Depth-Anything-V2-Metric-Indoor-Small + VN ref dimensions + VI haptic labels."""

    # --- Tier 1 ---
    def test_f02_t1_01_mock_depth_map_positive_float32(self):
        est = MetricDepthEstimator(use_mock=True)
        frame = make_synthetic_bgr_frame(width=320, height=240)
        dmap = est.predict_depth_map(frame)
        self.assertEqual(dmap.shape, (240, 320))
        self.assertEqual(dmap.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(dmap)))
        self.assertTrue(np.all(dmap > 0.0))

    def test_f02_t1_02_vn_reference_dimensions_covered_and_calibrate(self):
        combined_keys = set(DEFAULT_REFERENCE_WIDTHS_M.keys()) | set(DEFAULT_REFERENCE_HEIGHTS_M.keys())
        for expected_cls in ("door", "stairs", "cabinet", "fan", "slippers"):
            self.assertIn(
                expected_cls,
                combined_keys,
                f"PROJECT.md F2 expects VN indoor reference dimension for {expected_cls!r}",
            )
        est = MetricDepthEstimator(use_mock=True)
        scale = est.calibrate_pinhole_scale(measured_distance_m=2.0, bbox=(100, 40, 260, 420), label="door")
        self.assertGreaterEqual(scale, 0.5)
        self.assertLessEqual(scale, 2.0)

    def test_f02_t1_03_hybrid_pinhole_distance_half_meter_quantized(self):
        est = MetricDepthEstimator(use_mock=True)
        dmap = np.full((480, 640), 2.35, dtype=np.float32)
        dist = est.estimate_object_distance_m(
            dmap,
            (180, 60, 420, 420),
            use_pinhole_hybrid=True,
            label="door",
            round_to_half_m=True,
        )
        self.assertGreater(dist, 0.0)
        self.assertEqual(round(dist * 2.0), dist * 2.0)

    def test_f02_t1_04_haptic_alert_outputs_vietnamese_indoor_labels(self):
        haptic = HapticProximityAlert()
        expected_pairs = [
            ("stairs", "cầu thang"),
            ("cabinet", "tủ"),
            ("slippers", "dép"),
            ("fan", "quạt"),
            ("door", "cửa"),
            ("chair", "ghế"),
        ]
        for eng, vi in expected_pairs:
            res = haptic.evaluate(0.8, label=eng, direction="Trái")
            self.assertEqual(res["level"], "CRITICAL")
            self.assertTrue(res["should_alert"])
            self.assertIn(vi, res["voice_prompt"].lower(), f"Expected Vietnamese label {vi!r} for {eng!r}: {res['voice_prompt']}")

    def test_f02_t1_05_evaluate_obstacles_picks_closest_vn_hazard(self):
        haptic = HapticProximityAlert()
        res = haptic.evaluate_obstacles(
            [
                {"label": "cabinet", "distance_m": 2.4, "direction": "Phải"},
                {"label": "fan", "distance_m": 1.2, "direction": "Trái"},
                {"label": "stairs", "distance_m": 0.7, "direction": "Giữa"},
            ]
        )
        self.assertEqual(res["level"], "CRITICAL")
        self.assertAlmostEqual(res["distance_m"], 0.7, places=2)
        self.assertIn("cầu thang", res["voice_prompt"].lower())

    # --- Tier 2 ---
    def test_f02_t2_01_missing_checkpoint_local_only_degrades_to_mock(self):
        est = MetricDepthEstimator(checkpoint_path="models/nonexistent_depth_999", local_files_only=True, use_mock=False)
        dmap = est.predict_depth_map(make_synthetic_bgr_frame(width=120, height=90))
        self.assertEqual(dmap.shape, (90, 120))
        self.assertTrue(np.all(dmap > 0.0))

    def test_f02_t2_02_unknown_label_leaves_pinhole_scale_unchanged(self):
        est = MetricDepthEstimator(use_mock=True)
        before = est.pinhole_scale
        after = est.calibrate_pinhole_scale(measured_distance_m=2.0, bbox=(50, 50, 150, 150), label="unknown_vn_xyz")
        self.assertEqual(after, before)

    def test_f02_t2_03_haptic_invalid_distances_and_unknown_label(self):
        haptic = HapticProximityAlert()
        for bad in (None, float("nan"), float("inf"), 0.0, -1.2):
            res = haptic.evaluate(bad, label="stairs", direction="Giữa")
            self.assertEqual(res["level"], "UNKNOWN")
            self.assertFalse(res["should_alert"])
        unk = haptic.evaluate(0.9, label=None, direction="Giữa")
        self.assertIn("vật cản", unk["voice_prompt"].lower())

    def test_f02_t2_04_hybrid_pinhole_extreme_tiny_bbox_clamped(self):
        est = MetricDepthEstimator(use_mock=True)
        dmap = np.full((480, 640), 2.0, dtype=np.float32)
        dist = est.estimate_object_distance_m(dmap, (100, 100, 101, 101), use_pinhole_hybrid=True, label="door")
        self.assertTrue(math.isfinite(dist))
        self.assertGreaterEqual(dist, 0.0)
        self.assertLessEqual(dist, 20.0)

    def test_f02_t2_05_nan_inf_depth_map_and_tiny_frame_safe(self):
        est = MetricDepthEstimator(use_mock=True)
        bad_map = np.full((10, 10), np.nan, dtype=np.float32)
        bad_map[0, 0] = np.inf
        min_d = est.estimate_min_distance_m(bad_map)
        self.assertTrue(math.isfinite(min_d))
        self.assertGreaterEqual(min_d, 0.0)


# =============================================================================
# F3: Offline Vietnamese STT Upgrade (5 T1 + 5 T2)
# =============================================================================
class TestR1F03OfflineVietnameseSTTUpgrade(unittest.TestCase):
    """F3: PhoWhisper CTranslate2 primary + faster-whisper small fallback."""

    # --- Tier 1 ---
    def test_f03_t1_01_default_signature_targets_phowhisper_and_fallback_small(self):
        sig = inspect.signature(VoiceSTTEngine.__init__)
        self.assertIn(
            "fallback_model_size",
            sig.parameters,
            "PROJECT.md F3 contract requires `fallback_model_size` parameter on VoiceSTTEngine",
        )
        engine = VoiceSTTEngine(lazy_load=True)
        self.assertEqual(engine.device, "cpu")
        self.assertEqual(getattr(engine, "fallback_model_size", None), "small")
        self.assertIn("phowhisper", str(engine.model_size).lower())

    def test_f03_t1_02_explicit_faster_whisper_small_transcribes_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = make_synthetic_wav_file(Path(tmp) / "test.wav", duration_sec=0.8, amplitude=0.0)
            engine = VoiceSTTEngine(model_size="small", compute_type="int8", lazy_load=True)
            self.assertEqual(engine.model_size, "small")
            text = engine.transcribe_audio(str(wav_path))
            self.assertIsInstance(text, str)

    def test_f03_t1_03_missing_phowhisper_falls_back_to_faster_whisper_small(self):
        with env_var_context({"PHOWHISPER_MODEL_ID": "nonexistent/phowhisper-missing-r1", "HF_HUB_OFFLINE": "1"}):
            engine = VoiceSTTEngine(lazy_load=True)
            with tempfile.TemporaryDirectory() as tmp:
                wav_path = make_synthetic_wav_file(Path(tmp) / "fb.wav", duration_sec=0.6, amplitude=0.0)
                details = engine.transcribe_with_details(str(wav_path))
            self.assertIsInstance(details["text"], str)
            self.assertGreaterEqual(details["latency_ms"], 0.0)

    def test_f03_t1_04_transcribe_with_details_schema_and_no_path_leak(self):
        engine = VoiceSTTEngine(model_size="small", compute_type="int8", lazy_load=True)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = make_synthetic_wav_file(Path(tmp) / "secret_dir_name_123.wav", duration_sec=0.5, amplitude=0.0)
            details = engine.transcribe_with_details(str(wav_path))
        for k in ("text", "latency_ms", "language", "segments_count"):
            self.assertIn(k, details)
        self.assertNotIn("secret_dir_name_123", json.dumps(details, ensure_ascii=False))

    def test_f03_t1_05_vn_medical_currency_and_navigation_intent_classification(self):
        engine = VoiceSTTEngine(lazy_load=True)
        med = engine.classify_intent("kiểm tra đơn thuốc giúp tôi")
        nav = engine.classify_intent("cầu thang phía trước có vật cản không")
        sos = engine.classify_intent("cứu tôi với tôi bị ngã")
        self.assertIn("intent", med)
        self.assertNotEqual(med["intent"], "SOS_TRIGGER")
        self.assertNotEqual(nav["intent"], "SOS_TRIGGER")
        self.assertEqual(sos["intent"], "SOS_TRIGGER")

    # --- Tier 2 ---
    def test_f03_t2_01_invalid_model_size_triggers_safe_fallback(self):
        engine = VoiceSTTEngine(model_size="nonexistent-stt-model-xyz", lazy_load=True)
        pcm = np.zeros(8000, dtype=np.int16)
        txt = engine.transcribe_audio(pcm)
        self.assertIsInstance(txt, str)

    def test_f03_t2_02_offline_hf_hub_with_missing_phowhisper_degrades_gracefully(self):
        with env_var_context({"HF_HUB_OFFLINE": "1", "PHOWHISPER_MODEL_ID": "missing/phowhisper-ct2"}):
            engine = VoiceSTTEngine(lazy_load=True)
            pcm = np.zeros(8000, dtype=np.float32)
            out = engine.transcribe_audio(pcm)
            self.assertIsInstance(out, str)

    def test_f03_t2_03_negated_vn_phrases_never_misclassify_sos_cancel(self):
        engine = VoiceSTTEngine(lazy_load=True)
        r1 = engine.classify_intent("tôi không hề ổn chút nào")
        r2 = engine.classify_intent("không phải sos đâu")
        self.assertNotEqual(r1["intent"], "SOS_CANCEL")
        self.assertNotEqual(r2["intent"], "SOS_TRIGGER")

    def test_f03_t2_04_empty_none_zero_byte_wav_and_odd_pcm_safe(self):
        engine = VoiceSTTEngine(model_size="small", compute_type="int8", lazy_load=True)
        self.assertEqual(engine.transcribe_audio(None), "")  # type: ignore[arg-type]
        self.assertEqual(engine.transcribe_audio(b""), "")
        self.assertEqual(engine.transcribe_audio(b"\x01\x02\x03"), "")
        with tempfile.TemporaryDirectory() as tmp:
            empty_wav = Path(tmp) / "empty.wav"
            empty_wav.write_bytes(b"")
            try:
                out = engine.transcribe_audio(str(empty_wav))
                self.assertEqual(out, "")
            except (ValueError, RuntimeError, OSError, EOFError):
                pass

    def test_f03_t2_05_non_16khz_stereo_numpy_resampling_safe(self):
        engine = VoiceSTTEngine(model_size="small", compute_type="int8", lazy_load=True)
        stereo_44k = np.zeros((22050, 2), dtype=np.int16)
        out = engine.transcribe_audio(stereo_44k, sample_rate=44100)
        self.assertIsInstance(out, str)


# =============================================================================
# F4: Runtime Dependencies & Env Config (5 T1 + 5 T2)
# =============================================================================
class TestR1F04RuntimeDependenciesAndEnvConfig(unittest.TestCase):
    """F4: requirements.txt, .env.example R1 keys, and optional-package graceful fallback."""

    # --- Tier 1 ---
    def test_f04_t1_01_requirements_txt_contains_r1_and_r2_packages(self):
        req_text = (REPO_ROOT / "code" / "requirements.txt").read_text(encoding="utf-8")
        pkg_names = set()
        for raw_line in req_text.splitlines():
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            name = re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].strip().lower()
            if name:
                pkg_names.add(name)
        for required_pkg in (
            "ultralytics",
            "python-multipart",
            "faster-whisper",
            "paddleocr",
            "transformers",
            "pyod",
            "fastapi",
            "uvicorn",
            "httpx",
        ):
            self.assertIn(required_pkg, pkg_names, f"Missing {required_pkg!r} in code/requirements.txt")
        self.assertIn("vietocr", req_text.lower(), "Expected `vietocr` (or --no-deps install note) in code/requirements.txt")

    def test_f04_t1_02_env_example_contains_r1_keys_and_safe_defaults(self):
        env_text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        kv: Dict[str, str] = {}
        for line in env_text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            k, v = stripped.split("=", 1)
            kv[k.strip()] = v.strip()
        for key in (
            "VISION_API_PROVIDER",
            "VISION_FALLBACK_ENABLED",
            "GEMINI_API_KEY",
            "GEMINI_MODEL",
            "VISION_API_URL",
            "PHOWHISPER_MODEL_ID",
            "WHISPER_MODEL_SIZE",
            "DEPTH_MODEL_ID",
            "MEDIAPIPE_MODEL_PATH",
            "PYOD_MODEL_PATH",
        ):
            self.assertIn(key, kv, f"Missing {key!r} in .env.example")
        self.assertNotRegex(kv["GEMINI_API_KEY"], r"^AIza[0-9A-Za-z\-_]{20,}")

    def test_f04_t1_03_all_core_and_upgrade_modules_import_cleanly_in_subprocess(self):
        snippet = (
            "import sys; sys.path.insert(0, r'" + str(CODE_DIR) + "'); "
            "import main_pipeline, api.server, evaluation.run_benchmarks, "
            "map_vision.drift_detector, map_vision.depth_estimator, map_vision.haptic_alert, map_vision.localizer, "
            "medicine_ocr.ocr_engine, medicine_ocr.medicine_checker, medicine_ocr.vaipe_dataset, "
            "vnd_currency.currency_recognizer, voice_io.stt_engine, voice_io.tts_engine, "
            "lifestyle_tracker.activity_monitor, lifestyle_tracker.step_counter, "
            "sos_engine.smart_sos, sos_engine.notifier; print('ALL_IMPORTS_OK')"
        )
        proc = _run_py_snippet(snippet)
        self.assertEqual(proc.returncode, 0, f"Subprocess import failed:\n{proc.stderr}")
        self.assertIn("ALL_IMPORTS_OK", proc.stdout)

    def test_f04_t1_04_offline_fallback_weights_and_configs_present(self):
        for rel in (
            "models/efficientdet_lite0.tflite",
            "models/lifestyle_pyod.pkl",
            "models/medicine_box_classifier.pth",
            "models/vnd_currency_mobilenet.pth",
            "configs/medical_profile_sample.json",
            "configs/indoor_map_sample.json",
        ):
            p = REPO_ROOT / rel
            self.assertTrue(p.exists(), f"Required baseline artifact missing: {rel}")
            self.assertGreater(p.stat().st_size, 0)

    def test_f04_t1_05_env_overrides_propagate_to_subsystems(self):
        with env_var_context({"WHISPER_MODEL_SIZE": "tiny", "VISION_FALLBACK_ENABLED": "true", "GEMINI_MODEL": "gemini-2.5-flash"}):
            stt = VoiceSTTEngine(lazy_load=True)
            checker = MedicineSafetyChecker(str(MEDICAL_PROFILE))
            self.assertTrue(checker.external_api_enabled)
            self.assertIsInstance(stt.model_size, str)

    # --- Tier 2 ---
    def test_f04_t2_01_missing_ultralytics_degrades_to_mediapipe_in_subprocess(self):
        snippet = (
            "import sys; sys.modules['ultralytics'] = None; sys.path.insert(0, r'" + str(CODE_DIR) + "'); "
            "from map_vision.drift_detector import MapDriftDetector; "
            "from tests_e2e.harness import make_composite_person_frame; "
            f"d = MapDriftDetector(r'{INDOOR_MAP}', backend='auto'); "
            "dets = d.detect_objects(make_composite_person_frame('center')); "
            "assert isinstance(dets, list) and len(dets) >= 1, dets; "
            "print('MEDIAPIPE_FALLBACK_OK')"
        )
        proc = _run_py_snippet(snippet)
        self.assertEqual(proc.returncode, 0, f"Fallback failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn("MEDIAPIPE_FALLBACK_OK", proc.stdout)

    def test_f04_t2_02_missing_vietocr_degrades_to_paddle_in_subprocess(self):
        snippet = (
            "import sys; sys.modules['vietocr'] = None; sys.path.insert(0, r'" + str(CODE_DIR) + "'); "
            "from medicine_ocr.ocr_engine import MedicineOCREngine; "
            "from tests_e2e.harness import make_synthetic_bgr_frame; "
            "eng = MedicineOCREngine(ocr_backend='auto'); "
            "res = eng.extract_text_from_image(make_synthetic_bgr_frame(text_lines=['Amlodipine 5mg'])); "
            "assert 'lines' in res and 'raw_text' in res and 'backend_used' in res, res; "
            "print('PADDLE_FALLBACK_OK')"
        )
        proc = _run_py_snippet(snippet)
        self.assertEqual(proc.returncode, 0, f"VietOCR fallback failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn("PADDLE_FALLBACK_OK", proc.stdout)

    def test_f04_t2_03_missing_phowhisper_degrades_to_faster_whisper_in_subprocess(self):
        snippet = "\n".join(
            [
                "import sys, tempfile",
                f"sys.path.insert(0, r'{CODE_DIR}')",
                "from voice_io.stt_engine import VoiceSTTEngine",
                "from tests_e2e.harness import make_synthetic_wav_file",
                "eng = VoiceSTTEngine()",
                "with tempfile.TemporaryDirectory() as td:",
                "    w = make_synthetic_wav_file(td + '/t.wav', duration_sec=0.5)",
                "    txt = eng.transcribe_audio(str(w))",
                "assert isinstance(txt, str)",
                "print('WHISPER_FALLBACK_OK')",
            ]
        )
        proc = _run_py_snippet(snippet, env_overrides={"PHOWHISPER_MODEL_ID": "nonexistent/phowhisper-missing", "HF_HUB_OFFLINE": "1"})
        self.assertEqual(proc.returncode, 0, f"PhoWhisper fallback failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn("WHISPER_FALLBACK_OK", proc.stdout)

    def test_f04_t2_04_invalid_env_boolean_and_numeric_values_safe(self):
        with env_var_context({"VISION_FALLBACK_ENABLED": "maybe_invalid", "SOS_VERIFY_TIMEOUT_SEC": "not_an_int"}):
            checker = MedicineSafetyChecker(str(MEDICAL_PROFILE))
            self.assertFalse(checker.external_api_enabled)

    def test_f04_t2_05_requirements_no_unpinned_opencv_collision_or_secret_urls(self):
        req_text = (REPO_ROOT / "code" / "requirements.txt").read_text(encoding="utf-8")
        active_lines = [line.split("#", 1)[0].strip().lower() for line in req_text.splitlines() if line.split("#", 1)[0].strip()]
        self.assertFalse(any("opencv-python-headless" in line for line in active_lines), f"Unexpected opencv-python-headless pin: {active_lines}")
        self.assertNotRegex(req_text, r"https?://[^/\s:@]+:[^/\s:@]+@")


# =============================================================================
# F5: Medicine & Prescription OCR Upgrade (5 T1 + 5 T2)
# =============================================================================
class TestR1F05MedicineOCRVietOCRUpgrade(unittest.TestCase):
    """F5: PaddleOCR det + VietOCR recognition + pure PaddleOCR fallback."""

    @classmethod
    def setUpClass(cls):
        cls.paddle_engine = MedicineOCREngine(lang="vi", use_angle_cls=True)

    # --- Tier 1 ---
    def test_f05_t1_01_ocr_backend_auto_contract_and_return_keys(self):
        sig = inspect.signature(MedicineOCREngine.__init__)
        self.assertIn("ocr_backend", sig.parameters, "PROJECT.md F5 requires `ocr_backend` parameter on MedicineOCREngine")
        eng = MedicineOCREngine(ocr_backend="auto")
        img = make_synthetic_bgr_frame(text_lines=["Amlodipine 5mg", "HSD: 12/2028"])
        res = eng.extract_text_from_image(img)
        for key in ("lines", "avg_confidence", "raw_text", "backend_used"):
            self.assertIn(key, res, f"Missing contract key {key!r} in extract_text_from_image()")
        self.assertIsInstance(res["lines"], list)
        self.assertIsInstance(res["raw_text"], str)
        self.assertIsInstance(res["backend_used"], str)
        self.assertGreater(len(res["backend_used"]), 0)

    def test_f05_t1_02_vietnamese_prescription_text_and_parse(self):
        eng = MedicineOCREngine(ocr_backend="auto")
        img = make_synthetic_bgr_frame(
            width=760,
            height=300,
            text_lines=["Thuốc Hạ Sốt Paracetamol 500mg", "Uống 1 viên/lần", "HSD: 12/2028"],
            font_size=30,
        )
        res = eng.extract_text_from_image(img)
        self.assertGreater(len(res["lines"]), 0)
        self.assertGreater(res["avg_confidence"], 0.0)
        parsed = eng.parse_raw_text(res["lines"])
        self.assertIsNotNone(parsed["detected_name"])
        self.assertEqual(parsed["expiry_date"], "12/2028")

    def test_f05_t1_03_explicit_paddle_backend_sets_backend_used(self):
        sig = inspect.signature(MedicineOCREngine.__init__)
        self.assertIn("ocr_backend", sig.parameters)
        eng = MedicineOCREngine(ocr_backend="paddle")
        img = make_synthetic_bgr_frame(text_lines=["Amlodipine 5mg", "HSD: 12/2028"])
        res = eng.extract_text_from_image(img)
        self.assertIn("paddle", res["backend_used"].lower())
        self.assertGreater(len(res["lines"]), 0)

    def test_f05_t1_04_raw_text_consistent_with_lines_and_confidence_bounded(self):
        eng = MedicineOCREngine(ocr_backend="auto")
        img = make_synthetic_bgr_frame(text_lines=["Vitamin C 500mg", "HSD: 08/2028"])
        res = eng.extract_text_from_image(img)
        self.assertIn("raw_text", res)
        if res["lines"]:
            self.assertIn(res["lines"][0], res["raw_text"])
        self.assertGreaterEqual(res["avg_confidence"], 0.0)
        self.assertLessEqual(res["avg_confidence"], 1.0)

    def test_f05_t1_05_real_medicine_box_sample_image_succeeds(self):
        sample_img = _find_first_medicine_box_sample()
        eng = MedicineOCREngine(ocr_backend="auto")
        res = eng.extract_text_from_image(str(sample_img))
        for key in ("lines", "avg_confidence", "raw_text", "backend_used"):
            self.assertIn(key, res)

    # --- Tier 2 ---
    def test_f05_t2_01_unavailable_vietocr_falls_back_to_paddle(self):
        sig = inspect.signature(MedicineOCREngine.__init__)
        self.assertIn("ocr_backend", sig.parameters)
        with env_var_context({"VIETOCR_CONFIG_PATH": "models/nonexistent_vietocr.yml"}):
            eng = MedicineOCREngine(ocr_backend="auto")
            img = make_synthetic_bgr_frame(text_lines=["Metformin 500mg", "HSD: 11/2028"])
            res = eng.extract_text_from_image(img)
            self.assertIn("backend_used", res)
            self.assertIsInstance(res["lines"], list)

    def test_f05_t2_02_enable_paddle_false_returns_empty_contract(self):
        eng = MedicineOCREngine(enable_paddle=False)
        img = make_synthetic_bgr_frame(text_lines=["Paracetamol 500mg"])
        res = eng.extract_text_from_image(img)
        self.assertEqual(res["lines"], [])
        self.assertEqual(res["avg_confidence"], 0.0)
        self.assertIn("raw_text", res)
        self.assertEqual(res["raw_text"], "")

    def test_f05_t2_03_blank_none_and_missing_path_return_empty_safe(self):
        blank = np.full((240, 320, 3), 255, dtype=np.uint8)
        for bad in (blank, None, "nonexistent/med_img_999.jpg"):
            res = self.paddle_engine.extract_text_from_image(bad)
            self.assertEqual(res["lines"], [])
            self.assertEqual(res["avg_confidence"], 0.0)
            self.assertEqual(res.get("raw_text", ""), "")

    def test_f05_t2_04_rotated_180_deg_vietnamese_prescription_safe(self):
        img = make_synthetic_bgr_frame(
            text_lines=["Thuốc Hạ Sốt", "Paracetamol 500mg"],
            rotate_deg=180,
        )
        res = self.paddle_engine.extract_text_from_image(img)
        self.assertIsInstance(res["lines"], list)
        self.assertIn("raw_text", res)

    def test_f05_t2_05_tiny_crop_and_large_image_bounded(self):
        tiny = make_synthetic_bgr_frame(width=64, height=24, text_lines=["5mg"], font_size=14)
        large = make_synthetic_bgr_frame(width=1800, height=1200, text_lines=["Amlodipine 5mg"])
        for img in (tiny, large):
            res = self.paddle_engine.extract_text_from_image(img)
            self.assertGreaterEqual(res["avg_confidence"], 0.0)
            self.assertLessEqual(res["avg_confidence"], 1.0)


# =============================================================================
# F6: VND Polymer Currency OCR Routing Upgrade (5 T1 + 5 T2)
# =============================================================================
class TestR1F06VNDCurrencyOCRRoutingUpgrade(unittest.TestCase):
    """F6: VNDCurrencyRecognizer routed through upgraded MedicineOCREngine."""

    # --- Tier 1 ---
    def test_f06_t1_01_default_recognizer_routes_ocr_through_medicine_ocr_engine(self):
        rec = VNDCurrencyRecognizer(enable_ocr=True)
        note = make_synthetic_vnd_note(100000)
        res = rec.predict(note)
        self.assertIsInstance(
            getattr(rec, "_ocr_engine", None) or getattr(rec, "ocr_engine", None),
            MedicineOCREngine,
            "PROJECT.md F6 contract: VNDCurrencyRecognizer must route default OCR through MedicineOCREngine",
        )
        self.assertIn("ocr_digits", res)
        self.assertIn("voice_prompt", res)

    def test_f06_t1_02_explicit_paddle_medicine_ocr_engine_all_denominations(self):
        ocr = MedicineOCREngine(ocr_backend="paddle")
        rec = VNDCurrencyRecognizer(ocr_engine=ocr, enable_ocr=True)
        for denom in (10000, 20000, 50000, 100000, 200000, 500000):
            res = rec.predict(make_synthetic_vnd_note(denom))
            self.assertIn("denomination_vnd", res)
            self.assertIn("confidence", res)
            self.assertEqual(res.get("ocr_digits"), denom)

    def test_f06_t1_03_auto_ocr_backend_vietnamese_voice_prompt(self):
        ocr = MedicineOCREngine(ocr_backend="auto")
        rec = VNDCurrencyRecognizer(ocr_engine=ocr, enable_ocr=True)
        res = rec.predict(make_synthetic_vnd_note(500000))
        self.assertIsInstance(res["voice_prompt"], str)
        self.assertGreater(len(res["voice_prompt"]), 0)

    def test_f06_t1_04_sum_notes_totals_accurately(self):
        rec = VNDCurrencyRecognizer(enable_ocr=False)
        total_res = rec.sum_notes(
            [
                {"denomination_vnd": 500000},
                {"denomination_vnd": 100000},
                {"denomination_vnd": 20000},
            ]
        )
        self.assertEqual(total_res["total_vnd"], 620000)
        self.assertEqual(total_res["recognized_count"], 3)

    def test_f06_t1_05_disable_ocr_cnn_only_mode_clean(self):
        rec = VNDCurrencyRecognizer(enable_ocr=False)
        res = rec.predict(make_synthetic_vnd_note(200000))
        self.assertIsNone(res["ocr_digits"])
        self.assertGreaterEqual(res["confidence"], 0.0)

    # --- Tier 2 ---
    def test_f06_t2_01_cnn_vs_ocr_mismatch_rejected_with_upgraded_engine(self):
        ocr = MedicineOCREngine(ocr_backend="auto")
        rec = VNDCurrencyRecognizer(ocr_engine=ocr, enable_ocr=True)
        mismatched = make_synthetic_vnd_note(500000, override_digits="20000")
        res = rec.predict(mismatched)
        self.assertFalse(res.get("agreement", True) and res.get("denomination_vnd") == 500000)

    def test_f06_t2_02_paddle_fallback_still_extracts_digits(self):
        ocr = MedicineOCREngine(ocr_backend="paddle")
        rec = VNDCurrencyRecognizer(ocr_engine=ocr, enable_ocr=True)
        res = rec.predict(make_synthetic_vnd_note(50000))
        self.assertEqual(res.get("ocr_digits"), 50000)

    def test_f06_t2_03_blank_none_and_noise_note_return_none_denom(self):
        rec = VNDCurrencyRecognizer(enable_ocr=False)
        blank = np.full((220, 480, 3), 255, dtype=np.uint8)
        for bad in (blank, None):
            res = rec.predict(bad)
            self.assertIsNone(res["denomination_vnd"])

    def test_f06_t2_04_dark_and_overexposed_notes_do_not_crash(self):
        rec = VNDCurrencyRecognizer(enable_ocr=False)
        for scale in (0.15, 1.8):
            res = rec.predict(make_synthetic_vnd_note(100000, brightness_scale=scale))
            self.assertIn("denomination_vnd", res)
            self.assertIn("confidence", res)

    def test_f06_t2_05_rotated_note_and_invalid_digits_bounded(self):
        ocr = MedicineOCREngine(ocr_backend="paddle")
        rec = VNDCurrencyRecognizer(ocr_engine=ocr, enable_ocr=True)
        res = rec.predict(make_synthetic_vnd_note(100000, override_digits="999999", rotate_deg=180))
        if res["denomination_vnd"] is not None:
            self.assertIn(res["denomination_vnd"], VALID_VND_DENOMINATIONS)


# =============================================================================
# F7: 3-Layer Medicine Checker & Gemini 2.0/2.5 Flash + VAIPE (5 T1 + 5 T2)
# =============================================================================
class TestR1F07ThreeLayerMedicineAndGeminiUpgrade(unittest.TestCase):
    """F7: Gemini 2.0/2.5 Flash, Layer 2 before Layer 3, and vaipe_dataset.find_vaipe_match()."""

    # --- Tier 1 ---
    def test_f07_t1_01_gemini_25_and_20_flash_via_mock_vision_api(self):
        sig = inspect.signature(MedicineSafetyChecker.__init__)
        self.assertIn("gemini_model", sig.parameters, "PROJECT.md F7 requires `gemini_model` parameter")

        gemini_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "medicine_name": "Paracetamol 500mg",
                                        "dosage": "500mg",
                                        "expiry_date": "12/2028",
                                        "confidence": 0.92,
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        with MockWebhookServer(status_code=200, response_body=gemini_payload) as mock_api:
            with env_var_context(
                {
                    "VISION_API_PROVIDER": "gemini",
                    "VISION_FALLBACK_ENABLED": "true",
                    "GEMINI_API_KEY": "e2e_dummy_gemini_key",
                    "VISION_API_URL": mock_api.url,
                    "GEMINI_MODEL": "gemini-2.5-flash",
                }
            ):
                checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), gemini_model="gemini-2.5-flash")
                blank_img = np.full((240, 320, 3), 240, dtype=np.uint8)
                res = checker.fallback_external_vision_api(blank_img)
                self.assertEqual(res.get("predicted_name"), "Paracetamol 500mg")
                self.assertIn("gemini", str(res.get("source", "")).lower())
                reqs = mock_api.get_requests()
                self.assertEqual(len(reqs), 1)
                self.assertEqual(reqs[0]["headers"].get("x-goog-api-key"), "e2e_dummy_gemini_key")

    def test_f07_t1_02_layer2_executes_before_layer3_when_ocr_confidence_low(self):
        sample_box = _find_first_medicine_box_sample()
        gemini_payload = {
            "candidates": [{"content": {"parts": [{"text": '{"medicine_name":"Penicillin V","confidence":0.95}'}]}}]
        }
        with MockWebhookServer(status_code=200, response_body=gemini_payload) as mock_api:
            with env_var_context(
                {
                    "VISION_API_PROVIDER": "gemini",
                    "VISION_FALLBACK_ENABLED": "true",
                    "GEMINI_API_KEY": "e2e_dummy_key",
                    "VISION_API_URL": mock_api.url,
                }
            ):
                checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
                res = checker.evaluate_medicine(
                    raw_lines=[],
                    image=str(sample_box),
                    ocr_confidence=0.20,
                    today=date(2026, 11, 22),
                )
                self.assertEqual(
                    res["source"],
                    "local_visual_ml",
                    f"Layer 2 local_visual_ml MUST run before Layer 3 when visual box matches! Got {res}",
                )
                self.assertEqual(len(mock_api.get_requests()), 0, "Layer 3 API must NOT be called when Layer 2 succeeds")

    def test_f07_t1_03_layer3_triggers_when_layer2_fails_on_unfamiliar_image(self):
        gemini_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "medicine_name": "Amlodipine 5mg",
                                        "dosage": "5mg",
                                        "expiry_date": "12/2028",
                                        "confidence": 0.93,
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        # Uniform gray frame forces Layer 2 visual confidence low or mismatch, or mock visual model missing
        with tempfile.TemporaryDirectory() as tmp:
            missing_vis = Path(tmp) / "no_visual.pth"
            with MockWebhookServer(status_code=200, response_body=gemini_payload) as mock_api:
                with env_var_context(
                    {
                        "VISION_API_PROVIDER": "gemini",
                        "VISION_FALLBACK_ENABLED": "true",
                        "GEMINI_API_KEY": "e2e_dummy_key",
                        "VISION_API_URL": mock_api.url,
                    }
                ):
                    checker = MedicineSafetyChecker(
                        str(MEDICAL_PROFILE),
                        visual_model_path=str(missing_vis),
                        external_api_enabled=True,
                    )
                    res = checker.evaluate_medicine(
                        raw_lines=[],
                        image=make_synthetic_bgr_frame(),
                        ocr_confidence=0.15,
                        today=date(2026, 11, 22),
                    )
                    self.assertEqual(len(mock_api.get_requests()), 1)
                    self.assertEqual(res["medicine_name"], "Amlodipine 5mg")
                    self.assertEqual(res["status"], "SAFE")

    def test_f07_t1_04_vaipe_brand_matching_wired_into_evaluate_medicine(self):
        self.assertIsNotNone(find_vaipe_match("KAVASDIN 5"))
        checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=False)

        safe_res = checker.evaluate_medicine(
            raw_lines=["KAVASDIN 5", "HSD: 12/2028"],
            ocr_confidence=0.95,
            today=date(2026, 11, 22),
        )
        self.assertEqual(safe_res["status"], "SAFE", f"Expected KAVASDIN 5 -> Amlodipine 5mg SAFE via VAIPE: {safe_res}")

        allergy_res = checker.evaluate_medicine(
            raw_lines=["OSPEN 500", "HSD: 12/2028"],
            ocr_confidence=0.95,
            today=date(2026, 11, 22),
        )
        self.assertEqual(
            allergy_res["status"],
            "DANGER_ALLERGY",
            f"Expected OSPEN 500 -> Penicillin V DANGER_ALLERGY via VAIPE: {allergy_res}",
        )

    def test_f07_t1_05_safety_hierarchy_enforces_allergy_and_expired_over_high_layer3_conf(self):
        expired_payload = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "medicine_name": "Penicillin V 500mg",
                                        "expiry_date": "01/2020",
                                        "confidence": 0.99,
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            with MockWebhookServer(status_code=200, response_body=expired_payload) as mock_api:
                with env_var_context(
                    {
                        "VISION_API_PROVIDER": "gemini",
                        "VISION_FALLBACK_ENABLED": "true",
                        "GEMINI_API_KEY": "e2e_dummy_key",
                        "VISION_API_URL": mock_api.url,
                    }
                ):
                    checker = MedicineSafetyChecker(
                        str(MEDICAL_PROFILE),
                        visual_model_path=str(Path(tmp) / "none.pth"),
                        external_api_enabled=True,
                    )
                    res = checker.evaluate_medicine(
                        raw_lines=[],
                        image=make_synthetic_bgr_frame(),
                        ocr_confidence=0.1,
                        today=date(2026, 11, 22),
                    )
        self.assertEqual(res["status"], "DANGER_ALLERGY")

    # --- Tier 2 ---
    def test_f07_t2_01_layer3_http_500_fails_closed_without_secret_leak(self):
        secret = "E2E_SECRET_GEMINI_500_TEST"
        with tempfile.TemporaryDirectory() as tmp:
            with MockWebhookServer(status_code=500, response_body={"error": f"bad key {secret}"}) as mock_api:
                with env_var_context(
                    {
                        "VISION_API_PROVIDER": "gemini",
                        "VISION_FALLBACK_ENABLED": "true",
                        "GEMINI_API_KEY": secret,
                        "VISION_API_URL": mock_api.url,
                    }
                ):
                    checker = MedicineSafetyChecker(
                        str(MEDICAL_PROFILE),
                        visual_model_path=str(Path(tmp) / "none.pth"),
                        external_api_enabled=True,
                    )
                    res = checker.evaluate_medicine(raw_lines=[], image=make_synthetic_bgr_frame(), ocr_confidence=0.1)
        self.assertEqual(res["status"], "NEEDS_VERIFICATION")
        self.assertNotIn(secret, json.dumps(res, ensure_ascii=False))

    def test_f07_t2_02_vision_api_url_query_key_stripped_and_redacted(self):
        secret = "E2E_SECRET_QUERY_KEY_999"
        with MockWebhookServer(status_code=200, response_body={"candidates": []}) as mock_api:
            with env_var_context(
                {
                    "VISION_API_PROVIDER": "gemini",
                    "VISION_FALLBACK_ENABLED": "true",
                    "GEMINI_API_KEY": secret,
                    "VISION_API_URL": f"{mock_api.url}?key={secret}",
                }
            ):
                checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
                res = checker.fallback_external_vision_api(make_synthetic_bgr_frame())
                reqs = mock_api.get_requests()
        self.assertEqual(len(reqs), 1)
        self.assertNotIn(secret, reqs[0]["path"])
        self.assertNotIn(secret, json.dumps(res, ensure_ascii=False))

    def test_f07_t2_03_find_vaipe_match_empty_and_noise_returns_none(self):
        self.assertIsNone(find_vaipe_match(""))
        self.assertIsNone(find_vaipe_match("XYZ_UNKNOWN_GARBAGE_999"))

    def test_f07_t2_04_missing_expiry_date_never_returns_safe(self):
        payload = {"candidates": [{"content": {"parts": [{"text": '{"medicine_name":"Amlodipine 5mg","confidence":0.95}'}]}}]}
        with tempfile.TemporaryDirectory() as tmp:
            with MockWebhookServer(status_code=200, response_body=payload) as mock_api:
                with env_var_context(
                    {
                        "VISION_API_PROVIDER": "gemini",
                        "VISION_FALLBACK_ENABLED": "true",
                        "GEMINI_API_KEY": "e2e_dummy_key",
                        "VISION_API_URL": mock_api.url,
                    }
                ):
                    checker = MedicineSafetyChecker(
                        str(MEDICAL_PROFILE),
                        visual_model_path=str(Path(tmp) / "none.pth"),
                        external_api_enabled=True,
                    )
                    res = checker.evaluate_medicine(raw_lines=[], image=make_synthetic_bgr_frame(), ocr_confidence=0.1)
        self.assertEqual(res["status"], "NEEDS_VERIFICATION")

    def test_f07_t2_05_fenced_json_parses_and_garbage_fails_closed(self):
        fenced_payload = {
            "candidates": [
                {"content": {"parts": [{"text": '```json\n{"medicine_name":"Paracetamol 500mg","expiry_date":"12/2028","confidence":0.91}\n```'}]}}
            ]
        }
        garbage_payload = {"candidates": [{"content": {"parts": [{"text": "not valid json at all %%%"}]}}]}
        with MockWebhookServer(status_code=200, response_body=fenced_payload) as mock_ok:
            with env_var_context(
                {
                    "VISION_API_PROVIDER": "gemini",
                    "VISION_FALLBACK_ENABLED": "true",
                    "GEMINI_API_KEY": "e2e_dummy_key",
                    "VISION_API_URL": mock_ok.url,
                }
            ):
                checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
                ok_res = checker.fallback_external_vision_api(make_synthetic_bgr_frame())
                self.assertEqual(ok_res.get("predicted_name"), "Paracetamol 500mg")

        with MockWebhookServer(status_code=200, response_body=garbage_payload) as mock_bad:
            with env_var_context(
                {
                    "VISION_API_PROVIDER": "gemini",
                    "VISION_FALLBACK_ENABLED": "true",
                    "GEMINI_API_KEY": "e2e_dummy_key",
                    "VISION_API_URL": mock_bad.url,
                }
            ):
                checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
                bad_res = checker.fallback_external_vision_api(make_synthetic_bgr_frame())
                self.assertIsNone(bad_res.get("predicted_name"))


# =============================================================================
# F14: Real Evaluation Benchmark Runner (5 T1 + 5 T2)
# =============================================================================
class TestR1F14LiveEvaluationBenchmarks(unittest.TestCase):
    """F14: code/evaluation/run_benchmarks.py executes real subsystems, non-hardcoded metrics."""

    # --- Tier 1 ---
    def test_f14_t1_01_run_all_benchmarks_writes_valid_json_and_md(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_benchmarks.run_all_benchmarks(output_dir=tmp, data_dir=TRAIN_DATA_DIR)
            json_p = Path(tmp) / "evaluation_summary.json"
            md_p = Path(tmp) / "evaluation_summary.md"
            self.assertTrue(json_p.exists())
            self.assertTrue(md_p.exists())
            parsed = json.loads(json_p.read_text(encoding="utf-8"))
            self.assertIn("groups", parsed)
            self.assertGreaterEqual(len(parsed["groups"]), 4)
            for row in parsed["groups"]:
                for key in ("group", "precision", "recall", "f1_score", "latency_ms"):
                    self.assertIn(key, row)

    def test_f14_t1_02_anti_hardcode_live_latency_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            s1 = run_benchmarks.run_all_benchmarks(output_dir=tmp, data_dir=TRAIN_DATA_DIR)
            latencies = [float(g["latency_ms"]) for g in s1["groups"]]
            self.assertTrue(all(lat > 0.0 for lat in latencies), f"All live latencies must be > 0: {latencies}")
            legacy_frozen = [28.5, 42.1, 3.8, 65.2]
            self.assertNotEqual(
                latencies[:4],
                legacy_frozen,
                "run_all_benchmarks() still returns hardcoded legacy frozen latencies (28.5, 42.1, 3.8, 65.2)!",
            )

    def test_f14_t1_03_data_dir_sensitivity_changes_provenance_or_counts(self):
        with tempfile.TemporaryDirectory() as tmp_real, tempfile.TemporaryDirectory() as tmp_empty, tempfile.TemporaryDirectory() as empty_data:
            s_real = run_benchmarks.run_all_benchmarks(output_dir=tmp_real, data_dir=TRAIN_DATA_DIR)
            s_empty = run_benchmarks.run_all_benchmarks(output_dir=tmp_empty, data_dir=empty_data)
            self.assertNotEqual(
                json.dumps(s_real.get("groups"), sort_keys=True),
                json.dumps(s_empty.get("groups"), sort_keys=True),
                "run_all_benchmarks() must respond to data_dir rather than ignoring it with hardcoded output",
            )

    def test_f14_t1_04_r1_stack_names_and_exact_f1_formula(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_benchmarks.run_all_benchmarks(output_dir=tmp, data_dir=TRAIN_DATA_DIR)
        for g in summary["groups"]:
            p, r, f1 = float(g["precision"]), float(g["recall"]), float(g["f1_score"])
            expected_f1 = round((2.0 * p * r) / (p + r), 4) if (p + r) > 0 else 0.0
            self.assertAlmostEqual(f1, expected_f1, places=3)
        names_blob = " ".join(str(g.get("name", "")) for g in summary["groups"]).lower()
        self.assertTrue(
            any(tok in names_blob for tok in ("yolo", "vietocr", "phowhisper")),
            f"Benchmark group descriptions should reflect upgraded R1 stack, got: {names_blob}",
        )

    def test_f14_t1_05_compute_classification_metrics_exact_values(self):
        m = run_benchmarks.compute_classification_metrics(
            y_true=[1, 1, 0, 0, 1],
            y_pred=[1, 0, 0, 1, 1],
            latencies_ms=[10.0, 20.0, 30.0, 40.0, 50.0],
        )
        self.assertEqual(m["tp"], 2)
        self.assertEqual(m["fp"], 1)
        self.assertEqual(m["fn"], 1)
        self.assertEqual(m["tn"], 1)
        self.assertAlmostEqual(m["precision"], 2 / 3, places=3)
        self.assertAlmostEqual(m["recall"], 2 / 3, places=3)
        self.assertAlmostEqual(m["avg_latency_ms"], 30.0, places=2)

    # --- Tier 2 ---
    def test_f14_t2_01_missing_data_dir_falls_back_to_synthetic_without_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing_dir = Path(tmp) / "does_not_exist_999"
            summary = run_benchmarks.run_all_benchmarks(output_dir=tmp, data_dir=missing_dir)
            self.assertIn("groups", summary)
            self.assertGreaterEqual(len(summary["groups"]), 4)

    def test_f14_t2_02_output_dir_none_returns_in_memory_without_stray_files(self):
        docs_json = REPO_ROOT / "docs" / "evaluation_summary.json"
        before_bytes = docs_json.read_bytes() if docs_json.exists() else None
        summary = run_benchmarks.run_all_benchmarks(output_dir=None, data_dir=TRAIN_DATA_DIR)
        self.assertIn("groups", summary)
        if before_bytes is not None:
            self.assertEqual(docs_json.read_bytes(), before_bytes)

    def test_f14_t2_03_deterministic_metrics_on_identical_data_dir(self):
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            s1 = run_benchmarks.run_all_benchmarks(output_dir=t1, data_dir=TRAIN_DATA_DIR)
            s2 = run_benchmarks.run_all_benchmarks(output_dir=t2, data_dir=TRAIN_DATA_DIR)
        g1 = {g["group"]: (g["precision"], g["recall"], g["f1_score"]) for g in s1["groups"]}
        g2 = {g["group"]: (g["precision"], g["recall"], g["f1_score"]) for g in s2["groups"]}
        self.assertEqual(g1, g2)

    def test_f14_t2_04_compute_classification_metrics_edge_cases(self):
        empty = run_benchmarks.compute_classification_metrics([], [])
        self.assertEqual(empty["f1_score"], 0.0)
        zero_div = run_benchmarks.compute_classification_metrics([0, 0], [0, 0])
        self.assertEqual(zero_div["precision"], 0.0)
        self.assertEqual(zero_div["accuracy"], 1.0)
        multi = run_benchmarks.compute_classification_metrics(["cửa", "quạt", "ghế"], ["cửa", "quạt", "tủ"])
        self.assertAlmostEqual(multi["accuracy"], 2 / 3, places=3)

    def test_f14_t2_05_benchmark_outputs_contain_zero_secrets_or_pii(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_benchmarks.run_all_benchmarks(output_dir=tmp, data_dir=TRAIN_DATA_DIR)
            blob = (Path(tmp) / "evaluation_summary.json").read_text(encoding="utf-8") + "\n" + (Path(tmp) / "evaluation_summary.md").read_text(encoding="utf-8")
        self.assertNotRegex(blob, r"AIza[0-9A-Za-z\-_]{20,}")
        self.assertNotRegex(blob, r"\bsk-[0-9A-Za-z\-_]{16,}")
        self.assertNotRegex(blob, r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


# =============================================================================
# Tier 3: 6 Cross-Feature Pairwise Interactions for R1 Upgrades
# =============================================================================
class TestR1Tier3CrossFeatureCombinations(unittest.TestCase):
    """Tier 3: 6 Pairwise interactions across upgraded R1 & F14 subsystems."""

    def test_r1_t3_01_f1_detector_and_f2_depth_haptic_corridor_scene(self):
        scene = TRAIN_DATA_DIR / "raw" / "indoor_maps" / "scene_corridor_chair.png"
        frame = cv2.imread(str(scene)) if scene.exists() else make_composite_person_frame("center")
        detector = MapDriftDetector(str(INDOOR_MAP), backend="auto")
        depth = MetricDepthEstimator(use_mock=True)
        haptic = HapticProximityAlert()

        dets = detector.detect_objects(frame)
        dmap = depth.predict_depth_map(frame)
        for obj in dets:
            obj["distance_m"] = depth.estimate_object_distance_m(dmap, obj["bbox"], use_pinhole_hybrid=True, label=obj["label"])
        alert = haptic.evaluate_obstacles(dets)
        self.assertIn("level", alert)
        self.assertIn("voice_prompt", alert)

    def test_r1_t3_02_f3_stt_and_f5_ocr_voice_triggered_medicine_read(self):
        stt = VoiceSTTEngine(model_size="small", compute_type="int8", lazy_load=True)
        intent = stt.classify_intent("đọc giúp tôi đơn thuốc Paracetamol")
        self.assertNotEqual(intent["intent"], "SOS_TRIGGER")
        ocr = MedicineOCREngine(ocr_backend="auto")
        img = make_synthetic_bgr_frame(text_lines=["Paracetamol 500mg", "HSD: 12/2028"])
        res = ocr.extract_text_from_image(img)
        self.assertIn("raw_text", res)
        self.assertGreater(len(res["lines"]), 0)

    def test_r1_t3_03_f5_ocr_and_f6_vnd_currency_crosscheck(self):
        ocr = MedicineOCREngine(ocr_backend="auto")
        rec = VNDCurrencyRecognizer(ocr_engine=ocr, enable_ocr=True)
        ok_note = rec.predict(make_synthetic_vnd_note(200000))
        bad_note = rec.predict(make_synthetic_vnd_note(500000, override_digits="10000"))
        self.assertEqual(ok_note.get("ocr_digits"), 200000)
        self.assertFalse(bad_note.get("agreement", True) and bad_note.get("denomination_vnd") == 500000)

    def test_r1_t3_04_f7_vaipe_layer1_layer2_layer3_cascade(self):
        checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=False)
        l1 = checker.evaluate_medicine(raw_lines=["HAPACOL 500", "HSD: 12/2028"], ocr_confidence=0.95, today=date(2026, 11, 22))
        self.assertEqual(l1["status"], "UNLISTED")
        self.assertIn("Paracetamol", l1["medicine_name"])

        sample_box = _find_first_medicine_box_sample()
        with MockWebhookServer(status_code=200, response_body={"candidates": []}) as mock_api:
            with env_var_context(
                {
                    "VISION_API_PROVIDER": "gemini",
                    "VISION_FALLBACK_ENABLED": "true",
                    "GEMINI_API_KEY": "e2e_dummy_key",
                    "VISION_API_URL": mock_api.url,
                }
            ):
                c2 = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
                l2 = c2.evaluate_medicine(raw_lines=[], image=str(sample_box), ocr_confidence=0.15, today=date(2026, 11, 22))
                self.assertEqual(l2["source"], "local_visual_ml")
                self.assertEqual(len(mock_api.get_requests()), 0)

    def test_r1_t3_05_f1_to_f7_into_f14_live_benchmark_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_benchmarks.run_all_benchmarks(output_dir=tmp, data_dir=TRAIN_DATA_DIR)
            self.assertGreater(summary["metrics"]["overall_avg_latency_ms"], 0.0)
            self.assertTrue((Path(tmp) / "evaluation_summary.json").exists())
            self.assertTrue((Path(tmp) / "evaluation_summary.md").exists())

    def test_r1_t3_06_offline_fallback_mode_over_live_server_ws_camera(self):
        with backup_and_restore_logs():
            with LiveServerContext(env_overrides={"VISION_FALLBACK_ENABLED": "false"}, startup_timeout=60.0) as srv:
                jpeg = make_synthetic_jpeg_bytes(frame_bgr=make_composite_person_frame("center"))
                with srv.ws_connect("/ws/camera") as ws:
                    ws.send(jpeg)
                    msg = json.loads(ws.recv(timeout=20.0))
                    self.assertEqual(msg["event"], "VISION_GUIDANCE")
                    self.assertGreater(msg["min_distance_m"], 0.0)


# =============================================================================
# Tier 4: 4 Real-World Vietnamese Senior Care Journeys for R1
# =============================================================================
class TestR1Tier4VietnameseSeniorCareJourneys(unittest.TestCase):
    """Tier 4: 4 realistic Vietnamese visually-impaired senior care journeys."""

    def test_r1_t4_01_morning_vn_medicine_vaipe_and_gemini25_allergy_alarm(self):
        stt = VoiceSTTEngine(model_size="small", compute_type="int8", lazy_load=True)
        tts = VoiceTTSEngine()
        intent = stt.classify_intent("kiểm tra giúp tôi hộp thuốc này")
        self.assertNotEqual(intent["intent"], "SOS_TRIGGER")

        # Brand KAVASDIN 5 resolved via VAIPE -> Amlodipine 5mg -> SAFE
        checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=False)
        res_safe = checker.evaluate_medicine(raw_lines=["KAVASDIN 5", "HSD: 12/2028"], ocr_confidence=0.92, today=date(2026, 11, 22))
        self.assertEqual(res_safe["status"], "SAFE")
        tts.speak(res_safe["voice_prompt"])

        # Blurry unrecognized blister falls through Layer 2 -> Layer 3 Gemini 2.5 Flash -> Penicillin V -> DANGER_ALLERGY
        gemini_resp = {
            "candidates": [
                {"content": {"parts": [{"text": '{"medicine_name":"Penicillin V","expiry_date":"12/2028","confidence":0.94}'}]}}
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            with MockWebhookServer(status_code=200, response_body=gemini_resp) as mock_api:
                with env_var_context(
                    {
                        "VISION_API_PROVIDER": "gemini",
                        "VISION_FALLBACK_ENABLED": "true",
                        "GEMINI_API_KEY": "e2e_dummy_key",
                        "VISION_API_URL": mock_api.url,
                        "GEMINI_MODEL": "gemini-2.5-flash",
                    }
                ):
                    c_api = MedicineSafetyChecker(
                        str(MEDICAL_PROFILE),
                        visual_model_path=str(Path(tmp) / "none.pth"),
                        external_api_enabled=True,
                        gemini_model="gemini-2.5-flash",
                    )
                    res_danger = c_api.evaluate_medicine(
                        raw_lines=[],
                        image=make_synthetic_bgr_frame(),
                        ocr_confidence=0.10,
                        today=date(2026, 11, 22),
                    )
        self.assertEqual(res_danger["status"], "DANGER_ALLERGY")
        spoken = tts.speak(res_danger["voice_prompt"])
        self.assertIn("dị ứng", spoken.lower())

    def test_r1_t4_02_indoor_vn_household_navigation_stairs_fan_door(self):
        vn_map = {
            "static_landmarks": [
                {"label": "cửa", "position_m": [0.0, 3.5]},
                {"label": "cầu thang", "position_m": [1.5, 2.0]},
            ],
            "movable_objects": [{"label": "quạt", "position_m": [-1.0, 1.5]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            mp = Path(tmp) / "house.json"
            mp.write_text(json.dumps(vn_map, ensure_ascii=False), encoding="utf-8")
            detector = MapDriftDetector(str(mp), backend="auto")
            depth = MetricDepthEstimator(use_mock=True)
            haptic = HapticProximityAlert()

            scale = depth.calibrate_pinhole_scale(measured_distance_m=3.5, bbox=(180, 40, 340, 420), label="door")
            self.assertGreater(scale, 0.0)
            drift = detector.check_drift(
                detected_objects=[
                    {"label": "door", "distance_m": 3.5, "angle_deg": 0.0},
                    {"label": "fan", "distance_m": 1.2, "angle_deg": 15.0},
                    {"label": "stairs", "distance_m": 0.8, "angle_deg": 0.0},
                ],
                user_position={"x_m": 0.0, "y_m": 0.0},
            )
            self.assertTrue(drift["has_drift"])
            alert = haptic.evaluate_obstacles(
                [
                    {"label": "stairs", "distance_m": 0.8, "direction": "Giữa"},
                    {"label": "fan", "distance_m": 1.2, "direction": "Phải"},
                ]
            )
            self.assertEqual(alert["level"], "CRITICAL")
            self.assertIn("cầu thang", alert["voice_prompt"].lower())

    def test_r1_t4_03_vn_market_cash_payment_with_upgraded_ocr(self):
        ocr = MedicineOCREngine(ocr_backend="auto")
        rec = VNDCurrencyRecognizer(ocr_engine=ocr, enable_ocr=True)
        valid_notes = [rec.predict(make_synthetic_vnd_note(d)) for d in (500000, 100000, 20000)]
        for res, d in zip(valid_notes, (500000, 100000, 20000)):
            self.assertEqual(res.get("ocr_digits"), d)
        mismatched = rec.predict(make_synthetic_vnd_note(500000, override_digits="20000"))
        self.assertFalse(mismatched.get("agreement", True) and mismatched.get("denomination_vnd") == 500000)
        summary = rec.sum_notes([{"denomination_vnd": 500000}, {"denomination_vnd": 100000}, {"denomination_vnd": 20000}])
        self.assertEqual(summary["total_vnd"], 620000)

    def test_r1_t4_04_reproducible_offline_benchmark_audit(self):
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            s1 = run_benchmarks.run_all_benchmarks(output_dir=t1, data_dir=TRAIN_DATA_DIR)
            s2 = run_benchmarks.run_all_benchmarks(output_dir=t2, data_dir=TRAIN_DATA_DIR)
            self.assertEqual(
                [(g["group"], g["precision"], g["recall"], g["f1_score"]) for g in s1["groups"]],
                [(g["group"], g["precision"], g["recall"], g["f1_score"]) for g in s2["groups"]],
            )
            self.assertTrue(all(g["latency_ms"] > 0.0 for g in s1["groups"]))
            md_text = (Path(t1) / "evaluation_summary.md").read_text(encoding="utf-8")
            self.assertNotRegex(md_text, r"AIza[0-9A-Za-z\-_]{20,}")
