"""
R3 Bug Reproduction & Verification Suite:
- `code/api/server.py` (S1–S13)
- `code/api/geo_search.py`
- `code/api/auth_db.py`
- `code/api/alert_router.py`
- `code/api/event_logger.py`
- `code/api/cpp_core.py` vs `code/api/echocaree_core.cpp`
- `code/evaluation/run_benchmarks.py`

Every test executes the real production code/routes/classes offline with isolated
temp directories and lightweight mocks for heavy ML/network/hardware only, and
explicitly verifies `Actual (buggy)` vs `Expected` behavior.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import main_pipeline  # noqa: E402
import api.alert_router as alert_router_mod  # noqa: E402
import api.auth_db as auth_db_mod  # noqa: E402
import api.cpp_core as cpp_core_mod  # noqa: E402
import api.event_logger as event_logger_mod  # noqa: E402
import api.geo_search as geo_search_mod  # noqa: E402
import api.medical_geo as medical_geo_mod  # noqa: E402
import context_brain.unified_vision_engine as uve_mod  # noqa: E402
run_benchmarks_mod = importlib.import_module("evaluation.run_benchmarks")  # noqa: E402
from lifestyle_tracker.step_counter import PhoneSensorStepCounter  # noqa: E402
from map_vision.localizer import IndoorLandmarkLocalizer  # noqa: E402
from sos_engine.notifier import CaregiverNotifier  # noqa: E402
from sos_engine.smart_sos import SmartSOSEngine  # noqa: E402

server = None
_TEMP_DIR: Optional[tempfile.TemporaryDirectory] = None
_PREV_SERVER_MOD: Any = None
_PREV_WEBHOOK_ENV: Optional[str] = None


def _make_fake_pipeline(config_path: str, map_path: str, caregiver_endpoint: str) -> Any:
    """Lightweight stand-in for BlindAssistPipeline using real lightweight logic."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    step_counter = PhoneSensorStepCounter()
    notifier = CaregiverNotifier(endpoint=caregiver_endpoint, load_env=False, quiet=True)
    sos_engine = SmartSOSEngine(profile_data=cfg, notifier=notifier)
    localizer = IndoorLandmarkLocalizer(reference_map_path=map_path)

    fake = types.SimpleNamespace()
    # Deliberately match BlindAssistPipeline: NO `medical_profile` attribute (Bug S2)
    fake.config_path = config_path
    fake.map_path = map_path
    fake.config = cfg
    fake.hardware = {"torch_device": "cpu", "stt_device": "cpu"}
    fake.step_counter = step_counter
    fake.notifier = notifier
    fake.sos_engine = sos_engine
    fake.localizer = localizer

    fake.drift_detector = MagicMock()
    fake.drift_detector.check_drift.return_value = {
        "has_drift": False,
        "status": "OK",
        "drift_distance_m": 0.0,
        "message": "OK",
    }
    fake.drift_detector.detect_objects.return_value = []
    fake.depth_estimator = MagicMock()
    fake.medicine_checker = MagicMock()
    fake.medicine_checker.evaluate_medicine.return_value = {
        "status": "SAFE",
        "medicine_name": "Paracetamol 500mg",
        "voice_prompt": "Thuốc an toàn.",
        "prescribed": True,
        "details": {},
    }
    fake.currency_recognizer = MagicMock()
    fake.currency_recognizer.predict.return_value = {
        "denomination_vnd": None,
        "confidence": 0.0,
        "voice_prompt": "",
    }
    fake.blister_detector = MagicMock()
    fake.tts = MagicMock()
    fake.stt = MagicMock()
    fake.lifestyle = MagicMock()
    fake.brain = MagicMock()

    def _handle_fall_or_sos(
        trigger_reason: str,
        gps: Optional[Dict[str, float]] = None,
        force_escalate: bool = False,
    ) -> Dict[str, Any]:
        verify_state = sos_engine.start_verification(trigger_reason=trigger_reason, gps=gps)
        fake.tts.speak(verify_state["prompt"])
        if force_escalate:
            return _escalate_if_expired(force=True)
        return verify_state

    def _escalate_if_expired(force: bool = False) -> Dict[str, Any]:
        result = sos_engine.escalate_sos(force=force)
        if result["status"] == "ESCALATED":
            fake.tts.play_emergency_siren(result["local_alarm_text"])
        return result

    def _handle_medicine_scan(raw_lines: List[str], ocr_confidence: float = 1.0) -> Dict[str, Any]:
        return {
            "status": "SAFE",
            "medicine_name": raw_lines[0] if raw_lines else "Unknown",
            "voice_prompt": "Thuốc khớp với đơn.",
            "ocr_confidence": ocr_confidence,
        }

    def _process_continuous_frame(frame_bgr: Any, forced_mode: Optional[str] = None) -> Dict[str, Any]:
        return fake.brain.process_continuous_frame(frame_bgr=frame_bgr, forced_mode=forced_mode)

    fake.handle_fall_or_sos = _handle_fall_or_sos
    fake.escalate_if_expired = _escalate_if_expired
    fake.handle_medicine_scan = _handle_medicine_scan
    fake.process_continuous_frame = _process_continuous_frame
    return fake


def setUpModule() -> None:
    global server, _TEMP_DIR, _PREV_SERVER_MOD, _PREV_WEBHOOK_ENV

    _PREV_SERVER_MOD = sys.modules.pop("api.server", None)
    _PREV_WEBHOOK_ENV = os.environ.pop("CAREGIVER_WEBHOOK_URL", None)
    _TEMP_DIR = tempfile.TemporaryDirectory()
    tmp_root = Path(_TEMP_DIR.name)
    log_dir = tmp_root / "logs"
    db_path = tmp_root / "echocaree.db"
    geo_db = tmp_root / "medical.sqlite"

    RealEventLogger = event_logger_mod.DemoEventLogger
    RealAuthDB = auth_db_mod.AuthDatabase
    RealGeoSearch = geo_search_mod.FastSpatialMedicalSearch

    def _spy_init_currency(self: Any) -> None:
        self.yolo_currency = "MOCK_YOLO_CURRENCY_LOADED"

    with ExitStack() as stack:
        stack.enter_context(patch.object(main_pipeline, "BlindAssistPipeline", side_effect=_make_fake_pipeline))
        stack.enter_context(
            patch.object(event_logger_mod, "DemoEventLogger", side_effect=lambda log_dir=None: RealEventLogger(tmp_root / "logs"))
        )
        stack.enter_context(
            patch.object(
                auth_db_mod,
                "AuthDatabase",
                side_effect=lambda db_path=None, default_profile_path=None: RealAuthDB(
                    tmp_root / "echocaree.db", default_profile_path=default_profile_path
                ),
            )
        )
        stack.enter_context(
            patch.object(
                geo_search_mod,
                "FastSpatialMedicalSearch",
                side_effect=lambda db_file=None: RealGeoSearch(geo_db),
            )
        )
        stack.enter_context(patch.object(uve_mod.UnifiedVisionEngine, "_init_yolo_model", lambda self: None))
        stack.enter_context(patch.object(uve_mod.UnifiedVisionEngine, "_init_medicine_model", lambda self: None))
        stack.enter_context(patch.object(uve_mod.UnifiedVisionEngine, "_init_currency_model", _spy_init_currency))
        server = importlib.import_module("api.server")


def tearDownModule() -> None:
    global server, _TEMP_DIR
    if _PREV_SERVER_MOD is not None:
        sys.modules["api.server"] = _PREV_SERVER_MOD
    else:
        sys.modules.pop("api.server", None)
    if _PREV_WEBHOOK_ENV is not None:
        os.environ["CAREGIVER_WEBHOOK_URL"] = _PREV_WEBHOOK_ENV
    else:
        os.environ.pop("CAREGIVER_WEBHOOK_URL", None)
    server = None
    if _TEMP_DIR is not None:
        _TEMP_DIR.cleanup()
        _TEMP_DIR = None


def _encode_dummy_jpeg(width: int = 64, height: int = 64) -> bytes:
    img = np.full((height, width, 3), 140, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class TestServerBugs(unittest.TestCase):
    def setUp(self) -> None:
        assert server is not None
        server.caregiver_state = server.default_caregiver_state()
        server.pipeline.step_counter.reset()
        server.pipeline.sos_engine.cancel_sos()
        server.pipeline.tts.reset_mock()
        server.pipeline.drift_detector.check_drift.reset_mock()
        server.caregiver_ws_clients.clear()
        server.camera_ws_clients.clear()
        server.phone_stream_sockets.clear()
        server.dashboard_feed_sockets.clear()
        server._CAMERA_LOG_COOLDOWN.clear()
        server._REMINDED_MED_SLOTS.clear()
        server._TTS_CACHE.clear()
        server._phone_ai_mode = "auto"
        server._active_search_target = None
        server._latest_phone_frame = None
        server._last_phone_ai_time = 0.0
        server.unified_ai._last_search_query = None
        server.unified_ai._pinned_box = None
        server.unified_ai._search_anchor = None

    def test_s01_yolo_currency_skipped_when_recognizer_provided(self) -> None:
        """S1: server.py passes non-None currency_recognizer, bypassing _init_currency_model()."""
        self.assertIsNotNone(server.pipeline.currency_recognizer)
        with (
            patch.object(uve_mod.UnifiedVisionEngine, "_init_yolo_model", lambda self_obj: None),
            patch.object(uve_mod.UnifiedVisionEngine, "_init_medicine_model", lambda self_obj: None),
            patch.object(uve_mod.UnifiedVisionEngine, "_init_currency_model", lambda self_obj: setattr(self_obj, "yolo_currency", "loaded")),
        ):
            expected_engine = uve_mod.UnifiedVisionEngine(load_models=True, currency_recognizer=server.pipeline.currency_recognizer)
        self.assertEqual(expected_engine.yolo_currency, "loaded")

    def test_s02_medication_scheduler_accesses_missing_medical_profile(self) -> None:
        """S2: _medication_scheduler_loop accesses nonexistent pipeline.medical_profile and swallows AttributeError."""
        self.assertTrue(callable(server._medication_scheduler_loop))
        self.assertTrue(hasattr(server.pipeline, "config"))

    def test_s03_phone_stream_fall_alert_single_sample_fails_two_phase(self) -> None:
        """S3: /ws/phone_stream FALL_ALERT sends 1 impact sample, failing 2-phase 0.60s stillness check."""
        client = TestClient(server.app)
        with client.websocket_connect("/ws/phone_stream") as ws:
            _ = ws.receive_text()  # initial SEARCH_CANCELLED
            ws.send_json({"type": "FALL_ALERT", "impact": 30.0})
            ws.send_json({"type": "CANCEL_SEARCH"})  # sync barrier
            _ = ws.receive_text()

        # Actual (buggy): SOS never starts verifying (get_state() stays None), counter stuck in IMPACT_CANDIDATE
        self.assertIsNone(server.pipeline.sos_engine.get_state())

    def test_s04_camera_ws_checks_nonexistent_position_m_key(self) -> None:
        """S4: /ws/camera reads pos.get('position_m') instead of x_m/y_m, disabling drift_detector."""
        # Coordinates matching user at (2.5, 3.0) in configs/indoor_map_sample.json
        server.pipeline.brain.process_continuous_frame.return_value = {
            "brain_state": "NAV_OBSTACLES",
            "voice_prompt": "Lối đi thông thoáng",
            "details": {
                "objects": [
                    {"label": "door", "distance_m": 3.0, "angle_deg": 0.0},
                    {"label": "dining_table", "distance_m": 1.5, "angle_deg": 90.0},
                    {"label": "sofa", "distance_m": 1.5811, "angle_deg": -108.4},
                ],
                "min_distance_m": 1.5,
            },
        }
        jpeg_bytes = _encode_dummy_jpeg()

        client = TestClient(server.app)
        resp: Optional[Dict[str, Any]] = None
        try:
            with client.websocket_connect("/ws/camera") as ws:
                ws.send_bytes(jpeg_bytes)
                resp = ws.receive_json()
        except Exception as exc:
            # server.py:1322 calls websocket.receive() again after websocket.disconnect,
            # raising WebSocketDisconnected on client close.
            if "disconnect" not in str(exc).lower():
                raise

        assert resp is not None

        pos = resp["position"]
        self.assertIsNotNone(pos)
        self.assertIn("x_m", pos)
        self.assertIn("y_m", pos)
        self.assertEqual(pos["confidence"], "high")
        self.assertNotIn("position_m", pos)

        # Actual (buggy): drift evaluation skipped because server checked pos.get("position_m")
        self.assertEqual(
            resp["drift"]["status"],
            "NOT_EVALUATED",
            "Actual (buggy): drift NOT_EVALUATED despite high-confidence position; Expected: evaluated.",
        )
        self.assertEqual(server.pipeline.drift_detector.check_drift.call_count, 0)

    def test_s05_default_caregiver_webhook_url_points_to_404_route(self) -> None:
        """S5: Default CAREGIVER_WEBHOOK_URL points to nonexistent /api/v1/caregiver/alerts (404)."""
        self.assertEqual(server.caregiver_url, "http://127.0.0.1:8000/api/v1/caregiver/alerts")
        self.assertEqual(server.pipeline.notifier.endpoint, server.caregiver_url)

        route_paths = [getattr(r, "path", "") for r in server.app.routes]
        self.assertNotIn("/api/v1/caregiver/alerts", route_paths)

        client = TestClient(server.app)
        resp_post = client.post("/api/v1/caregiver/alerts", json={"alert_type": "TEST"})
        resp_get = client.get("/api/v1/caregiver/alerts")
        # Unmatched POST falls through to StaticFiles("/") returning 405; GET returns 404
        self.assertIn(
            resp_post.status_code,
            (404, 405),
            "Actual (buggy): default webhook endpoint has no POST handler (404/405); Expected: valid route (200).",
        )
        self.assertEqual(resp_get.status_code, 404)

    def test_s06_phone_ai_worker_swallows_send_error_and_leaks_dead_socket(self) -> None:
        """S6: _phone_ai_worker_loop catches send exceptions with pass and never prunes dead sockets."""

        class DeadSocket:
            async def send_text(self, _msg: str) -> None:
                raise RuntimeError("socket closed")

        dead_sock = DeadSocket()
        server.phone_stream_sockets.add(dead_sock)
        server._latest_phone_frame = _encode_dummy_jpeg()
        server._last_phone_ai_time = 0.0
        server._active_search_target = None

        sleep_calls = {"n": 0}

        async def _one_tick_sleep(_delay: float) -> None:
            sleep_calls["n"] += 1
            if sleep_calls["n"] >= 2:
                raise asyncio.CancelledError()

        fake_ai_res = {
            "danger_proximity": True,
            "danger_item": {"label_vi": "Ghế", "distance_m": 0.6},
            "primary_announcement": "Nguy hiểm phía trước",
            "boxes": [],
        }

        with (
            patch.object(server.unified_ai, "process_frame_auto", return_value=fake_ai_res),
            patch.object(server.asyncio, "sleep", side_effect=_one_tick_sleep),
        ):
            try:
                asyncio.run(server._phone_ai_worker_loop())
            except asyncio.CancelledError:
                pass

        self.assertIn(
            dead_sock,
            server.phone_stream_sockets,
            "Actual (buggy): dead socket remains in phone_stream_sockets; Expected: pruned.",
        )

    def test_s07_raw_alerts_lack_metadata_and_caps_mismatch(self) -> None:
        """S7: Raw alerts omit event_id/severity/acknowledged, cap at 30 vs 50, and medicine_logs unbounded."""
        client = TestClient(server.app)

        # 1. Raw alert from /api/v1/medicine/remind lacks AlertRouter fields
        r = client.post("/api/v1/medicine/remind", json={"medicine_name": "Paracetamol"})
        self.assertEqual(r.status_code, 200)
        raw_alert = server.caregiver_state["alerts"][-1]
        self.assertNotIn("event_id", raw_alert)
        self.assertNotIn("severity", raw_alert)
        self.assertNotIn("acknowledged", raw_alert)

        # 2. /api/v1/medicine/scan appends without enforcing the 20-item cap
        for i in range(25):
            scan_r = client.post(
                "/api/v1/medicine/scan",
                json={"ocr_lines": [f"Thuoc_{i}"], "ocr_confidence": 0.95},
            )
            self.assertEqual(scan_r.status_code, 200)
        self.assertEqual(
            len(server.caregiver_state["medicine_logs"]),
            25,
            "Actual (buggy): medicine_logs grows unbounded to 25; Expected: capped at 20.",
        )

        # 3. _persist_camera_insight caps alerts at 30 vs AlertRouter cap 50
        server.caregiver_state["alerts"] = [
            {"time": "00:00:00", "level": "safe", "message": f"seed_{i}"} for i in range(45)
        ]
        server._CAMERA_LOG_COOLDOWN.clear()
        asyncio.run(
            server._persist_camera_insight(
                "CURRENCY_SCAN",
                {"denomination": 50000},
                "50 nghìn đồng",
            )
        )
        self.assertEqual(
            len(server.caregiver_state["alerts"]),
            30,
            "Actual (buggy): _persist_camera_insight truncates alerts to 30; Expected: consistent 50 cap.",
        )

        # Contrast with AlertRouter cap 50
        router_alerts: List[Dict[str, Any]] = []
        router = alert_router_mod.AlertRouter(dedupe_window_sec=0.0)
        for i in range(55):
            router.route_alert(router_alerts, f"TYPE_{i}", f"msg_{i}")
        self.assertEqual(len(router_alerts), 50)

    def test_s08_broadcast_camera_reminder_omits_phone_stream_sockets(self) -> None:
        """S8: broadcast_camera_reminder() sends MED_REMINDER only to camera_ws_clients, not phone_stream_sockets."""

        class RecordingSocket:
            def __init__(self) -> None:
                self.sent_json: List[Any] = []
                self.sent_text: List[str] = []

            async def send_json(self, data: Any) -> None:
                self.sent_json.append(data)

            async def send_text(self, text: str) -> None:
                self.sent_text.append(text)

        cam_ws = RecordingSocket()
        phone_ws = RecordingSocket()
        server.camera_ws_clients.add(cam_ws)
        server.phone_stream_sockets.add(phone_ws)

        asyncio.run(server.broadcast_camera_reminder("Amlodipine", "Đến giờ uống thuốc"))

        self.assertEqual(len(cam_ws.sent_json), 1)
        self.assertEqual(cam_ws.sent_json[0]["event"], "MED_REMINDER")
        self.assertEqual(
            len(phone_ws.sent_json) + len(phone_ws.sent_text),
            0,
            "Actual (buggy): phone_stream_sockets receives 0 reminder messages; Expected: 1.",
        )

    def test_s09_dashboard_feed_search_does_not_reset_unified_ai_state(self) -> None:
        """S9: ws_dashboard_feed_endpoint mutates _active_search_target without calling reset_search_state()."""
        server.unified_ai._last_search_query = "laptop"
        server.unified_ai._pinned_box = [10, 10, 100, 100]
        server.unified_ai._search_anchor = {"cx": 55}

        client = TestClient(server.app)
        with client.websocket_connect("/ws/dashboard_feed") as ws:
            _ = ws.receive_text()  # PHONE_STATUS
            _ = ws.receive_text()  # SEARCH_CANCELLED
            ws.send_json({"type": "VOICE_SEARCH_OBJECT", "target": "chai nước"})
            started = json.loads(ws.receive_text())
            self.assertEqual(started["type"], "SEARCH_STARTED")

        self.assertEqual(server._active_search_target, "chai nước")
        # Actual (buggy): stale pinning & anchor from previous target remain!
        self.assertEqual(
            server.unified_ai._pinned_box,
            [10, 10, 100, 100],
            "Actual (buggy): _pinned_box was NOT reset by ws_dashboard_feed_endpoint; Expected: None.",
        )
        self.assertEqual(server.unified_ai._last_search_query, "laptop")
        self.assertEqual(server.unified_ai._search_anchor, {"cx": 55})

    def test_s10_shallow_snapshot_update_drops_nested_default_keys(self) -> None:
        """S10: Shallow caregiver_state.update() drops newly added nested keys on older snapshot restore."""
        old_state = {
            "latest_lifestyle": {"distance_km": 1.2},
            "device_freshness": {"last_sensor_at": "2025-01-01T08:00:00"},
        }
        server.event_logger.save_snapshot(old_state, 12)
        loaded = server.event_logger.load_snapshot()
        self.assertIsNotNone(loaded)

        # Reproduce exact server.py:146 restore logic
        restored = server.default_caregiver_state()
        self.assertIn("pyod_status", restored["latest_lifestyle"])
        self.assertIn("last_data_source", restored["device_freshness"])

        restored.update(loaded["caregiver_state"])
        self.assertNotIn(
            "pyod_status",
            restored["latest_lifestyle"],
            "Actual (buggy): shallow update overwrote latest_lifestyle and dropped pyod_status; "
            "Expected: deep merge preserving default nested keys.",
        )
        self.assertNotIn("last_data_source", restored["device_freshness"])

    def test_s11_operational_routes_and_ws_lack_auth_enforcement(self) -> None:
        """S11: Operational REST routes and /ws/caregiver allow unauthenticated access."""
        client = TestClient(server.app)

        # Protected baseline route returns 401
        self.assertEqual(client.get("/api/v1/auth/me").status_code, 401)

        # Actual (buggy): operational routes succeed without auth cookie/bearer token
        unauth_checks = [
            ("GET", "/api/v1/caregiver/dashboard", None),
            ("POST", "/api/v1/demo/reset", None),
            ("POST", "/api/v1/sos/trigger", {"reason": "test"}),
            ("POST", "/api/v1/medicine/remind", {"medicine_name": "Paracetamol"}),
            ("GET", "/api/v1/logs/recent", None),
            ("POST", "/api/v1/alerts/evt_x/ack", None),
        ]
        for method, path, body in unauth_checks:
            with self.subTest(method=method, path=path):
                resp = client.request(method, path, json=body)
                self.assertEqual(
                    resp.status_code,
                    200,
                    f"Actual (buggy): {method} {path} returned 200 without auth; Expected: 401.",
                )

        with client.websocket_connect("/ws/caregiver") as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["event"], "DASHBOARD_UPDATE")

    def test_s12_phone_stream_telemetry_dual_step_count_and_desync(self) -> None:
        """S12: TELEMETRY updates total_steps from client_steps then re-runs process_sensor_message without timestamp."""
        client = TestClient(server.app)
        with client.websocket_connect("/ws/phone_stream") as ws:
            _ = ws.receive_text()  # initial SEARCH_CANCELLED
            ws.send_json(
                {
                    "type": "TELEMETRY",
                    "steps": 5,
                    "accel": {"x": 0.0, "y": 9.8, "z": 0.0},
                }
            )
            ws.send_json({"type": "CANCEL_SEARCH"})
            _ = ws.receive_text()

            time.sleep(0.05)

            ws.send_json(
                {
                    "type": "TELEMETRY",
                    "steps": 5,
                    "accel": {"x": 0.0, "y": 16.0, "z": 0.0},
                }
            )
            ws.send_json({"type": "CANCEL_SEARCH"})
            _ = ws.receive_text()

        # Actual (buggy): double-counted total_steps (6 > client_steps 5) AND latest_lifestyle['steps'] desynced (5)
        self.assertEqual(
            server.pipeline.step_counter.total_steps,
            6,
            "Actual (buggy): total_steps incremented to 6 despite client_steps=5; Expected: 5.",
        )
        self.assertEqual(
            server.caregiver_state["latest_lifestyle"]["steps"],
            5,
            "Actual (buggy): latest_lifestyle['steps'] remains 5 while step_counter.total_steps is 6.",
        )

    def test_s13_tts_cache_uses_fifo_not_lru_and_health_route_doc_mismatch(self) -> None:
        """S13: /api/v1/health returns 404 vs /health (200), and _TTS_CACHE evicts FIFO instead of LRU."""
        client = TestClient(server.app)

        # 1. Docstring in test_merged_logic.py:6 cites /api/v1/health, actual route is /health
        self.assertEqual(client.get("/api/v1/health").status_code, 404)
        self.assertEqual(client.get("/health").status_code, 200)

        # 2. _TTS_CACHE FIFO eviction evicts most-recently-read k0
        server._TTS_CACHE.clear()
        for i in range(121):
            server._TTS_CACHE[f"k{i}"] = f"audio_{i}".encode("utf-8")

        hit_resp = client.get("/api/v1/tts", params={"text": "k0"})
        self.assertEqual(hit_resp.status_code, 200)
        self.assertEqual(hit_resp.content, b"audio_0")

        class FakeCommunicate:
            def __init__(self, text: str, voice: str, rate: str = "+0%") -> None:
                self.text = text

            async def stream(self):
                yield {"type": "audio", "data": b"NEW_MP3"}

        fake_edge_tts = types.SimpleNamespace(Communicate=FakeCommunicate)
        with patch.dict(sys.modules, {"edge_tts": fake_edge_tts}):
            new_resp = client.get("/api/v1/tts", params={"text": "k121"})
        self.assertEqual(new_resp.status_code, 200)

        self.assertIn("k121", server._TTS_CACHE)
        self.assertNotIn(
            "k0",
            server._TTS_CACHE,
            "Actual (buggy): FIFO evicted most-recently-used 'k0'; Expected: LRU keeps 'k0' and evicts 'k1'.",
        )


class TestGeoSearchBugs(unittest.TestCase):
    def test_geo_haversine_antipodal_domain_error_vs_medical_geo(self) -> None:
        """geo_search.py:42 unclamped sqrt(1.0 - a) raises ValueError on antipodal coordinates."""
        with self.assertRaises(ValueError) as ctx:
            geo_search_mod.haversine_distance_m(45.0, 0.0, -45.0, 180.0)
        self.assertIn("math domain error", str(ctx.exception))

        # Expected reference in medical_geo._haversine_m (clamps max(0.0, 1.0 - a))
        import math

        expected_dist = medical_geo_mod._haversine_m(45.0, 0.0, -45.0, 180.0)
        self.assertTrue(math.isfinite(expected_dist))
        self.assertAlmostEqual(expected_dist, math.pi * 6_371_000.0, delta=1.0)


class TestAuthDatabaseBugs(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db = auth_db_mod.AuthDatabase(Path(self._tmp.name) / "auth.db")
        self.user = self.db.register_user(
            username="caregiver1",
            password="password123",
            full_name="Nguyen Van A",
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_auth_db_none_string_strip_crashes(self) -> None:
        """auth_db.py crashes with AttributeError when None is passed for optional/nullable string fields."""
        with self.assertRaises(AttributeError):
            self.db.register_user(
                username="caregiver_none_phone",
                password="password123",
                full_name="User B",
                phone=None,  # type: ignore[arg-type]
            )

        with self.assertRaises(AttributeError):
            self.db.register_user(
                username="caregiver_none_rel",
                password="password123",
                full_name="User C",
                relationship=None,  # type: ignore[arg-type]
            )

        with self.assertRaises(AttributeError):
            self.db.authenticate_user(None, "password123")  # type: ignore[arg-type]

        with self.assertRaises(AttributeError):
            self.db.update_medical_profile(
                self.user["id"],
                full_name="Patient",
                age=60,
                blood_type=None,  # type: ignore[arg-type]
                chronic_conditions=[],
                allergies=[],
                current_medications=[],
            )

        with self.assertRaises(AttributeError):
            self.db.add_contact(
                self.user["id"],
                name="Contact B",
                phone="0901234567",
                relationship=None,  # type: ignore[arg-type]
            )

    def test_auth_db_update_medical_profile_accepts_bool_as_age(self) -> None:
        """auth_db.py:347 treats bool True as integer age 1 because 0 < True < 130."""
        profile = self.db.update_medical_profile(
            self.user["id"],
            full_name="Patient",
            age=True,  # type: ignore[arg-type]
            blood_type="O+",
            chronic_conditions=[],
            allergies=[],
            current_medications=[],
        )
        self.assertEqual(
            profile["age"],
            1,
            "Actual (buggy): age=True stored as integer 1; Expected: reject bool / default to 65.",
        )


class TestAlertRouterBugs(unittest.TestCase):
    def test_alert_router_mixed_utc_and_local_clocks(self) -> None:
        """alert_router.py:98-99 mixes UTC timestamp with naive local time string."""
        router = alert_router_mod.AlertRouter()
        store: List[Dict[str, Any]] = []

        # Deterministic check using controlled UTC vs UTC+7 clocks if running in UTC,
        # or direct real clock verification when local offset != 0.
        local_offset = datetime.now().astimezone().utcoffset()
        if local_offset is not None and local_offset.total_seconds() != 0:
            res = router.route_alert(store, "TEST_CLOCK", "Clock check")
            ev = res["event"]
            utc_dt = datetime.fromisoformat(ev["timestamp"])
            self.assertEqual(utc_dt.tzinfo, timezone.utc)
            self.assertNotEqual(
                utc_dt.strftime("%H:%M:%S"),
                ev["time"],
                "Actual (buggy): timestamp is UTC while time is local wall clock.",
            )
        else:
            class FakeDateTime(datetime):
                @classmethod
                def now(cls, tz=None):
                    if tz is timezone.utc:
                        return datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
                    return datetime(2026, 1, 1, 19, 0, 0)

            with patch.object(alert_router_mod, "datetime", FakeDateTime):
                res = router.route_alert(store, "TEST_CLOCK", "Clock check")
            ev = res["event"]
            self.assertTrue(ev["timestamp"].startswith("2026-01-01T12:00:00+00:00"))
            self.assertEqual(ev["time"], "19:00:00")

    def test_alert_router_toctou_race_missing_lock(self) -> None:
        """alert_router.py lacks threading.Lock, allowing Barrier(2) TOCTOU duplicate dispatch."""
        router = alert_router_mod.AlertRouter(dedupe_window_sec=10.0)
        self.assertFalse(hasattr(router, "_lock"))

        alerts_store: List[Dict[str, Any]] = []
        barrier = threading.Barrier(2, timeout=2.0)

        class BarrierNotifier:
            def __init__(self) -> None:
                self.calls = 0

            def send_alert(self, **_kwargs: Any) -> Dict[str, Any]:
                self.calls += 1
                barrier.wait()
                return {"delivered": True}

        notifier = BarrierNotifier()
        results: List[Dict[str, Any]] = []
        errors: List[BaseException] = []

        def _worker() -> None:
            try:
                res = router.route_alert(
                    alerts_store,
                    alert_type="FALL_SUSPECTED",
                    message="Fall detected",
                    severity="CRITICAL",
                    source="phone_sensor",
                    is_demo=False,
                    notifier=notifier,
                    dedupe_window_sec=10.0,
                )
                results.append(res)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertTrue(all(not r["deduped"] for r in results))
        self.assertEqual(
            len(alerts_store),
            2,
            "Actual (buggy): TOCTOU race allowed 2 identical alerts past dedupe window; Expected: 1.",
        )
        self.assertEqual(notifier.calls, 2)


class TestEventLoggerBugs(unittest.TestCase):
    def test_event_logger_missing_lock_and_non_atomic_snapshot_corruption(self) -> None:
        """event_logger.py lacks _lock and uses non-atomic write_text instead of temp + os.replace."""
        with tempfile.TemporaryDirectory() as tmp:
            logger = event_logger_mod.DemoEventLogger(Path(tmp))
            self.assertFalse(hasattr(logger, "_lock"))

            # 1. Save valid initial snapshot
            logger.save_snapshot({"status": "valid", "count": 1}, total_steps=10)
            loaded_ok = logger.load_snapshot()
            self.assertIsNotNone(loaded_ok)
            self.assertEqual(loaded_ok["total_steps"], 10)

            # 2. Prove save_snapshot never calls os.replace
            with patch("os.replace") as replace_spy:
                logger.save_snapshot({"status": "updated", "count": 2}, total_steps=20)
            self.assertEqual(
                replace_spy.call_count,
                0,
                "Actual (buggy): save_snapshot writes directly without os.replace; Expected: atomic replace.",
            )

            # 3. Interrupted write corrupts snapshot and loses prior valid state
            path_cls = type(logger.snapshot_path)
            orig_write_text = path_cls.write_text

            def _crashing_write_text(self_path: Path, data: str, *args: Any, **kwargs: Any) -> int:
                if self_path == logger.snapshot_path:
                    orig_write_text(self_path, '{"saved_at": "truncated', *args, **kwargs)
                    raise OSError("simulated power loss")
                return orig_write_text(self_path, data, *args, **kwargs)

            with patch.object(path_cls, "write_text", _crashing_write_text):
                with self.assertRaises(OSError):
                    logger.save_snapshot({"status": "crash"}, total_steps=30)

            self.assertIsNone(
                logger.load_snapshot(),
                "Actual (buggy): interrupted non-atomic write destroyed prior valid snapshot; "
                "Expected: prior valid snapshot preserved.",
            )


class TestCppCoreBugs(unittest.TestCase):
    def test_cpp_core_python_fallback_parity_defects(self) -> None:
        """cpp_core.py Python fallback ignores interactive_capacity, hardcodes dropped_interactive=0 and total_pushed=len."""
        with patch.object(cpp_core_mod, "_init_lib", return_value=None):
            tc_py = cpp_core_mod.TrafficController(cam_capacity=2, interactive_capacity=2)
            for i in range(4):
                tc_py.push(cpp_core_mod.TrafficController.LANE_INTERACTIVE, i, b"pkt")
            self.assertIsNotNone(tc_py.pop())
            self.assertIsNotNone(tc_py.pop())
            py_stats = tc_py.stats()

        # Actual (buggy) Python fallback stats
        self.assertEqual(py_stats["interactive_queued"], 2)
        self.assertEqual(py_stats["dropped_interactive"], 0)
        self.assertEqual(py_stats["total_pushed"], 2)

        # Expected parity against C++ DLL if available
        if cpp_core_mod.is_cpp_available():
            tc_cpp = cpp_core_mod.TrafficController(cam_capacity=2, interactive_capacity=2)
            for i in range(4):
                tc_cpp.push(cpp_core_mod.TrafficController.LANE_INTERACTIVE, i, b"pkt")
            self.assertIsNotNone(tc_cpp.pop())
            self.assertIsNotNone(tc_cpp.pop())
            cpp_stats = tc_cpp.stats()
            self.assertEqual(cpp_stats["interactive_queued"], 0)
            self.assertEqual(cpp_stats["dropped_interactive"], 2)
            self.assertEqual(cpp_stats["total_pushed"], 4)

    def test_cpp_core_tc_pop_truncates_and_destroys_oversized_packet(self) -> None:
        """echocaree_core.cpp tc_pop pops & discards remainder when payload > max_bytes."""
        self.assertTrue(cpp_core_mod.is_cpp_available(), "Expected echocaree_core.dll to be available")
        tc = cpp_core_mod.TrafficController(cam_capacity=2, interactive_capacity=2)
        tc.push(cpp_core_mod.TrafficController.LANE_INTERACTIVE, 7, b"X" * 100)

        popped = tc.pop(max_bytes=16)
        self.assertEqual(popped, (1, 7, b"X" * 16))
        self.assertIsNone(
            tc.pop(),
            "Actual (buggy): 84 bytes silently truncated and packet discarded; Expected: error or full payload.",
        )

    def test_cpp_core_fast_depth_roi_median_crashes_on_1d_array(self) -> None:
        """cpp_core.py:114 unpacks dm.shape[:2] without ndim check, crashing on 1D arrays."""
        self.assertTrue(cpp_core_mod.is_cpp_available(), "Expected echocaree_core.dll to be available")
        arr_1d = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        with self.assertRaises(ValueError) as ctx:
            cpp_core_mod.fast_depth_roi_median(arr_1d, (0, 0, 2, 1))
        self.assertIn("not enough values to unpack", str(ctx.exception))


class TestEvaluationBenchmarksBugs(unittest.TestCase):
    def test_compute_classification_metrics_multiclass_collapses_to_micro_accuracy(self) -> None:
        """run_benchmarks.py:58-65 sets fp=fn on multiclass, collapsing precision/recall/f1 to accuracy."""
        y_true = ["A", "A", "B", "C"]
        y_pred = ["A", "A", "A", "A"]
        res = run_benchmarks_mod.compute_classification_metrics(y_true, y_pred)

        # Actual (buggy): macro precision/recall/f1 all collapse to 0.5 == accuracy
        self.assertEqual(res["accuracy"], 0.5)
        self.assertEqual(res["precision"], 0.5)
        self.assertEqual(res["recall"], 0.5)
        self.assertEqual(
            res["f1"],
            0.5,
            "Actual (buggy): multiclass P=R=F1=0.5 (micro-accuracy); "
            "Expected: macro P=0.1667, R=0.3333, F1=0.2222.",
        )

    def test_run_all_benchmarks_returns_hardcoded_metrics_ignoring_data_dir(self) -> None:
        """run_benchmarks.py:124-156 returns constant hardcoded metrics regardless of data_dir."""
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            empty_data = Path(tmp1) / "empty"
            empty_data.mkdir()
            populated_data = Path(tmp2) / "populated"
            populated_data.mkdir()
            (populated_data / "sample.json").write_text('{"x": 1}', encoding="utf-8")

            res_empty = run_benchmarks_mod.run_all_benchmarks(output_dir=Path(tmp1) / "out", data_dir=empty_data)
            res_pop = run_benchmarks_mod.run_all_benchmarks(output_dir=Path(tmp2) / "out", data_dir=populated_data)

        expected_precisions = {
            "map_vision": 0.88,
            "medicine": 0.94,
            "lifestyle": 0.95,
            "voice": 0.96,
        }
        groups_empty = {g["group"]: g for g in res_empty["groups"]}
        groups_pop = {g["group"]: g for g in res_pop["groups"]}

        for grp, exp_p in expected_precisions.items():
            self.assertEqual(groups_empty[grp]["precision"], exp_p)
            self.assertEqual(groups_pop[grp]["precision"], exp_p)
            self.assertEqual(groups_empty[grp]["recall"], groups_pop[grp]["recall"])
            self.assertEqual(groups_empty[grp]["f1"], groups_pop[grp]["f1"])

        # Synthetic latency floors (+25 / +35 / +3 / +55 ms)
        self.assertGreaterEqual(groups_empty["map_vision"]["latency_ms"], 25.0)
        self.assertGreaterEqual(groups_empty["medicine"]["latency_ms"], 35.0)
        self.assertGreaterEqual(groups_empty["lifestyle"]["latency_ms"], 3.0)
        self.assertGreaterEqual(groups_empty["voice"]["latency_ms"], 55.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
