"""Opaque-box E2E Tier 3 (15 pairwise) & Tier 4 (7 real-world Vietnamese journeys).

22 tests total:
- Tier 3 (`T3-1`..`T3-15`): Cross-feature pairwise combinatorial scenarios.
- Tier 4 (`T4-1`..`T4-7`): End-to-end Vietnamese visually-impaired user journeys.
"""

from __future__ import annotations

import importlib
import json
import math
import tempfile
import time
import unittest
from datetime import date
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from tests_e2e import CONFIGS_DIR, LOGS_DIR, MODELS_DIR, REPO_ROOT, TRAIN_DATA_DIR, ensure_code_on_path
from tests_e2e.harness import (
    LiveServerContext,
    MockWebhookServer,
    backup_and_restore_logs,
    env_var_context,
    make_composite_person_frame,
    make_fall_stream,
    make_synthetic_bgr_frame,
    make_synthetic_jpeg_bytes,
    make_synthetic_vnd_note,
    make_walking_stream,
    next_sensor_ts_base,
)
from tests_e2e.test_e2e_map_vision import _call_haptic, _is_haptic_active, _load_haptic_callable
from tests_e2e.test_e2e_medicine_vnd import _extract_denom, _get_vnd_image, _load_vnd_api
from tests_e2e.test_e2e_voice_sos_eval import (
    _call_eval_runner,
    _extract_group_rows,
    _get_unused_localhost_url,
    _load_evaluation_module,
)

ensure_code_on_path()

from lifestyle_tracker.activity_monitor import LifestyleMonitor
from lifestyle_tracker.step_counter import PhoneSensorStepCounter
from main_pipeline import BlindAssistPipeline
from map_vision.depth_estimator import MetricDepthEstimator
from map_vision.drift_detector import MapDriftDetector
from map_vision.localizer import IndoorLandmarkLocalizer
from medicine_ocr.medicine_checker import MedicineSafetyChecker
from sos_engine.notifier import CaregiverNotifier
from sos_engine.smart_sos import SmartSOSEngine
from voice_io.stt_engine import VoiceSTTEngine
from voice_io.tts_engine import VoiceTTSEngine

MEDICAL_PROFILE = CONFIGS_DIR / "medical_profile_sample.json"
INDOOR_MAP = CONFIGS_DIR / "indoor_map_sample.json"


class _SharedLiveServerMixin(unittest.TestCase):
    _logs_cm: Any = None
    webhook: MockWebhookServer
    server: LiveServerContext

    @classmethod
    def setUpClass(cls):
        cls._logs_cm = backup_and_restore_logs()
        cls._logs_cm.__enter__()
        cls.webhook = MockWebhookServer(status_code=200)
        cls.webhook.start()
        cls.server = LiveServerContext(
            env_overrides={
                "CAREGIVER_WEBHOOK_URL": cls.webhook.url,
                "SOS_VERIFY_TIMEOUT_SEC": "15",
                "GEMINI_API_KEY": "E2E_SECRET_GEMINI_999",
                "CAREGIVER_PUSH_TOKEN": "E2E_SECRET_PUSH_888",
                "VISION_API_KEY": "E2E_SECRET_VISION_777",
            },
            startup_timeout=60.0,
        )
        cls.server.__enter__()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.server.__exit__(None, None, None)
        finally:
            try:
                cls.webhook.stop()
            finally:
                if cls._logs_cm is not None:
                    cls._logs_cm.__exit__(None, None, None)

    def setUp(self):
        self.webhook.clear()
        self.server.reset_demo()


class TestTier3CrossFeatureInteractions(_SharedLiveServerMixin):
    """Tier 3: 15 Cross-Feature Pairwise Combinatorial E2E Scenarios."""

    def test_t3_01_camera_ws_vision_guidance_pipeline(self):
        frame = make_composite_person_frame(zone="center", width=640, height=480)
        jpeg_bytes = make_synthetic_jpeg_bytes(frame_bgr=frame)
        with self.server.ws_connect("/ws/camera") as ws_cam:
            ws_cam.send(jpeg_bytes)
            msg = json.loads(ws_cam.recv(timeout=20.0))
            self.assertEqual(msg.get("event"), "VISION_GUIDANCE")
            for key in ("objects", "min_distance_m", "haptic_alert", "position", "drift", "voice_prompt", "latency_ms"):
                self.assertIn(key, msg)

    def test_t3_02_sensors_ws_fall_to_sos_and_caregiver_ws(self):
        with self.server.ws_connect("/ws/caregiver") as ws_cg:
            json.loads(ws_cg.recv(timeout=5.0))
            base_ts = next_sensor_ts_base()
            with self.server.ws_connect("/ws/sensors") as ws_sens:
                for sample in make_walking_stream(num_steps=2, start_ts=base_ts, gps=(21.0291, 105.8550)):
                    ws_sens.send(json.dumps(sample))
                    self.assertEqual(json.loads(ws_sens.recv(timeout=5.0))["event"], "STEP_UPDATE")

                saw_sos = False
                for sample in make_fall_stream(start_ts=base_ts + 10.0, impact_ms2=28.5, stillness_sec=0.8, gps=(21.0291, 105.8550)):
                    ws_sens.send(json.dumps(sample))
                    res = json.loads(ws_sens.recv(timeout=5.0))
                    if res["event"] == "SOS_VERIFY":
                        saw_sos = True
                        break
                self.assertTrue(saw_sos, "Expected SOS_VERIFY after walking + 2-phase fall")

            sos_dash = None
            for _ in range(40):
                upd = json.loads(ws_cg.recv(timeout=5.0))
                if upd.get("event") == "DASHBOARD_UPDATE" and (upd["data"].get("sos_state") or {}).get("status") == "VERIFYING":
                    sos_dash = upd["data"]
                    break
            self.assertIsNotNone(sos_dash)
            assert sos_dash is not None
            self.assertEqual(sos_dash["latest_location"], {"lat": 21.0291, "lng": 105.8550})

    def test_t3_03_voice_cancel_vs_sos_escalation_webhook_and_siren(self):
        pipeline = BlindAssistPipeline(str(MEDICAL_PROFILE), str(INDOOR_MAP), self.webhook.url)
        prompt = pipeline.handle_voice_navigation("cứu tôi")
        self.assertIn("Tôi ổn", prompt)
        self.assertEqual((pipeline.sos_engine.get_state() or {}).get("status"), "VERIFYING")

        pipeline.handle_voice_navigation("tôi ổn")
        self.assertIsNone(pipeline.sos_engine.get_state())
        self.assertEqual(len(self.webhook.get_requests()), 0)

        pipeline.handle_fall_or_sos("Té ngã nặng", gps={"lat": 21.0285, "lng": 105.8542}, force_escalate=False)
        esc = pipeline.escalate_if_expired(force=True)
        self.assertEqual(esc["status"], "ESCALATED")
        self.assertIn("Nguyen Van A (Sample)", esc["local_alarm_text"])
        reqs = self.webhook.wait_for_requests(1, timeout=3.0)
        self.assertGreaterEqual(len(reqs), 1)
        self.assertEqual(reqs[0]["json_body"]["alert_type"], "SMART_SOS_ESCALATED")

    def test_t3_04_medicine_3layer_cascade_and_dashboard_logs(self):
        checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=False)
        r_l1 = checker.evaluate_medicine(["Amlodipine 5mg", "HSD: 12/2028"], ocr_confidence=0.95, today=date(2026, 11, 21))
        self.assertEqual(r_l1["source"], "paddle_ocr")
        r_l3_off = checker.evaluate_medicine([], image=make_synthetic_bgr_frame(160, 160), ocr_confidence=0.1)
        self.assertEqual(r_l3_off["status"], "NEEDS_VERIFICATION")

        with self.server.http_client() as client:
            scan = client.post(
                "/api/v1/medicine/scan",
                json={"ocr_lines": ["Penicillin V 500mg", "HSD: 12/2028"], "ocr_confidence": 0.95},
            )
            self.assertEqual(scan.status_code, 200)
            self.assertEqual(scan.json()["status"], "DANGER_ALLERGY")

            dash = client.get("/api/v1/caregiver/dashboard").json()
            self.assertGreaterEqual(len(dash["recent_medicine_logs"]), 1)
            self.assertTrue(any(a["level"] == "danger" for a in dash["recent_alerts"]))

    def test_t3_05_voice_disambiguation_medicine_no_false_sos(self):
        pipeline = BlindAssistPipeline(str(MEDICAL_PROFILE), str(INDOOR_MAP), self.webhook.url)
        intent = pipeline.stt.classify_intent("đọc giúp tôi hộp thuốc")
        self.assertEqual(intent["intent"], "MEDICINE_CHECK")
        pipeline.handle_voice_navigation("đọc giúp tôi hộp thuốc")
        self.assertIsNone(pipeline.sos_engine.get_state())
        med = pipeline.handle_medicine_scan(["Amlodipine 5mg", "HSD: 12/2028"])
        self.assertEqual(med["status"], "SAFE")

    def test_t3_06_lifestyle_pyod_rest_webhook_and_snapshot(self):
        with self.server.http_client() as client:
            norm = client.post(
                "/api/v1/lifestyle/log",
                json={"distance_km": 2.0, "inactive_minutes": 25, "actual_wakeup_time": "06:40", "medication_adherence_rate": 1.0},
            ).json()
            self.assertEqual(norm["severity"], "NORMAL")
            self.assertIn(norm["pyod_status"], {"normal", "anomaly"})

            rem = client.post(
                "/api/v1/lifestyle/log",
                json={"distance_km": 1.8, "inactive_minutes": 25, "actual_wakeup_time": "06:35", "medication_adherence_rate": 0.7},
            ).json()
            self.assertEqual(rem["severity"], "REMINDER")

            anom = client.post(
                "/api/v1/lifestyle/log",
                json={"distance_km": 0.1, "inactive_minutes": 210, "actual_wakeup_time": "09:00", "medication_adherence_rate": 0.4},
            ).json()
            self.assertEqual(anom["severity"], "NEEDS_CHECK")
            self.assertTrue(anom["has_anomaly"])

        reqs = self.webhook.wait_for_requests(1, timeout=3.0)
        self.assertTrue(any((r.get("json_body") or {}).get("alert_type") == "LIFESTYLE_ANOMALY" for r in reqs))
        snap_path = LOGS_DIR / "caregiver_state_snapshot.json"
        self.assertTrue(snap_path.exists())
        snap_data = json.loads(snap_path.read_text(encoding="utf-8"))
        self.assertEqual(snap_data["caregiver_state"]["latest_lifestyle"]["severity"], "NEEDS_CHECK")

    def test_t3_07_sos_timeout_auto_escalation_via_dashboard_poll(self):
        with self.server.http_client() as client:
            trig = client.post("/api/v1/sos/trigger", json={"reason": "Auto escalate test", "lat": 21.03, "lng": 105.85})
            self.assertEqual(trig.status_code, 200)
            timeout_sec = int(trig.json()["timeout_sec"])
            self.assertTrue(15 <= timeout_sec <= 30)

            early = client.post("/api/v1/sos/escalate", json={"force": False}).json()
            self.assertEqual(early["status"], "VERIFYING")

            time.sleep(timeout_sec + 0.8)
            dash = client.get("/api/v1/caregiver/dashboard").json()
            self.assertIsNotNone(dash["sos_state"])
            self.assertEqual(dash["sos_state"]["status"], "ESCALATED")
            self.assertTrue(any(a["level"] == "danger" for a in dash["recent_alerts"]))

    def test_t3_08_vnd_currency_voice_intent_total_and_tts(self):
        stt = VoiceSTTEngine()
        tts = VoiceTTSEngine()
        intent = stt.classify_intent("tờ tiền này bao nhiêu")
        self.assertNotEqual(intent["intent"], "SOS_TRIGGER")

        recognize_fn, total_fn = _load_vnd_api()
        self.assertIsNotNone(total_fn)
        r100 = recognize_fn(_get_vnd_image(100000))
        r50 = recognize_fn(_get_vnd_image(50000))
        self.assertEqual(_extract_denom(r100), 100000)
        self.assertEqual(_extract_denom(r50), 50000)
        tot = total_fn([100000, 50000])
        total_val = tot.get("total_vnd", tot.get("total")) if isinstance(tot, dict) else int(tot)
        self.assertEqual(total_val, 150000)
        spoken = tts.speak(tot["voice_prompt"] if isinstance(tot, dict) and "voice_prompt" in tot else f"Tổng cộng {total_val} đồng")
        self.assertIsInstance(spoken, str)

    def test_t3_09_event_logger_jsonl_snapshot_and_demo_reset(self):
        with self.server.ws_connect("/ws/sensors") as ws_sens:
            ws_sens.send(json.dumps({"ax": 0.0, "ay": 9.81, "az": 0.0, "timestamp": next_sensor_ts_base()}))
            ws_sens.recv(timeout=5.0)

        with self.server.http_client() as client:
            client.post("/api/v1/medicine/scan", json={"ocr_lines": ["Amlodipine 5mg", "HSD: 12/2028"], "ocr_confidence": 0.95})
            client.post("/api/v1/lifestyle/log", json={"distance_km": 1.2, "inactive_minutes": 10, "steps_override": 250})
            logs = client.get("/api/v1/logs/recent?limit=10").json()
            self.assertGreaterEqual(logs["count"], 1)
            snap_path = LOGS_DIR / "caregiver_state_snapshot.json"
            self.assertTrue(snap_path.exists())

            client.post("/api/v1/demo/reset")
            dash = client.get("/api/v1/caregiver/dashboard").json()
            self.assertEqual(dash["step_counter"]["total_steps"], 0)
            self.assertEqual(dash["recent_medicine_logs"], [])
            self.assertFalse(snap_path.exists())

    def test_t3_10_pinhole_calibration_flips_haptic_and_tts_rounding(self):
        haptic_fn = _load_haptic_callable()
        est = MetricDepthEstimator()
        tts = VoiceTTSEngine()
        raw_depth = np.full((120, 120), 1.7, dtype=np.float32)

        uncalibrated = est.estimate_object_distance_m(raw_depth, bbox=(20, 20, 100, 100), pinhole_scale=1.0)
        calibrated = est.estimate_object_distance_m(raw_depth, bbox=(20, 20, 100, 100), pinhole_scale=0.6)
        self.assertGreaterEqual(uncalibrated, 1.5)
        self.assertLess(calibrated, 1.5)
        self.assertEqual(round(calibrated * 2) / 2.0, calibrated)

        self.assertFalse(_is_haptic_active(_call_haptic(haptic_fn, uncalibrated)))
        self.assertTrue(_is_haptic_active(_call_haptic(haptic_fn, calibrated)))
        spoken = tts.speak(f"Chú ý vật cản phía trước cách {calibrated} mét.")
        self.assertIn(str(calibrated), spoken)

    def test_t3_11_env_secret_hygiene_never_leaks_keys(self):
        sentinels = ("E2E_SECRET_GEMINI_999", "E2E_SECRET_PUSH_888", "E2E_SECRET_VISION_777")
        with env_var_context(
            {
                "GEMINI_API_KEY": sentinels[0],
                "CAREGIVER_PUSH_TOKEN": sentinels[1],
                "VISION_API_KEY": sentinels[2],
                "VISION_API_URL": self.webhook.url,
                "VISION_FALLBACK_ENABLED": "true",
            }
        ):
            chk = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
            res = chk.evaluate_medicine([], image=make_synthetic_bgr_frame(160, 160), ocr_confidence=0.1)
            notifier = CaregiverNotifier(self.webhook.url)
            alert_payload = notifier.send_alert("TEST_ALERT", "Kiểm tra bảo mật")
            combined = json.dumps({"res": res, "alert": alert_payload}, ensure_ascii=False)
            for s in sentinels:
                self.assertNotIn(s, combined)

        with self.server.http_client() as client:
            for ep in ("/health", "/api/v1/caregiver/dashboard", "/api/v1/logs/recent?limit=20"):
                txt = client.get(ep).text
                for s in sentinels:
                    self.assertNotIn(s, txt)

        env_ex = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        for s in sentinels:
            self.assertNotIn(s, env_ex)

    def test_t3_12_pipeline_voice_nav_localizer_and_map_drift(self):
        pipeline = BlindAssistPipeline(str(MEDICAL_PROFILE), str(INDOOR_MAP), self.webhook.url)
        spoken = pipeline.handle_voice_navigation(
            "Tìm đường ra cửa",
            observations=[
                {"label": "door", "distance_m": 2.5, "angle_deg": 0.0},
                {"label": "sofa", "distance_m": 1.803, "angle_deg": 0.0},
                {"label": "chair", "offset_m": 0.7, "position_m": [4.2, 3.0]},
            ],
        )
        self.assertIn("chair", spoken)
        self.assertIn("m,", spoken)

    def test_t3_13_medicine_remind_rest_broadcasts_caregiver_ws(self):
        with self.server.ws_connect("/ws/caregiver") as ws_cg:
            json.loads(ws_cg.recv(timeout=5.0))
            with self.server.http_client() as client:
                resp = client.post("/api/v1/medicine/remind", json={"medicine_name": "Amlodipine 5mg"})
                self.assertEqual(resp.status_code, 200)
                self.assertEqual(resp.json()["status"], "sent")
            upd = json.loads(ws_cg.recv(timeout=5.0))
            self.assertEqual(upd["event"], "DASHBOARD_UPDATE")
            self.assertTrue(
                any(
                    a["level"] == "safe" and "Amlodipine 5mg" in a["message"]
                    for a in upd["data"]["recent_alerts"]
                )
            )

    def test_t3_14_step_counter_mixed_batch_feeds_lifestyle_goal_pct(self):
        counter = PhoneSensorStepCounter()
        batch = (
            make_walking_stream(num_steps=3, unit="g", start_ts=0.0)
            + make_walking_stream(num_steps=3, unit="m/s2", start_ts=5.0)
            + [{"ax": float("nan"), "ay": 9.8, "az": 0.0}, {"ax": True, "ay": 9.8, "az": 0.0}]
        )
        step_res = counter.process_batch(batch)
        self.assertEqual(step_res["rejected_samples"], 2)
        self.assertGreater(step_res["distance_km"], 0.0)

        mon = LifestyleMonitor({"daily_distance_goal_km": 2.0})
        life_res = mon.evaluate_daily_activity(
            distance_km=step_res["distance_km"],
            minutes_since_last_activity=15,
            actual_wakeup_time="06:40",
        )
        expected_pct = round((step_res["distance_km"] / 2.0) * 100, 1)
        self.assertEqual(life_res["goal_progress_pct"], expected_pct)

    def test_t3_15_evaluation_runner_with_train_data_and_pyod_model(self):
        self.assertTrue((MODELS_DIR / "lifestyle_pyod.pkl").exists(), "Missing models/lifestyle_pyod.pkl")
        mod = _load_evaluation_module()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            summary = _call_eval_runner(mod, out_dir, data_dir=TRAIN_DATA_DIR)
            rows = _extract_group_rows(summary)
            self.assertGreaterEqual(len(rows), 4)
            for row in rows:
                self.assertTrue(math.isfinite(float(row.get("precision", -1))))
                self.assertTrue(math.isfinite(float(row.get("recall", -1))))
                self.assertTrue(math.isfinite(float(row.get("f1_score", row.get("f1", -1)))))
                self.assertGreaterEqual(float(row.get("latency_ms", -1)), 0.0)
            self.assertGreaterEqual(len(list(out_dir.rglob("*"))), 1)


class TestTier4RealWorldJourneys(_SharedLiveServerMixin):
    """Tier 4: 7 Real-World Vietnamese Visually-Impaired User Journeys."""

    def test_t4_01_morning_routine_and_safe_medication(self):
        with self.server.ws_connect("/ws/sensors") as ws_sens:
            for sample in make_walking_stream(
                num_steps=4, unit="m/s2", start_ts=next_sensor_ts_base(), gps=(21.0285, 105.8542)
            ):
                ws_sens.send(json.dumps(sample))
                self.assertEqual(json.loads(ws_sens.recv(timeout=5.0))["event"], "STEP_UPDATE")

        with self.server.http_client() as client:
            med = client.post(
                "/api/v1/medicine/scan",
                json={"ocr_lines": ["Amlodipine 5mg", "HSD: 12/2027"], "ocr_confidence": 0.95},
            ).json()
            self.assertEqual(med["status"], "SAFE")
            self.assertIn("1 vien/ngay sau an sang", med["voice_prompt"])

            life = client.post(
                "/api/v1/lifestyle/log",
                json={"distance_km": 1.2, "inactive_minutes": 20, "actual_wakeup_time": "06:45", "medication_adherence_rate": 1.0},
            ).json()
            self.assertEqual(life["severity"], "NORMAL")

            dash = client.get("/api/v1/caregiver/dashboard").json()
            self.assertFalse(dash["is_demo_data"])
            self.assertGreater(dash["step_counter"]["total_steps"], 0)
            self.assertEqual(dash["latest_location"], {"lat": 21.0285, "lng": 105.8542})
            self.assertEqual(dash["recent_medicine_logs"][-1]["status"], "SAFE")

    def test_t4_02_allergy_expired_and_torn_blister_protection(self):
        with self.server.http_client() as client:
            allergy = client.post(
                "/api/v1/medicine/scan",
                json={"ocr_lines": ["Penicillin V 500mg", "HSD: 12/2028"], "ocr_confidence": 0.96},
            ).json()
            self.assertEqual(allergy["status"], "DANGER_ALLERGY")

            expired = client.post(
                "/api/v1/medicine/scan",
                json={"ocr_lines": ["Amlodipine 5mg", "HSD: 05/2026"], "ocr_confidence": 0.96},
            ).json()
            self.assertEqual(expired["status"], "EXPIRED")

            torn = client.post(
                "/api/v1/medicine/scan",
                json={"ocr_lines": ["Amlodipine 5mg"], "ocr_confidence": 0.96},
            ).json()
            self.assertEqual(torn["status"], "NEEDS_VERIFICATION")
            self.assertNotEqual(torn["status"], "SAFE")

            dash = client.get("/api/v1/caregiver/dashboard").json()
            levels = [a["level"] for a in dash["recent_alerts"]]
            self.assertIn("danger", levels)
            self.assertIn("warn", levels)

    def test_t4_03_grocery_payment_vnd_polymer_notes(self):
        recognize_fn, total_fn = _load_vnd_api()
        self.assertIsNotNone(total_fn)
        picked = []
        for denom in (50000, 20000, 500000):
            res = recognize_fn(_get_vnd_image(denom))
            got = _extract_denom(res)
            self.assertEqual(got, denom, f"Failed VNĐ payment recognition for {denom}: {res}")
            picked.append(got)
        summary = total_fn(picked)
        total_val = summary.get("total_vnd", summary.get("total")) if isinstance(summary, dict) else int(summary)
        self.assertEqual(total_val, 570000)

        blank_res = recognize_fn(make_synthetic_bgr_frame(480, 220, bg_color=(255, 255, 255)))
        self.assertTrue(
            _extract_denom(blank_res) in (None, 0)
            or blank_res.get("needs_rescan") is True
            or blank_res.get("is_verified") is False
        )

    def test_t4_04_indoor_navigation_shifted_chair_haptic_warning(self):
        haptic_fn = _load_haptic_callable()
        stt = VoiceSTTEngine()
        intent = stt.classify_intent("Tìm đường ra cửa")
        self.assertEqual(intent["intent"], "NAVIGATION")

        detector = MapDriftDetector(str(INDOOR_MAP), model_path=str(MODELS_DIR / "efficientdet_lite0.tflite"))
        localizer = IndoorLandmarkLocalizer(str(INDOOR_MAP))
        tts = VoiceTTSEngine()

        drift = detector.check_drift(detected_objects=[{"label": "chair", "offset_m": 0.75, "position_m": [4.25, 3.0]}])
        self.assertTrue(drift["has_drift"])
        pos = localizer.estimate_user_position(
            [
                {"label": "door", "distance_m": 2.5, "angle_deg": 0.0},
                {"label": "sofa", "distance_m": 1.803, "angle_deg": 0.0},
            ]
        )
        self.assertIsNotNone(pos)
        assert pos is not None
        self.assertNotEqual(pos.get("method"), "landmark_vector_average_demo")

        haptic = _call_haptic(haptic_fn, 0.75)
        self.assertTrue(_is_haptic_active(haptic))

        jpeg = make_synthetic_jpeg_bytes(frame_bgr=make_composite_person_frame("center", 640, 480))
        with self.server.ws_connect("/ws/camera") as ws_cam:
            ws_cam.send(jpeg)
            cam_msg = json.loads(ws_cam.recv(timeout=20.0))
            self.assertEqual(cam_msg.get("event"), "VISION_GUIDANCE")

        spoken = tts.speak(f"{drift['message']} Vị trí ({pos['x_m']}m, {pos['y_m']}m).")
        self.assertIn("chair", spoken)

    def test_t4_05_false_jolt_vs_voice_cancel_vs_real_fall_sos(self):
        stt = VoiceSTTEngine()
        base_ts = next_sensor_ts_base()
        with self.server.ws_connect("/ws/sensors") as ws_sens:
            # (A) False jolt followed by normal walking > 2.5s -> NO SOS_VERIFY
            ws_sens.send(json.dumps({"ax": 2.0, "ay": 26.5, "az": 1.0, "timestamp": base_ts + 1.0}))
            self.assertEqual(json.loads(ws_sens.recv(timeout=5.0))["event"], "STEP_UPDATE")
            ws_sens.send(json.dumps({"ax": 0.5, "ay": 13.2, "az": 0.5, "timestamp": base_ts + 1.4}))
            self.assertEqual(json.loads(ws_sens.recv(timeout=5.0))["event"], "STEP_UPDATE")
            ws_sens.send(json.dumps({"ax": 0.2, "ay": 12.0, "az": 0.2, "timestamp": base_ts + 4.0}))
            self.assertEqual(json.loads(ws_sens.recv(timeout=5.0))["event"], "STEP_UPDATE")

        # (B) Trigger SOS_VERIFY then voice cancel "tôi ổn" -> 0 webhooks
        with self.server.http_client() as client:
            client.post("/api/v1/sos/trigger", json={"reason": "Vấp nhẹ", "lat": 21.0285, "lng": 105.8542})
            self.assertEqual(stt.classify_intent("tôi ổn")["intent"], "SOS_CANCEL")
            c_res = client.post("/api/v1/sos/cancel").json()
            self.assertEqual(c_res["status"], "CANCELLED")
        self.assertEqual(len(self.webhook.get_requests()), 0)

        # (C) Real fall over /ws/sensors -> SOS_VERIFY -> escalate -> webhook + medical summary
        with self.server.ws_connect("/ws/sensors") as ws_sens:
            saw_sos = False
            for sample in make_fall_stream(start_ts=base_ts + 10.0, impact_ms2=28.5, stillness_sec=0.8, gps=(21.0291, 105.8550)):
                ws_sens.send(json.dumps(sample))
                if json.loads(ws_sens.recv(timeout=5.0))["event"] == "SOS_VERIFY":
                    saw_sos = True
                    break
            self.assertTrue(saw_sos)

        with self.server.http_client() as client:
            esc = client.post("/api/v1/sos/escalate", json={"force": True}).json()
            self.assertEqual(esc["status"], "ESCALATED")
            for tok in ("Nguyen Van A (Sample)", "O+", "Penicillin"):
                self.assertIn(tok, esc["local_alarm_text"])
        reqs = self.webhook.wait_for_requests(1, timeout=3.0)
        self.assertTrue(any((r.get("json_body") or {}).get("alert_type") == "SMART_SOS_ESCALATED" for r in reqs))

    def test_t4_06_charging_inactivity_grace_vs_real_unresponsive_pyod(self):
        with self.server.http_client() as client:
            charging = client.post(
                "/api/v1/lifestyle/log",
                json={
                    "distance_km": 1.8,
                    "inactive_minutes": 200,
                    "actual_wakeup_time": "06:35",
                    "is_phone_charging": True,
                    "medication_adherence_rate": 1.0,
                },
            ).json()
            self.assertEqual(charging["severity"], "NORMAL")
            self.assertFalse(charging["has_anomaly"])

            self.webhook.clear()
            unresp = client.post(
                "/api/v1/lifestyle/log",
                json={
                    "distance_km": 0.2,
                    "inactive_minutes": 200,
                    "actual_wakeup_time": "09:50",
                    "is_phone_charging": False,
                    "medication_adherence_rate": 0.5,
                },
            ).json()
            self.assertEqual(unresp["severity"], "NEEDS_CHECK")
            self.assertTrue(unresp["has_anomaly"])
            self.assertIn(unresp["pyod_status"], {"normal", "anomaly"})

        reqs = self.webhook.wait_for_requests(1, timeout=3.0)
        self.assertTrue(any((r.get("json_body") or {}).get("alert_type") == "LIFESTYLE_ANOMALY" for r in reqs))

    def test_t4_07_offline_degraded_and_malformed_input_resilience(self):
        # 1. Offline Layer 3 Vision API -> NEEDS_VERIFICATION
        with env_var_context({"GEMINI_API_KEY": None, "VISION_API_KEY": None, "VISION_FALLBACK_ENABLED": "true"}):
            chk = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
            med = chk.evaluate_medicine([], image=make_synthetic_bgr_frame(160, 160), ocr_confidence=0.1)
            self.assertEqual(med["status"], "NEEDS_VERIFICATION")

        # 2. Dead webhook -> SmartSOSEngine still escalates locally
        profile = json.loads(MEDICAL_PROFILE.read_text(encoding="utf-8"))
        sos = SmartSOSEngine(profile, CaregiverNotifier(_get_unused_localhost_url()))
        sos.start_verification("Mất mạng")
        esc = sos.escalate_sos(force=True)
        self.assertEqual(esc["status"], "ESCALATED")

        # 3. Malformed /ws/sensors & /ws/camera -> keep WS open for subsequent valid payloads
        with self.server.ws_connect("/ws/sensors") as ws_sens:
            ws_sens.send("{{bad_json")
            self.assertEqual(json.loads(ws_sens.recv(timeout=5.0))["event"], "INVALID_PAYLOAD")
            ws_sens.send(json.dumps({"ax": float("nan") if False else "NaN", "ay": 9.8, "az": 0.0}))
            self.assertEqual(json.loads(ws_sens.recv(timeout=5.0))["event"], "INVALID_PAYLOAD")
            ws_sens.send(json.dumps({"ax": 0.0, "ay": 9.81, "az": 0.0, "timestamp": next_sensor_ts_base()}))
            self.assertEqual(json.loads(ws_sens.recv(timeout=5.0))["event"], "STEP_UPDATE")

        with self.server.ws_connect("/ws/camera") as ws_cam:
            ws_cam.send(b"corrupt_jpeg_bytes")
            err = json.loads(ws_cam.recv(timeout=10.0))
            self.assertNotEqual(err.get("event"), "VISION_GUIDANCE_DEMO")
            ws_cam.send(make_synthetic_jpeg_bytes(width=320, height=240))
            ok = json.loads(ws_cam.recv(timeout=15.0))
            self.assertEqual(ok.get("event"), "VISION_GUIDANCE")

        # 4. None/empty inputs on core modules -> zero unhandled exceptions
        self.assertEqual(MapDriftDetector(str(INDOOR_MAP)).detect_objects(None), [])
        self.assertIsNotNone(MetricDepthEstimator().predict_depth_map(None))
        self.assertIsNone(IndoorLandmarkLocalizer(str(INDOOR_MAP)).estimate_user_position([]))
        self.assertEqual(VoiceSTTEngine().transcribe_audio(None), "")


if __name__ == "__main__":
    unittest.main()
