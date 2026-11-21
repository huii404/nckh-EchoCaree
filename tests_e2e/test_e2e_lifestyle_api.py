"""Opaque-box E2E tests for Group 3 & Core API (Features #10, #11, #14).

30 tests total:
- Feature #10: Step Counter Noise Filter & 2-Phase Fall Detector (`step_counter.py`) (5 T1 + 5 T2)
- Feature #11: PyOD 30-Day Anomaly Detection (`activity_monitor.py`) (5 T1 + 5 T2)
- Feature #14: FastAPI REST, /ws/caregiver, /ws/sensors, /ws/camera & BlindAssistPipeline (5 T1 + 5 T2)
"""

from __future__ import annotations

import json
import unittest
from typing import Any, Dict

from tests_e2e import CONFIGS_DIR, MODELS_DIR, ensure_code_on_path
from tests_e2e.harness import (
    LiveServerContext,
    MockWebhookServer,
    backup_and_restore_logs,
    make_synthetic_jpeg_bytes,
    make_walking_stream,
    next_sensor_ts_base,
)

ensure_code_on_path()

from lifestyle_tracker.activity_monitor import LifestyleMonitor
from lifestyle_tracker.step_counter import PhoneSensorStepCounter, validate_sensor_payload
from main_pipeline import BlindAssistPipeline

MEDICAL_PROFILE = CONFIGS_DIR / "medical_profile_sample.json"
INDOOR_MAP = CONFIGS_DIR / "indoor_map_sample.json"


class TestFeature10StepCounterAndFallDetector(unittest.TestCase):
    """Feature #10: Step Counter Noise Filter & 2-Phase Fall Detector (5 T1 + 5 T2)."""

    # --- Tier 1 ---
    def test_f10_t1_01_stillness_zero_steps(self):
        counter = PhoneSensorStepCounter()
        last: Dict[str, Any] = {}
        for i in range(15):
            last = counter.process_sample(0.0, 9.81, 0.0, timestamp_sec=i * 0.1)
        self.assertEqual(last["total_steps"], 0)
        self.assertEqual(last["distance_km"], 0.0)
        self.assertEqual(last["activity_state"], "STILL")
        self.assertFalse(last["fall_suspected"])

    def test_f10_t1_02_walking_cycle_counts_steps_and_distance(self):
        counter = PhoneSensorStepCounter()
        stream = make_walking_stream(num_steps=5, unit="m/s2", start_ts=0.0)
        res = counter.process_batch(stream)
        self.assertGreaterEqual(res["total_steps"], 4)
        expected_dist = round((res["total_steps"] * 0.65) / 1000.0, 3)
        self.assertEqual(res["distance_km"], expected_dist)
        self.assertEqual(res["activity_state"], "WALKING")
        self.assertFalse(res["fall_suspected"])

    def test_f10_t1_03_unit_g_auto_scales_to_ms2(self):
        counter = PhoneSensorStepCounter()
        stream = make_walking_stream(num_steps=4, unit="g", start_ts=0.0)
        res = counter.process_batch(stream)
        self.assertGreaterEqual(res["total_steps"], 3)
        self.assertGreater(res["magnitude_ms2"], 8.0)

    def test_f10_t1_04_true_two_phase_fall_triggers_fall_suspected(self):
        counter = PhoneSensorStepCounter(fall_stillness_window_sec=0.60)
        s1 = counter.process_sample(3.0, 28.5, 2.0, timestamp_sec=1.0)
        self.assertFalse(s1["fall_suspected"])
        self.assertEqual(s1["activity_state"], "IMPACT_CANDIDATE")

        s2 = counter.process_sample(0.05, 9.80, 0.05, timestamp_sec=1.3)
        self.assertFalse(s2["fall_suspected"])

        s3 = counter.process_sample(0.05, 9.80, 0.05, timestamp_sec=1.7)
        self.assertTrue(s3["fall_suspected"])
        self.assertEqual(s3["activity_state"], "FALL_SUSPECTED")

    def test_f10_t1_05_process_batch_mixed_valid_and_invalid(self):
        counter = PhoneSensorStepCounter()
        valid = make_walking_stream(num_steps=3, unit="m/s2", start_ts=0.0)
        invalid = [
            {"ax": float("nan"), "ay": 9.8, "az": 0.0},
            {"ax": 0.0, "ay": 9.8},
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "lat": 21.0, "lng": 200.0},
        ]
        res = counter.process_batch(valid + invalid)
        self.assertEqual(res["rejected_samples"], 3)
        self.assertGreaterEqual(res["total_steps"], 2)
        self.assertFalse(res["fall_suspected"])

    # --- Tier 2 ---
    def test_f10_t2_01_step_debounce_0_30s_prevents_double_count(self):
        counter = PhoneSensorStepCounter(min_step_interval_sec=0.30, unit="g", ema_alpha=1.0)
        r1 = counter.process_sample(0.0, 1.3, 0.0, timestamp_sec=1.0)
        counter.process_sample(0.0, 0.9, 0.0, timestamp_sec=1.05)
        r3 = counter.process_sample(0.0, 1.3, 0.0, timestamp_sec=1.15)
        counter.process_sample(0.0, 0.9, 0.0, timestamp_sec=1.20)
        r5 = counter.process_sample(0.0, 1.3, 0.0, timestamp_sec=1.45)
        self.assertTrue(r1["step_detected"])
        self.assertFalse(r3["step_detected"])
        self.assertTrue(r5["step_detected"])
        self.assertEqual(counter.total_steps, 2)

    def test_f10_t2_02_single_impact_spike_then_walking_clears_after_2_5s(self):
        counter = PhoneSensorStepCounter(fall_stillness_window_sec=0.60)
        r1 = counter.process_sample(2.0, 27.0, 1.0, timestamp_sec=1.0)
        self.assertFalse(r1["fall_suspected"])
        r2 = counter.process_sample(0.5, 13.2, 0.5, timestamp_sec=1.2)
        self.assertFalse(r2["fall_suspected"])
        r3 = counter.process_sample(0.2, 12.0, 0.2, timestamp_sec=3.8)
        self.assertFalse(r3["fall_suspected"])
        self.assertNotEqual(r3["activity_state"], "FALL_SUSPECTED")

    def test_f10_t2_03_post_impact_stillness_insufficient_time_or_samples(self):
        counter = PhoneSensorStepCounter(fall_stillness_window_sec=0.60)
        counter.process_sample(0.0, 27.0, 0.0, timestamp_sec=1.0)
        r2 = counter.process_sample(0.0, 9.8, 0.0, timestamp_sec=1.3)
        self.assertFalse(r2["fall_suspected"])
        self.assertEqual(r2["activity_state"], "IMPACT_CANDIDATE")

    def test_f10_t2_04_validate_sensor_payload_rejects_bad_types_and_values(self):
        bad_payloads = [
            {"ax": float("nan"), "ay": 9.8, "az": 0.0},
            {"ax": 0.0, "ay": float("inf"), "az": 0.0},
            {"ax": 0.0, "ay": float("-inf"), "az": 0.0},
            {"ax": True, "ay": 9.8, "az": 0.0},
            {"ax": None, "ay": 9.8, "az": 0.0},
            {"ax": "abc", "ay": 9.8, "az": 0.0},
            [],
            {"ax": 0.0, "ay": 9.8},
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "unit": "km/h"},
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "timestamp": -0.1},
        ]
        for payload in bad_payloads:
            clean, err = validate_sensor_payload(payload)
            self.assertIsNone(clean, f"Expected rejection for {payload!r}")
            self.assertIsNotNone(err)

    def test_f10_t2_05_validate_sensor_payload_gps_boundaries(self):
        for bad_gps in (
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "lat": 21.0},
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "lng": 105.0},
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "lat": 90.01, "lng": 105.0},
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "lat": -90.01, "lng": 105.0},
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "lat": 21.0, "lng": 180.01},
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "lat": 21.0, "lng": -180.01},
        ):
            clean, err = validate_sensor_payload(bad_gps)
            self.assertIsNone(clean)
            self.assertIsNotNone(err)

        clean_ok, err_ok = validate_sensor_payload(
            {"ax": "0.2", "ay": 9.81, "az": 0.0, "lat": 90.0, "lng": -180.0}
        )
        self.assertIsNone(err_ok)
        assert clean_ok is not None
        self.assertEqual(clean_ok["gps"], {"lat": 90.0, "lng": -180.0})


class TestFeature11PyODActivityMonitor(unittest.TestCase):
    """Feature #11: PyOD 30-Day Anomaly Detection (5 T1 + 5 T2)."""

    def setUp(self):
        self.baseline = {
            "typical_wakeup_time": "06:30",
            "wakeup_grace_minutes": 45,
            "typical_sleep_time": "22:00",
            "daily_distance_goal_km": 2.0,
            "max_daytime_inactivity_minutes": 180,
        }

    # --- Tier 1 ---
    def test_f11_t1_01_normal_daily_activity(self):
        mon = LifestyleMonitor(self.baseline)
        res = mon.evaluate_daily_activity(
            distance_km=2.0,
            minutes_since_last_activity=30,
            actual_wakeup_time="06:45",
            medication_adherence_rate=1.0,
        )
        self.assertEqual(res["severity"], "NORMAL")
        self.assertFalse(res["has_anomaly"])
        self.assertEqual(res["goal_progress_pct"], 100.0)

    def test_f11_t1_02_low_medication_adherence_reminder_only(self):
        mon = LifestyleMonitor(self.baseline)
        res = mon.evaluate_daily_activity(
            distance_km=1.8,
            minutes_since_last_activity=20,
            actual_wakeup_time="06:30",
            medication_adherence_rate=0.7,
        )
        self.assertEqual(res["severity"], "REMINDER")
        self.assertFalse(res["has_anomaly"])
        self.assertEqual(len(res["reminders"]), 1)

    def test_f11_t1_03_daytime_inactivity_triggers_needs_check(self):
        mon = LifestyleMonitor(self.baseline)
        res = mon.evaluate_daily_activity(
            distance_km=1.0,
            minutes_since_last_activity=185,
            is_daytime=True,
            is_phone_charging=False,
        )
        self.assertEqual(res["severity"], "NEEDS_CHECK")
        self.assertTrue(res["has_anomaly"])
        self.assertGreaterEqual(len(res["alerts"]), 1)

    def test_f11_t1_04_late_wakeup_beyond_grace_triggers_needs_check(self):
        mon = LifestyleMonitor(self.baseline)
        res = mon.evaluate_daily_activity(
            distance_km=1.5,
            minutes_since_last_activity=15,
            actual_wakeup_time="07:30",
        )
        self.assertEqual(res["wakeup_delay_min"], 60)
        self.assertEqual(res["severity"], "NEEDS_CHECK")
        self.assertTrue(res["has_anomaly"])

    def test_f11_t1_05_trained_pyod_model_loaded_from_models_pkl(self):
        pyod_pkl = MODELS_DIR / "lifestyle_pyod.pkl"
        self.assertTrue(pyod_pkl.exists(), f"Expected trained PyOD model at {pyod_pkl}")
        mon = LifestyleMonitor(self.baseline)
        normal = mon.evaluate_daily_activity(
            distance_km=2.1,
            minutes_since_last_activity=25,
            actual_wakeup_time="06:35",
            medication_adherence_rate=1.0,
        )
        self.assertIn(normal["pyod_status"], {"normal", "anomaly"})
        self.assertEqual(normal["pyod_status"], "normal")

        outlier = mon.evaluate_daily_activity(
            distance_km=0.05,
            minutes_since_last_activity=320,
            actual_wakeup_time="11:30",
            medication_adherence_rate=0.1,
        )
        self.assertEqual(outlier["pyod_status"], "anomaly")
        self.assertTrue(outlier["pyod_anomaly"])
        self.assertTrue(outlier["has_anomaly"])

    # --- Tier 2 ---
    def test_f11_t2_01_midnight_wrap_around_wakeup_delay(self):
        mon = LifestyleMonitor(self.baseline)
        early = mon.evaluate_daily_activity(distance_km=1.8, minutes_since_last_activity=20, actual_wakeup_time="05:45")
        self.assertEqual(early["wakeup_delay_min"], -45)
        self.assertFalse(early["has_anomaly"])

        mon_night = LifestyleMonitor({"typical_wakeup_time": "23:50", "wakeup_grace_minutes": 45})
        wrapped = mon_night.evaluate_daily_activity(
            distance_km=1.8, minutes_since_last_activity=20, actual_wakeup_time="00:10"
        )
        self.assertEqual(wrapped["wakeup_delay_min"], 20)
        self.assertFalse(wrapped["has_anomaly"])

    def test_f11_t2_02_phone_charging_adds_60_min_inactivity_grace(self):
        mon = LifestyleMonitor(self.baseline)
        unplugged = mon.evaluate_daily_activity(
            distance_km=1.8,
            minutes_since_last_activity=210,
            is_daytime=True,
            is_phone_charging=False,
        )
        charging = mon.evaluate_daily_activity(
            distance_km=1.8,
            minutes_since_last_activity=210,
            is_daytime=True,
            is_phone_charging=True,
        )
        self.assertEqual(unplugged["severity"], "NEEDS_CHECK")
        self.assertTrue(unplugged["has_anomaly"])
        self.assertEqual(charging["severity"], "NORMAL")
        self.assertFalse(charging["has_anomaly"])

    def test_f11_t2_03_nighttime_inactivity_does_not_alert_on_rule(self):
        mon = LifestyleMonitor(self.baseline)
        res = mon.evaluate_daily_activity(
            distance_km=2.0,
            minutes_since_last_activity=300,
            is_daytime=False,
            is_phone_charging=False,
        )
        self.assertFalse(any("ban ngày" in a.lower() for a in res["alerts"]))

    def test_f11_t2_04_fit_pyod_baseline_min_7_rows_boundary(self):
        mon = LifestyleMonitor(self.baseline)
        six_rows = [[2.0, 5.0, 20.0, 1.0] for _ in range(6)]
        seven_rows = [[2.0 + 0.1 * i, float(i), 20.0 + i, 1.0] for i in range(7)]
        self.assertFalse(mon.fit_pyod_baseline(six_rows))
        self.assertTrue(mon.fit_pyod_baseline(seven_rows))
        res = mon.evaluate_daily_activity(distance_km=2.1, minutes_since_last_activity=22)
        self.assertIn(res["pyod_status"], {"normal", "anomaly"})

    def test_f11_t2_05_exact_rule_thresholds_180_45_0_8(self):
        mon = LifestyleMonitor(self.baseline)
        inact_180 = mon.evaluate_daily_activity(distance_km=2.0, minutes_since_last_activity=180, is_daytime=True)
        inact_179 = mon.evaluate_daily_activity(distance_km=2.0, minutes_since_last_activity=179, is_daytime=True)
        self.assertEqual(inact_180["severity"], "NEEDS_CHECK")
        self.assertFalse(any("ban ngày" in a.lower() for a in inact_179["alerts"]))

        delay_45 = mon.evaluate_daily_activity(distance_km=2.0, minutes_since_last_activity=10, actual_wakeup_time="07:15")
        delay_46 = mon.evaluate_daily_activity(distance_km=2.0, minutes_since_last_activity=10, actual_wakeup_time="07:16")
        self.assertEqual(delay_45["wakeup_delay_min"], 45)
        self.assertFalse(any("trễ" in a.lower() for a in delay_45["alerts"]))
        self.assertEqual(delay_46["wakeup_delay_min"], 46)
        self.assertTrue(any("trễ" in a.lower() for a in delay_46["alerts"]))

        adh_080 = mon.evaluate_daily_activity(distance_km=2.0, minutes_since_last_activity=10, medication_adherence_rate=0.8)
        adh_079 = mon.evaluate_daily_activity(distance_km=2.0, minutes_since_last_activity=10, medication_adherence_rate=0.79)
        self.assertEqual(adh_080["reminders"], [])
        self.assertEqual(len(adh_079["reminders"]), 1)


class TestFeature14FastAPIRESTAndWebSockets(unittest.TestCase):
    """Feature #14: FastAPI REST, /ws/* & BlindAssistPipeline (5 T1 + 5 T2)."""

    _logs_cm: Any = None
    server: LiveServerContext

    @classmethod
    def setUpClass(cls):
        cls._logs_cm = backup_and_restore_logs()
        cls._logs_cm.__enter__()
        cls.server = LiveServerContext(startup_timeout=60.0)
        cls.server.__enter__()

    @classmethod
    def tearDownClass(cls):
        try:
            cls.server.__exit__(None, None, None)
        finally:
            if cls._logs_cm is not None:
                cls._logs_cm.__exit__(None, None, None)

    def setUp(self):
        self.server.reset_demo()

    # --- Tier 1 ---
    def test_f14_t1_01_rest_health_and_dashboard_app_js_contract(self):
        with self.server.http_client() as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json()["status"], "ok")

            dash = client.get("/api/v1/caregiver/dashboard")
            self.assertEqual(dash.status_code, 200)
            data = dash.json()
            for required_key in (
                "is_demo_data",
                "user_profile",
                "emergency_contacts_priority",
                "step_counter",
                "latest_lifestyle",
                "lifestyle_history_7d",
                "latest_location",
                "recent_medicine_logs",
                "recent_alerts",
                "sos_state",
            ):
                self.assertIn(required_key, data)
            self.assertIn("total_steps", data["step_counter"])

    def test_f14_t1_02_rest_medicine_lifestyle_sos_and_demo_reset(self):
        with self.server.http_client() as client:
            med = client.post(
                "/api/v1/medicine/scan",
                json={"ocr_lines": ["Amlodipine 5mg", "HSD: 12/2028"], "ocr_confidence": 0.95},
            )
            self.assertEqual(med.status_code, 200)
            self.assertEqual(med.json()["status"], "SAFE")

            rem = client.post("/api/v1/medicine/remind", json={"medicine_name": "Amlodipine 5mg"})
            self.assertEqual(rem.status_code, 200)
            self.assertEqual(rem.json()["status"], "sent")

            life = client.post(
                "/api/v1/lifestyle/log",
                json={
                    "distance_km": 1.6,
                    "inactive_minutes": 25,
                    "actual_wakeup_time": "06:40",
                    "steps_override": 500,
                },
            )
            self.assertEqual(life.status_code, 200)

            sos_t = client.post("/api/v1/sos/trigger", json={"reason": "Demo test", "lat": 21.02, "lng": 105.85})
            self.assertEqual(sos_t.status_code, 200)
            self.assertEqual(sos_t.json()["status"], "VERIFYING")

            sos_c = client.post("/api/v1/sos/cancel")
            self.assertEqual(sos_c.status_code, 200)
            self.assertEqual(sos_c.json()["status"], "CANCELLED")

            rst = client.post("/api/v1/demo/reset")
            self.assertEqual(rst.status_code, 200)
            dash = client.get("/api/v1/caregiver/dashboard").json()
            self.assertTrue(dash["is_demo_data"])
            self.assertEqual(dash["step_counter"]["total_steps"], 0)
            self.assertIsNone(dash["sos_state"])
            self.assertEqual(dash["recent_medicine_logs"], [])

    def test_f14_t1_03_ws_sensors_step_update_and_caregiver_broadcast(self):
        with self.server.ws_connect("/ws/caregiver") as ws_cg:
            initial = json.loads(ws_cg.recv(timeout=5.0))
            self.assertEqual(initial["event"], "DASHBOARD_UPDATE")

            with self.server.ws_connect("/ws/sensors") as ws_sens:
                for sample in make_walking_stream(
                    num_steps=3,
                    unit="m/s2",
                    start_ts=next_sensor_ts_base(),
                    gps=(21.0285, 105.8542),
                ):
                    ws_sens.send(json.dumps(sample))
                    reply = json.loads(ws_sens.recv(timeout=5.0))
                    self.assertEqual(reply["event"], "STEP_UPDATE")

            latest_dash = None
            for _ in range(30):
                msg = json.loads(ws_cg.recv(timeout=5.0))
                if msg.get("event") == "DASHBOARD_UPDATE":
                    data = msg["data"]
                    if data["step_counter"]["total_steps"] > 0 and data["latest_location"] is not None:
                        latest_dash = data
                        break
            self.assertIsNotNone(latest_dash, "Did not receive live STEP_UPDATE broadcast on /ws/caregiver")
            assert latest_dash is not None
            self.assertEqual(latest_dash["latest_location"], {"lat": 21.0285, "lng": 105.8542})

    def test_f14_t1_04_ws_camera_live_vision_guidance(self):
        jpeg_bytes = make_synthetic_jpeg_bytes(width=640, height=480)
        with self.server.ws_connect("/ws/camera") as ws_cam:
            ws_cam.send(jpeg_bytes)
            msg = json.loads(ws_cam.recv(timeout=15.0))
            self.assertEqual(msg.get("event"), "VISION_GUIDANCE", f"Expected live VISION_GUIDANCE, got {msg}")
            for required_key in (
                "objects",
                "min_distance_m",
                "haptic_alert",
                "position",
                "drift",
                "voice_prompt",
                "latency_ms",
            ):
                self.assertIn(required_key, msg)

    def test_f14_t1_05_blind_assist_pipeline_public_methods_with_mock_webhook(self):
        with MockWebhookServer(status_code=200) as mock_hook:
            pipeline = BlindAssistPipeline(
                config_path=str(MEDICAL_PROFILE),
                map_path=str(INDOOR_MAP),
                caregiver_endpoint=mock_hook.url,
            )
            nav = pipeline.handle_voice_navigation(
                "Tìm đường ra cửa",
                observations=[{"label": "door", "distance_m": 2.5, "angle_deg": 0.0}],
            )
            self.assertIsInstance(nav, str)

            med = pipeline.handle_medicine_scan(["Amlodipine 5mg", "HSD: 12/2028"])
            self.assertEqual(med["status"], "SAFE")

            life = pipeline.check_lifestyle_status(
                distance_km=0.4,
                inactive_minutes=200,
                actual_wakeup_time="06:45",
            )
            self.assertTrue(life["has_anomaly"])

            sos = pipeline.handle_fall_or_sos("Té ngã", gps={"lat": 21.02, "lng": 105.85}, force_escalate=True)
            self.assertEqual(sos["status"], "ESCALATED")
            reqs = mock_hook.wait_for_requests(1, timeout=3.0)
            self.assertGreaterEqual(len(reqs), 1, "Pipeline did not POST real webhook alert to MockWebhookServer")

    # --- Tier 2 ---
    def test_f14_t2_01_ws_sensors_malformed_json_and_nan_keeps_socket_open(self):
        with self.server.ws_connect("/ws/sensors") as ws_sens:
            ws_sens.send("not-json{")
            r1 = json.loads(ws_sens.recv(timeout=5.0))
            self.assertEqual(r1["event"], "INVALID_PAYLOAD")

            ws_sens.send(json.dumps({"ax": "NaN", "ay": 9.8, "az": 0.0}))
            r2 = json.loads(ws_sens.recv(timeout=5.0))
            self.assertEqual(r2["event"], "INVALID_PAYLOAD")

            ws_sens.send(json.dumps({"ax": 0.0, "ay": 9.81, "az": 0.0, "timestamp": next_sensor_ts_base()}))
            r3 = json.loads(ws_sens.recv(timeout=5.0))
            self.assertEqual(r3["event"], "STEP_UPDATE")

    def test_f14_t2_02_ws_camera_empty_and_corrupt_bytes_keeps_socket_open(self):
        valid_jpeg = make_synthetic_jpeg_bytes(width=320, height=240)
        with self.server.ws_connect("/ws/camera") as ws_cam:
            for bad_bytes in (b"", b"not-a-valid-jpeg-stream"):
                ws_cam.send(bad_bytes)
                err_msg = json.loads(ws_cam.recv(timeout=10.0))
                self.assertIsInstance(err_msg, dict)
                self.assertIn("event", err_msg)
                self.assertNotEqual(err_msg["event"], "VISION_GUIDANCE_DEMO")

            ws_cam.send(valid_jpeg)
            ok_msg = json.loads(ws_cam.recv(timeout=15.0))
            self.assertEqual(ok_msg.get("event"), "VISION_GUIDANCE")

    def test_f14_t2_03_rest_pydantic_validation_returns_422_not_500(self):
        with self.server.http_client() as client:
            r1 = client.post("/api/v1/medicine/scan", json={})
            r2 = client.post("/api/v1/lifestyle/log", json={"distance_km": "invalid_float", "inactive_minutes": 10})
            self.assertEqual(r1.status_code, 422)
            self.assertEqual(r2.status_code, 422)

    def test_f14_t2_04_logs_recent_limit_bounds(self):
        base_ts = next_sensor_ts_base()
        with self.server.ws_connect("/ws/sensors") as ws_sens:
            for i in range(4):
                ws_sens.send(json.dumps({"ax": 0.0, "ay": 9.8, "az": 0.0, "timestamp": base_ts + float(i)}))
                ws_sens.recv(timeout=5.0)

        with self.server.http_client() as client:
            r2 = client.get("/api/v1/logs/recent?limit=2")
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["count"], 2)

            r0 = client.get("/api/v1/logs/recent?limit=0")
            self.assertEqual(r0.status_code, 200)
            self.assertLessEqual(r0.json()["count"], 1)

    def test_f14_t2_05_dead_caregiver_ws_client_discarded_cleanly(self):
        with self.server.ws_connect("/ws/caregiver") as ws_b:
            json.loads(ws_b.recv(timeout=5.0))
            with self.server.ws_connect("/ws/caregiver") as ws_a:
                json.loads(ws_a.recv(timeout=5.0))

            with self.server.http_client() as client:
                rem = client.post("/api/v1/medicine/remind", json={"medicine_name": "Amlodipine 5mg"})
                self.assertEqual(rem.status_code, 200)

            update_b = json.loads(ws_b.recv(timeout=5.0))
            self.assertEqual(update_b["event"], "DASHBOARD_UPDATE")
            self.assertTrue(
                any("Amlodipine 5mg" in a.get("message", "") for a in update_b["data"]["recent_alerts"])
            )


if __name__ == "__main__":
    unittest.main()
