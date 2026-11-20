"""
Bộ kiểm thử đơn vị (Unit Tests) cho các logic cốt lõi của bản khung demo.
Chạy bằng Python chuẩn (không cần pytest):
    python -m unittest discover -s code -p "test_*.py" -v
"""

import sys
import unittest
from datetime import date
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from sos_engine.notifier import CaregiverNotifier
from sos_engine.smart_sos import SmartSOSEngine
from medicine_ocr.medicine_checker import MedicineSafetyChecker
from lifestyle_tracker.activity_monitor import LifestyleMonitor
from lifestyle_tracker.step_counter import PhoneSensorStepCounter, validate_sensor_payload
from api.event_logger import DemoEventLogger


BASE_DIR = CODE_DIR.parent
SAMPLE_PROFILE = str(BASE_DIR / "configs" / "medical_profile_sample.json")


class TestSmartSOSBackend(unittest.TestCase):
    def setUp(self):
        self.profile = {
            "user_profile": {"full_name": "Test User", "blood_type": "O+", "chronic_conditions": [], "allergies": []},
            "lifestyle_baseline": {"sos_verification_timeout_sec": 20},
            "emergency_contacts_priority": [{"priority": 1, "name": "Caregiver 1", "phone": "+84900000000"}],
        }
        self.sos = SmartSOSEngine(self.profile, CaregiverNotifier("http://127.0.0.1:8000/alerts"))

    def test_cannot_auto_escalate_before_timeout(self):
        state = self.sos.start_verification("Té ngã")
        self.assertEqual(state["status"], "VERIFYING")
        self.assertGreater(state["remaining_sec"], 0)

        res = self.sos.escalate_sos(force=False)
        self.assertEqual(res["status"], "VERIFYING")

    def test_force_escalate_and_cancel(self):
        self.sos.start_verification("Té ngã")
        cancelled = self.sos.cancel_sos()
        self.assertEqual(cancelled["status"], "CANCELLED")
        self.assertIsNone(self.sos.get_state())

        self.sos.start_verification("Té ngã")
        forced = self.sos.escalate_sos(force=True)
        self.assertEqual(forced["status"], "ESCALATED")


class TestMedicineSafetyChecker(unittest.TestCase):
    def setUp(self):
        self.checker = MedicineSafetyChecker(SAMPLE_PROFILE)

    def test_expired_same_year_earlier_month_is_caught(self):
        res = self.checker.evaluate_medicine(
            raw_lines=["Amlodipine 5mg", "HSD: 05/2026"],
            ocr_confidence=0.95,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "EXPIRED")

    def test_missing_expiry_returns_needs_verification_not_safe(self):
        res = self.checker.evaluate_medicine(
            raw_lines=["Amlodipine 5mg"],
            ocr_confidence=0.95,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "NEEDS_VERIFICATION")

    def test_allergy_has_highest_priority(self):
        res = self.checker.evaluate_medicine(
            raw_lines=["Penicillin V 500mg", "HSD: 12/2028"],
            ocr_confidence=0.95,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "DANGER_ALLERGY")


class TestLifestyleAndStepCounter(unittest.TestCase):
    def test_wakeup_midnight_wrap_and_pyod_status(self):
        mon = LifestyleMonitor({"typical_wakeup_time": "06:30", "wakeup_grace_minutes": 45})
        res = mon.evaluate_daily_activity(
            distance_km=1.5,
            minutes_since_last_activity=20,
            actual_wakeup_time="05:45",
            medication_adherence_rate=0.7,
        )
        self.assertEqual(res["wakeup_delay_min"], -45)
        self.assertEqual(res["pyod_status"], "not_loaded")
        self.assertEqual(res["severity"], "REMINDER")
        self.assertFalse(res["has_anomaly"])

    def test_validate_sensor_payload_rejects_bad_data(self):
        self.assertIsNotNone(validate_sensor_payload({"ax": float("nan"), "ay": 9.8, "az": 0.0})[1])
        self.assertIsNotNone(validate_sensor_payload({"ax": 0.0, "ay": float("inf"), "az": 0.0})[1])
        self.assertIsNotNone(validate_sensor_payload({"ax": 0.0, "ay": 9.8})[1])
        self.assertIsNotNone(validate_sensor_payload({"ax": 0.0, "ay": 9.8, "az": 0.0, "lat": 95.0, "lng": 105.0})[1])
        self.assertIsNotNone(validate_sensor_payload({"ax": True, "ay": 9.8, "az": 0.0})[1])

        clean, err = validate_sensor_payload(
            {"timestamp": 10.5, "ax": "0.2", "ay": 9.81, "az": -0.1, "lat": 21.02, "lng": 105.85}
        )
        self.assertIsNone(err)
        self.assertEqual(clean["gps"], {"lat": 21.02, "lng": 105.85})

    def test_step_counter_debounce_and_g_unit(self):
        counter = PhoneSensorStepCounter(min_step_interval_sec=0.30, unit="g", ema_alpha=1.0)
        r1 = counter.process_sample(0.0, 1.3, 0.0, timestamp_sec=1.0)
        counter.process_sample(0.0, 0.9, 0.0, timestamp_sec=1.05)
        r3 = counter.process_sample(0.0, 1.3, 0.0, timestamp_sec=1.10)
        counter.process_sample(0.0, 0.9, 0.0, timestamp_sec=1.20)
        r5 = counter.process_sample(0.0, 1.3, 0.0, timestamp_sec=1.40)
        self.assertTrue(r1["step_detected"])
        self.assertFalse(r3["step_detected"])
        self.assertTrue(r5["step_detected"])
        self.assertEqual(counter.total_steps, 2)

    def test_fall_requires_post_impact_stillness_not_single_spike(self):
        counter = PhoneSensorStepCounter(fall_stillness_window_sec=0.60)
        # Một cú va đập đơn lẻ -> chỉ vào IMPACT_CANDIDATE, chưa kích hoạt fall_suspected
        s1 = counter.process_sample(0.0, 27.0, 0.0, timestamp_sec=1.0)
        self.assertFalse(s1["fall_suspected"])
        self.assertEqual(s1["activity_state"], "IMPACT_CANDIDATE")

        # Bất động ngay sau va đập >= 0.6s -> kích hoạt FALL_SUSPECTED
        counter.process_sample(0.0, 9.8, 0.0, timestamp_sec=1.3)
        s3 = counter.process_sample(0.0, 9.8, 0.0, timestamp_sec=1.7)
        self.assertTrue(s3["fall_suspected"])
        self.assertEqual(s3["activity_state"], "FALL_SUSPECTED")


class TestDemoEventLogger(unittest.TestCase):
    def test_log_and_snapshot_roundtrip(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            logger = DemoEventLogger(Path(tmp))
            logger.log_event("/ws/sensors", {"ax": 0.1, "ay": 9.8, "az": 0.0}, {"event": "STEP_UPDATE"})
            logs = logger.read_recent_logs(limit=10)
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["channel"], "/ws/sensors")

            logger.save_snapshot({"is_demo_data": False}, total_steps=42)
            loaded = logger.load_snapshot()
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["total_steps"], 42)


if __name__ == "__main__":
    unittest.main()
