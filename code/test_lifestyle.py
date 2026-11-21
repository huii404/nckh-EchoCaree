"""
Bộ kiểm thử đơn vị và tích hợp (Unit & Integration Tests) cho Milestone 4:
- Step Counter & 2-Phase Fall Detection (`step_counter.py`, `simulate_phone_sensors.py`)
- LifestyleMonitor & PyOD 30-day Training/Tuning (`activity_monitor.py`, `train_lifestyle_pyod.py`)
- Benchmark Helper (`benchmark_lifestyle.py`)

Chạy độc lập hoặc qua unittest discovery:
    python -m unittest discover -s code -p "test_*.py" -v
"""

import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lifestyle_tracker.activity_monitor import LifestyleMonitor
from lifestyle_tracker.benchmark_lifestyle import (
    compute_classification_metrics,
    run_lifestyle_benchmarks,
)
from lifestyle_tracker.simulate_phone_sensors import (
    generate_fall_stillness_trace,
    generate_gentle_walking_trace,
    generate_noisy_standing_trace,
    generate_noisy_walking_trace,
    generate_phone_drop_trace,
    generate_running_stairs_trace,
)
from lifestyle_tracker.step_counter import PhoneSensorStepCounter, validate_sensor_payload
from lifestyle_tracker.train_lifestyle_pyod import (
    CSV_COLUMNS,
    DEFAULT_CSV_PATH,
    DEFAULT_MODEL_PATH,
    generate_30d_lifestyle_dataset,
    generate_heldout_lifestyle_dataset,
    load_baseline_config,
    train_and_tune_models,
)


class TestStepCounterNoiseAndFall(unittest.TestCase):
    def test_noisy_hand_tremor_produces_zero_steps(self):
        counter = PhoneSensorStepCounter()
        trace = generate_noisy_standing_trace(duration_sec=6.0, hz=20.0, jitter_amp=2.0, tremor_hz=6.0, seed=42)
        res = counter.process_batch(trace)
        self.assertEqual(res["total_steps"], 0)
        self.assertFalse(res["fall_suspected"])
        self.assertEqual(res["activity_state"], "STILL")

    def test_gentle_walking_and_multi_rate_noisy_walking(self):
        gentle = generate_gentle_walking_trace(duration_sec=10.0, hz=20.0, cadence_hz=1.6, amp=1.35)
        c_gentle = PhoneSensorStepCounter()
        r_gentle = c_gentle.process_batch(gentle)
        self.assertGreaterEqual(r_gentle["total_steps"], 13)
        self.assertLessEqual(r_gentle["total_steps"], 17)
        self.assertFalse(r_gentle["fall_suspected"])

        for hz in (10.0, 20.0, 50.0):
            noisy = generate_noisy_walking_trace(steps=12, hz=hz, cadence_hz=1.7, jitter_amp=1.4, seed=42)
            counter = PhoneSensorStepCounter()
            res = counter.process_batch(noisy)
            self.assertGreaterEqual(res["total_steps"], 10, f"hz={hz} counted too few: {res['total_steps']}")
            self.assertLessEqual(res["total_steps"], 13, f"hz={hz} counted too many: {res['total_steps']}")
            self.assertEqual(res["activity_state"], "WALKING")
            self.assertAlmostEqual(res["distance_km"], round((res["total_steps"] * 0.65) / 1000.0, 3), places=3)
            self.assertFalse(res["fall_suspected"])

    def test_running_and_stair_spikes_do_not_trigger_fall(self):
        counter = PhoneSensorStepCounter()
        trace = generate_running_stairs_trace(duration_sec=10.0, hz=20.0, cadence_hz=2.8, include_landing_spikes=True)
        res = counter.process_batch(trace)
        self.assertGreaterEqual(res["total_steps"], 24)
        self.assertLessEqual(res["total_steps"], 30)
        self.assertFalse(res["fall_suspected"])

    def test_phone_drop_and_stale_impact_vs_real_fall_with_stillness(self):
        # (a) Rơi điện thoại + nhặt lên đặt yên -> KHÔNG báo té ngã
        c1 = PhoneSensorStepCounter()
        r1 = c1.process_batch(generate_phone_drop_trace(mode="pickup_and_rest"))
        self.assertFalse(r1["fall_suspected"])

        # (b) Rơi điện thoại + đi tiếp -> KHÔNG báo té ngã
        c2 = PhoneSensorStepCounter()
        r2 = c2.process_batch(generate_phone_drop_trace(mode="resume_walking"))
        self.assertFalse(r2["fall_suspected"])

        # (c) Va đập cũ quá hạn (> 2.5s) sau khi đã cử động -> KHÔNG báo té ngã muộn
        c3 = PhoneSensorStepCounter()
        c3.process_sample(0.0, 27.0, 0.0, timestamp_sec=1.0)
        c3.process_sample(0.0, 13.5, 0.0, timestamp_sec=1.4)
        c3.process_sample(0.0, 9.81, 0.0, timestamp_sec=5.0)
        r3 = c3.process_sample(0.0, 9.81, 0.0, timestamp_sec=5.2)
        self.assertFalse(r3["fall_suspected"])

        # (d) Va đập + chỉ 1 mẫu bất động < 0.6s -> chưa kích hoạt FALL_SUSPECTED
        c4 = PhoneSensorStepCounter(fall_stillness_window_sec=0.60)
        s1 = c4.process_sample(0.0, 27.5, 0.0, timestamp_sec=1.0)
        s2 = c4.process_sample(0.0, 9.81, 0.0, timestamp_sec=1.3)
        self.assertEqual(s1["activity_state"], "IMPACT_CANDIDATE")
        self.assertFalse(s2["fall_suspected"])
        self.assertEqual(s2["activity_state"], "IMPACT_CANDIDATE")

        # (e) Va đập + >= 0.6s & >= 2 mẫu bất động -> kích hoạt FALL_SUSPECTED
        s3 = c4.process_sample(0.0, 9.81, 0.0, timestamp_sec=1.7)
        self.assertTrue(s3["fall_suspected"])
        self.assertEqual(s3["activity_state"], "FALL_SUSPECTED")

    def test_g_unit_and_ms2_parity_and_unit_aliases(self):
        c_ms2 = PhoneSensorStepCounter(unit="m/s2")
        c_g = PhoneSensorStepCounter(unit="g")

        trace_ms2 = generate_fall_stillness_trace(unit="m/s2", impact_ms2=28.5, stillness_sec=1.0, hz=10.0)
        trace_g = generate_fall_stillness_trace(unit="g", impact_ms2=28.5, stillness_sec=1.0, hz=10.0)

        r_ms2 = c_ms2.process_batch(trace_ms2)
        r_g = c_g.process_batch(trace_g)
        self.assertEqual(r_ms2["total_steps"], r_g["total_steps"])
        self.assertEqual(r_ms2["distance_km"], r_g["distance_km"])
        self.assertEqual(r_ms2["fall_suspected"], r_g["fall_suspected"])
        self.assertTrue(r_g["fall_suspected"])

        # Chuẩn hóa unit None / m/s² / m/s^2 và từ chối đơn vị lạ
        clean_none, err_none = validate_sensor_payload({"ax": 0.0, "ay": 9.8, "az": 0.0, "unit": None})
        self.assertIsNone(err_none)
        self.assertEqual(clean_none["unit"], "m/s2")

        for alias in ("m/s²", "m/s^2"):
            clean_a, err_a = validate_sensor_payload({"ax": 0.0, "ay": 9.8, "az": 0.0, "unit": alias})
            self.assertIsNone(err_a)
            self.assertEqual(clean_a["unit"], "m/s2")

        _, err_bad = validate_sensor_payload({"ax": 0.0, "ay": 9.8, "az": 0.0, "unit": "km/h"})
        self.assertIsNotNone(err_bad)

    def test_backward_timestamp_reset_and_counter_reset(self):
        counter = PhoneSensorStepCounter(ema_alpha=1.0)
        r1 = counter.process_sample(0.0, 12.5, 0.0, timestamp_sec=10.0)
        self.assertTrue(r1["step_detected"])
        # Đồng hồ client lùi về 0.5s khi kết nối lại -> không bị kẹt step
        r2 = counter.process_sample(0.0, 9.5, 0.0, timestamp_sec=0.2)
        r3 = counter.process_sample(0.0, 12.6, 0.0, timestamp_sec=0.6)
        self.assertFalse(r2["step_detected"])
        self.assertTrue(r3["step_detected"])
        self.assertEqual(counter.total_steps, 2)

        counter.reset()
        self.assertEqual(counter.total_steps, 0)
        self.assertIsNone(counter._last_sample_ts)

    def test_process_batch_skips_invalid_and_keeps_fall_flag(self):
        counter = PhoneSensorStepCounter()
        fall_samples = generate_fall_stillness_trace(unit="m/s2", impact_ms2=28.5, stillness_sec=0.9, hz=10.0)
        mixed = [
            {"ax": float("nan"), "ay": 9.8, "az": 0.0},
            {"ax": 0.0, "ay": float("inf"), "az": 0.0},
            {"ax": True, "ay": 9.8, "az": 0.0},
            {"ax": 0.0, "ay": 9.8, "az": 0.0, "lat": 95.0, "lng": 105.0},
            *fall_samples,
        ]
        res = counter.process_batch(mixed)
        self.assertEqual(res["rejected_samples"], 4)
        self.assertTrue(res["fall_suspected"])


class TestLifestyleMonitorRulesAndContracts(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "typical_wakeup_time": "06:30",
            "wakeup_grace_minutes": 45,
            "typical_sleep_time": "22:00",
            "daily_distance_goal_km": 2.0,
            "max_daytime_inactivity_minutes": 180,
        }

    def test_not_loaded_contract_preserved(self):
        mon = LifestyleMonitor(self.cfg)
        self.assertIsNone(mon.pyod_model)
        res = mon.evaluate_daily_activity(
            distance_km=1.8,
            minutes_since_last_activity=45,
            actual_wakeup_time="06:35",
            medication_adherence_rate=1.0,
        )
        self.assertEqual(res["pyod_status"], "not_loaded")
        self.assertFalse(res["pyod_anomaly"])
        self.assertEqual(res["severity"], "NORMAL")

    def test_midnight_wrap_and_wakeup_grace_boundaries(self):
        self.assertEqual(LifestyleMonitor._wakeup_delay_minutes("23:50", "00:10"), -20)
        self.assertEqual(LifestyleMonitor._wakeup_delay_minutes("00:10", "23:50"), 20)
        self.assertEqual(LifestyleMonitor._wakeup_delay_minutes("05:45", "06:30"), -45)

        mon = LifestyleMonitor(self.cfg)
        r_ok = mon.evaluate_daily_activity(distance_km=1.8, minutes_since_last_activity=30, actual_wakeup_time="07:15")
        self.assertEqual(r_ok["wakeup_delay_min"], 45)
        self.assertEqual(r_ok["severity"], "NORMAL")
        self.assertFalse(r_ok["has_anomaly"])

        r_late = mon.evaluate_daily_activity(distance_km=1.8, minutes_since_last_activity=30, actual_wakeup_time="07:16")
        self.assertEqual(r_late["wakeup_delay_min"], 46)
        self.assertEqual(r_late["severity"], "NEEDS_CHECK")
        self.assertTrue(r_late["has_anomaly"])

    def test_charging_grace_plus_60_minutes(self):
        mon = LifestyleMonitor(self.cfg)
        r_no_charge = mon.evaluate_daily_activity(
            distance_km=1.6,
            minutes_since_last_activity=210,
            is_daytime=True,
            actual_wakeup_time="06:35",
            is_phone_charging=False,
        )
        self.assertEqual(r_no_charge["severity"], "NEEDS_CHECK")
        self.assertTrue(r_no_charge["has_anomaly"])

        r_charging_ok = mon.evaluate_daily_activity(
            distance_km=1.6,
            minutes_since_last_activity=210,
            is_daytime=True,
            actual_wakeup_time="06:35",
            is_phone_charging=True,
        )
        self.assertEqual(r_charging_ok["severity"], "NORMAL")
        self.assertFalse(r_charging_ok["has_anomaly"])

        r_charging_over = mon.evaluate_daily_activity(
            distance_km=1.6,
            minutes_since_last_activity=240,
            is_daytime=True,
            actual_wakeup_time="06:35",
            is_phone_charging=True,
        )
        self.assertEqual(r_charging_over["severity"], "NEEDS_CHECK")
        self.assertTrue(r_charging_over["has_anomaly"])

    def test_severity_tiers_and_alert_composition(self):
        mon = LifestyleMonitor(self.cfg)
        r_norm = mon.evaluate_daily_activity(
            distance_km=2.0, minutes_since_last_activity=30, actual_wakeup_time="06:30", medication_adherence_rate=1.0
        )
        self.assertEqual(r_norm["severity"], "NORMAL")
        self.assertEqual(r_norm["alerts"], [])

        r_rem = mon.evaluate_daily_activity(
            distance_km=2.0, minutes_since_last_activity=30, actual_wakeup_time="06:30", medication_adherence_rate=0.6
        )
        self.assertEqual(r_rem["severity"], "REMINDER")
        self.assertFalse(r_rem["has_anomaly"])
        self.assertEqual(len(r_rem["reminders"]), 1)

        r_check = mon.evaluate_daily_activity(
            distance_km=2.0, minutes_since_last_activity=200, actual_wakeup_time="06:30", medication_adherence_rate=0.6
        )
        self.assertEqual(r_check["severity"], "NEEDS_CHECK")
        self.assertTrue(r_check["has_anomaly"])
        self.assertEqual(len(r_check["alerts"]), 2)


class TestPyODTrainingAndRoundtrip(unittest.TestCase):
    def test_generate_30d_lifestyle_csv_schema_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "a.csv"
            p2 = Path(tmp) / "b.csv"
            df1 = generate_30d_lifestyle_dataset(output_csv_path=p1, seed=42)
            df2 = generate_30d_lifestyle_dataset(output_csv_path=p2, seed=42)

            self.assertEqual(len(df1), 30)
            self.assertEqual(list(df1.columns), CSV_COLUMNS)
            self.assertTrue(p1.read_text(encoding="utf-8") == p2.read_text(encoding="utf-8"))
            self.assertTrue((df1["distance_km"] >= 0).all())
            self.assertTrue((df1["med_adherence_rate"].between(0.0, 1.0)).all())
            self.assertTrue(set(df1["is_anomaly"].unique()).issubset({0, 1}))
            self.assertGreaterEqual(int(df1["is_anomaly"].sum()), 2)

    def test_iforest_and_lof_tuning_reduces_fpr_vs_untuned(self):
        cfg = load_baseline_config()
        df_train = generate_30d_lifestyle_dataset(output_csv_path=None, seed=42, baseline_config=cfg)
        df_heldout = generate_heldout_lifestyle_dataset(seed=101, num_days=24, baseline_config=cfg)
        with tempfile.TemporaryDirectory() as tmp:
            model_file = Path(tmp) / "lifestyle_pyod.pkl"
            res = train_and_tune_models(
                df_train=df_train,
                df_heldout=df_heldout,
                model_output_path=model_file,
                csv_output_path=None,
                seed=42,
                baseline_config=cfg,
            )
            m = res["metrics"]
            untuned = m["untuned_iforest"]
            selected = m[f"tuned_{res['selected_model']}"]
            self.assertLess(selected["fpr"], untuned["fpr"])
            self.assertGreaterEqual(selected["recall"], 0.80)
            self.assertGreaterEqual(selected["f1_score"], 0.80)

    def test_fit_iforest_and_lof_and_pkl_save_load_roundtrip(self):
        cfg = load_baseline_config()
        df_train = generate_30d_lifestyle_dataset(output_csv_path=None, seed=42, baseline_config=cfg)
        df_heldout = generate_heldout_lifestyle_dataset(seed=101, num_days=24, baseline_config=cfg)

        # Kiểm tra fit_pyod_baseline cho cả iforest lẫn lof
        hist = [
            [
                float(r["distance_km"]),
                float(LifestyleMonitor._wakeup_delay_minutes(str(r["wakeup_time"]), "06:30")),
                float(r["max_inactive_min"]),
                float(r["med_adherence_rate"]),
            ]
            for _, r in df_train.iterrows()
        ]
        for mtype in ("iforest", "lof"):
            mon_fit = LifestyleMonitor(cfg)
            ok = mon_fit.fit_pyod_baseline(hist, model_type=mtype, contamination=0.05)
            self.assertTrue(ok)
            self.assertEqual(mon_fit.pyod_model_type, mtype)
            self.assertIsNotNone(mon_fit.pyod_scaler)

        with tempfile.TemporaryDirectory() as tmp:
            pkl_path = Path(tmp) / "bundle.pkl"
            res = train_and_tune_models(
                df_train=df_train,
                df_heldout=df_heldout,
                model_output_path=pkl_path,
                csv_output_path=None,
                seed=42,
                baseline_config=cfg,
            )
            self.assertTrue(pkl_path.exists())

            # Đọc được bằng cả pickle.load và joblib.load
            with pkl_path.open("rb") as f:
                by_pickle = pickle.load(f)
            by_joblib = joblib.load(pkl_path)
            self.assertEqual(by_pickle["model_type"], by_joblib["model_type"])
            self.assertEqual(by_pickle["model_type"], res["selected_model"])

            mon_loaded = LifestyleMonitor(cfg, model_path=str(pkl_path))
            self.assertIsNotNone(mon_loaded.pyod_model)

            # Ca bình thường (cuối tuần + sạc pin) -> pyod_status == "normal"
            r_normal = mon_loaded.evaluate_daily_activity(
                distance_km=1.45,
                minutes_since_last_activity=205,
                is_daytime=True,
                actual_wakeup_time="07:05",
                is_phone_charging=True,
                medication_adherence_rate=1.0,
            )
            self.assertEqual(r_normal["pyod_status"], "normal")
            self.assertEqual(r_normal["severity"], "NORMAL")

            # Ca bất thường thật -> pyod_status == "anomaly", NEEDS_CHECK
            r_anom = mon_loaded.evaluate_daily_activity(
                distance_km=0.25,
                minutes_since_last_activity=290,
                is_daytime=True,
                actual_wakeup_time="08:45",
                is_phone_charging=False,
                medication_adherence_rate=0.25,
            )
            self.assertEqual(r_anom["pyod_status"], "anomaly")
            self.assertEqual(r_anom["severity"], "NEEDS_CHECK")

        # Kiểm tra artifact trên đĩa nếu đã được sinh bởi train_lifestyle_pyod.py
        if DEFAULT_CSV_PATH.exists():
            df_disk = pd.read_csv(DEFAULT_CSV_PATH)
            self.assertEqual(len(df_disk), 30)
            self.assertEqual(list(df_disk.columns), CSV_COLUMNS)
        if DEFAULT_MODEL_PATH.exists():
            mon_disk = LifestyleMonitor(cfg, model_path=str(DEFAULT_MODEL_PATH))
            self.assertIsNotNone(mon_disk.pyod_model)


class TestLifestyleBenchmarkHelper(unittest.TestCase):
    def test_compute_classification_metrics_handles_zero_divisions(self):
        m = compute_classification_metrics([0, 0], [0, 0])
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["fpr"], 0.0)
        self.assertEqual(m["accuracy"], 1.0)

    def test_run_lifestyle_benchmarks_schema_and_metrics(self):
        report = run_lifestyle_benchmarks(model_path=None, seed=42)
        self.assertIn("step_detection", report)
        self.assertIn("fall_detection", report)
        self.assertIn("pyod", report)
        self.assertIn("summary_rows", report)
        self.assertGreaterEqual(len(report["summary_rows"]), 5)

        for row in report["summary_rows"]:
            for k in ("precision", "recall", "f1_score", "fpr"):
                self.assertGreaterEqual(row[k], 0.0)
                self.assertLessEqual(row[k], 1.0)
            self.assertGreater(row["latency_ms"], 0.0)

        pyod_info = report["pyod"]
        best_key = f"tuned_{pyod_info['best_model']}"
        self.assertLess(pyod_info[best_key]["fpr"], pyod_info["untuned_iforest"]["fpr"])


if __name__ == "__main__":
    unittest.main()
