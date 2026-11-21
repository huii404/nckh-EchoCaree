"""Opaque-box E2E tests for Group 4: Voice IO, Smart SOS & Evaluation (Features #12, #13, #15).

30 tests total:
- Feature #12: faster-whisper (int8 CPU) Vietnamese STT, Intent & TTS (5 T1 + 5 T2)
- Feature #13: Smart SOS Countdown & HTTP/Push Notifier (5 T1 + 5 T2)
- Feature #15: Evaluation Benchmark Runner & Metrics Summary (`code/evaluation/`) (5 T1 + 5 T2)
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import socket
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tests_e2e import CONFIGS_DIR, TRAIN_DATA_DIR, ensure_code_on_path
from tests_e2e.harness import MockWebhookServer, make_synthetic_wav_file

ensure_code_on_path()

from sos_engine.notifier import CaregiverNotifier
from sos_engine.smart_sos import SmartSOSEngine
from voice_io.stt_engine import VoiceSTTEngine
from voice_io.tts_engine import VoiceTTSEngine

MEDICAL_PROFILE = CONFIGS_DIR / "medical_profile_sample.json"


def _get_unused_localhost_url() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    return f"http://127.0.0.1:{port}/alerts"


def _load_evaluation_module():
    """Deferred import of `code/evaluation/` so discovery succeeds while M6 is planned."""
    for mod_name in ("evaluation.run_benchmarks", "evaluation"):
        try:
            return importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
    return importlib.import_module("evaluation")


def _call_eval_runner(mod: Any, output_dir: Path, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    for fn_name in ("run_all_benchmarks", "run_benchmarks", "evaluate_all", "run_evaluation"):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            kwargs: Dict[str, Any] = {}
            for param_name in sig.parameters:
                if param_name in ("output_dir", "out_dir", "report_dir"):
                    kwargs[param_name] = str(output_dir)
                elif param_name in ("data_dir", "train_data_dir", "dataset_dir") and data_dir is not None:
                    kwargs[param_name] = str(data_dir)
            res = fn(**kwargs)
            if isinstance(res, dict):
                return res
            if isinstance(res, list):
                return {"results": res}
    raise AssertionError("`evaluation` module exposes no recognized public benchmark runner callable.")


def _call_metric_helper(mod: Any, y_true: List[Any], y_pred: List[Any]) -> Dict[str, float]:
    for fn_name in (
        "compute_classification_metrics",
        "compute_metrics",
        "precision_recall_f1",
        "calculate_metrics",
    ):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            res = fn(y_true, y_pred)
            if isinstance(res, dict):
                return {k: float(v) for k, v in res.items() if isinstance(v, (int, float))}
    raise AssertionError("`evaluation` module exposes no recognized classification metric helper.")


def _extract_group_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ("groups", "benchmarks", "results", "modules", "metrics"):
        val = summary.get(key)
        if isinstance(val, list):
            return [r for r in val if isinstance(r, dict)]
        if isinstance(val, dict):
            return [{"group": k, **v} if isinstance(v, dict) else {"group": k} for k, v in val.items()]
    rows = [v for v in summary.values() if isinstance(v, dict) and ("precision" in v or "f1_score" in v or "f1" in v)]
    return rows


class TestFeature12VoiceSTTAndTTS(unittest.TestCase):
    """Feature #12: faster-whisper (int8 CPU) Vietnamese STT, Intent & TTS (5 T1 + 5 T2)."""

    @classmethod
    def setUpClass(cls):
        cls.stt = VoiceSTTEngine(model_size="small", device="cpu", compute_type="int8")
        cls.tts = VoiceTTSEngine(lang="vi", rate=160)

    # --- Tier 1 ---
    def test_f12_t1_01_whisper_int8_wav_and_pcm_transcription(self):
        self.assertEqual(self.stt.compute_type, "int8")
        self.assertEqual(self.stt.device, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = make_synthetic_wav_file(
                Path(tmp) / "sample_16k.wav",
                duration_sec=1.0,
                sample_rate=16000,
                freq_hz=440.0,
                amplitude=0.1,
            )
            txt_wav = self.stt.transcribe_audio(str(wav_path))
            self.assertIsInstance(txt_wav, str)
            self.assertNotIn(str(wav_path), txt_wav)
            self.assertFalse(txt_wav.lower().endswith(".wav"))

        pcm = np.zeros(16000, dtype=np.float32)
        txt_pcm = self.stt.transcribe_audio(pcm)
        self.assertIsInstance(txt_pcm, str)

    def test_f12_t1_02_sos_trigger_intents(self):
        for phrase in ("cứu tôi", "cấp cứu", "tôi bị ngã", "sos"):
            res = self.stt.classify_intent(phrase)
            self.assertEqual(res["intent"], "SOS_TRIGGER", f"Failed on {phrase!r}")
            self.assertEqual(res["text"], phrase)

    def test_f12_t1_03_sos_cancel_intents(self):
        for phrase in ("tôi ổn", "không sao", "hủy cảnh báo", "ổn rồi"):
            res = self.stt.classify_intent(phrase)
            self.assertEqual(res["intent"], "SOS_CANCEL", f"Failed on {phrase!r}")

    def test_f12_t1_04_medicine_and_currency_intents(self):
        for med_phrase in ("đọc giúp tôi hộp thuốc này", "kiểm tra hạn dùng thuốc"):
            res = self.stt.classify_intent(med_phrase)
            self.assertEqual(res["intent"], "MEDICINE_CHECK", f"Misclassified {med_phrase!r}: {res}")

        for cur_phrase in ("tờ tiền này bao nhiêu", "đọc giúp tôi tờ tiền"):
            res = self.stt.classify_intent(cur_phrase)
            self.assertNotEqual(res["intent"], "SOS_TRIGGER", f"False SOS on {cur_phrase!r}: {res}")

    def test_f12_t1_05_navigation_intent_and_tts_speak_siren(self):
        nav = self.stt.classify_intent("tìm đường ra cửa")
        self.assertEqual(nav["intent"], "NAVIGATION")
        spoken = self.tts.speak("Phía trước có cửa ra cách 2 mét.")
        self.assertEqual(spoken, "Phía trước có cửa ra cách 2 mét.")
        self.tts.play_emergency_siren("Cấp cứu! Nhóm máu O+")

    # --- Tier 2 ---
    def test_f12_t2_01_benign_giup_toi_never_false_triggers_sos(self):
        for benign in (
            "đọc giúp tôi",
            "đọc giúp tôi tên thuốc",
            "giúp tôi xem tờ tiền",
            "giúp tôi mở cửa",
            "xem giúp tôi hạn sử dụng",
        ):
            res = self.stt.classify_intent(benign)
            self.assertNotEqual(
                res["intent"],
                "SOS_TRIGGER",
                f"Benign phrase {benign!r} must NOT false-trigger SOS_TRIGGER",
            )

    def test_f12_t2_02_whitespace_and_case_normalization(self):
        self.assertEqual(self.stt.classify_intent("  CỨU TÔI  ")["intent"], "SOS_TRIGGER")
        self.assertEqual(self.stt.classify_intent("\nTôi Ổn\t")["intent"], "SOS_CANCEL")
        self.assertEqual(
            self.stt.classify_intent("  KIỂM TRA HẠN DÙNG THUỐC ")["intent"],
            "MEDICINE_CHECK",
        )

    def test_f12_t2_03_empty_and_whitespace_transcripts(self):
        for blank in ("", "   ", "\t\n"):
            res = self.stt.classify_intent(blank)
            self.assertIsInstance(res, dict)
            self.assertNotEqual(res.get("intent"), "SOS_TRIGGER")

    def test_f12_t2_04_missing_empty_corrupt_audio_safe_fallback(self):
        with self.assertRaises(FileNotFoundError):
            self.stt.transcribe_audio("does_not_exist_999.wav")

        for empty_buf in (None, b"", np.array([], dtype=np.float32)):
            self.assertEqual(self.stt.transcribe_audio(empty_buf), "")

        with tempfile.TemporaryDirectory() as tmp:
            zero_wav = Path(tmp) / "empty.wav"
            zero_wav.write_bytes(b"")
            corrupt_wav = Path(tmp) / "corrupt.wav"
            corrupt_wav.write_bytes(b"RIFF_BAD_HEADER_0000")

            for bad_file in (str(zero_wav), str(corrupt_wav)):
                try:
                    out = self.stt.transcribe_audio(bad_file)
                    self.assertIsInstance(out, str)
                except (ValueError, RuntimeError, OSError, EOFError):
                    pass

    def test_f12_t2_05_tts_empty_and_mixed_sos_cancel_phrase(self):
        self.assertEqual(self.tts.speak(""), "")
        self.tts.play_emergency_siren("")
        mixed = self.stt.classify_intent("tôi ổn rồi không cần cứu tôi nữa")
        self.assertIn(mixed.get("intent"), {"SOS_CANCEL", "SOS_TRIGGER", "NAVIGATION"})


class TestFeature13SmartSOSAndNotifier(unittest.TestCase):
    """Feature #13: Smart SOS Countdown & HTTP/Push Notifier (5 T1 + 5 T2)."""

    def setUp(self):
        self.profile = json.loads(MEDICAL_PROFILE.read_text(encoding="utf-8"))

    # --- Tier 1 ---
    def test_f13_t1_01_start_verification_countdown_window(self):
        sos = SmartSOSEngine(self.profile, CaregiverNotifier(_get_unused_localhost_url()))
        state = sos.start_verification("Té ngã", gps={"lat": 21.0285, "lng": 105.8542})
        self.assertEqual(state["status"], "VERIFYING")
        self.assertTrue(15 <= state["timeout_sec"] <= 30)
        self.assertGreater(state["remaining_sec"], 0)
        self.assertFalse(state["is_expired"])
        self.assertIn("Tôi ổn", state["prompt"])

    def test_f13_t1_02_cancel_sos_clears_state(self):
        sos = SmartSOSEngine(self.profile, CaregiverNotifier(_get_unused_localhost_url()))
        sos.start_verification("Té ngã")
        cancelled = sos.cancel_sos()
        self.assertEqual(cancelled["status"], "CANCELLED")
        self.assertIsNone(sos.get_state())

    def test_f13_t1_03_force_escalate_medical_summary_and_sorted_contacts(self):
        profile_unsorted = dict(self.profile)
        profile_unsorted["emergency_contacts_priority"] = [
            {"priority": 3, "name": "Neighbor", "phone": "+8498"},
            {"priority": 1, "name": "Son", "phone": "+8490"},
            {"priority": 2, "name": "Daughter", "phone": "+8491"},
        ]
        with MockWebhookServer(status_code=200) as mock_srv:
            sos = SmartSOSEngine(profile_unsorted, CaregiverNotifier(mock_srv.url))
            sos.start_verification("Khẩn cấp", gps={"lat": 21.03, "lng": 105.85})
            res = sos.escalate_sos(force=True)
            self.assertEqual(res["status"], "ESCALATED")
            alarm_text = res["local_alarm_text"]
            for expected in ("Nguyen Van A (Sample)", "O+", "Tang huyet ap", "Penicillin"):
                self.assertIn(expected, alarm_text)
            contacts = res["dispatched_payload"]["extra"]["priority_contacts"]
            self.assertEqual([c["priority"] for c in contacts], [1, 2, 3])

    def test_f13_t1_04_timeout_expiry_auto_escalation(self):
        short_profile = json.loads(json.dumps(self.profile))
        short_profile["lifestyle_baseline"]["sos_verification_timeout_sec"] = 15
        with MockWebhookServer(status_code=200) as mock_srv:
            sos = SmartSOSEngine(short_profile, CaregiverNotifier(mock_srv.url))
            state = sos.start_verification("Té ngã thực tế", gps={"lat": 21.029, "lng": 105.855})
            self.assertEqual(state["timeout_sec"], 15)
            early = sos.escalate_sos(force=False)
            self.assertEqual(early["status"], "VERIFYING")

            time.sleep(15.4)
            expired = sos.escalate_sos(force=False)
            self.assertEqual(expired["status"], "ESCALATED")
            final_state = sos.get_state()
            self.assertIsNotNone(final_state)
            assert final_state is not None
            self.assertEqual(final_state["status"], "ESCALATED")

    def test_f13_t1_05_real_http_webhook_post_via_mock_server(self):
        with MockWebhookServer(status_code=200) as mock_srv:
            notifier = CaregiverNotifier(mock_srv.url)
            sos = SmartSOSEngine(self.profile, notifier)
            sos.start_verification("Té ngã", gps={"lat": 21.0285, "lng": 105.8542})
            sos.escalate_sos(force=True)
            reqs = mock_srv.wait_for_requests(1, timeout=3.0)
            self.assertGreaterEqual(len(reqs), 1, "CaregiverNotifier did not POST HTTP alert to webhook")
            body = reqs[0]["json_body"]
            self.assertIsInstance(body, dict)
            self.assertEqual(body.get("alert_type"), "SMART_SOS_ESCALATED")
            self.assertEqual(body.get("extra", {}).get("gps"), {"lat": 21.0285, "lng": 105.8542})
            self.assertGreaterEqual(len(body.get("extra", {}).get("priority_contacts", [])), 1)

    # --- Tier 2 ---
    def test_f13_t2_01_premature_escalation_blocked_without_webhook(self):
        with MockWebhookServer(status_code=200) as mock_srv:
            sos = SmartSOSEngine(self.profile, CaregiverNotifier(mock_srv.url))
            sos.start_verification("Va đập nhẹ")
            res = sos.escalate_sos(force=False)
            self.assertEqual(res["status"], "VERIFYING")
            self.assertGreater(res["remaining_sec"], 0)
            time.sleep(0.15)
            self.assertEqual(len(mock_srv.get_requests()), 0)

    def test_f13_t2_02_escalate_and_cancel_when_idle(self):
        sos = SmartSOSEngine(self.profile, CaregiverNotifier(_get_unused_localhost_url()))
        self.assertEqual(sos.escalate_sos(force=False)["status"], "IDLE")
        cancelled = sos.cancel_sos()
        self.assertEqual(cancelled["status"], "CANCELLED")
        self.assertIsNone(sos.get_state())

    def test_f13_t2_03_dead_webhook_and_http_500_resilience(self):
        dead_notifier = CaregiverNotifier(_get_unused_localhost_url())
        sos_dead = SmartSOSEngine(self.profile, dead_notifier)
        sos_dead.start_verification("Té ngã")
        res_dead = sos_dead.escalate_sos(force=True)
        self.assertEqual(res_dead["status"], "ESCALATED")
        self.assertIn("local_alarm_text", res_dead)

        with MockWebhookServer(status_code=500, response_body={"error": "server_err"}) as err_srv:
            sos_500 = SmartSOSEngine(self.profile, CaregiverNotifier(err_srv.url))
            sos_500.start_verification("Té ngã")
            res_500 = sos_500.escalate_sos(force=True)
            self.assertEqual(res_500["status"], "ESCALATED")

    def test_f13_t2_04_missing_gps_and_empty_contacts(self):
        minimal = json.loads(json.dumps(self.profile))
        minimal["emergency_contacts_priority"] = []
        sos = SmartSOSEngine(minimal, CaregiverNotifier(_get_unused_localhost_url()))
        sos.start_verification("Khẩn cấp", gps=None)
        res = sos.escalate_sos(force=True)
        self.assertEqual(res["status"], "ESCALATED")
        self.assertEqual(res["dispatched_payload"]["extra"]["gps"], {"lat": 0.0, "lng": 0.0})
        self.assertEqual(res["dispatched_payload"]["extra"]["priority_contacts"], [])

    def test_f13_t2_05_missing_optional_profile_fields(self):
        sos = SmartSOSEngine({}, CaregiverNotifier(_get_unused_localhost_url()))
        self.assertEqual(sos.verification_timeout_sec, 20)
        summary = sos.build_medical_summary()
        self.assertIn("Người dùng", summary)
        self.assertIn("Chưa rõ", summary)
        self.assertIn("Không ghi nhận", summary)


class TestFeature15EvaluationBenchmarks(unittest.TestCase):
    """Feature #15: Evaluation Benchmark Runner & Metrics Summary (5 T1 + 5 T2)."""

    # --- Tier 1 ---
    def test_f15_t1_01_runner_covers_all_four_groups(self):
        mod = _load_evaluation_module()
        with tempfile.TemporaryDirectory() as tmp:
            summary = _call_eval_runner(mod, Path(tmp))
            serialized = json.dumps(summary, ensure_ascii=False).lower()
            for expected_group in ("map_vision", "medicine", "lifestyle", "voice"):
                self.assertIn(expected_group, serialized, f"Missing group {expected_group} in {summary}")

    def test_f15_t1_02_metric_ranges_and_f1_formula(self):
        mod = _load_evaluation_module()
        with tempfile.TemporaryDirectory() as tmp:
            summary = _call_eval_runner(mod, Path(tmp))
            rows = _extract_group_rows(summary)
            self.assertGreaterEqual(len(rows), 4)
            for row in rows:
                p = float(row.get("precision", -1.0))
                r = float(row.get("recall", -1.0))
                f1 = float(row.get("f1_score", row.get("f1", -1.0)))
                lat = float(row.get("latency_ms", -1.0))
                for val in (p, r, f1, lat):
                    self.assertTrue(math.isfinite(val), f"Non-finite metric in {row}")
                self.assertTrue(0.0 <= p <= 1.0)
                self.assertTrue(0.0 <= r <= 1.0)
                self.assertTrue(0.0 <= f1 <= 1.0)
                self.assertGreaterEqual(lat, 0.0)
                if p + r > 0:
                    expected_f1 = (2.0 * p * r) / (p + r)
                    self.assertAlmostEqual(f1, expected_f1, delta=1e-2)

    def test_f15_t1_03_zero_division_safety(self):
        mod = _load_evaluation_module()
        metrics = _call_metric_helper(mod, [0, 0, 0], [0, 0, 0])
        f1 = metrics.get("f1_score", metrics.get("f1", 0.0))
        self.assertEqual(metrics.get("precision", 0.0), 0.0)
        self.assertEqual(metrics.get("recall", 0.0), 0.0)
        self.assertEqual(f1, 0.0)

    def test_f15_t1_04_export_markdown_and_json_summary(self):
        mod = _load_evaluation_module()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _call_eval_runner(mod, tmp_path)
            files = list(tmp_path.rglob("*"))
            exts = {p.suffix.lower() for p in files if p.is_file()}
            self.assertTrue(
                ".md" in exts or ".json" in exts,
                f"Expected Markdown/JSON evaluation artifacts in {tmp_path}, found {files}",
            )
            md_files = [p for p in files if p.suffix.lower() == ".md"]
            if md_files:
                md_text = md_files[0].read_text(encoding="utf-8").lower()
                self.assertIn("precision", md_text)
                self.assertIn("recall", md_text)
                self.assertIn("f1", md_text)

    def test_f15_t1_05_dataset_provenance_transparency(self):
        mod = _load_evaluation_module()
        with tempfile.TemporaryDirectory() as tmp:
            summary = _call_eval_runner(mod, Path(tmp))
            serialized = json.dumps(summary, ensure_ascii=False).lower()
            self.assertTrue(
                any(tok in serialized for tok in ("synthetic", "sample", "demo", "provenance", "dataset")),
                f"Expected explicit dataset provenance metadata in {summary}",
            )

    # --- Tier 2 ---
    def test_f15_t2_01_empty_evaluation_slice(self):
        mod = _load_evaluation_module()
        metrics = _call_metric_helper(mod, [], [])
        self.assertEqual(metrics.get("precision", 0.0), 0.0)
        self.assertEqual(metrics.get("recall", 0.0), 0.0)
        self.assertEqual(metrics.get("f1_score", metrics.get("f1", 0.0)), 0.0)

    def test_f15_t2_02_all_false_positives_or_false_negatives(self):
        mod = _load_evaluation_module()
        fp_only = _call_metric_helper(mod, [0, 0, 0], [1, 1, 1])
        fn_only = _call_metric_helper(mod, [1, 1, 1], [0, 0, 0])
        self.assertEqual(fp_only.get("f1_score", fp_only.get("f1", 0.0)), 0.0)
        self.assertEqual(fn_only.get("f1_score", fn_only.get("f1", 0.0)), 0.0)

    def test_f15_t2_03_missing_optional_dataset_dir_handled_gracefully(self):
        mod = _load_evaluation_module()
        with tempfile.TemporaryDirectory() as tmp:
            empty_data = Path(tmp) / "missing_train_data"
            out_dir = Path(tmp) / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            summary = _call_eval_runner(mod, out_dir, data_dir=empty_data)
            self.assertIsInstance(summary, dict)

    def test_f15_t2_04_single_sample_slice(self):
        mod = _load_evaluation_module()
        tp1 = _call_metric_helper(mod, [1], [1])
        fp1 = _call_metric_helper(mod, [0], [1])
        self.assertEqual(tp1.get("f1_score", tp1.get("f1")), 1.0)
        self.assertEqual(fp1.get("f1_score", fp1.get("f1")), 0.0)

    def test_f15_t2_05_deterministic_reproducibility(self):
        mod = _load_evaluation_module()
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            s1 = _call_eval_runner(mod, Path(t1))
            s2 = _call_eval_runner(mod, Path(t2))
            r1 = _extract_group_rows(s1)
            r2 = _extract_group_rows(s2)
            self.assertEqual(len(r1), len(r2))
            for a, b in zip(r1, r2):
                self.assertEqual(a.get("precision"), b.get("precision"))
                self.assertEqual(a.get("recall"), b.get("recall"))
                self.assertEqual(a.get("f1_score", a.get("f1")), b.get("f1_score", b.get("f1")))


if __name__ == "__main__":
    unittest.main()
