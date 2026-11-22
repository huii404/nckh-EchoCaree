"""
Kiểm thử đơn vị, tích hợp và hàm benchmark M5 (Voice I/O + Smart SOS).
Chạy bằng:
    python -m unittest discover -s code -p "test_*.py" -v
"""

import io
import json
import os
import socket
import statistics
import sys
import tempfile
import threading
import time
import unittest
import wave
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np
import requests

CODE_DIR = Path(__file__).resolve().parent
BASE_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from sos_engine.notifier import CaregiverNotifier
from sos_engine.smart_sos import SmartSOSEngine
from voice_io.stt_engine import VoiceSTTEngine
from voice_io.tts_engine import VoiceTTSEngine

VOICE_SAMPLES_DIR = BASE_DIR / "train_data" / "raw" / "voice_samples"
SOS_HELP_WAV = VOICE_SAMPLES_DIR / "sos_help.wav"
SAFE_OKAY_WAV = VOICE_SAMPLES_DIR / "safe_okay.wav"


# ---------------------------------------------------------------------------
# Dữ liệu chuẩn & Hàm Benchmark phục vụ M6 (`code/evaluation/run_benchmarks.py`)
# ---------------------------------------------------------------------------

INTENT_BENCHMARK_CORPUS: List[Tuple[str, str]] = [
    # SOS_TRIGGER (10)
    ("Cứu tôi với", "SOS_TRIGGER"),
    ("Cấp cứu", "SOS_TRIGGER"),
    ("Tôi bị ngã rồi", "SOS_TRIGGER"),
    ("SOS", "SOS_TRIGGER"),
    ("S.O.S. giúp tôi", "SOS_TRIGGER"),
    ("Khó thở quá", "SOS_TRIGGER"),
    ("Đau tim", "SOS_TRIGGER"),
    ("Nguy hiểm quá", "SOS_TRIGGER"),
    ("Khẩn cấp", "SOS_TRIGGER"),
    ("cuu toi voi", "SOS_TRIGGER"),
    # SOS_CANCEL (6)
    ("Tôi ổn", "SOS_CANCEL"),
    ("Tôi ổn rồi", "SOS_CANCEL"),
    ("Không sao đâu", "SOS_CANCEL"),
    ("Tôi an toàn", "SOS_CANCEL"),
    ("Hủy cảnh báo", "SOS_CANCEL"),
    ("Hủy SOS", "SOS_CANCEL"),
    # MEDICINE_CHECK — gồm bẫy "giúp tôi" (4)
    ("Đọc giúp tôi hộp thuốc", "MEDICINE_CHECK"),
    ("Kiểm tra giúp tôi hạn dùng vỉ thuốc", "MEDICINE_CHECK"),
    ("Hộp thuốc này uống thế nào", "MEDICINE_CHECK"),
    ("Quét đơn thuốc giúp tôi", "MEDICINE_CHECK"),
    # CURRENCY_CHECK — gồm bẫy "giúp tôi" (4)
    ("Xem giúp tôi tờ tiền này bao nhiêu", "CURRENCY_CHECK"),
    ("Đếm giúp tôi tiền polymer", "CURRENCY_CHECK"),
    ("Đọc mệnh giá tờ tiền", "CURRENCY_CHECK"),
    ("Bao nhiêu tiền vậy", "CURRENCY_CHECK"),
    # NAVIGATION — gồm bẫy "giúp tôi" & "ngã tư" (4)
    ("Tìm giúp tôi đường ra cửa", "NAVIGATION"),
    ("Chỉ lối đi giúp tôi", "NAVIGATION"),
    ("Rẽ trái ở ngã tư", "NAVIGATION"),
    ("Phía trước có vật cản không", "NAVIGATION"),
    # UNKNOWN / phủ định an toàn (4)
    ("Tôi không ổn", "UNKNOWN"),
    ("Chưa ổn chút nào", "UNKNOWN"),
    ("Hôm nay trời mát quá", "UNKNOWN"),
    ("", "UNKNOWN"),
]


def compute_binary_metrics(y_true: List[bool], y_pred: List[bool]) -> Dict[str, Any]:
    """Tính TP, FP, FN, TN, Precision, Recall, F1-Score, Accuracy cho phân loại nhị phân."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have identical lengths")

    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and yp)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and (not yp))
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if (not yt) and (not yp))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if y_true else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1_score, 4),
        "accuracy": round(accuracy, 4),
    }


def _latency_summary(latencies_ms: List[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {"mean": 0.0, "p95": 0.0, "max": 0.0}
    ordered = sorted(latencies_ms)
    p95_idx = min(len(ordered) - 1, int(0.95 * (len(ordered) - 1)))
    return {
        "mean": round(statistics.mean(ordered), 4),
        "p95": round(ordered[p95_idx], 4),
        "max": round(ordered[-1], 4),
    }


def benchmark_sos_intent(stt_engine: Optional[VoiceSTTEngine] = None) -> Dict[str, Any]:
    """Đánh giá Precision, Recall, F1-Score và độ trễ của bộ phân loại ý định SOS."""
    engine = stt_engine or VoiceSTTEngine(lazy_load=True)
    y_true_sos: List[bool] = []
    y_pred_sos: List[bool] = []
    latencies_ms: List[float] = []
    per_class: Dict[str, Dict[str, int]] = {}
    errors: List[Dict[str, str]] = []

    labels = sorted({label for _, label in INTENT_BENCHMARK_CORPUS})
    for lbl in labels:
        per_class[lbl] = {"tp": 0, "fp": 0, "fn": 0}

    exact_matches = 0
    for text, expected in INTENT_BENCHMARK_CORPUS:
        t0 = time.perf_counter()
        pred = engine.classify_intent(text)["intent"]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        y_true_sos.append(expected == "SOS_TRIGGER")
        y_pred_sos.append(pred == "SOS_TRIGGER")

        if pred == expected:
            exact_matches += 1
            per_class[expected]["tp"] += 1
        else:
            per_class[expected]["fn"] += 1
            per_class.setdefault(pred, {"tp": 0, "fp": 0, "fn": 0})["fp"] += 1
            errors.append({"text": text, "expected": expected, "predicted": pred})

    binary_sos = compute_binary_metrics(y_true_sos, y_pred_sos)
    class_f1s: List[float] = []
    for lbl, counts in per_class.items():
        denom = 2 * counts["tp"] + counts["fp"] + counts["fn"]
        class_f1s.append((2.0 * counts["tp"] / denom) if denom > 0 else 0.0)

    return {
        "samples": len(INTENT_BENCHMARK_CORPUS),
        "exact_accuracy": round(exact_matches / len(INTENT_BENCHMARK_CORPUS), 4),
        "precision": binary_sos["precision"],
        "recall": binary_sos["recall"],
        "f1_score": binary_sos["f1_score"],
        "macro_f1": round(statistics.mean(class_f1s), 4),
        "sos_binary": binary_sos,
        "latency_ms": _latency_summary(latencies_ms),
        "errors": errors,
    }


def benchmark_stt_cpu(
    stt_engine: Optional[VoiceSTTEngine] = None,
    audio_clips: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Đánh giá hiệu năng faster-whisper int8 CPU và Silero VAD trên file WAV và audio im lặng."""
    engine = stt_engine or VoiceSTTEngine(
        model_size="small",
        device="cpu",
        compute_type="int8",
        local_files_only=True,
        vad_filter=True,
        lazy_load=True,
    )
    engine.load_model()
    model_load_ms = engine.last_load_latency_ms or 0.0

    clips = audio_clips
    if clips is None:
        clips = []
        if SOS_HELP_WAV.is_file():
            clips.append({"audio": SOS_HELP_WAV, "expected_intent": "SOS_TRIGGER"})
        if SAFE_OKAY_WAV.is_file():
            clips.append({"audio": SAFE_OKAY_WAV, "expected_intent": "SOS_CANCEL"})

    speech_latencies: List[float] = []
    intent_matches = 0
    transcripts: List[Dict[str, Any]] = []

    for clip in clips:
        details = engine.transcribe_with_details(clip["audio"])
        speech_latencies.append(details["latency_ms"])
        intent = engine.classify_intent(details["text"])["intent"]
        matched = intent == clip["expected_intent"]
        if matched:
            intent_matches += 1
        transcripts.append(
            {
                "text": details["text"],
                "expected_intent": clip["expected_intent"],
                "predicted_intent": intent,
                "matched": matched,
                "latency_ms": details["latency_ms"],
            }
        )

    silence_arr = np.zeros(16000, dtype=np.float32)
    silence_details = engine.transcribe_with_details(silence_arr, sample_rate=16000)

    return {
        "model_size": engine.model_size,
        "compute_type": engine.compute_type,
        "vad_filter": engine.vad_filter,
        "model_load_ms": model_load_ms,
        "clips_tested": len(clips),
        "intent_match_rate": round(intent_matches / len(clips), 4) if clips else 0.0,
        "speech_latency_ms": _latency_summary(speech_latencies),
        "silence_vad_latency_ms": silence_details["latency_ms"],
        "silence_text": silence_details["text"],
        "transcripts": transcripts,
    }


def _find_unused_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def benchmark_sos_http_delivery() -> Dict[str, Any]:
    """Đo độ tin cậy gửi cảnh báo HTTP POST qua server cục bộ và fallback ngoại tuyến."""
    received: List[Dict[str, Any]] = []

    class _BenchmarkHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            received.append(json.loads(body.decode("utf-8")))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _BenchmarkHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    y_true: List[bool] = []
    y_pred: List[bool] = []
    latencies_ms: List[float] = []

    try:
        ok_notifier = CaregiverNotifier(
            endpoint=f"http://127.0.0.1:{port}/webhook",
            push_token="benchmark-token-secret",
            timeout_sec=1.0,
            max_retries=1,
            retry_backoff_sec=0.0,
            load_env=False,
            quiet=True,
        )
        for idx in range(3):
            t0 = time.perf_counter()
            res = ok_notifier.send_alert("SMART_SOS_ESCALATED", f"Benchmark SOS #{idx}")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            y_true.append(True)
            y_pred.append(bool(res["delivered"]))

        dead_port = _find_unused_port()
        fail_notifier = CaregiverNotifier(
            endpoint=f"http://127.0.0.1:{dead_port}/webhook",
            timeout_sec=0.15,
            max_retries=0,
            retry_backoff_sec=0.0,
            load_env=False,
            quiet=True,
        )
        t0 = time.perf_counter()
        fail_res = fail_notifier.send_alert("SMART_SOS_ESCALATED", "Offline fallback check")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        y_true.append(False)
        y_pred.append(bool(fail_res["delivered"]))
    finally:
        server.shutdown()
        server.server_close()

    metrics = compute_binary_metrics(y_true, y_pred)
    return {
        "trials": len(y_true),
        "received_server_count": len(received),
        "delivery_success_rate": round(sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp) / 3.0, 4),
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "latency_ms": _latency_summary(latencies_ms),
    }


def run_voice_sos_benchmark(include_whisper_stt: bool = True) -> Dict[str, Any]:
    """Điểm vào benchmark tổng hợp cho M5 (tương thích M6 evaluation)."""
    intent_res = benchmark_sos_intent()
    http_res = benchmark_sos_http_delivery()
    result: Dict[str, Any] = {
        "module": "m5_voice_sos",
        "intent_classification": intent_res,
        "sos_http_delivery": http_res,
        "precision": intent_res["precision"],
        "recall": intent_res["recall"],
        "f1_score": intent_res["f1_score"],
        "latency_ms": intent_res["latency_ms"],
    }
    if include_whisper_stt:
        result["whisper_stt_cpu"] = benchmark_stt_cpu()
    return result


# ---------------------------------------------------------------------------
# Bộ kiểm thử Unit & Integration
# ---------------------------------------------------------------------------


def _read_wav_pcm_bytes(wav_path: Path) -> Tuple[bytes, int]:
    with wave.open(str(wav_path), "rb") as wf:
        return wf.readframes(wf.getnframes()), wf.getframerate()


def _make_sine_wave(freq_hz: float, duration_sec: float, sample_rate: int = 16000) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sample_rate)), dtype=np.float32) / float(sample_rate)
    return (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class TestVoiceSTTRealWhisper(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = VoiceSTTEngine(
            model_size="small",
            device="cpu",
            compute_type="int8",
            local_files_only=True,
            vad_filter=True,
            language="vi",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            lazy_load=True,
        )
        cls.engine.load_model()

    def test_lazy_init_does_not_load_model_eagerly(self) -> None:
        t0 = time.perf_counter()
        lazy_engine = VoiceSTTEngine()
        init_ms = (time.perf_counter() - t0) * 1000.0
        self.assertIsNone(lazy_engine.model)
        self.assertTrue(lazy_engine.vad_filter)
        self.assertEqual(lazy_engine.compute_type, "int8")
        self.assertLess(init_ms, 50.0)

    def test_transcribe_real_wav_and_all_buffer_formats(self) -> None:
        self.assertTrue(SOS_HELP_WAV.is_file(), f"Missing fixture: {SOS_HELP_WAV}")
        self.assertTrue(SAFE_OKAY_WAV.is_file(), f"Missing fixture: {SAFE_OKAY_WAV}")

        # 1. File path (str & Path)
        txt_str = self.engine.transcribe_audio(str(SOS_HELP_WAV))
        self.assertIn("sos", txt_str.lower())
        self.assertEqual(self.engine.classify_intent(txt_str)["intent"], "SOS_TRIGGER")
        self.assertIsNotNone(self.engine.last_transcription_info)
        self.assertGreater(self.engine.last_transcription_info["segments_count"], 0)
        self.assertGreater(self.engine.last_transcription_info["latency_ms"], 0.0)

        txt_path = self.engine.transcribe_audio(SOS_HELP_WAV)
        self.assertIn("sos", txt_path.lower())

        # 2. WAV container bytes & BytesIO
        wav_bytes = SOS_HELP_WAV.read_bytes()
        txt_wav_bytes = self.engine.transcribe_audio(wav_bytes)
        self.assertEqual(self.engine.classify_intent(txt_wav_bytes)["intent"], "SOS_TRIGGER")

        txt_bio = self.engine.transcribe_audio(io.BytesIO(wav_bytes))
        self.assertEqual(self.engine.classify_intent(txt_bio)["intent"], "SOS_TRIGGER")

        # 3. Raw 16-bit LE PCM bytes
        pcm_bytes, sr = _read_wav_pcm_bytes(SOS_HELP_WAV)
        txt_pcm = self.engine.transcribe_audio(pcm_bytes, sample_rate=sr)
        self.assertEqual(self.engine.classify_intent(txt_pcm)["intent"], "SOS_TRIGGER")

        # 4. np.ndarray (int16, float32, stereo 2D, and resampled 8kHz)
        int16_arr = np.frombuffer(pcm_bytes, dtype="<i2")
        txt_int16 = self.engine.transcribe_audio(int16_arr, sample_rate=sr)
        self.assertEqual(self.engine.classify_intent(txt_int16)["intent"], "SOS_TRIGGER")

        float_arr = int16_arr.astype(np.float32) / 32768.0
        stereo_arr = np.stack([float_arr, float_arr], axis=1)
        txt_stereo = self.engine.transcribe_audio(stereo_arr, sample_rate=sr)
        self.assertEqual(self.engine.classify_intent(txt_stereo)["intent"], "SOS_TRIGGER")

        downsampled_8k = float_arr[::2]
        txt_resampled = self.engine.transcribe_audio(downsampled_8k, sample_rate=8000)
        self.assertEqual(self.engine.classify_intent(txt_resampled)["intent"], "SOS_TRIGGER")

        # 5. Safe confirmation WAV clip -> SOS_CANCEL
        safe_txt = self.engine.transcribe_audio(SAFE_OKAY_WAV)
        self.assertTrue(len(safe_txt) > 0)
        self.assertEqual(self.engine.classify_intent(safe_txt)["intent"], "SOS_CANCEL")

    def test_vad_silence_and_tone_fast_path(self) -> None:
        silence = np.zeros(24000, dtype=np.float32)
        res_silence = self.engine.transcribe_with_details(silence, sample_rate=16000)
        self.assertEqual(res_silence["text"], "")
        self.assertEqual(res_silence["segments_count"], 0)
        self.assertLess(res_silence["latency_ms"], 500.0)

        tone = _make_sine_wave(440.0, 1.0, 16000)
        res_tone = self.engine.transcribe_with_details(tone, sample_rate=16000)
        self.assertEqual(res_tone["text"], "")
        self.assertEqual(res_tone["segments_count"], 0)
        self.assertLess(res_tone["latency_ms"], 500.0)

    def test_edge_and_invalid_inputs(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.engine.transcribe_audio(str(VOICE_SAMPLES_DIR / "nonexistent_clip_xyz.wav"))

        self.assertEqual(self.engine.transcribe_audio(b""), "")
        self.assertEqual(self.engine.transcribe_audio(""), "")
        self.assertEqual(self.engine.transcribe_audio(None), "")
        self.assertEqual(self.engine.transcribe_audio(np.array([], dtype=np.float32)), "")

        nan_arr = np.full(16000, np.nan, dtype=np.float32)
        nan_arr[100] = np.inf
        nan_arr[200] = -np.inf
        self.assertEqual(self.engine.transcribe_audio(nan_arr, sample_rate=16000), "")


class TestIntentDisambiguation(unittest.TestCase):
    def setUp(self) -> None:
        self.stt = VoiceSTTEngine(lazy_load=True)

    def test_false_positive_traps_and_negation_guards(self) -> None:
        self.assertNotIn("giúp tôi", self.stt.SOS_KEYWORDS)

        # Benign "giúp tôi" must never trigger SOS
        self.assertEqual(self.stt.classify_intent("Đọc giúp tôi hộp thuốc")["intent"], "MEDICINE_CHECK")
        self.assertEqual(self.stt.classify_intent("Kiểm tra giúp tôi hạn dùng vỉ thuốc")["intent"], "MEDICINE_CHECK")
        self.assertEqual(self.stt.classify_intent("Xem giúp tôi tờ tiền này bao nhiêu")["intent"], "CURRENCY_CHECK")
        self.assertEqual(self.stt.classify_intent("Đếm giúp tôi tiền polymer")["intent"], "CURRENCY_CHECK")
        self.assertEqual(self.stt.classify_intent("Tìm giúp tôi đường ra cửa")["intent"], "NAVIGATION")
        self.assertEqual(self.stt.classify_intent("Chỉ lối đi giúp tôi")["intent"], "NAVIGATION")
        self.assertEqual(self.stt.classify_intent("Rẽ trái ở ngã tư")["intent"], "NAVIGATION")

        # Negations must NOT trigger SOS_CANCEL or SOS_TRIGGER falsely
        self.assertNotEqual(self.stt.classify_intent("Tôi không ổn")["intent"], "SOS_CANCEL")
        self.assertNotEqual(self.stt.classify_intent("Tôi không ổn rồi")["intent"], "SOS_CANCEL")
        self.assertNotEqual(self.stt.classify_intent("Chưa ổn chút nào")["intent"], "SOS_CANCEL")
        self.assertNotEqual(self.stt.classify_intent("Không nguy hiểm đâu")["intent"], "SOS_TRIGGER")
        self.assertNotEqual(self.stt.classify_intent("Không phải SOS")["intent"], "SOS_TRIGGER")

        # Word-boundary & S.O.S. checks
        self.assertEqual(self.stt.classify_intent("S.O.S. giúp tôi")["intent"], "SOS_TRIGGER")
        self.assertEqual(self.stt.classify_intent("Hủy S.O.S.")["intent"], "SOS_CANCEL")
        self.assertEqual(self.stt.classify_intent("isosorbide")["intent"], "UNKNOWN")

    def test_labeled_corpus_precision_recall_f1(self) -> None:
        bench = benchmark_sos_intent(self.stt)
        self.assertEqual(bench["errors"], [])
        self.assertEqual(bench["precision"], 1.0)
        self.assertEqual(bench["recall"], 1.0)
        self.assertEqual(bench["f1_score"], 1.0)
        self.assertEqual(bench["exact_accuracy"], 1.0)


class TestVoiceTTS(unittest.TestCase):
    def test_speak_siren_history_and_callbacks_headless(self) -> None:
        spoken_events: List[str] = []
        siren_events: List[str] = []
        done_speak = threading.Event()
        done_siren = threading.Event()

        def _on_speak(txt: str) -> None:
            spoken_events.append(txt)
            done_speak.set()

        def _on_siren(summary: str) -> None:
            siren_events.append(summary)
            done_siren.set()

        tts = VoiceTTSEngine(
            lang="vi",
            rate=160,
            enable_audio_output=False,
            on_speak=_on_speak,
            on_siren=_on_siren,
            max_history=5,
            quiet=True,
        )

        self.assertEqual(tts.speak(""), "")
        self.assertEqual(tts.speak(None), "")
        self.assertEqual(tts.speak("Lối đi an toàn."), "Lối đi an toàn.")
        self.assertTrue(done_speak.wait(timeout=1.0))

        tts.play_emergency_siren("Cấp cứu! Nguyễn Văn A, nhóm máu O+.")
        self.assertTrue(done_siren.wait(timeout=1.0))

        hist = tts.get_history()
        self.assertEqual(len(hist["spoken_history"]), 2)
        self.assertEqual(len(hist["siren_history"]), 1)
        self.assertEqual(spoken_events[0], "Lối đi an toàn.")
        self.assertIn("Nguyễn Văn A", siren_events[0])

        wav_bytes = tts.build_siren_wav_bytes(duration_sec=0.2)
        self.assertTrue(wav_bytes.startswith(b"RIFF"))
        self.assertGreater(len(wav_bytes), 44)

        tts.clear_history()
        self.assertEqual(tts.get_history(), {"spoken_history": [], "siren_history": []})


class TestSmartSOSAndNotifier(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = {
            "user_profile": {
                "full_name": "Nguyễn Văn An",
                "blood_type": "A+",
                "chronic_conditions": ["Cao huyết áp"],
                "allergies": ["Penicillin"],
            },
            "lifestyle_baseline": {"sos_verification_timeout_sec": 20},
            "emergency_contacts_priority": [
                {"priority": 2, "name": "Con thứ", "phone": "+84900000002"},
                {"priority": 1, "name": "Con cả", "phone": "+84900000001"},
            ],
        }

    def test_timeout_resolution_clamping_and_subsecond_expiry(self) -> None:
        dummy_notifier = CaregiverNotifier(endpoint="", load_env=False, quiet=True)

        self.assertEqual(SmartSOSEngine({}, dummy_notifier).verification_timeout_sec, 20)
        self.assertEqual(
            SmartSOSEngine({"lifestyle_baseline": {"sos_verification_timeout_sec": 5}}, dummy_notifier).verification_timeout_sec,
            15,
        )
        self.assertEqual(
            SmartSOSEngine({"lifestyle_baseline": {"sos_verification_timeout_sec": 90}}, dummy_notifier).verification_timeout_sec,
            30,
        )
        self.assertEqual(
            SmartSOSEngine({"lifestyle_baseline": {"sos_verification_timeout_sec": "invalid"}}, dummy_notifier).verification_timeout_sec,
            20,
        )
        with patch.dict(os.environ, {"SOS_VERIFY_TIMEOUT_SEC": "25"}, clear=False):
            self.assertEqual(SmartSOSEngine({}, dummy_notifier).verification_timeout_sec, 25)

        fast_sos = SmartSOSEngine(
            self.profile,
            dummy_notifier,
            verification_timeout_sec=0.06,
            enforce_timeout_bounds=False,
        )
        st = fast_sos.start_verification("Té ngã")
        self.assertEqual(st["status"], "VERIFYING")
        self.assertGreater(st["remaining_sec"], 0)
        self.assertFalse(st["is_expired"])
        self.assertIn("started_at", st)
        self.assertIn("expires_at", st)

        time.sleep(0.09)
        expired_state = fast_sos.get_state()
        self.assertIsNotNone(expired_state)
        self.assertEqual(expired_state["remaining_sec"], 0)
        self.assertTrue(expired_state["is_expired"])

        escalated = fast_sos.escalate_sos(force=False)
        self.assertEqual(escalated["status"], "ESCALATED")
        contacts = escalated["dispatched_payload"]["extra"]["priority_contacts"]
        self.assertEqual([c["priority"] for c in contacts], [1, 2])

    def test_monotonic_no_premature_expiry_and_idempotency(self) -> None:
        mock_clock = [1000.0]

        class _CountingNotifier(CaregiverNotifier):
            def __init__(self) -> None:
                super().__init__(endpoint="", load_env=False, quiet=True)
                self.calls = 0

            def send_sos_escalation(self, **kwargs: Any) -> Dict[str, Any]:
                self.calls += 1
                return super().send_sos_escalation(**kwargs)

        notifier = _CountingNotifier()
        sos = SmartSOSEngine(self.profile, notifier)

        with patch("sos_engine.smart_sos.time.monotonic", side_effect=lambda: mock_clock[0]):
            st0 = sos.start_verification("Va đập mạnh", gps={"lat": 21.02, "lng": 105.85})
            started_iso = st0["started_at"]

            # 19.6s trên ngưỡng 20s -> ceil(0.4) == 1, KHÔNG hết hạn sớm
            mock_clock[0] = 1019.6
            self.assertEqual(sos.get_remaining_sec(), 1)
            self.assertFalse(sos.get_state()["is_expired"])
            self.assertEqual(sos.escalate_sos(force=False)["status"], "VERIFYING")

            # Gọi lại start_verification khi đang VERIFYING -> không reset đồng hồ
            st_repeat = sos.start_verification("Va đập lặp lại")
            self.assertEqual(st_repeat["started_at"], started_iso)

            # Đúng 20.0s -> hết hạn và leo thang 1 lần duy nhất
            mock_clock[0] = 1020.0
            self.assertEqual(sos.get_remaining_sec(), 0)
            self.assertTrue(sos.get_state()["is_expired"])
            esc1 = sos.escalate_sos(force=False)
            self.assertEqual(esc1["status"], "ESCALATED")
            self.assertEqual(notifier.calls, 1)

            esc2 = sos.escalate_sos(force=False)
            self.assertEqual(esc2["status"], "ESCALATED")
            self.assertTrue(esc2.get("already_escalated"))
            self.assertEqual(notifier.calls, 1)

    def test_http_delivery_retry_auth_and_token_redaction(self) -> None:
        captured_requests: List[Dict[str, Any]] = []
        server_behavior = {"mode": "ok", "count": 0}

        class _TestHandler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                server_behavior["count"] += 1
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                captured_requests.append(
                    {
                        "path": self.path,
                        "auth": self.headers.get("Authorization"),
                        "body": json.loads(raw.decode("utf-8")),
                    }
                )
                if server_behavior["mode"] == "503_then_200" and server_behavior["count"] == 1:
                    self.send_response(503)
                    self.end_headers()
                    return
                if server_behavior["mode"] == "404":
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status":"received"}')

            def log_message(self, format: str, *args: Any) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _TestHandler)
        port = srv.server_address[1]
        thr = threading.Thread(target=srv.serve_forever, daemon=True)
        thr.start()

        secret = "secret-demo-token-999"
        try:
            # 1. Thành công 200 OK + kiểm tra Bearer header & không rò rỉ token
            notifier = CaregiverNotifier(
                endpoint=f"http://127.0.0.1:{port}/webhook",
                push_token=secret,
                timeout_sec=1.0,
                max_retries=2,
                retry_backoff_sec=0.01,
                load_env=False,
            )
            sos = SmartSOSEngine(self.profile, notifier)
            sos.start_verification("Nút SOS", gps={"lat": 21.0285, "lng": 105.8542})

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                esc = sos.escalate_sos(force=True)

            self.assertEqual(esc["status"], "ESCALATED")
            payload = esc["dispatched_payload"]
            self.assertTrue(payload["delivered"])
            self.assertEqual(payload["status_code"], 200)
            self.assertIsNone(payload["error"])
            self.assertEqual(payload["attempts"], 1)
            self.assertEqual(len(notifier.sent_alerts), 1)
            self.assertEqual(captured_requests[0]["auth"], f"Bearer {secret}")
            self.assertEqual(captured_requests[0]["body"]["alert_type"], "SMART_SOS_ESCALATED")
            self.assertEqual(captured_requests[0]["body"]["extra"]["gps"], {"lat": 21.0285, "lng": 105.8542})

            # Token không bao giờ xuất hiện ở repr / alert / stdout
            self.assertNotIn(secret, repr(notifier))
            self.assertNotIn(secret, json.dumps(notifier.sent_alerts))
            self.assertNotIn(secret, stdout_buf.getvalue())

            # 2. Retry 503 -> 200 ở lần thử thứ 2
            server_behavior["mode"] = "503_then_200"
            server_behavior["count"] = 0
            retried = notifier.send_alert("LIFESTYLE_ANOMALY", "Ít vận động")
            self.assertTrue(retried["delivered"])
            self.assertEqual(retried["status_code"], 200)
            self.assertEqual(retried["attempts"], 2)

            # 3. 404 không retry & không ném ngoại lệ
            server_behavior["mode"] = "404"
            server_behavior["count"] = 0
            not_found = notifier.send_alert("REMINDER", "Test 404")
            self.assertFalse(not_found["delivered"])
            self.assertEqual(not_found["status_code"], 404)
            self.assertEqual(not_found["attempts"], 1)
        finally:
            srv.shutdown()
            srv.server_close()

        # 4. Cổng không kết nối được + ngoại lệ chứa token bị che giấu
        dead_port = _find_unused_port()
        offline_notifier = CaregiverNotifier(
            endpoint=f"http://127.0.0.1:{dead_port}/offline",
            push_token=secret,
            timeout_sec=0.15,
            max_retries=1,
            retry_backoff_sec=0.0,
            load_env=False,
            quiet=True,
        )
        offline_sos = SmartSOSEngine(self.profile, offline_notifier)
        offline_sos.start_verification("Khẩn cấp offline")
        offline_esc = offline_sos.escalate_sos(force=True)
        self.assertEqual(offline_esc["status"], "ESCALATED")
        self.assertFalse(offline_esc["dispatched_payload"]["delivered"])
        self.assertIsNone(offline_esc["dispatched_payload"]["status_code"])
        self.assertTrue(bool(offline_esc["dispatched_payload"]["error"]))

        with patch(
            "sos_engine.notifier.requests.post",
            side_effect=requests.ConnectionError(f"Leak attempt Bearer {secret} and {secret}"),
        ):
            leaked_exc_res = offline_notifier.send_alert("TEST", "Scrub check")
            self.assertFalse(leaked_exc_res["delivered"])
            self.assertNotIn(secret, leaked_exc_res["error"])
            self.assertIn("[REDACTED]", leaked_exc_res["error"])

    def test_env_configuration_fallback_and_placeholder_ignored(self) -> None:
        with patch.dict(
            os.environ,
            {
                "CAREGIVER_WEBHOOK_URL": "http://127.0.0.1:9999/env-hook",
                "CAREGIVER_PUSH_TOKEN": "your_caregiver_push_token_here",
            },
            clear=False,
        ):
            n1 = CaregiverNotifier(endpoint=None, push_token=None, load_env=False, quiet=True)
            self.assertEqual(n1.endpoint, "http://127.0.0.1:9999/env-hook")
            self.assertIsNone(n1._push_token)

        with patch.dict(
            os.environ,
            {
                "CAREGIVER_WEBHOOK_URL": "http://127.0.0.1:9999/env-hook",
                "CAREGIVER_PUSH_TOKEN": "real_env_token_123",
            },
            clear=False,
        ):
            n2 = CaregiverNotifier(endpoint="http://127.0.0.1:8888/explicit", load_env=False, quiet=True)
            self.assertEqual(n2.endpoint, "http://127.0.0.1:8888/explicit")
            self.assertEqual(n2._push_token, "real_env_token_123")


class TestPhoWhisperAndFallback(unittest.TestCase):
    def test_primary_resolution_and_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_pho_dir = Path(tmp) / "phowhisper-small-ct2"
            fake_pho_dir.mkdir(parents=True, exist_ok=True)
            (fake_pho_dir / "model.bin").write_bytes(b"ct2")

            with patch("voice_io.stt_engine.DEFAULT_PHOWHISPER_DIR", fake_pho_dir):
                with patch.dict(os.environ, {"PHOWHISPER_MODEL_ID": "", "WHISPER_MODEL_SIZE": "small"}, clear=False):
                    eng_default = VoiceSTTEngine(lazy_load=True)
                    self.assertEqual(eng_default.model_size, str(fake_pho_dir))
                    self.assertEqual(eng_default.fallback_model_size, "small")

                with patch.dict(os.environ, {"PHOWHISPER_MODEL_ID": "vinai/PhoWhisper-small"}, clear=False):
                    eng_env = VoiceSTTEngine(lazy_load=True)
                    self.assertEqual(eng_env.model_size, "vinai/PhoWhisper-small")

                    eng_explicit = VoiceSTTEngine(model_size="small", lazy_load=True)
                    self.assertEqual(eng_explicit.model_size, "small")

                with patch.dict(os.environ, {"PHOWHISPER_MODEL_ID": "disabled", "WHISPER_MODEL_SIZE": "small"}, clear=False):
                    eng_disabled = VoiceSTTEngine(lazy_load=True)
                    self.assertEqual(eng_disabled.model_size, "small")

    def test_missing_phowhisper_or_offline_falls_back_to_small(self) -> None:
        eng = VoiceSTTEngine(
            model_size="models/nonexistent-phowhisper-ct2",
            device="cpu",
            compute_type="int8",
            local_files_only=True,
            lazy_load=True,
        )
        details = eng.transcribe_with_details(SAFE_OKAY_WAV)
        self.assertTrue(eng.used_fallback)
        self.assertEqual(eng.active_model, "small")
        self.assertEqual(eng.backend_used, "faster-whisper-fallback")
        self.assertIsNotNone(eng.fallback_reason)
        self.assertIn("FileNotFoundError", eng.fallback_reason)
        self.assertTrue(details["used_fallback"])
        self.assertEqual(details["active_model"], "small")
        self.assertEqual(details["backend_used"], "faster-whisper-fallback")
        self.assertEqual(eng.classify_intent(details["text"])["intent"], "SOS_CANCEL")

        # Kiểm tra giữ nguyên fallback_reason qua lần gọi tiếp theo
        first_reason = eng.fallback_reason
        silence_details = eng.transcribe_with_details(np.zeros(16000, dtype=np.float32), sample_rate=16000)
        self.assertEqual(eng.fallback_reason, first_reason)
        self.assertEqual(silence_details["text"], "")
        self.assertTrue(silence_details["used_fallback"])

        with patch.dict(
            os.environ,
            {"HF_HUB_OFFLINE": "1", "PHOWHISPER_MODEL_ID": "vinai/nonexistent-phowhisper-ct2"},
            clear=False,
        ):
            eng_offline = VoiceSTTEngine(lazy_load=True)
            eng_offline.load_model()
            self.assertTrue(eng_offline.used_fallback)
            self.assertEqual(eng_offline.active_model, "small")
            self.assertEqual(eng_offline.backend_used, "faster-whisper-fallback")

        eng_no_fb = VoiceSTTEngine(
            model_size="models/nonexistent-phowhisper-ct2",
            fallback_model_size=None,
            local_files_only=True,
            lazy_load=True,
        )
        with self.assertRaises(FileNotFoundError):
            eng_no_fb.load_model()

    def test_phowhisper_primary_observability_and_real_weights(self) -> None:
        class _FakeSeg:
            def __init__(self, text: str) -> None:
                self.text = text

        class _FakeInfo:
            language = "vi"
            language_probability = 0.99
            duration = 1.5

        class _FakeWhisper:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

            def transcribe(self, *args: Any, **kwargs: Any) -> Tuple[List[_FakeSeg], _FakeInfo]:
                return ([_FakeSeg("Tôi ổn rồi")], _FakeInfo())

        with tempfile.TemporaryDirectory() as tmp:
            fake_pho_dir = Path(tmp) / "phowhisper-small-ct2"
            fake_pho_dir.mkdir(parents=True, exist_ok=True)
            (fake_pho_dir / "model.bin").write_bytes(b"ct2")
            with (
                patch("voice_io.stt_engine.DEFAULT_PHOWHISPER_DIR", fake_pho_dir),
                patch.dict(os.environ, {"PHOWHISPER_MODEL_ID": ""}, clear=False),
                patch("faster_whisper.WhisperModel", _FakeWhisper),
            ):
                mock_eng = VoiceSTTEngine(lazy_load=True)
                res = mock_eng.transcribe_with_details(np.ones(16000, dtype=np.float32) * 0.05)
                self.assertFalse(mock_eng.used_fallback)
                self.assertEqual(mock_eng.backend_used, "phowhisper-ct2")
                self.assertEqual(mock_eng.active_model, str(fake_pho_dir))
                self.assertIsNone(mock_eng.fallback_reason)
                self.assertEqual(res["backend_used"], "phowhisper-ct2")
                self.assertFalse(res["used_fallback"])
                self.assertEqual(res["text"], "Tôi ổn rồi")

        real_pho_bin = BASE_DIR / "models" / "phowhisper-small-ct2" / "model.bin"
        if real_pho_bin.is_file():
            with patch.dict(os.environ, {"PHOWHISPER_MODEL_ID": ""}, clear=False):
                real_eng = VoiceSTTEngine(local_files_only=True, lazy_load=True)
                real_eng.load_model()
                self.assertFalse(real_eng.used_fallback)
                self.assertEqual(real_eng.backend_used, "phowhisper-ct2")
                self.assertIn("phowhisper-small-ct2", str(real_eng.active_model).lower())

                safe_details = real_eng.transcribe_with_details(SAFE_OKAY_WAV)
                self.assertTrue(len(safe_details["text"]) > 0)
                self.assertEqual(real_eng.classify_intent(safe_details["text"])["intent"], "SOS_CANCEL")

                sos_details = real_eng.transcribe_with_details(SOS_HELP_WAV)
                self.assertTrue(len(sos_details["text"]) > 0)
                self.assertEqual(real_eng.classify_intent(sos_details["text"])["intent"], "SOS_TRIGGER")

                silence_details = real_eng.transcribe_with_details(np.zeros(16000, dtype=np.float32), sample_rate=16000)
                self.assertEqual(silence_details["text"], "")
                self.assertEqual(silence_details["segments_count"], 0)

    def test_contraction_cancel_cuu_negation_and_custom_ct2_backend_label(self) -> None:
        stt = VoiceSTTEngine(lazy_load=True)

        # Apostrophe contraction "I'm ok." / "I'm okay." -> SOS_CANCEL
        for safe_phrase in ("I'm ok.", "I'm okay.", "i m ok", "I'm OK!"):
            res = stt.classify_intent(safe_phrase)
            self.assertEqual(res["intent"], "SOS_CANCEL", f"Failed on {safe_phrase!r}")

        # Negated cứu tôi / cứu với / cứu mạng must NOT trigger SOS_TRIGGER
        for negated_phrase in (
            "không cần cứu tôi",
            "không cần cứu với",
            "không cần cứu mạng",
            "đừng cứu tôi",
            "khong can cuu toi",
        ):
            res = stt.classify_intent(negated_phrase)
            self.assertEqual(res["intent"], "UNKNOWN", f"False SOS on {negated_phrase!r}")

        # Positive & explicit safe phrases remain accurate
        self.assertEqual(stt.classify_intent("cứu tôi với")["intent"], "SOS_TRIGGER")
        self.assertEqual(stt.classify_intent("không cần cấp cứu")["intent"], "SOS_CANCEL")

        # Custom PHOWHISPER_MODEL_ID dir without "phowhisper" in name still sets backend_used="phowhisper-ct2"
        class _FakeWhisper:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            custom_dir = Path(tmp) / "vi_stt_ct2"
            custom_dir.mkdir(parents=True, exist_ok=True)
            (custom_dir / "model.bin").write_bytes(b"ct2")
            with (
                patch.dict(os.environ, {"PHOWHISPER_MODEL_ID": str(custom_dir)}, clear=False),
                patch("faster_whisper.WhisperModel", _FakeWhisper),
            ):
                custom_eng = VoiceSTTEngine(lazy_load=True)
                custom_eng.load_model()
                self.assertEqual(custom_eng.backend_used, "phowhisper-ct2")
                self.assertFalse(custom_eng.used_fallback)


if __name__ == "__main__":
    unittest.main()
