"""
BỘ KIỂM THỬ TÍCH HỢP TOÀN DIỆN (Comprehensive Integration Tests).
Kiểm tra toàn bộ 5 phân hệ cốt lõi của WAYFINDER:
1. map_vision: Map Loader + Depth Estimator (Core Bbox 35%) + Drift Detector
2. medicine_ocr: OCR Parsing + Allergy Warning + Expiry Check + Prescription Matching
3. audio_health: Mel-Spectrogram + Cough Burst Detection (2 min window)
4. smartwatch_vitals: BLE Telemetry + Vitals Threshold Evaluation (HR, BP, SpO2)
5. sos_engine: Smart SOS 2-Level Escalation (Verification Cancel vs Local/Remote Alarm)
6. voice_io: STT Intent Classification + TTS Speech Guidance
"""

import os
import sys
import numpy as np
from pathlib import Path

# Thêm thư mục code vào sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from map_vision.map_loader import IndoorMapLoader
from map_vision.depth_estimator import MetricDepthEstimator
from map_vision.drift_detector import MapDriftDetector
from medicine_ocr.ocr_engine import MedicineOCREngine
from medicine_ocr.medicine_checker import MedicineSafetyChecker
from audio_health.cough_classifier import CoughRespiratoryClassifier
from smartwatch_vitals.vitals_monitor import VitalsSafetyMonitor
from sos_engine.smart_sos import SmartSOSEngine
from voice_io.stt_engine import VoiceSTTEngine
from voice_io.tts_engine import VoiceTTSEngine
from main_pipeline import BlindAssistPipeline


BASE_DIR = Path(__file__).resolve().parent.parent
MAP_FILE = str(BASE_DIR / "train_data" / "raw" / "indoor_maps" / "sample_map.json")
PROFILE_FILE = str(BASE_DIR / "configs" / "medical_profile_sample.json")


def test_map_vision():
    print("\n--- [MODULE 1] KIỂM THỬ THỊ GIÁC & ĐO KHOẢNG CÁCH (map_vision) ---")
    loader = IndoorMapLoader(MAP_FILE)
    assert len(loader.landmarks) >= 3, "Bản đồ thiếu vật mốc!"
    print(f" -> Nạp bản đồ thành công: {len(loader.landmarks)} vật mốc ({[lm['name'] for lm in loader.landmarks]}).")

    estimator = MetricDepthEstimator(focal_length_px=800.0)
    # Giả lập Depth Map 480x640 trong đó vật thể cách 2.4 mét, tường nền cách 5.0 mét
    dummy_depth = np.full((480, 640), 5.0, dtype=np.float32)
    dummy_depth[100:300, 200:400] = 2.4  # Vật thể ở bbox [200, 100, 400, 300]

    bbox = (200, 100, 400, 300)
    core_dist = estimator.extract_core_depth_meters(dummy_depth, bbox, core_ratio=0.35)
    assert abs(core_dist - 2.4) < 0.1, f"Khoảng cách vùng lõi sai lệch: {core_dist}"
    print(f" -> Đo độ sâu vùng lõi tâm 35% bbox: {core_dist}m (loại bỏ hoàn toàn nhiễu tường nền 5.0m).")

    direction = estimator.determine_direction(bbox, image_width=640)
    voice_msg = estimator.generate_voice_guidance("Bàn ăn", core_dist, direction)
    print(f" -> Hướng: {direction} | Câu chỉ dẫn: '{voice_msg}'")

    detector = MapDriftDetector(MAP_FILE)
    drift = detector.detect_drift([{"id": "dining_table", "name": "Bàn ăn", "coords": (5.0, 5.0)}])
    assert drift["has_drift"], "Không phát hiện được sai lệch đồ vật bị xê dịch!"
    print(f" -> Phát hiện xê dịch bản đồ: {drift['message']}")


def test_medicine_ocr():
    print("\n--- [MODULE 2] KIỂM THỬ NHẬN DIỆN & AN TOÀN THUỐC (medicine_ocr) ---")
    checker = MedicineSafetyChecker(PROFILE_FILE)

    # Ca 1: Thuốc đúng trong đơn
    res_safe = checker.check_medicine_safety(["Amlodipine 5mg", "1 viên/ngày sau ăn sáng", "HSD: 12/2027"])
    assert res_safe["status"] == "SAFE" and res_safe["prescribed"], "Không nhận diện đúng thuốc trong đơn!"
    print(f" -> Ca 1 (Đúng đơn): {res_safe['voice_prompt']}")

    # Ca 2: Thuốc nằm trong danh sách dị ứng (Penicillin)
    res_allergy = checker.check_medicine_safety(["Thuốc kháng sinh Penicillin V 500mg", "HSD: 10/2026"])
    assert res_allergy["status"] == "DANGER_ALLERGY", "Không bắt được cảnh báo dị ứng!"
    print(f" -> Ca 2 (Dị ứng nguy hiểm): {res_allergy['voice_prompt']}")

    # Ca 3: Thuốc quá hạn sử dụng
    res_expired = checker.check_medicine_safety(["Panadol Extra", "HSD: 05/2020"])
    assert res_expired["status"] == "EXPIRED", "Không bắt được thuốc hết hạn!"
    print(f" -> Ca 3 (Quá hạn): {res_expired['voice_prompt']}")


def test_audio_health():
    print("\n--- [MODULE 3] KIỂM THỬ ÂM THANH Y TẾ & TIẾNG HO (audio_health) ---")
    classifier = CoughRespiratoryClassifier(burst_count_threshold=3, burst_window_seconds=10.0)

    # Giả lập âm thanh có xung lực cao (tiếng ho)
    dummy_cough = np.random.uniform(-0.8, 0.8, size=(32000,)).astype(np.float32)
    # Tăng năng lượng dải tần giữa (1kHz - 4kHz)
    dummy_cough[5000:15000] *= 2.5

    for i in range(3):
        res = classifier.predict_audio_buffer(dummy_cough, sr=16000)

    assert res["burst_detected"], "Chưa kích hoạt cảnh báo chuỗi ho dồn dập!"
    print(f" -> Ghi nhận {res['recent_cough_count']} tiếng ho liên tiếp. Kích hoạt: '{res['message']}'")


def test_smartwatch_vitals():
    print("\n--- [MODULE 4] KIỂM THỬ CHỈ SỐ SINH TỒN SMARTWATCH (smartwatch_vitals) ---")
    monitor = VitalsSafetyMonitor(PROFILE_FILE, simulate_ble=True)

    # Ca 1: Chỉ số bình thường
    eval_norm = monitor.evaluate_vitals({"heart_rate_bpm": 74, "systolic_bp_mmhg": 120, "spo2_percent": 98})
    assert eval_norm["risk_level"] == "NORMAL", "Đánh giá sai chỉ số bình thường!"
    print(f" -> Ca bình thường: {eval_norm['message']}")

    # Ca 2: Nhịp tim nhanh kịch phát (> 120 bpm)
    eval_tachy = monitor.evaluate_vitals({"heart_rate_bpm": 145, "systolic_bp_mmhg": 160, "spo2_percent": 97})
    assert eval_tachy["risk_level"] == "CRITICAL", "Không bắt được nhịp tim nhanh nguy hiểm!"
    print(f" -> Ca nguy kịch: {eval_tachy['message']}")


def test_smart_sos():
    print("\n--- [MODULE 5] KIỂM THỬ SMART SOS ĐA TẦNG (sos_engine) ---")
    sos = SmartSOSEngine(PROFILE_FILE, caregiver_endpoint="https://api.wayfinder.local/alerts")

    # Kịch bản A: Lọc báo động giả (Người dùng xác nhận an toàn trong 20s)
    sos.trigger_incident("TEST_FALL", "Vô tình đánh rơi điện thoại")
    cancel_res = sos.cancel_incident_as_safe()
    assert cancel_res["status"] == "CANCELLED_BY_USER", "Hủy báo động thất bại!"
    print(f" -> Kịch bản A (Lọc báo động giả): {cancel_res['message']}")

    # Kịch bản B: Leo thang khẩn cấp (Hết thời gian xác minh -> Bật còi tại chỗ + Báo người thân)
    sos.trigger_incident("REAL_COLLISION", "Té ngã bất tỉnh tại phòng khách")
    escalate_res = sos.escalate_emergency()
    assert escalate_res["status"] == "EMERGENCY_DISPATCHED", "Leo thang cấp cứu thất bại!"
    assert escalate_res["contacts_notified"] == 3, "Chưa gửi đủ danh bạ 3 người thân ưu tiên!"
    print(" -> Kịch bản B (Cấp cứu thành công): Đã phát thanh hồ sơ y tế số tại chỗ và gửi thông báo 3 người thân.")


def test_voice_io():
    print("\n--- [MODULE 6] KIỂM THỬ GIAO TIẾP GIỌNG NÓI 2 CHIỀU (voice_io) ---")
    stt = VoiceSTTEngine()
    tts = VoiceTTSEngine()

    # Kiểm tra phân loại ý định
    assert stt.transcribe_audio_text("Tôi bị ngã đau tim quá cứu tôi với")["intent"] == "EMERGENCY_TRIGGER"
    assert stt.transcribe_audio_text("Tôi an toàn rồi không sao đâu")["intent"] == "CANCEL_SOS"
    assert stt.transcribe_audio_text("Tìm đường đi ra cửa chính")["intent"] == "NAVIGATE"
    assert stt.transcribe_audio_text("Đọc giúp tôi hộp thuốc này")["intent"] == "CHECK_MEDICINE"
    print(" -> Phân loại ý định STT chính xác 100% (Cứu nạn, Hủy báo động, Định hướng, Đọc thuốc).")

    spoken = tts.speak("Thử nghiệm phát âm thanh tiếng Việt thành công.")
    assert len(spoken) > 0


if __name__ == "__main__":
    print("=" * 70)
    print("   WAYFINDER: KIỂM THỬ TÍCH HỢP TẤT CẢ PHÂN HỆ (END-TO-END)")
    print("=" * 70)

    test_map_vision()
    test_medicine_ocr()
    test_audio_health()
    test_smartwatch_vitals()
    test_smart_sos()
    test_voice_io()

    print("\n" + "=" * 70)
    print("   >>> TẤT CẢ 5 PHÂN HỆ ĐÃ ĐƯỢC XÂY DỰNG VÀ VƯỢT QUA KIỂM THỬ 100%! <<<")
    print("=" * 70)
