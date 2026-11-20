"""
Unit / Integration smoke test cho Phase 1 Pipeline
Kiểm tra:
1. Trích xuất Mel-Spectrogram (Librosa + Numpy)
2. Kiểm tra sai lệch bản đồ (Map Drift)
3. Gửi cảnh báo khẩn cấp (Caregiver Notifier)
4. Khởi động và dừng đa luồng trong BlindAssistPipeline
"""

import os
import sys
import numpy as np

# Thêm thư mục hiện tại vào sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from audio_health.feature_librosa import extract_mel_spectrogram
from map_vision.drift_detector import check_map_drift
from sos_engine.notifier import CaregiverNotifier
from main_pipeline import BlindAssistPipeline


def test_audio_feature():
    print("[TEST 1] Kiểm tra audio_health.extract_mel_spectrogram...")
    # Tạo 2 giây âm thanh giả lập (16kHz)
    dummy_audio = np.random.uniform(-0.5, 0.5, size=(32000,)).astype(np.float32)
    mel = extract_mel_spectrogram(dummy_audio, sr=16000, n_mels=64)
    assert mel.shape[0] == 64, f"Số chiều mel không đúng: {mel.shape}"
    assert mel.min() >= 0.0 and mel.max() <= 1.0, "Mel spectrogram chưa được chuẩn hóa [0, 1]"
    print(f" -> OK: Mel-Spectrogram shape = {mel.shape}, range = [{mel.min():.2f}, {mel.max():.2f}]")


def test_map_drift():
    print("[TEST 2] Kiểm tra map_vision.check_map_drift...")
    map_file = os.path.join(os.path.dirname(__file__), "..", "train_data", "raw", "indoor_maps", "sample_map.json")
    result = check_map_drift(map_file, current_frame=None)
    assert "has_drift" in result and "message" in result
    print(f" -> OK: {result['message']}")


def test_notifier():
    print("[TEST 3] Kiểm tra sos_engine.CaregiverNotifier...")
    notifier = CaregiverNotifier("https://api.wayfinder.local/alerts")
    alert = notifier.send_alert("TEST_VIBRATION", "Rung chấn thử nghiệm thành công")
    assert alert["alert_type"] == "TEST_VIBRATION"
    print(" -> OK: Notifier tạo payload thành công.")


def test_pipeline_lifecycle():
    print("[TEST 4] Kiểm tra vòng đời BlindAssistPipeline (Start -> Voice -> Stop)...")
    map_file = os.path.join(os.path.dirname(__file__), "..", "train_data", "raw", "indoor_maps", "sample_map.json")
    pipeline = BlindAssistPipeline(map_path=map_file, caregiver_endpoint="https://api.wayfinder.local/alerts")
    
    pipeline.start()
    response = pipeline.handle_voice_navigation("Tìm lối ra cửa chính")
    print(f" -> Phản hồi điều hướng: {response}")
    
    pipeline.handle_vibration_interrupt(vibration_level=3.2, threshold=2.5)
    pipeline.stop()
    print(" -> OK: Pipeline khởi động và kết thúc suôn sẻ.")


if __name__ == "__main__":
    print("=== BẮT ĐẦU SMOKE TEST PHASE 1 ===")
    test_audio_feature()
    test_map_drift()
    test_notifier()
    test_pipeline_lifecycle()
    print("=== TẤT CẢ TEST ĐỀU THÀNH CÔNG! ===")
