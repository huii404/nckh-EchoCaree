"""
Bộ điều phối trung tâm (Orchestrator) cho hệ thống hỗ trợ người khiếm thị & giám sát y tế.
Chạy 3 luồng song song:
1. Voice & Map Navigation (On-demand)
2. Medical Audio Monitoring (Background: Cough / Respiratory)
3. Vibration / IMU Safety Interrupt
"""

import time
import threading
from audio_health.feature_librosa import extract_mel_spectrogram
from map_vision.drift_detector import check_map_drift
from alerts.notifier import CaregiverNotifier


class BlindAssistPipeline:
    def __init__(self, map_path: str, caregiver_endpoint: str):
        self.map_path = map_path
        self.notifier = CaregiverNotifier(endpoint=caregiver_endpoint)
        self.running = False
        self.cough_count_window = 0

    def run_medical_audio_loop(self):
        """Luồng nền: thu âm 2s, trích Mel-Spectrogram và kiểm tra tiếng ho."""
        while self.running:
            # TODO: Kết nối micro thực tế (sounddevice / pyaudio)
            # mel = extract_mel_spectrogram(audio_buffer, sr=16000)
            # prob = cough_model.predict(mel)
            time.sleep(2.0)

    def handle_voice_navigation(self, command_text: str):
        """Luồng định hướng: nhận lệnh giọng nói và đối chiếu bản đồ."""
        drift_result = check_map_drift(self.map_path, current_frame=None)
        if drift_result["has_drift"]:
            return f"Cảnh báo: {drift_result['message']}"
        return f"Đã nhận lệnh '{command_text}'. Lối đi an toàn."

    def handle_vibration_interrupt(self, vibration_level: float, threshold: float = 2.5):
        """Luồng ngắt cảm biến độ rung: cảnh báo va vấp / té ngã."""
        if vibration_level >= threshold:
            self.notifier.send_alert(
                alert_type="FALL_OR_COLLISION",
                message=f"Phát hiện rung chấn mạnh ({vibration_level:.2f}g). Cần kiểm tra ngay!",
            )

    def start(self):
        self.running = True
        audio_thread = threading.Thread(target=self.run_medical_audio_loop, daemon=True)
        audio_thread.start()
        print("[Pipeline] Hệ thống đã khởi động (Voice + Map + Medical Audio + Safety).")

    def stop(self):
        self.running = False
        print("[Pipeline] Hệ thống đã dừng.")


if __name__ == "__main__":
    app = BlindAssistPipeline(
        map_path="../train_data/raw/indoor_maps/sample_map.json",
        caregiver_endpoint="https://api.example.com/alerts",
    )
    app.start()
    print(app.handle_voice_navigation("Tìm đường ra cửa"))
    app.stop()
