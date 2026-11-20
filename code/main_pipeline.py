"""
Bộ điều phối trung tâm (Central Orchestrator) cho Hệ thống Hỗ trợ Người khiếm thị & Giám sát Y tế WAYFINDER.
Tích hợp toàn diện 5 phân hệ cốt lõi:
1. Định hướng không gian & Đo khoảng cách mét (map_vision: Depth-Anything-V2 + MediaPipe + Pinhole)
2. Quản lý an toàn & Nhận diện thuốc (medicine_ocr: PaddleOCR + Hồ sơ y tế số)
3. Giám sát âm thanh y tế nền (audio_health: Librosa Mel-Spectrogram + Phân loại tiếng ho)
4. Giám sát chỉ số sinh tồn Smartwatch BLE (smartwatch_vitals: Bleak + Ngưỡng tim/huyết áp)
5. Smart SOS Đa tầng & Leo thang khẩn cấp (sos_engine: Xác minh 20s + Phát thanh y tế tại chỗ)
"""

import os
import sys
import time
import threading
from pathlib import Path
from typing import Dict, Any, Optional, List

# Cấu hình đường dẫn và cache Numba
sys.path.insert(0, str(Path(__file__).resolve().parent))
_cache_dir = Path(__file__).resolve().parent.parent / ".cache" / "numba"
_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_cache_dir))

from audio_health.feature_librosa import extract_mel_spectrogram
from audio_health.cough_classifier import CoughRespiratoryClassifier
from map_vision.map_loader import IndoorMapLoader
from map_vision.depth_estimator import MetricDepthEstimator
from map_vision.drift_detector import MapDriftDetector
from medicine_ocr.medicine_checker import MedicineSafetyChecker
from smartwatch_vitals.vitals_monitor import VitalsSafetyMonitor
from sos_engine.smart_sos import SmartSOSEngine
from voice_io.stt_engine import VoiceSTTEngine
from voice_io.tts_engine import VoiceTTSEngine


class BlindAssistPipeline:
    def __init__(self, map_path: str, profile_path: str, caregiver_endpoint: str):
        self.map_path = map_path
        self.profile_path = profile_path
        self.caregiver_endpoint = caregiver_endpoint
        self.running = False

        # Khởi tạo 5 phân hệ
        self.map_loader = IndoorMapLoader(map_path)
        self.depth_estimator = MetricDepthEstimator(focal_length_px=800.0)
        self.drift_detector = MapDriftDetector(map_path)
        self.medicine_checker = MedicineSafetyChecker(profile_path)
        self.cough_classifier = CoughRespiratoryClassifier()
        self.vitals_monitor = VitalsSafetyMonitor(profile_path, simulate_ble=True)
        self.sos_engine = SmartSOSEngine(profile_path, caregiver_endpoint)
        self.stt = VoiceSTTEngine()
        self.tts = VoiceTTSEngine()

    def handle_voice_command(self, voice_input: str) -> str:
        """
        Xử lý lệnh giọng nói từ người khiếm thị bằng Bộ phân loại ý định (STT).
        """
        parsed = self.stt.transcribe_audio_text(voice_input)
        intent = parsed.get("intent")

        if intent == "CANCEL_SOS":
            res = self.sos_engine.cancel_incident_as_safe()
            return self.tts.speak(res.get("message", "Đã hủy báo động."))

        elif intent == "EMERGENCY_TRIGGER":
            self.sos_engine.trigger_incident(
                trigger_type="VOICE_KEYWORD",
                description=f"Người dùng phát lệnh cầu cứu: '{voice_input}'",
            )
            return self.tts.speak("Đã nhận tín hiệu khẩn cấp! Đang đếm ngược xác minh an toàn.", priority="ALERT")

        elif intent == "NAVIGATE":
            target = parsed.get("target_object", "lối đi")
            return self.handle_navigation_request(target)

        elif intent == "CHECK_MEDICINE":
            return self.tts.speak("Xin hãy giơ hộp thuốc trước camera để hệ thống đọc thông tin.")

        elif intent == "CHECK_VITALS":
            eval_res = self.vitals_monitor.evaluate_vitals()
            return self.tts.speak(eval_res["message"])

        else:
            return self.tts.speak(f"Đã nghe: '{voice_input}'. Tôi có thể giúp tìm đường, đọc thuốc hoặc kiểm tra sức khỏe.")

    def handle_navigation_request(self, target_name: str) -> str:
        """
        Định hướng không gian, đối chiếu bản đồ và đo khoảng cách mét.
        """
        # Kiểm tra sai lệch bản đồ
        drift = self.drift_detector.detect_drift()
        if drift["has_drift"]:
            self.tts.speak(drift["message"], priority="ALERT")

        # Giả lập phát hiện vật thể và đo độ sâu lõi
        # (Trong thực tế sẽ nhận frame từ camera và depth map từ Depth-Anything-V2)
        simulated_bbox = (200, 150, 450, 500)
        direction = self.depth_estimator.determine_direction(simulated_bbox, image_width=640)
        guidance = self.depth_estimator.generate_voice_guidance(target_name, distance_meters=1.8, direction=direction)
        return self.tts.speak(guidance)

    def scan_medicine_box(self, ocr_lines: List[str]) -> Dict[str, Any]:
        """
        Phân hệ Nhận diện & Kiểm tra an toàn thuốc.
        """
        result = self.medicine_checker.check_medicine_safety(ocr_lines)
        priority = "ALERT" if result["status"] == "DANGER_ALLERGY" else "NORMAL"
        self.tts.speak(result["voice_prompt"], priority=priority)
        return result

    def check_smartwatch_vitals_tick(self) -> Dict[str, Any]:
        """
        Kiểm tra định kỳ chỉ số sinh tồn BLE (nhịp tim, huyết áp, SpO2).
        """
        vitals_eval = self.vitals_monitor.evaluate_vitals()
        if vitals_eval["is_emergency"]:
            self.tts.speak(vitals_eval["message"], priority="EMERGENCY")
            self.sos_engine.trigger_incident(
                trigger_type="CRITICAL_VITALS",
                description=vitals_eval["message"],
                vitals=vitals_eval["telemetry"],
            )
        return vitals_eval

    def handle_vibration_interrupt(self, vibration_level: float, threshold: float = 2.5):
        """
        Ngắt phần cứng gia tốc / va chạm té ngã.
        """
        if vibration_level >= threshold:
            desc = f"Phát hiện chấn động mạnh ({vibration_level:.2f}g) nghi ngờ té ngã"
            self.tts.speak(desc, priority="ALERT")
            self.sos_engine.trigger_incident(
                trigger_type="FALL_DETECTED",
                description=desc,
            )

    def run_medical_audio_loop(self):
        """
        Luồng nền giám sát âm thanh hô hấp (tiếng ho / khò khè).
        """
        import numpy as np
        while self.running:
            # Thu âm 2s âm thanh nền (giả lập mẫu)
            dummy_sample = np.random.uniform(-0.1, 0.1, size=(32000,)).astype(np.float32)
            cough_res = self.cough_classifier.predict_audio_buffer(dummy_sample, sr=16000)
            if cough_res["burst_detected"]:
                self.tts.speak(cough_res["message"], priority="ALERT")
                self.sos_engine.trigger_incident(
                    trigger_type="RESPIRATORY_DISTRESS",
                    description=cough_res["message"],
                )
            time.sleep(2.0)

    def start(self):
        self.running = True
        self.audio_thread = threading.Thread(target=self.run_medical_audio_loop, daemon=True)
        self.audio_thread.start()
        print("[Pipeline] WAYFINDER đã khởi động toàn bộ 5 phân hệ (Vision + Medicine + Audio + BLE + Smart SOS).")

    def stop(self):
        self.running = False
        print("[Pipeline] WAYFINDER đã dừng an toàn.")


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    sample_map = str(base_dir / "train_data" / "raw" / "indoor_maps" / "sample_map.json")
    sample_profile = str(base_dir / "configs" / "medical_profile_sample.json")

    pipeline = BlindAssistPipeline(
        map_path=sample_map,
        profile_path=sample_profile,
        caregiver_endpoint="https://api.wayfinder.local/alerts",
    )
    pipeline.start()

    print("\n--- 1. Thử nghiệm giọng nói tìm đường ---")
    pipeline.handle_voice_command("Tìm đường ra cửa chính")

    print("\n--- 2. Thử nghiệm kiểm tra thuốc ---")
    pipeline.scan_medicine_box(["Amlodipine 5mg", "1 viên/ngày sau ăn sáng", "HSD: 12/2027"])

    print("\n--- 3. Thử nghiệm té ngã & ngắt gia tốc ---")
    pipeline.handle_vibration_interrupt(3.6)

    pipeline.stop()
