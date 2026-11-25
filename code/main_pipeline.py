"""
Bộ điều phối trung tâm (Orchestrator) cho hệ thống hỗ trợ người khiếm thị
theo định hướng Web – App – Theo dõi Lối sống & Smart SOS (Phiên bản Khung Demo).
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Optional

from map_vision.drift_detector import MapDriftDetector
from map_vision.depth_estimator import MetricDepthEstimator
from map_vision.localizer import IndoorLandmarkLocalizer
from medicine_ocr.medicine_checker import MedicineSafetyChecker
from medicine_ocr.blister_detector import BlisterPackDetector
from vnd_currency.currency_recognizer import VNDCurrencyRecognizer
from lifestyle_tracker.activity_monitor import LifestyleMonitor
from lifestyle_tracker.step_counter import PhoneSensorStepCounter
from voice_io.stt_engine import VoiceSTTEngine
from voice_io.tts_engine import VoiceTTSEngine
from sos_engine.notifier import CaregiverNotifier
from sos_engine.smart_sos import SmartSOSEngine
from context_brain.coordinator import ContextAwareCoordinator
from api.hardware import detect_hardware_profile


class BlindAssistPipeline:
    def __init__(self, config_path: str, map_path: str, caregiver_endpoint: str):
        self.config_path = config_path
        self.map_path = map_path
        self.config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.hardware = detect_hardware_profile(configure_threads=True)

        # 1. Map Vision & Indoor Localization (tự động chọn GPU/CPU theo cấu hình máy)
        self.drift_detector = MapDriftDetector(reference_map_path=map_path)
        self.depth_estimator = MetricDepthEstimator(device=self.hardware["torch_device"])
        self.localizer = IndoorLandmarkLocalizer(reference_map_path=map_path)

        # 2. Medicine OCR + Hybrid Safety Checker & Currency Recognizer
        self.medicine_checker = MedicineSafetyChecker(profile_path=config_path)
        self.blister_detector = BlisterPackDetector()
        self.currency_recognizer = VNDCurrencyRecognizer(enable_ocr=True)

        # 3. Lifestyle Tracker & Phone Step Counter
        self.lifestyle = LifestyleMonitor(self.config.get("lifestyle_baseline", {}), auto_load=True)
        self.step_counter = PhoneSensorStepCounter()

        # 4. Voice I/O & Smart SOS
        self.stt = VoiceSTTEngine(device=self.hardware["stt_device"])
        self.tts = VoiceTTSEngine()
        caregiver_url = os.getenv("CAREGIVER_WEBHOOK_URL") or caregiver_endpoint
        self.notifier = CaregiverNotifier(endpoint=caregiver_url)
        self.sos_engine = SmartSOSEngine(profile_data=self.config, notifier=self.notifier)

        # 5. Master Context Brain (Bộ não điều phối chủ động liên tục & kiểm soát xung đột)
        self.brain = ContextAwareCoordinator(pipeline=self)

    def handle_voice_navigation(
        self,
        command_text: str,
        observations: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Luồng định hướng: nhận lệnh giọng nói, định vị mốc cố định và kiểm tra sai lệch bản đồ."""
        intent = self.stt.classify_intent(command_text)
        if intent["intent"] == "SOS_TRIGGER":
            sos_state = self.sos_engine.start_verification(trigger_reason=f"Từ khóa giọng nói: {command_text}")
            return self.tts.speak(sos_state["prompt"])

        if intent["intent"] == "SOS_CANCEL":
            res = self.sos_engine.cancel_sos()
            return self.tts.speak(res["message"])

        drift_result = self.drift_detector.check_drift(detected_objects=observations)
        position = self.localizer.estimate_user_position(observations or [])
        pos_text = f" Vị trí ước lượng: ({position['x_m']}m, {position['y_m']}m)." if position else ""

        if drift_result["has_drift"]:
            return self.tts.speak(f"Cảnh báo: {drift_result['message']}{pos_text}")
        return self.tts.speak(f"Đã nhận lệnh '{command_text}'. Lối đi an toàn.{pos_text}")

    def handle_medicine_scan(self, raw_lines: List[str], ocr_confidence: float = 1.0) -> Dict[str, Any]:
        """Luồng nhận diện & kiểm tra an toàn thuốc."""
        result = self.medicine_checker.evaluate_medicine(raw_lines=raw_lines, ocr_confidence=ocr_confidence)
        self.tts.speak(result["voice_prompt"])
        return result

    def check_lifestyle_status(
        self,
        distance_km: float,
        inactive_minutes: int,
        actual_wakeup_time: Optional[str] = None,
        is_phone_charging: bool = False,
        medication_adherence_rate: float = 1.0,
    ) -> Dict[str, Any]:
        """Luồng theo dõi lối sống: km/ngày, khung giờ dậy, uống thuốc & phát hiện bất thường."""
        status = self.lifestyle.evaluate_daily_activity(
            distance_km=distance_km,
            minutes_since_last_activity=inactive_minutes,
            actual_wakeup_time=actual_wakeup_time,
            is_phone_charging=is_phone_charging,
            medication_adherence_rate=medication_adherence_rate,
        )
        if status["has_anomaly"]:
            self.notifier.send_alert(
                alert_type="LIFESTYLE_ANOMALY",
                message="; ".join(status["alerts"]),
            )
        return status

    def handle_fall_or_sos(
        self,
        trigger_reason: str,
        gps: Optional[Dict[str, float]] = None,
        force_escalate: bool = False,
    ) -> Dict[str, Any]:
        """
        Kích hoạt quy trình Smart SOS:
        - Mặc định CHỈ bắt đầu đếm ngược xác minh 15–30s và hỏi thăm bằng giọng nói.
        - Chỉ leo thang khi gọi `escalate_if_expired()` sau khi hết hạn hoặc khi `force_escalate=True`.
        """
        verify_state = self.sos_engine.start_verification(trigger_reason=trigger_reason, gps=gps)
        self.tts.speak(verify_state["prompt"])
        if force_escalate:
            return self.escalate_if_expired(force=True)
        return verify_state

    def escalate_if_expired(self, force: bool = False) -> Dict[str, Any]:
        """Kiểm tra hết hạn xác minh ở backend; chỉ phát còi & gửi SOS khi đã hết giờ hoặc force=True."""
        result = self.sos_engine.escalate_sos(force=force)
        if result["status"] == "ESCALATED":
            self.tts.play_emergency_siren(result["local_alarm_text"])
        return result

    def process_continuous_frame(
        self,
        frame_bgr: Any,
        forced_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Nhận diện chủ động liên tục (Active Continuous Perception) qua Bộ não điều phối.
        Phân tầng và chống xung đột giữa các module.
        """
        return self.brain.process_continuous_frame(frame_bgr=frame_bgr, forced_mode=forced_mode)


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    app = BlindAssistPipeline(
        config_path=str(base / "configs" / "medical_profile_sample.json"),
        map_path=str(base / "configs" / "indoor_map_sample.json"),
        caregiver_endpoint="https://api.example.com/alerts",
    )
    print(
        app.handle_voice_navigation(
            "Tìm đường ra cửa",
            observations=[
                {"label": "door", "distance_m": 2.5, "angle_deg": 0.0},
                {"label": "dining_table", "distance_m": 1.5, "angle_deg": 45.0},
            ],
        )
    )
    print(app.handle_medicine_scan(["Amlodipine 5mg", "HSD: 12/2027"]))
    print(
        app.check_lifestyle_status(
            distance_km=1.4,
            inactive_minutes=30,
            actual_wakeup_time="06:45",
        )
    )
