"""
Bộ kiểm thử đơn vị cho Module Context Brain & Priority TTS Engine.
Kiểm tra:
1. Nhận diện chủ động liên tục (Active Continuous Perception).
2. Điều phối tầng bậc (Cascade Execution) & Tránh xung đột tài nguyên.
3. Telemetry thời gian thực (FPS, Latency Breakdown, Overlay).
4. Audio Priority Queue, De-duplication, và Preemption Cancel.
"""

import sys
import time
import unittest
from pathlib import Path

import numpy as np

# Đảm bảo import đúng từ thư mục code
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from context_brain.coordinator import BrainState, ContextAwareCoordinator
from main_pipeline import BlindAssistPipeline
from voice_io.tts_engine import PriorityLevel, VoiceTTSEngine


class TestContextBrainAndPriorityTTS(unittest.TestCase):
    def setUp(self) -> None:
        base = Path(__file__).resolve().parent.parent
        self.config_path = str(base / "configs" / "medical_profile_sample.json")
        self.map_path = str(base / "configs" / "indoor_map_sample.json")
        self.pipeline = BlindAssistPipeline(
            config_path=self.config_path,
            map_path=self.map_path,
            caregiver_endpoint="http://127.0.0.1:8000/webhook",
        )
        self.coordinator = ContextAwareCoordinator(pipeline=self.pipeline)

    def test_tts_priority_deduplication_and_preemption(self) -> None:
        """Kiểm tra Audio Priority Queue, Cooldown 3s và Preemption ngắt lời."""
        spoken_events = []
        tts = VoiceTTSEngine(
            on_speak=lambda text: spoken_events.append(text),
            cooldown_sec=2.0,
            quiet=True,
        )

        # 1. Phát bình thường
        res1 = tts.speak("Lối đi an toàn.", priority=PriorityLevel.INFO)
        self.assertEqual(res1, "Lối đi an toàn.")
        time.sleep(0.05)
        self.assertIn("Lối đi an toàn.", spoken_events)

        # 2. Phát lại cùng câu ngay lập tức -> Phải bị de-duplication chặn (không dispatch thêm lần 2)
        spoken_len_before = len(spoken_events)
        res2 = tts.speak("Lối đi an toàn.", priority=PriorityLevel.INFO)
        self.assertEqual(res2, "Lối đi an toàn.")
        time.sleep(0.05)
        self.assertEqual(len(spoken_events), spoken_len_before, "Phải chặn lặp lại câu trùng trong thời gian cooldown")

        # 3. Phát câu khẩn cấp (CRITICAL) -> Phải lập tức vượt qua cooldown và phát ngay
        tts.speak("Cảnh báo SOS! Phát hiện té ngã.", priority=PriorityLevel.CRITICAL)
        time.sleep(0.05)
        self.assertIn("Cảnh báo SOS! Phát hiện té ngã.", spoken_events)

        # 4. Kiểm tra lịch sử
        hist = tts.get_history()
        self.assertGreaterEqual(len(hist["spoken_history"]), 2)
        critical_items = [h for h in hist["spoken_history"] if h.get("is_critical")]
        self.assertEqual(len(critical_items), 1)

    def test_fast_scene_gatekeeper(self) -> None:
        """Kiểm tra bộ phân tầng Gatekeeper nhận diện đặc trưng ảnh."""
        # A. Khung hình trống
        empty_state, meta = self.coordinator._fast_scene_gatekeeper(np.array([]))
        self.assertEqual(empty_state, BrainState.IDLE)

        # B. Khung hình thường (không gian rộng, ít cạnh) -> Spatial Navigation
        normal_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        state_nav, meta_nav = self.coordinator._fast_scene_gatekeeper(normal_frame)
        self.assertEqual(state_nav, BrainState.NAV_OBSTACLES)

    def test_process_continuous_frame_telemetry(self) -> None:
        """Kiểm tra quy trình nhận diện chủ động liên tục và sinh Telemetry đầy đủ."""
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)

        # Chạy nhận diện chủ động
        result = self.coordinator.process_continuous_frame(frame)

        self.assertEqual(result["status"], "OK")
        self.assertIn("brain_state", result)
        self.assertIn("telemetry", result)

        telemetry = result["telemetry"]
        self.assertIn("fps", telemetry)
        self.assertIn("latency_ms", telemetry)
        self.assertTrue(telemetry.get("cpu_contention_guarded"))

        breakdown = telemetry["breakdown"]
        self.assertIn("gatekeeper_ms", breakdown)
        self.assertIn("vision_ms", breakdown)
        self.assertIn("depth_ms", breakdown)
        self.assertIn("ocr_ms", breakdown)
        self.assertIn("total_ms", breakdown)

        # Kiểm tra Overlay cấu trúc
        self.assertIn("overlay", result)
        self.assertIsInstance(result["overlay"]["boxes"], list)

    def test_emergency_sos_preemption_in_brain(self) -> None:
        """Kiểm tra khi kích hoạt SOS, Bộ não lập tức đóng băng các model thị giác nặng."""
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)

        # Kích hoạt chế độ khẩn cấp
        self.coordinator.set_emergency_mode(True)
        self.assertEqual(self.coordinator.current_state, BrainState.EMERGENCY_SOS)

        result = self.coordinator.process_continuous_frame(frame)
        self.assertEqual(result["status"], "SOS_ACTIVE")
        self.assertEqual(result["brain_state"], BrainState.EMERGENCY_SOS.value)
        self.assertIn("chế độ cấp cứu", result["voice_prompt"])
        self.assertEqual(result["telemetry"]["breakdown"]["ocr_ms"], 0.0)

        # Tắt chế độ khẩn cấp
        self.coordinator.set_emergency_mode(False)
        self.assertEqual(self.coordinator.current_state, BrainState.NAV_OBSTACLES)


if __name__ == "__main__":
    unittest.main()
