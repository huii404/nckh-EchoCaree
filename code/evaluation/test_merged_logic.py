"""
Bộ kiểm thử logic & hồi quy (Logic Check & Regression Suite) sau khi gộp code từ test/ vào hệ thống chính.
Kiểm tra:
1. FastSpatialMedicalSearch (L1 RAM + L2 SQLite < 5ms).
2. UnifiedVisionEngine (Temporal Stabilization, Priority Arbiter, Voice Search + Pinning + Anchor, False Positive Guard).
3. FastAPI Server Regression (/api/v1/health, /phone, /, /api/v1/fast_medical_nearby, camera PC ở dashboard và mobile chỉ cảm biến).
"""

from __future__ import annotations

import sys
import time
import asyncio
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from api.geo_search import FastSpatialMedicalSearch
from context_brain.unified_vision_engine import UnifiedVisionEngine
from context_brain.coordinator import ContextAwareCoordinator


class TestMergedSystem(unittest.TestCase):
    def test_context_brain_skips_inference_during_sos(self):
        brain = ContextAwareCoordinator()
        brain.set_emergency_mode(True)
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        result = brain.process_continuous_frame(frame)
        self.assertEqual(result["status"], "SOS_ACTIVE")
        self.assertEqual(result["brain_state"], "EMERGENCY_SOS")

    def test_dashboard_camera_websocket_rejects_anonymous_session(self):
        from api.server import ws_dashboard_camera_endpoint

        class AnonymousSocket:
            cookies = {}
            close_args = None

            async def close(self, **kwargs):
                self.close_args = kwargs

        socket = AnonymousSocket()
        asyncio.run(ws_dashboard_camera_endpoint(socket))
        self.assertEqual(socket.close_args["code"], 1008)

    def test_geo_search_l2_and_l1_speed(self):
        engine = FastSpatialMedicalSearch()
        res_l2 = engine.search_nearby_fast(16.0718, 108.2144, radius_km=5.0, allow_remote_fallback=False)
        self.assertEqual(res_l2["status"], "ok")
        self.assertGreater(res_l2["total_found"], 0)
        self.assertLess(res_l2["latency_ms"], 25.0)

        res_l1 = engine.search_nearby_fast(16.0718, 108.2144, radius_km=5.0, allow_remote_fallback=False)
        self.assertEqual(res_l1["source"], "L1_MEMORY_GRID")
        self.assertLess(res_l1["latency_ms"], 5.0)

    def test_temporal_stabilization_prevents_single_frame_flicker(self):
        ai = UnifiedVisionEngine(load_models=False)
        cand = {"type": "CURRENCY", "denomination": 50000, "text_vi": "Tiền 50.000 VNĐ", "confidence": 0.92}

        self.assertIsNone(ai._stabilize_detection(cand, "currency"))
        confirmed = ai._stabilize_detection(cand, "currency")
        self.assertIsNotNone(confirmed)
        self.assertEqual(confirmed["denomination"], 50000)
        self.assertIsNotNone(ai._stabilize_detection(None, "currency"))

    def test_priority_arbiter_danger_obstacle_overrides_medicine_currency(self):
        ai = UnifiedVisionEngine(load_models=False)
        ai.detect_person_and_obstacles = lambda frame, conf_threshold=0.35: [
            {
                "type": "OBSTACLE",
                "label": "person",
                "label_vi": "Người",
                "confidence": 0.91,
                "bbox": [100, 40, 300, 350],
                "distance_m": 0.7,
                "is_danger": True,
                "color": "#ef4444",
                "is_human": True,
            }
        ]
        ai.detect_medicine = lambda *args, **kwargs: {
            "type": "MEDICINE_BLISTER",
            "label_vi": "Vỉ thuốc y tế",
            "confidence": 0.92,
            "bbox": [10, 10, 80, 80],
        }
        ai.detect_currency = lambda *args, **kwargs: None

        frame = np.full((360, 480, 3), 120, dtype=np.uint8)
        ai.process_frame_auto(frame)
        res = ai.process_frame_auto(frame)
        self.assertTrue(res["danger_proximity"])
        self.assertIn("CẢNH BÁO", res["primary_announcement"])

    def test_voice_search_pinning_and_anchor_recovery(self):
        ai = UnifiedVisionEngine(load_models=False)
        frame = np.full((360, 480, 3), 120, dtype=np.uint8)

        obs_two = [
            {"label": "laptop", "label_vi": "Laptop (Máy tính)", "confidence": 0.85, "bbox": [20, 100, 140, 220], "distance_m": 1.2},
            {"label": "laptop", "label_vi": "Laptop (Máy tính)", "confidence": 0.82, "bbox": [320, 100, 440, 220], "distance_m": 1.5},
        ]
        res1 = ai.search_target_object(frame, "tìm laptop", precomputed_obstacles=obs_two)
        self.assertEqual(res1["status"], "UNCERTAIN")
        res1 = ai.search_target_object(frame, "tìm laptop", precomputed_obstacles=obs_two)
        self.assertEqual(res1["status"], "FOUND")
        self.assertEqual(res1["direction"], "left")
        self.assertEqual(res1["earcon"], "TURN_LEFT")

        obs_shifted = [
            {"label": "laptop", "label_vi": "Laptop (Máy tính)", "confidence": 0.85, "bbox": [25, 102, 145, 222], "distance_m": 1.7},
            {"label": "laptop", "label_vi": "Laptop (Máy tính)", "confidence": 0.82, "bbox": [320, 100, 440, 220], "distance_m": 1.2},
        ]
        res2 = ai.search_target_object(frame, "tìm laptop", precomputed_obstacles=obs_shifted)
        self.assertEqual(res2["status"], "FOUND")
        self.assertEqual(res2["direction"], "left")

        res_lost = ai.search_target_object(frame, "tìm laptop", precomputed_obstacles=[])
        self.assertEqual(res_lost["status"], "NOT_FOUND")
        self.assertEqual(res_lost["direction"], "left")

    def test_blank_frame_false_positive_guard(self):
        ai = UnifiedVisionEngine(load_models=False)
        blank = np.full((360, 480, 3), 240, dtype=np.uint8)
        res = ai.process_frame_auto(blank)
        self.assertEqual(res["boxes"], [])
        self.assertFalse(res["danger_proximity"])

    def test_server_endpoints_dashboard_camera_and_mobile_sensors(self):
        from fastapi.testclient import TestClient
        from api.server import app

        client = TestClient(app)

        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)

        r_phone = client.get("/phone")
        self.assertEqual(r_phone.status_code, 200)
        self.assertNotIn("getUserMedia", r_phone.text)
        self.assertNotIn("phoneVideo", r_phone.text)

        r_dash = client.get("/")
        self.assertEqual(r_dash.status_code, 200)
        self.assertIn("btnStopCamera", r_dash.text)
        self.assertIn("liveFeed", r_dash.text)

        app_js = (REPO_ROOT / "web_caregiver" / "app.js").read_text(encoding="utf-8")
        phone_feed_js = (REPO_ROOT / "web_caregiver" / "phone_feed.js").read_text(encoding="utf-8")
        phone_js = (REPO_ROOT / "web_caregiver" / "phone_client.js").read_text(encoding="utf-8")
        camera_js = (REPO_ROOT / "web_caregiver" / "dashboard_camera.js").read_text(encoding="utf-8")
        self.assertNotIn("getUserMedia", app_js)
        self.assertNotIn("getUserMedia", phone_feed_js)
        self.assertIn("/ws/dashboard_feed", phone_feed_js)
        self.assertIn("/ws/sensors", phone_js)
        self.assertNotIn("getUserMedia", phone_js)
        self.assertIn("/ws/dashboard_camera", camera_js)
        self.assertIn("getUserMedia", camera_js)

        r_geo = client.get("/api/v1/fast_medical_nearby?lat=16.0718&lng=108.2144&radius_km=3.0")
        self.assertEqual(r_geo.status_code, 401)

    def test_yolo_currency_model_and_inference(self):
        """Kiểm tra mô hình YOLO Currency riêng biệt được nạp và phát hiện đúng định dạng."""
        from context_brain.unified_vision_engine import UnifiedVisionEngine
        import cv2

        model_pt = REPO_ROOT / "models" / "vnd_currency_yolo.pt"
        self.assertTrue(model_pt.exists(), "File vnd_currency_yolo.pt phải tồn tại trong models/")

        ai = UnifiedVisionEngine(use_gpu=False, load_models=False)
        ai._init_currency_model()
        self.assertIsNotNone(ai.yolo_currency, "YOLO Currency model phải được nạp thành công")

        # Quét thử trên 1 ảnh thật từ tập validation
        val_imgs = list((REPO_ROOT / "train_data" / "raw" / "vnd_currency_yolo" / "valid" / "images").glob("*.jpg"))
        if val_imgs:
            test_img = cv2.imread(str(val_imgs[0]))
            curr = ai.detect_currency(test_img, is_forced=True)
            self.assertIsNotNone(curr, "YOLO Currency phải phát hiện được tờ tiền trong ảnh validation")
            self.assertEqual(curr["type"], "CURRENCY")
            self.assertIn("VNĐ", curr["text_vi"])
            self.assertGreaterEqual(len(curr["bbox"]), 4)
            self.assertGreater(curr["confidence"], 0.2)
            self.assertGreater(curr["distance_m"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
