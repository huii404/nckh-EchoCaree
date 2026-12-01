"""Regression coverage for one-household auth and bounded core inputs."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CODE_DIR = REPO_ROOT / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from api.auth_db import AuthDatabase
from api.server import ApiRequestBodyLimitMiddleware, MAX_IMAGE_JSON_BYTES
from context_brain.coordinator import ContextAwareCoordinator
from lifestyle_tracker.step_counter import validate_sensor_payload
from lifestyle_tracker.activity_monitor import LifestyleMonitor


class TestDeepBugFixes(unittest.TestCase):
    def test_registration_is_a_single_atomic_bootstrap(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            auth = AuthDatabase(Path(temp_dir) / "auth.sqlite3")
            self.assertFalse(auth.has_users())

            def try_register(username: str):
                try:
                    auth.register_user(username=username, password="secret123", full_name=username)
                    return "created"
                except ValueError:
                    return "closed"

            with ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = list(pool.map(try_register, ("caregiver_a", "caregiver_b")))
            self.assertCountEqual(outcomes, ["created", "closed"])
            self.assertTrue(auth.has_users())
            with self.assertRaisesRegex(ValueError, "đăng ký công khai đã đóng"):
                auth.register_user(username="intruder", password="secret123", full_name="Intruder")

    def test_sensor_validator_rejects_huge_finite_values(self):
        clean, error = validate_sensor_payload({"ax": 1e200, "ay": 0, "az": 9.8})
        self.assertIsNone(clean)
        self.assertIn("vượt giới hạn", error)

    def test_activity_monitor_handles_missing_distance_with_loaded_model(self):
        class ModelStub:
            def decision_function(self, _features):
                return [0.0]

            def predict(self, _features):
                return [0]

        monitor = LifestyleMonitor({}, auto_load=False)
        monitor.pyod_model = ModelStub()
        result = monitor.evaluate_daily_activity(
            distance_km=None,
            minutes_since_last_activity=30,
            actual_wakeup_time="06:30",
            medication_adherence_rate=1.0,
        )
        self.assertEqual(result["pyod_status"], "input_missing")

    def test_sos_mode_does_not_wait_for_inference_lock(self):
        brain = ContextAwareCoordinator()
        generation = brain.emergency_generation()
        brain._lock.acquire()
        try:
            brain.set_emergency_mode(True)
        finally:
            brain._lock.release()
        self.assertEqual(brain.current_state.value, "EMERGENCY_SOS")
        self.assertTrue(brain._emergency_event.is_set())
        self.assertEqual(brain.emergency_generation(), generation + 1)

    def test_api_body_limit_catches_chunked_oversize_before_handler(self):
        messages = [
            {"type": "http.request", "body": b"a" * 600_000, "more_body": True},
            {"type": "http.request", "body": b"b" * 450_000, "more_body": False},
        ]
        sent = []
        called = False

        async def receive():
            return messages.pop(0)

        async def send(message):
            sent.append(message)

        async def application(scope, receive_inner, send_inner):
            nonlocal called
            called = True

        asyncio.run(ApiRequestBodyLimitMiddleware(application)(
            {"type": "http", "path": "/api/v1/auth/login"}, receive, send
        ))
        self.assertFalse(called)
        self.assertEqual(sent[0]["status"], 413)

    def test_image_body_limit_is_larger_than_json_api_limit(self):
        self.assertGreater(MAX_IMAGE_JSON_BYTES, 1024 * 1024)

    def test_http_api_requires_session_and_registration_closes_after_bootstrap(self):
        from fastapi.testclient import TestClient
        import api.server as server

        original_db = server.auth_db
        original_sync = server._sync_pipeline_profile_for_user
        original_broadcast = server.broadcast_dashboard_update
        with tempfile.TemporaryDirectory() as temp_dir:
            server.auth_db = AuthDatabase(Path(temp_dir) / "auth.sqlite3")
            server._sync_pipeline_profile_for_user = lambda user_id: ({"full_name": "Patient"}, [])

            async def no_broadcast():
                return None

            server.broadcast_dashboard_update = no_broadcast
            try:
                client = TestClient(server.app)
                self.assertEqual(client.get("/api/v1/logs/recent").status_code, 401)
                self.assertTrue(client.get("/api/v1/auth/registration-status").json()["available"])
                first = client.post("/api/v1/auth/register", json={
                    "username": "caregiver", "password": "secret123", "full_name": "Caregiver"
                })
                self.assertEqual(first.status_code, 200, first.text)
                self.assertIn("httponly", first.headers["set-cookie"].lower())
                self.assertFalse(client.get("/api/v1/auth/registration-status").json()["available"])
                second = client.post("/api/v1/auth/register", json={
                    "username": "intruder", "password": "secret123", "full_name": "Intruder"
                })
                self.assertEqual(second.status_code, 409, second.text)
                self.assertEqual(client.get("/api/v1/logs/recent").status_code, 200)
            finally:
                server.auth_db = original_db
                server._sync_pipeline_profile_for_user = original_sync
                server.broadcast_dashboard_update = original_broadcast

    def test_anonymous_sensor_and_camera_websockets_are_rejected(self):
        import api.server as server

        class AnonymousSocket:
            cookies = {}
            headers = {"host": "localhost:8000", "origin": "http://localhost:8000"}
            close_args = None

            async def close(self, **kwargs):
                self.close_args = kwargs

        for endpoint in (server.websocket_phone_sensors, server.websocket_vision_camera):
            socket = AnonymousSocket()
            asyncio.run(endpoint(socket))
            self.assertEqual(socket.close_args["code"], 1008)


if __name__ == "__main__":
    unittest.main()
