from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import main
from app.care_store import CareStore
from app.voice.reminders import parse_reminder


class ReminderFlowTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "care.db"
        self.store = CareStore(self.path)
        self.store.initialize()
        token, _ = self.store.create_account("Người giám hộ", "test@example.com", "", "password-test")
        self.client = TestClient(main.app, cookies={"echocare_session": token})
        self.addCleanup(self.client.close)
        self.enterContext(patch.object(main, "care_store", self.store))
        self.clock = self.enterContext(patch.object(main.time, "time", return_value=1800000000))

    def voice(self, text, **payload):
        response = self.client.post("/api/v1/voice/command", json={"text": text, **payload})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def items(self):
        response = self.client.get("/api/v1/care/reminders")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["items"]

    def claim(self):
        return self.client.post("/api/v1/care/reminders/claim").json()["item"]

    def playing(self, item):
        return self.client.post(f"/api/v1/care/reminders/{item['id']}/playing",
                                params={"lease": item["claimed_until"]}).json()["recorded"]

    def test_timer_confirmation_snooze_finish_and_persistence(self):
        command = "Nhắc tôi kiểm tra máy giặt sau 10 giây"
        self.assertTrue(self.voice(command)["confirm_reminder"])
        self.assertEqual(self.items(), [])
        self.voice(command, confirm_reminder=True)
        item = self.items()[0]
        self.assertEqual(item["title"], "kiểm tra máy giặt")
        self.assertEqual(item["due_at"], self.clock.return_value + 10)
        self.assertIsNone(self.claim())
        self.clock.return_value += 10
        claimed = self.claim()
        self.assertIsNone(self.claim())
        self.assertEqual(self.items()[0]["status"], "pending")
        self.assertTrue(self.playing(claimed))
        self.assertFalse(self.playing(claimed))
        self.assertEqual(self.items()[0]["status"], "delivered")
        self.voice("Hoãn 5 phút")
        rows = CareStore(self.path).list_reminders(1)
        self.assertEqual({row["status"] for row in rows}, {"pending", "snoozed"})
        self.assertEqual(rows[0]["due_at"], self.clock.return_value + 300)
        self.clock.return_value += 300
        self.assertTrue(self.playing(self.claim()))
        self.voice("Xong")
        self.assertEqual({row["status"] for row in self.items()}, {"done", "snoozed"})

    def test_camera_transcript_with_missing_period(self):
        response = self.voice("đặt giờ nghỉ lúc 3")
        self.assertTrue(response["clarify_period"])
        self.assertEqual(self.items(), [])
        self.assertTrue(self.voice("đặt giờ nghỉ lúc 3 chiều")["confirm_reminder"])
        self.voice("đặt giờ nghỉ lúc 3 chiều", confirm_reminder=True)
        self.assertEqual(self.items()[0]["title"], "nghỉ")

    def test_daily_clock_and_cancel_series(self):
        self.voice("Nhắc tôi nghỉ lúc 15:30 mỗi ngày", confirm_reminder=True)
        first = self.items()[0]
        self.assertEqual(first["daily"], 1)
        self.clock.return_value = first["due_at"]
        self.assertTrue(self.playing(self.claim()))
        future = next(row for row in self.items() if row["status"] == "pending")
        self.assertEqual(future["due_at"] - first["due_at"], 86400)
        self.voice(f"Hủy lời nhắc số {future['id']}")
        self.assertEqual({row["status"] for row in self.items()}, {"cancelled"})

    def test_unplayed_reminder_can_be_reclaimed_and_old_lease_rejected(self):
        self.voice("Hẹn giờ 1 giây", confirm_reminder=True)
        self.clock.return_value += 1
        old = self.claim()
        self.clock.return_value += 30
        new = self.claim()
        self.assertEqual(old["id"], new["id"])
        self.assertFalse(self.playing(old))
        self.assertTrue(self.playing(new))

    def test_account_required_and_commands_stay_in_reminder_mode(self):
        with TestClient(main.app) as guest:
            self.assertEqual(guest.get("/api/v1/care/reminders").status_code, 401)
        self.assertEqual(self.voice("mở nhạc", reminder_only=True)["intent"], "reminder")
        self.assertIsNone(parse_reminder("nhạc thư giãn", self.clock.return_value))
        self.voice("Hẹn giờ 0 phút", confirm_reminder=True)
        self.assertEqual(self.items(), [])

