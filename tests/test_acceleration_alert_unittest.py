from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from app import main
from app.care_store import CareStore


class AccelerationAlertTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.store = CareStore(Path(directory) / "care.db")
        self.store.initialize()
        token, _ = self.store.create_account("Account", "account@example.com", "", "password-test")
        self.enterContext(patch.object(main, "care_store", self.store))
        self.send = self.enterContext(patch.object(main, "send_acceleration_email"))
        self.client = TestClient(main.app, cookies={"echocare_session": token})
        self.addCleanup(self.client.close)

    def test_repeated_simulations_do_not_block_real_alert(self):
        # Exercise the existing legacy state row, including SQLite's id=1 CHECK.
        self.assertTrue(self.store.record_acceleration_alert(30, 24, False, 1))
        for _ in range(2):
            response = self.client.post("/api/v1/care/alerts/acceleration", json={"simulated": True})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertTrue(response.json()["email_sent"])
        self.assertEqual(self.send.call_count, 2)
        with self.store._connection() as db:
            db.execute("UPDATE sensor_alert_state SET last_triggered_at='2000-01-01T00:00:00+00:00'")
        self.assertTrue(self.store.record_acceleration_alert(30, 24, False, 1))
        self.assertFalse(self.store.record_acceleration_alert(30, 24, False, 1))

    def test_simulation_does_not_set_cooldown_and_uses_caregiver_email(self):
        self.store.save_profile({"caregiver": {"full_name": "Guardian", "email": "guardian@example.com"}}, 1)
        response = self.client.post("/api/v1/care/alerts/acceleration", json={"simulated": True})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(self.send.call_args.args[1:3], ("guardian@example.com", "Guardian"))
        self.assertTrue(self.store.record_acceleration_alert(30, 24, False, 1))


if __name__ == "__main__":
    unittest.main()
