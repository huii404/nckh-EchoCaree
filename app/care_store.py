from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
from pathlib import Path
import secrets
import sqlite3
from contextlib import contextmanager
from typing import Any


class CareStore:
    """Small local SQLite store for household, patient and care history."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @contextmanager
    def _connection(self):
        connection = self.connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as db:
            db.execute("PRAGMA foreign_keys = OFF")
            self._create_base_schema(db)
            self._migrate_legacy_schema(db)
            self._create_account_indexes(db)
            reminder_columns = {row["name"] for row in db.execute("PRAGMA table_info(reminder)")}
            if "claimed_until" not in reminder_columns:
                db.execute("ALTER TABLE reminder ADD COLUMN claimed_until INTEGER")
            db.execute("PRAGMA foreign_keys = ON")

    @staticmethod
    def _create_base_schema(db: sqlite3.Connection) -> None:
        """Create only the account table first so legacy records can be migrated safely."""
        db.execute("""CREATE TABLE IF NOT EXISTS local_account (
            id INTEGER PRIMARY KEY CHECK (id = 1), full_name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE COLLATE NOCASE, phone TEXT NOT NULL DEFAULT '',
            password_hash TEXT NOT NULL, session_hash TEXT, session_expires_at TEXT,
            created_at TEXT NOT NULL)""")

    @staticmethod
    def _create_account_indexes(db: sqlite3.Connection) -> None:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS reminder (
            id INTEGER PRIMARY KEY, account_id INTEGER NOT NULL REFERENCES local_account(id),
            title TEXT NOT NULL, due_at INTEGER NOT NULL, daily INTEGER NOT NULL DEFAULT 0,
            series_id INTEGER, next_daily_at INTEGER, status TEXT NOT NULL DEFAULT 'pending',
            delivered_at INTEGER, responded_at INTEGER, claimed_until INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_reminder_due ON reminder(account_id, status, due_at);
        CREATE INDEX IF NOT EXISTS idx_medication_account ON medication(account_id, active, reminder_time);
        CREATE INDEX IF NOT EXISTS idx_health_note_account ON health_note(account_id, id DESC);
        CREATE INDEX IF NOT EXISTS idx_care_event_account ON care_event(account_id, id DESC);
        """)

    @staticmethod
    def _migrate_legacy_schema(db: sqlite3.Connection) -> None:
        """Upgrade the previous single-household schema without losing its records."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        tables = {
            "caregiver_account": "id INTEGER PRIMARY KEY AUTOINCREMENT, account_id INTEGER NOT NULL UNIQUE REFERENCES local_account(id), full_name TEXT NOT NULL DEFAULT '', email TEXT NOT NULL DEFAULT '', phone TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL",
            "patient_profile": "id INTEGER PRIMARY KEY AUTOINCREMENT, account_id INTEGER NOT NULL UNIQUE REFERENCES local_account(id), full_name TEXT NOT NULL DEFAULT '', date_of_birth TEXT NOT NULL DEFAULT '', vision_status TEXT NOT NULL DEFAULT '', medical_notes TEXT NOT NULL DEFAULT '', updated_at TEXT NOT NULL",
            "medication": "id INTEGER PRIMARY KEY AUTOINCREMENT, account_id INTEGER NOT NULL REFERENCES local_account(id), name TEXT NOT NULL, dose TEXT NOT NULL DEFAULT '', reminder_time TEXT NOT NULL, active INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL",
            "health_note": "id INTEGER PRIMARY KEY AUTOINCREMENT, account_id INTEGER NOT NULL REFERENCES local_account(id), note TEXT NOT NULL, created_at TEXT NOT NULL",
            "care_event": "id INTEGER PRIMARY KEY AUTOINCREMENT, account_id INTEGER NOT NULL REFERENCES local_account(id), event_type TEXT NOT NULL, message TEXT NOT NULL, created_at TEXT NOT NULL",
            "sensor_alert_state": "id INTEGER PRIMARY KEY CHECK(id=1), account_id INTEGER NOT NULL UNIQUE REFERENCES local_account(id), last_triggered_at TEXT",
        }
        for table, definition in tables.items():
            columns = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
            if not columns:
                db.execute(f"CREATE TABLE {table} ({definition})")
                continue
            if "account_id" in columns:
                continue
            temp = f"_{table}_legacy"
            db.execute(f"ALTER TABLE {table} RENAME TO {temp}")
            db.execute(f"CREATE TABLE {table} ({definition})")
            old_columns = {row[1] for row in db.execute(f"PRAGMA table_info({temp})")}
            target_columns = [part.split()[0] for part in definition.split(", ") if part.split()[0] != "PRIMARY"]
            # Keep migration explicit per table so primary keys and values remain intact.
            if table == "caregiver_account":
                db.execute(f"INSERT INTO {table}(id,account_id,full_name,email,phone,updated_at) SELECT id,1,full_name,email,phone,updated_at FROM {temp}")
            elif table == "patient_profile":
                db.execute(f"INSERT INTO {table}(id,account_id,full_name,date_of_birth,vision_status,medical_notes,updated_at) SELECT id,1,full_name,date_of_birth,vision_status,medical_notes,updated_at FROM {temp}")
            elif table == "medication":
                db.execute(f"INSERT INTO {table}(id,account_id,name,dose,reminder_time,active,created_at) SELECT id,1,name,dose,reminder_time,active,created_at FROM {temp}")
            elif table == "health_note":
                db.execute(f"INSERT INTO {table}(id,account_id,note,created_at) SELECT id,1,note,created_at FROM {temp}")
            elif table == "care_event":
                db.execute(f"INSERT INTO {table}(id,account_id,event_type,message,created_at) SELECT id,1,event_type,message,created_at FROM {temp}")
            elif table == "sensor_alert_state":
                db.execute(f"INSERT INTO {table}(id,account_id,last_triggered_at) SELECT id,1,last_triggered_at FROM {temp}")
            db.execute(f"DROP TABLE {temp}")
        # Related tables from the original schema are created after their parents have migrated.
        db.executescript("""
        CREATE TABLE IF NOT EXISTS medication_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            medication_id INTEGER NOT NULL REFERENCES medication(id) ON DELETE CASCADE,
            scheduled_for TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('taken','skipped')),
            updated_at TEXT NOT NULL, UNIQUE(medication_id, scheduled_for));
        CREATE TABLE IF NOT EXISTS medication_reminder (
            medication_id INTEGER NOT NULL REFERENCES medication(id) ON DELETE CASCADE,
            scheduled_for TEXT NOT NULL, created_at TEXT NOT NULL,
            PRIMARY KEY(medication_id, scheduled_for));
        CREATE TABLE IF NOT EXISTS patient_condition (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id INTEGER NOT NULL REFERENCES local_account(id) ON DELETE CASCADE,
            name TEXT NOT NULL, diagnosed_on TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'current', notes TEXT NOT NULL DEFAULT '',
            source TEXT NOT NULL DEFAULT 'family', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS patient_allergy (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id INTEGER NOT NULL REFERENCES local_account(id) ON DELETE CASCADE,
            allergen TEXT NOT NULL, reaction TEXT NOT NULL DEFAULT '', severity TEXT NOT NULL DEFAULT '',
            notes TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS patient_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id INTEGER NOT NULL REFERENCES local_account(id) ON DELETE CASCADE,
            event_type TEXT NOT NULL, event_date TEXT NOT NULL DEFAULT '', facility TEXT NOT NULL DEFAULT '',
            notes TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS medical_contact (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            account_id INTEGER NOT NULL REFERENCES local_account(id) ON DELETE CASCADE,
            name TEXT NOT NULL, service_type TEXT NOT NULL, specialty TEXT NOT NULL DEFAULT '',
            phone TEXT NOT NULL DEFAULT '', address TEXT NOT NULL DEFAULT '', area TEXT NOT NULL DEFAULT '',
            hours TEXT NOT NULL DEFAULT '', notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS weather_preference (
            account_id INTEGER PRIMARY KEY REFERENCES local_account(id) ON DELETE CASCADE,
            location_name TEXT NOT NULL, latitude REAL NOT NULL, longitude REAL NOT NULL,
            updated_at TEXT NOT NULL);
        """)
        # Older single-account databases always used id=1; preserve those records under that account.
        if db.execute("SELECT 1 FROM local_account WHERE id=1").fetchone():
            db.execute("UPDATE caregiver_account SET account_id=1 WHERE account_id IS NULL")
            db.execute("UPDATE patient_profile SET account_id=1 WHERE account_id IS NULL")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _password_hash(password: str, salt: bytes) -> bytes:
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 310_000)

    def has_account(self) -> bool:
        with self._connection() as db:
            return db.execute("SELECT 1 FROM local_account WHERE id=1").fetchone() is not None

    def create_account(self, full_name: str, email: str, phone: str, password: str,
                       patient: dict[str, str] | None = None) -> tuple[str, dict[str, Any]]:
        salt = secrets.token_bytes(16)
        password_hash = f"{salt.hex()}:{self._password_hash(password, salt).hex()}"
        token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc)
        expires = (now + timedelta(days=14)).isoformat(timespec="seconds")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM local_account WHERE id=1").fetchone():
                raise ValueError("account_exists")
            db.execute("""INSERT INTO local_account(id,full_name,email,phone,password_hash,session_hash,session_expires_at,created_at)
                VALUES(1,?,?,?,?,?,?,?)""", (full_name[:160], email.strip().casefold(), phone[:40], password_hash,
                                               hashlib.sha256(token.encode()).hexdigest(), expires, now.isoformat(timespec="seconds")))
            patient = patient or {}
            stamp = now.isoformat(timespec="seconds")
            db.execute("""INSERT OR IGNORE INTO caregiver_account(account_id,full_name,email,phone,updated_at)
                VALUES(?,?,?,?,?)""", (1, full_name[:160], email.strip()[:254], phone[:40], stamp))
            db.execute("""INSERT OR IGNORE INTO patient_profile(account_id,full_name,date_of_birth,vision_status,medical_notes,updated_at)
                VALUES(?,?,?,?,?,?)""", (1, patient.get("full_name", "")[:160], patient.get("date_of_birth", "")[:10],
                                             patient.get("vision_status", "")[:120], patient.get("medical_notes", "")[:4000], stamp))
        return token, {"full_name": full_name[:160], "email": email.strip(), "phone": phone[:40]}

    def login(self, email: str, password: str) -> tuple[str, dict[str, Any]] | None:
        with self._connection() as db:
            account = db.execute("SELECT * FROM local_account WHERE email=? COLLATE NOCASE", (email.strip(),)).fetchone()
            if not account:
                return None
            try:
                salt_hex, expected_hex = account["password_hash"].split(":", 1)
                actual = self._password_hash(password, bytes.fromhex(salt_hex)).hex()
            except (ValueError, TypeError):
                return None
            if not hmac.compare_digest(actual, expected_hex):
                return None
            token = secrets.token_urlsafe(32)
            expires = (datetime.now(timezone.utc) + timedelta(days=14)).isoformat(timespec="seconds")
            db.execute("UPDATE local_account SET session_hash=?,session_expires_at=? WHERE id=1",
                       (hashlib.sha256(token.encode()).hexdigest(), expires))
        return token, {"full_name": account["full_name"], "email": account["email"], "phone": account["phone"]}

    def authenticate(self, token: str | None) -> dict[str, Any] | None:
        if not token:
            return None
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        with self._connection() as db:
            row = db.execute("SELECT id,full_name,email,phone,session_expires_at FROM local_account WHERE session_hash=?",
                             (token_hash,)).fetchone()
        if not row or not row["session_expires_at"]:
            return None
        try:
            expires_at = datetime.fromisoformat(row["session_expires_at"])
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=timezone.utc)
        except (TypeError, ValueError, OverflowError):
            return None
        if expires_at <= datetime.now(timezone.utc):
            return None
        return {"id": row["id"], "full_name": row["full_name"], "email": row["email"], "phone": row["phone"]}

    def logout(self, token: str | None) -> None:
        if not token:
            return
        with self._connection() as db:
            db.execute("UPDATE local_account SET session_hash=NULL,session_expires_at=NULL WHERE session_hash=?",
                       (hashlib.sha256(token.encode()).hexdigest(),))

    def get_profile(self, account_id: int = 1) -> dict[str, Any]:
        with self._connection() as db:
            auth = db.execute("SELECT full_name,email,phone FROM local_account WHERE id=?", (account_id,)).fetchone()
            if auth:
                db.execute("INSERT OR IGNORE INTO caregiver_account(account_id,full_name,email,phone,updated_at) VALUES(?,?,?,?,?)",
                           (account_id, auth["full_name"], auth["email"], auth["phone"], self._now()))
                db.execute("INSERT OR IGNORE INTO patient_profile(account_id,updated_at) VALUES(?,?)",
                           (account_id, self._now()))
            account_row = db.execute("SELECT * FROM caregiver_account WHERE account_id=?", (account_id,)).fetchone()
            patient_row = db.execute("SELECT * FROM patient_profile WHERE account_id=?", (account_id,)).fetchone()
            account = dict(account_row) if account_row else {}
            patient = dict(patient_row) if patient_row else {}
        return {"caregiver": account, "patient": patient}

    def save_profile(self, data: dict[str, Any], account_id: int = 1) -> dict[str, Any]:
        caregiver = data.get("caregiver") or {}
        patient = data.get("patient") or {}
        now = self._now()
        with self._connection() as db:
            db.execute("""INSERT INTO caregiver_account(account_id,full_name,email,phone,updated_at) VALUES(?,?,?,?,?)
                ON CONFLICT(account_id) DO UPDATE SET full_name=excluded.full_name,email=excluded.email,
                phone=excluded.phone,updated_at=excluded.updated_at""",
                       (account_id, str(caregiver.get("full_name", ""))[:160], str(caregiver.get("email", ""))[:254], str(caregiver.get("phone", ""))[:40], now))
            db.execute("""INSERT INTO patient_profile(account_id,full_name,date_of_birth,vision_status,medical_notes,updated_at)
                VALUES(?,?,?,?,?,?) ON CONFLICT(account_id) DO UPDATE SET full_name=excluded.full_name,
                date_of_birth=excluded.date_of_birth,vision_status=excluded.vision_status,
                medical_notes=excluded.medical_notes,updated_at=excluded.updated_at""",
                       (account_id, str(patient.get("full_name", ""))[:160], str(patient.get("date_of_birth", ""))[:10],
                        str(patient.get("vision_status", ""))[:120], str(patient.get("medical_notes", ""))[:4000], now))
            self._event(db, account_id, "profile_updated", "Đã cập nhật hồ sơ người được chăm sóc và người giám hộ.")
        return self.get_profile(account_id)

    def get_medical_records(self, account_id: int) -> dict[str, list[dict[str, Any]]]:
        with self._connection() as db:
            result = {}
            for key, table in (("conditions", "patient_condition"), ("allergies", "patient_allergy"), ("history", "patient_history")):
                rows = db.execute(f"SELECT * FROM {table} WHERE account_id=? ORDER BY updated_at DESC,id DESC", (account_id,)).fetchall()
                result[key] = [dict(row) for row in rows]
        return result

    def add_medical_record(self, kind: str, data: dict[str, Any], account_id: int) -> dict[str, Any]:
        table_fields = {
            "conditions": ("patient_condition", ("name", "diagnosed_on", "status", "notes", "source")),
            "allergies": ("patient_allergy", ("allergen", "reaction", "severity", "notes")),
            "history": ("patient_history", ("event_type", "event_date", "facility", "notes")),
        }
        table, fields = table_fields[kind]
        values = [str(data.get(field, ""))[:4000 if field == "notes" else 500] for field in fields]
        now = self._now()
        columns = ",".join(("account_id", *fields, "created_at", "updated_at"))
        placeholders = ",".join("?" for _ in range(len(fields) + 3))
        with self._connection() as db:
            cursor = db.execute(f"INSERT INTO {table}({columns}) VALUES({placeholders})", (account_id, *values, now, now))
            row = db.execute(f"SELECT * FROM {table} WHERE id=? AND account_id=?", (cursor.lastrowid, account_id)).fetchone()
        return dict(row)

    def delete_medical_record(self, kind: str, record_id: int, account_id: int) -> bool:
        table = {"conditions": "patient_condition", "allergies": "patient_allergy", "history": "patient_history"}[kind]
        with self._connection() as db:
            cursor = db.execute(f"DELETE FROM {table} WHERE id=? AND account_id=?", (record_id, account_id))
        return cursor.rowcount > 0

    def list_medical_contacts(self, account_id: int) -> list[dict[str, Any]]:
        with self._connection() as db:
            return [dict(row) for row in db.execute("SELECT * FROM medical_contact WHERE account_id=? ORDER BY service_type,name", (account_id,)).fetchall()]

    def add_medical_contact(self, data: dict[str, Any], account_id: int) -> dict[str, Any]:
        fields = ("name", "service_type", "specialty", "phone", "address", "area", "hours", "notes")
        values = [str(data.get(field, ""))[:500] for field in fields]
        now = self._now()
        with self._connection() as db:
            cursor = db.execute("INSERT INTO medical_contact(account_id,name,service_type,specialty,phone,address,area,hours,notes,created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                                (account_id, *values, now, now))
            row = db.execute("SELECT * FROM medical_contact WHERE id=? AND account_id=?", (cursor.lastrowid, account_id)).fetchone()
        return dict(row)

    def delete_medical_contact(self, contact_id: int, account_id: int) -> bool:
        with self._connection() as db:
            cursor = db.execute("DELETE FROM medical_contact WHERE id=? AND account_id=?", (contact_id, account_id))
        return cursor.rowcount > 0

    def get_weather_preference(self, account_id: int) -> dict[str, Any] | None:
        with self._connection() as db:
            row = db.execute("SELECT location_name,latitude,longitude FROM weather_preference WHERE account_id=?", (account_id,)).fetchone()
        return dict(row) if row else None

    def save_weather_preference(self, location_name: str, latitude: float, longitude: float, account_id: int) -> dict[str, Any]:
        with self._connection() as db:
            db.execute("INSERT INTO weather_preference(account_id,location_name,latitude,longitude,updated_at) VALUES(?,?,?,?,?) "
                       "ON CONFLICT(account_id) DO UPDATE SET location_name=excluded.location_name,latitude=excluded.latitude,longitude=excluded.longitude,updated_at=excluded.updated_at",
                       (account_id, location_name[:160], latitude, longitude, self._now()))
        return self.get_weather_preference(account_id) or {}

    def list_medications(self, day: str, account_id: int = 1) -> list[dict[str, Any]]:
        with self._connection() as db:
            rows = db.execute("""SELECT m.*, l.status AS today_status,
                CASE WHEN r.medication_id IS NULL THEN 0 ELSE 1 END AS reminded_today
                FROM medication m LEFT JOIN medication_log l
                ON l.medication_id=m.id AND l.scheduled_for=?
                LEFT JOIN medication_reminder r
                ON r.medication_id=m.id AND r.scheduled_for=?
                WHERE m.active=1 AND m.account_id=? ORDER BY m.reminder_time, m.id""", (day, day, account_id)).fetchall()
        return [dict(row) for row in rows]

    def add_medication(self, name: str, dose: str, reminder_time: str, account_id: int = 1) -> dict[str, Any]:
        with self._connection() as db:
            cursor = db.execute("INSERT INTO medication(account_id,name,dose,reminder_time,created_at) VALUES(?,?,?,?,?)",
                                (account_id, name[:160], dose[:500], reminder_time, self._now()))
            self._event(db, account_id, "medication_added", f"Đã thêm lịch nhắc thuốc: {name[:160]} lúc {reminder_time}.")
            item = db.execute("SELECT * FROM medication WHERE id=?", (cursor.lastrowid,)).fetchone()
        result = dict(item)
        result["today_status"] = None
        return result

    def set_medication_status(self, medication_id: int, day: str, status: str, account_id: int = 1) -> dict[str, Any] | None:
        with self._connection() as db:
            medication = db.execute("SELECT * FROM medication WHERE id=? AND active=1 AND account_id=?", (medication_id, account_id)).fetchone()
            if not medication:
                return None
            db.execute("""INSERT INTO medication_log(medication_id,scheduled_for,status,updated_at)
                VALUES(?,?,?,?) ON CONFLICT(medication_id,scheduled_for) DO UPDATE SET
                status=excluded.status, updated_at=excluded.updated_at""",
                       (medication_id, day, status, self._now()))
            verb = "đã uống" if status == "taken" else "bỏ qua"
            self._event(db, account_id, f"medication_{status}", f"Đã ghi nhận {verb} thuốc {medication['name']} theo lịch {medication['reminder_time']}.")
        return next((item for item in self.list_medications(day, account_id) if item["id"] == medication_id), None)

    def delete_medication(self, medication_id: int, account_id: int = 1) -> bool:
        with self._connection() as db:
            medication = db.execute("SELECT name FROM medication WHERE id=? AND active=1 AND account_id=?", (medication_id, account_id)).fetchone()
            if not medication:
                return False
            db.execute("UPDATE medication SET active=0 WHERE id=?", (medication_id,))
            self._event(db, account_id, "medication_removed", f"Đã gỡ lịch thuốc: {medication['name']}.")
        return True

    def record_medication_reminder(self, medication_id: int, day: str, account_id: int = 1) -> bool:
        with self._connection() as db:
            item = db.execute("SELECT name, reminder_time FROM medication WHERE id=? AND active=1 AND account_id=?",
                              (medication_id, account_id)).fetchone()
            if not item:
                return False
            cursor = db.execute("INSERT OR IGNORE INTO medication_reminder(medication_id,scheduled_for,created_at) VALUES(?,?,?)",
                                (medication_id, day, self._now()))
            if cursor.rowcount:
                self._event(db, account_id, "medication_reminder", f"Đã nhắc uống {item['name']} lúc {item['reminder_time']}.")
                return True
        return False

    def record_patient_status(self, status: str, account_id: int = 1) -> None:
        messages = {"stable": "Gia đình ghi nhận người thân đang ổn định.",
                    "unwell": "Gia đình ghi nhận người thân không khỏe.",
                    "support": "Gia đình ghi nhận người thân cần hỗ trợ."}
        with self._connection() as db:
            self._event(db, account_id, f"patient_{status}", messages[status])

    def record_acceleration_alert(self, magnitude: float, threshold: float, simulated: bool = False, account_id: int = 1) -> bool:
        now = datetime.now(timezone.utc)
        stamp = now.isoformat(timespec="seconds")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if not simulated:
                previous = db.execute("SELECT last_triggered_at FROM sensor_alert_state WHERE account_id=?", (account_id,)).fetchone()
                if previous and previous["last_triggered_at"]:
                    last = datetime.fromisoformat(previous["last_triggered_at"])
                    if (now - last).total_seconds() < 60:
                        return False
            if not simulated:
                # The application currently has one local account and the legacy
                # table enforces id=1. Specify it even on an UPSERT: SQLite checks
                # the proposed row's CHECK constraint before resolving conflicts.
                db.execute("INSERT INTO sensor_alert_state(id,account_id,last_triggered_at) VALUES(1,?,?) "
                           "ON CONFLICT(account_id) DO UPDATE SET last_triggered_at=excluded.last_triggered_at", (account_id, stamp))
            kind = "acceleration_test" if simulated else "acceleration_alert"
            label = "Kiểm tra gửi cảnh báo" if simulated else "Gia tốc tăng đột ngột"
            self._event(db, account_id, kind, f"{label}: {magnitude:.1f} m/s² (ngưỡng {threshold:.1f} m/s²).")
        return True

    def save_health_note(self, note: str, account_id: int = 1) -> None:
        with self._connection() as db:
            db.execute("INSERT INTO health_note(account_id,note,created_at) VALUES(?,?,?)", (account_id, note[:4000], self._now()))
            self._event(db, account_id, "health_note", "Đã cập nhật ghi chú chăm sóc sức khỏe.")

    def list_notes(self, limit: int = 20, account_id: int = 1) -> list[dict[str, Any]]:
        with self._connection() as db:
            rows = db.execute("SELECT * FROM health_note WHERE account_id=? ORDER BY id DESC LIMIT ?", (account_id, limit)).fetchall()
        return [dict(row) for row in rows]

    def list_events(self, limit: int = 100, account_id: int = 1) -> list[dict[str, Any]]:
        with self._connection() as db:
            rows = db.execute("SELECT * FROM care_event WHERE account_id=? ORDER BY id DESC LIMIT ?", (account_id, limit)).fetchall()
        return [dict(row) for row in rows]

    def _event(self, db: sqlite3.Connection, account_id: int, event_type: str, message: str) -> None:
        db.execute("INSERT INTO care_event(account_id,event_type,message,created_at) VALUES(?,?,?,?)",
                   (account_id, event_type, message[:500], self._now()))


    def begin_voice_emergency(self, account_id: int) -> bool:
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat(timespec="seconds")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            recent = db.execute(
                """SELECT 1 FROM care_event WHERE account_id = ?
                AND event_type = 'voice_emergency' AND created_at > ? LIMIT 1""",
                (account_id, cutoff),
            ).fetchone()
            if recent:
                return False
            self._event(db, account_id, "voice_emergency", "Camera AI nhận yêu cầu hỗ trợ khẩn cấp qua mic.")
            return True

    def record_voice_emergency_result(self, account_id: int, sent: bool) -> None:
        with self._connection() as db:
            kind = "voice_emergency_sent" if sent else "voice_emergency_failed"
            message = "Đã gửi email khẩn cấp." if sent else "Chưa gửi được email khẩn cấp. Kiểm tra SMTP và email người giám hộ."
            self._event(db, account_id, kind, message)

    def list_reminders(self, account_id: int) -> list[dict[str, Any]]:
        with self._connection() as db:
            rows = db.execute("""
                SELECT * FROM reminder WHERE account_id = ?
                ORDER BY status IN ('pending', 'delivered') DESC, due_at DESC LIMIT 80
            """, (account_id,))
            return [dict(row) for row in rows]

    def create_reminder(self, account_id, title, due_at, daily):
        with self._connection() as db:
            cursor = db.execute("""
                INSERT INTO reminder(account_id, title, due_at, daily)
                VALUES (?, ?, ?, ?)
            """, (account_id, title, due_at, int(daily)))
            db.execute("UPDATE reminder SET series_id = id WHERE id = ?", (cursor.lastrowid,))
            return cursor.lastrowid

    def claim_reminder(self, account_id, now):
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT * FROM reminder WHERE account_id = ? AND status = 'pending'
                AND due_at <= ? AND COALESCE(claimed_until, 0) <= ? ORDER BY due_at, id LIMIT 1
            """, (account_id, now, now)).fetchone()
            if row is None:
                return None
            lease = now + 30
            db.execute("UPDATE reminder SET claimed_until = ? WHERE id = ?", (lease, row["id"]))
            return {**dict(row), "claimed_until": lease}

    def mark_reminder_playing(self, account_id, reminder_id, lease, now):
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT * FROM reminder WHERE account_id = ? AND id = ?
                AND status = 'pending' AND claimed_until = ?
            """, (account_id, reminder_id, lease)).fetchone()
            if row is None:
                return None
            db.execute("UPDATE reminder SET status = 'delivered', delivered_at = ? WHERE id = ?",
                       (now, row["id"]))
            if row["daily"] and row["next_daily_at"] != -1:
                base = row["next_daily_at"] or row["due_at"] + 86400
                due = base + max(0, (now - base) // 86400 + 1) * 86400
                db.execute("""
                    INSERT INTO reminder(account_id, title, due_at, daily, series_id)
                    VALUES (?, ?, ?, 1, ?)
                """, (account_id, row["title"], due, row["series_id"]))
                db.execute("UPDATE reminder SET next_daily_at = -1 WHERE id = ?", (row["id"],))
            return True

    def change_reminder(self, account_id, action, reminder_id, now, seconds=0):
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if reminder_id is None:
                row = db.execute("""
                    SELECT * FROM reminder WHERE account_id = ? AND status = 'delivered'
                    ORDER BY delivered_at DESC, id DESC LIMIT 1
                """, (account_id,)).fetchone()
            else:
                row = db.execute("""
                    SELECT * FROM reminder WHERE account_id = ? AND id = ?
                    AND status IN ('pending', 'delivered')
                """, (account_id, reminder_id)).fetchone()
            if row is None:
                return None
            if action == "cancel":
                db.execute("""
                    UPDATE reminder SET status = 'cancelled', responded_at = ?
                    WHERE account_id = ? AND series_id = ? AND status IN ('pending', 'delivered')
                """, (now, account_id, row["series_id"]))
            else:
                status = "snoozed" if action == "snooze" else "done"
                db.execute("UPDATE reminder SET status = ?, responded_at = ? WHERE id = ?",
                           (status, now, row["id"]))
                if action == "snooze":
                    db.execute("""
                        INSERT INTO reminder(account_id, title, due_at, daily, series_id, next_daily_at)
                        VALUES (?, ?, ?, ?, ?, -1)
                    """, (account_id, row["title"], now + seconds, row["daily"], row["series_id"]))
            return row["title"]
