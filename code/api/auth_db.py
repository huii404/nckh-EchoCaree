"""
Quản lý cơ sở dữ liệu SQLite cho xác thực người dùng (Login/Register/Logout),
phiên đăng nhập bảo mật, Hồ sơ Y tế số và Danh bạ Người thân khẩn cấp.

Bảo mật:
- Mật khẩu được băm bằng PBKDF2-HMAC-SHA256 (200,000 vòng lặp) với salt ngẫu nhiên 16 byte.
- Token phiên đăng nhập là chuỗi ngẫu nhiên 32 byte; chỉ lưu SHA-256 hash của token trong DB.
- So sánh hash bằng `hmac.compare_digest` để chống timing attack.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


PBKDF2_ITERATIONS = 200_000
SESSION_TTL_DAYS = 7


def hash_password(password: str) -> str:
    """Băm mật khẩu với PBKDF2-HMAC-SHA256 và salt ngẫu nhiên."""
    if not password or len(password) < 6:
        raise ValueError("Mật khẩu phải có ít nhất 6 ký tự.")
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Kiểm tra mật khẩu theo thời gian hằng (constant-time)."""
    try:
        algo, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except Exception:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(dk, expected)


def hash_session_token(raw_token: str) -> str:
    """Băm token phiên trước khi lưu/tra cứu trong SQLite."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class AuthDatabase:
    """Lớp truy cập SQLite thread-safe cho tài khoản, phiên đăng nhập và hồ sơ y tế."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    yield conn
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self._db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    email TEXT UNIQUE COLLATE NOCASE,
                    full_name TEXT NOT NULL,
                    phone TEXT DEFAULT '',
                    role TEXT NOT NULL DEFAULT 'caregiver',
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    token_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash);

                CREATE TABLE IF NOT EXISTS medical_profiles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL UNIQUE REFERENCES users(id) ON DELETE CASCADE,
                    full_name TEXT NOT NULL,
                    age INTEGER,
                    blood_type TEXT DEFAULT 'Chưa rõ',
                    chronic_conditions_json TEXT NOT NULL DEFAULT '[]',
                    allergies_json TEXT NOT NULL DEFAULT '[]',
                    current_medications_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS emergency_contacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    priority INTEGER NOT NULL DEFAULT 1,
                    name TEXT NOT NULL,
                    relationship TEXT DEFAULT '',
                    phone TEXT NOT NULL,
                    email TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                UPDATE medical_profiles
                SET full_name = 'Chưa thiết lập', age = NULL, blood_type = 'Chưa rõ',
                    chronic_conditions_json = '[]', allergies_json = '[]',
                    current_medications_json = '[]', updated_at = ?
                WHERE full_name = 'Nguyen Van A (Sample)'
                """,
                (datetime.now(timezone.utc).isoformat(),),
            )

    def register_user(
        self,
        *,
        username: str,
        password: str,
        full_name: str,
        phone: str = "",
        email: Optional[str] = None,
        relationship: str = "Người giám hộ chính",
        patient_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Tạo tài khoản mới, đồng thời khởi tạo hồ sơ y tế & liên hệ người thân mặc định."""
        clean_username = str(username or "").strip()
        clean_name = str(full_name or "").strip()
        clean_phone = str(phone or "").strip()
        clean_email_value = str(email or "").strip()
        clean_email = clean_email_value or None
        clean_relationship = str(relationship or "").strip() or "Người giám hộ chính"

        if len(clean_username) < 3:
            raise ValueError("Tên đăng nhập phải có ít nhất 3 ký tự.")
        if not clean_name:
            raise ValueError("Họ tên không được để trống.")

        pw_hash = hash_password(password)
        now_iso = datetime.now(timezone.utc).isoformat()

        med_full_name = (patient_name or "").strip() or "Chưa thiết lập"

        with self._db() as conn:
            # Serialize bootstrap across threads and server processes. A plain
            # SELECT followed by INSERT allows two first-run requests to both
            # observe an empty household and create separate owners.
            conn.execute("BEGIN IMMEDIATE")
            account_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if account_count:
                raise ValueError("Household đã có caregiver chính; đăng ký công khai đã đóng.")

            existing = conn.execute(
                "SELECT id FROM users WHERE username = ? OR (? IS NOT NULL AND email = ?)",
                (clean_username, clean_email, clean_email),
            ).fetchone()
            if existing:
                raise ValueError("Tên đăng nhập hoặc email đã tồn tại.")

            cur = conn.execute(
                """
                INSERT INTO users (username, email, full_name, phone, role, password_hash, created_at)
                VALUES (?, ?, ?, ?, 'caregiver', ?, ?)
                """,
                (clean_username, clean_email, clean_name, clean_phone, pw_hash, now_iso),
            )
            user_id = int(cur.lastrowid)

            conn.execute(
                """
                INSERT INTO medical_profiles (
                    user_id, full_name, age, blood_type,
                    chronic_conditions_json, allergies_json, current_medications_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    med_full_name,
                    None,
                    "Chưa rõ",
                    "[]",
                    "[]",
                    "[]",
                    now_iso,
                ),
            )

            # Tự động liên kết thông tin người thân/giám hộ vừa đăng ký vào danh bạ khẩn cấp
            conn.execute(
                """
                INSERT INTO emergency_contacts (user_id, priority, name, relationship, phone, email, created_at)
                VALUES (?, 1, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    clean_name,
                    clean_relationship,
                    clean_phone or "Chưa cập nhật SĐT",
                    clean_email or "",
                    now_iso,
                ),
            )

            return self.get_user_by_id(user_id, conn=conn)  # type: ignore[return-value]

    def has_users(self) -> bool:
        """Return whether the one-household caregiver bootstrap is complete."""
        with self._db() as conn:
            return conn.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None

    def authenticate_user(self, username: str, password: str) -> Optional[Dict[str, Any]]:
        """Xác thực tài khoản bằng username hoặc email."""
        clean = str(username or "").strip()
        if not clean or not password:
            return None
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? OR email = ?",
                (clean, clean),
            ).fetchone()
            if not row or not verify_password(password, row["password_hash"]):
                return None
            return {
                "id": row["id"],
                "username": row["username"],
                "email": row["email"] or "",
                "full_name": row["full_name"],
                "phone": row["phone"] or "",
                "role": row["role"],
                "created_at": row["created_at"],
            }

    def create_session(self, user_id: int) -> str:
        """Tạo token phiên mới và lưu hash vào DB."""
        raw_token = secrets.token_urlsafe(32)
        token_hash = hash_session_token(raw_token)
        now_utc = datetime.now(timezone.utc)
        expires_utc = now_utc + timedelta(days=SESSION_TTL_DAYS)
        with self._db() as conn:
            # Dọn bớt phiên đã hết hạn
            conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now_utc.isoformat(),))
            conn.execute(
                "INSERT INTO sessions (user_id, token_hash, created_at, expires_at) VALUES (?, ?, ?, ?)",
                (user_id, token_hash, now_utc.isoformat(), expires_utc.isoformat()),
            )
        return raw_token

    def get_user_by_session(self, raw_token: Optional[str]) -> Optional[Dict[str, Any]]:
        """Tra cứu người dùng từ session token hợp lệ (chưa hết hạn)."""
        if not raw_token:
            return None
        token_hash = hash_session_token(raw_token)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._db() as conn:
            row = conn.execute(
                """
                SELECT u.id, u.username, u.email, u.full_name, u.phone, u.role, u.created_at
                FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ? AND s.expires_at >= ?
                """,
                (token_hash, now_iso),
            ).fetchone()
            if not row:
                return None
            return dict(row)

    def revoke_session(self, raw_token: Optional[str]) -> None:
        """Thu hồi phiên đăng nhập khi người dùng Logout."""
        if not raw_token:
            return
        token_hash = hash_session_token(raw_token)
        with self._db() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))

    def get_user_by_id(self, user_id: int, conn: Optional[sqlite3.Connection] = None) -> Optional[Dict[str, Any]]:
        if conn is not None:
            row = conn.execute(
                "SELECT id, username, email, full_name, phone, role, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return dict(row) if row else None
        with self._db() as own_conn:
            row = own_conn.execute(
                "SELECT id, username, email, full_name, phone, role, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_medical_profile(self, user_id: int) -> Dict[str, Any]:
        with self._db() as conn:
            row = conn.execute(
                "SELECT * FROM medical_profiles WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if not row:
                return {
                    "full_name": "Chưa thiết lập",
                    "age": None,
                    "blood_type": "Chưa rõ",
                    "chronic_conditions": [],
                    "allergies": [],
                    "current_medications": [],
                }
            return {
                "full_name": row["full_name"],
                "age": row["age"],
                "blood_type": row["blood_type"] or "Chưa rõ",
                "chronic_conditions": json.loads(row["chronic_conditions_json"] or "[]"),
                "allergies": json.loads(row["allergies_json"] or "[]"),
                "current_medications": json.loads(row["current_medications_json"] or "[]"),
                "updated_at": row["updated_at"],
            }

    def update_medical_profile(
        self,
        user_id: int,
        *,
        full_name: str,
        age: Optional[int],
        blood_type: str,
        chronic_conditions: List[str],
        allergies: List[str],
        current_medications: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        clean_name = str(full_name or "").strip() or "Người dùng"
        clean_age = age if isinstance(age, int) and not isinstance(age, bool) and 0 < age < 130 else None
        clean_blood = str(blood_type or "").strip() or "Chưa rõ"
        clean_conditions = [c.strip() for c in chronic_conditions if str(c).strip()]
        clean_allergies = [a.strip() for a in allergies if str(a).strip()]
        clean_meds: List[Dict[str, Any]] = []
        for med in current_medications:
            if not isinstance(med, dict):
                continue
            m_name = str(med.get("name") or "").strip()
            if not m_name:
                continue
            m_dosage = str(med.get("dosage") or "").strip() or "Theo chỉ định"
            raw_sched = med.get("schedule") or []
            if isinstance(raw_sched, str):
                sched = [s.strip() for s in raw_sched.split(",") if s.strip()]
            else:
                sched = [str(s).strip() for s in raw_sched if str(s).strip()]
            clean_meds.append({"name": m_name, "dosage": m_dosage, "schedule": sched})

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._db() as conn:
            conn.execute(
                """
                INSERT INTO medical_profiles (
                    user_id, full_name, age, blood_type,
                    chronic_conditions_json, allergies_json, current_medications_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    age = excluded.age,
                    blood_type = excluded.blood_type,
                    chronic_conditions_json = excluded.chronic_conditions_json,
                    allergies_json = excluded.allergies_json,
                    current_medications_json = excluded.current_medications_json,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    clean_name,
                    clean_age,
                    clean_blood,
                    json.dumps(clean_conditions, ensure_ascii=False),
                    json.dumps(clean_allergies, ensure_ascii=False),
                    json.dumps(clean_meds, ensure_ascii=False),
                    now_iso,
                ),
            )
        return self.get_medical_profile(user_id)

    def list_contacts(self, user_id: int) -> List[Dict[str, Any]]:
        with self._db() as conn:
            rows = conn.execute(
                """
                SELECT id, priority, name, relationship, phone, email, created_at
                FROM emergency_contacts
                WHERE user_id = ?
                ORDER BY priority ASC, id ASC
                """,
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_contact(
        self,
        user_id: int,
        *,
        name: str,
        phone: str,
        email: str = "",
        relationship: str = "",
        priority: int = 1,
    ) -> Dict[str, Any]:
        clean_name = str(name or "").strip()
        clean_phone = str(phone or "").strip()
        clean_relationship = str(relationship or "").strip()
        clean_email = str(email or "").strip()
        if not clean_name:
            raise ValueError("Tên người thân không được để trống.")
        if not clean_phone:
            raise ValueError("Số điện thoại không được để trống.")
        prio = max(1, min(10, int(priority)))
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._db() as conn:
            cur = conn.execute(
                """
                INSERT INTO emergency_contacts (user_id, priority, name, relationship, phone, email, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, prio, clean_name, clean_relationship, clean_phone, clean_email, now_iso),
            )
            row = conn.execute(
                "SELECT id, priority, name, relationship, phone, email, created_at FROM emergency_contacts WHERE id = ?",
                (cur.lastrowid,),
            ).fetchone()
            return dict(row)

    def delete_contact(self, user_id: int, contact_id: int) -> bool:
        with self._db() as conn:
            cur = conn.execute(
                "DELETE FROM emergency_contacts WHERE id = ? AND user_id = ?",
                (contact_id, user_id),
            )
            return cur.rowcount > 0
