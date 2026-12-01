"""
Khung sườn Backend API (Bản Demo Local) kết nối giữa:
1. Dashboard máy tính stream camera; điện thoại phụ gửi cảm biến qua WebSocket.
2. Python ML Core (BlindAssistPipeline — hiện chạy ở chế độ khung sườn/mô phỏng).
3. Giao diện Web Người giám hộ (web_caregiver/) nhận cập nhật real-time qua `/ws/caregiver`.

Lưu ý bảo mật:
- Đây là bản DEMO LOCAL (đã có xác thực session SQLite cục bộ qua `auth_db.py`, chưa có JWT/OAuth/HTTPS production). Không mở port ra Internet công khai.

Chạy thử:
    uvicorn api.server:app --app-dir code --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import hashlib
import html as html_lib
import json
import logging
import math
import os
import re
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Set, Tuple
import base64
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

import cv2
import httpx
import numpy as np

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, UploadFile, File, Query, Depends, HTTPException, status
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import Response, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field, field_validator
except ImportError as exc:  # pragma: no cover
    raise ImportError("Cần cài đặt `fastapi` và `uvicorn` từ code/requirements.txt để chạy server.") from exc

from main_pipeline import BlindAssistPipeline
from lifestyle_tracker.step_counter import validate_sensor_payload
from map_vision.haptic_alert import HapticProximityAlert
from map_vision.drift_detector import _canonical_label
from api.event_logger import DemoEventLogger
from api.alert_router import AlertRouter
from api.auth_db import AuthDatabase
from api.cpp_core import TrafficController
from api.medical_geo import _reverse_geocode_address, _fetch_overpass_medical
from context_brain.unified_vision_engine import UnifiedVisionEngine

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WEB_DIR = BASE_DIR / "web_caregiver"
LOG_DIR = BASE_DIR / "train_data" / "raw" / "lifestyle_logs"

caregiver_url = os.getenv("CAREGIVER_WEBHOOK_URL", "").strip()
default_indoor_map = LOG_DIR / "indoor_map_uploaded.json"
indoor_map_env = Path(os.getenv("ECHOCARE_INDOOR_MAP", str(default_indoor_map if default_indoor_map.exists() else "configs/indoor_map_test.json")))
indoor_map_path = indoor_map_env if indoor_map_env.is_absolute() else BASE_DIR / indoor_map_env
pipeline = BlindAssistPipeline(
    config_path=str(BASE_DIR / "configs" / "medical_profile_default.json"),
    map_path=str(indoor_map_path),
    caregiver_endpoint=caregiver_url,
)
haptic_alert_engine = HapticProximityAlert(critical_m=1.0, warning_m=1.5)
event_logger = DemoEventLogger(log_dir=LOG_DIR)
alert_router = AlertRouter(dedupe_window_sec=5.0)
unified_ai = UnifiedVisionEngine(
    load_models=True,
    currency_recognizer=getattr(pipeline, "currency_recognizer", None),
    medicine_checker=getattr(pipeline, "medicine_checker", None),
    blister_detector=getattr(pipeline, "blister_detector", None),
)
auth_db = AuthDatabase(
    db_path=LOG_DIR / "echocaree.db",
)
SESSION_COOKIE_NAME = "echocaree_session"
MAX_DASHBOARD_FRAME_BYTES = 2 * 1024 * 1024
MAX_CAMERA_FRAME_BYTES = 2 * 1024 * 1024
MAX_SENSOR_MESSAGE_BYTES = 8 * 1024
MAX_IMAGE_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_IMAGE_JSON_BYTES = 7 * 1024 * 1024
WEBSOCKET_SEND_TIMEOUT_SECONDS = 2.0
logger = logging.getLogger(__name__)

app = FastAPI(
    title="nckh-EchoCaree API (Demo Prototype)",
    description="Backend khung sườn hỗ trợ người khiếm thị & Dashboard Người giám hộ (chỉ dùng demo local)",
    version="0.3.3-realtime-ws",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
    allow_credentials=True,
)


class ApiRequestBodyLimitMiddleware:
    """Bound streamed and Content-Length API bodies before JSON/multipart parsing."""

    def __init__(self, application):
        self.application = application

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope.get("path", "").startswith("/api/v1/"):
            await self.application(scope, receive, send)
            return

        path = scope.get("path", "")
        image_route = path.startswith("/api/v1/vision/") or path in {
            "/api/v1/medicine/scan-image", "/api/v1/brain/process_frame"
        }
        max_bytes = MAX_IMAGE_JSON_BYTES if image_route else 1024 * 1024
        messages = []
        total = 0
        while True:
            message = await receive()
            if message["type"] != "http.request":
                messages.append(message)
                break
            body = message.get("body", b"")
            total += len(body)
            if total > max_bytes:
                response_body = b'{"detail":"Request body exceeds allowed size."}'
                await send({"type": "http.response.start", "status": 413, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(response_body)).encode())]})
                await send({"type": "http.response.body", "body": response_body})
                return
            messages.append(message)
            if not message.get("more_body", False):
                break

        message_index = 0

        async def replay_receive():
            nonlocal message_index
            if message_index < len(messages):
                result = messages[message_index]
                message_index += 1
                return result
            return {"type": "http.request", "body": b"", "more_body": False}

        await self.application(scope, replay_receive, send)


app.add_middleware(ApiRequestBodyLimitMiddleware)


@app.middleware("http")
async def no_cache_static_web(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/v1/"):
        public_api_paths = {
            "/api/v1/auth/register",
            "/api/v1/auth/login",
            "/api/v1/auth/logout",
            "/api/v1/auth/registration-status",
            "/api/v1/news/latest",
        }
        if path not in public_api_paths:
            user = get_optional_user(request)
            if not user:
                return JSONResponse(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    content={"detail": "Cần đăng nhập caregiver để sử dụng chức năng này."},
                )

    content_length = request.headers.get("content-length")
    is_image_route = path.startswith("/api/v1/vision/") or path in {
        "/api/v1/medicine/scan-image", "/api/v1/brain/process_frame"
    }
    try:
        if content_length and int(content_length) > (MAX_IMAGE_JSON_BYTES if is_image_route else 1024 * 1024):
            return JSONResponse(
                status_code=413,
                content={"detail": "Ảnh vượt giới hạn cho phép." if is_image_route else "Request vượt giới hạn 1 MiB."},
            )
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "Content-Length không hợp lệ."})
    response = await call_next(request)
    if path == "/" or path.endswith((".html", ".css", ".js")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


@app.get("/api/v1/auth/registration-status")
def registration_status() -> Dict[str, bool]:
    """Expose only whether the one-time caregiver bootstrap is still available."""
    return {"available": not auth_db.has_users()}

# Trạng thái mặc định ban đầu (chỉ dùng khi chưa có snapshot JSON lưu trên đĩa)
def default_caregiver_state() -> Dict[str, Any]:
    return {
        "is_demo_data": False,
        "latest_lifestyle": {
            "timestamp": None,
            "distance_km": None,
            "goal_progress_pct": None,
            "wakeup_delay_min": None,
            "actual_wakeup_time": None,
            "medication_adherence_rate": None,
            "pyod_status": "not_loaded",
            "pyod_anomaly": None,
            "severity": "UNKNOWN",
            "has_anomaly": None,
            "reminders": [],
            "alerts": [],
        },
        "lifestyle_history_7d": [],
        "latest_location": None,
        "latest_sensor": None,
        "medicine_logs": [],
        "alerts": [],
        "device_freshness": {
            "last_camera_frame_at": None,
            "last_sensor_at": None,
            "last_data_source": None,
        },
    }


caregiver_state: Dict[str, Any] = default_caregiver_state()

# Tự động khôi phục trạng thái đã lưu từ file JSON phiên trước (nếu có)
_saved_snapshot = event_logger.load_snapshot()
def _deep_merge_state(defaults: Dict[str, Any], saved: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in saved.items():
        if isinstance(defaults.get(key), dict) and isinstance(value, dict):
            _deep_merge_state(defaults[key], value)
        else:
            defaults[key] = value
    return defaults


if _saved_snapshot and isinstance(_saved_snapshot.get("caregiver_state"), dict):
    _deep_merge_state(caregiver_state, _saved_snapshot["caregiver_state"])
    pipeline.step_counter.total_steps = int(_saved_snapshot.get("total_steps", 0))
    if caregiver_state["latest_lifestyle"].get("source") not in {"phone_sensor", "lifestyle_log"}:
        caregiver_state["latest_lifestyle"] = default_caregiver_state()["latest_lifestyle"]
    caregiver_state["lifestyle_history_7d"] = []

caregiver_ws_clients: Set[WebSocket] = set()
camera_ws_clients: Set[WebSocket] = set()
dashboard_camera_sockets: Set[WebSocket] = set()
_dashboard_camera_lock = asyncio.Lock()
dashboard_feed_sockets: Set[WebSocket] = set()
_last_sensor_dashboard_broadcast_at: float = 0.0
_last_sensor_snapshot_at: float = 0.0
_last_sensor_event_log_at: float = 0.0
_dashboard_camera_mode: str = "auto"
_active_search_target: Optional[str] = None
_search_session_id: int = 0
_latest_dashboard_frame: Optional[bytes] = None
_dashboard_camera_active: bool = False
_dashboard_camera_generation: int = 0
_last_dashboard_ai_time: float = 0.0
_dashboard_ai_worker_task: Optional[asyncio.Task] = None
_CAMERA_LOG_COOLDOWN: Dict[str, float] = {}
_CAMERA_ANNOUNCEMENT_LAST_SEEN: Dict[str, float] = {}
_REMINDED_MED_SLOTS: Set[str] = set()


class MedicineScanRequest(BaseModel):
    ocr_lines: List[str] = Field(..., max_length=40)
    ocr_confidence: float = Field(default=0.9, ge=0.0, le=1.0)

    @field_validator("ocr_lines")
    @classmethod
    def bound_ocr_lines(cls, values: List[str]) -> List[str]:
        clean = [str(value).strip() for value in values]
        if any(len(value) > 500 for value in clean):
            raise ValueError("Mỗi dòng OCR không được vượt quá 500 ký tự.")
        return clean


class MedicineRemindRequest(BaseModel):
    medicine_name: str = Field(..., min_length=1, max_length=120)


class LifestyleLogRequest(BaseModel):
    distance_km: Optional[float] = Field(default=None, ge=0.0, le=1000.0)
    inactive_minutes: Optional[int] = Field(default=None, ge=0, le=1440)
    actual_wakeup_time: Optional[str] = Field(default=None, pattern=r"^(?:[01]\d|2[0-3]):[0-5]\d$")
    is_phone_charging: bool = False
    medication_adherence_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    steps_override: Optional[int] = Field(default=None, ge=0, le=100_000_000)


class SOSTriggerRequest(BaseModel):
    reason: str = Field(..., min_length=1, max_length=300)
    lat: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    lng: Optional[float] = Field(default=None, ge=-180.0, le=180.0)


class SOSEscalateRequest(BaseModel):
    force: bool = False


class LocationUpdateRequest(BaseModel):
    """Payload cập nhật vị trí GPS từ trình duyệt có quyền vị trí."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lng: float = Field(..., ge=-180.0, le=180.0)
    accuracy_m: Optional[float] = Field(default=None, ge=0.0)
    source: str = Field(default="browser_ui", max_length=60)
    timestamp: Optional[str] = None


class AlertAckRequest(BaseModel):
    actor: str = Field(default="Caregiver", max_length=120)


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)
    full_name: str = Field(..., min_length=1, max_length=120)
    phone: str = Field(default="", max_length=32)
    email: Optional[str] = Field(default=None, max_length=120)
    relationship: str = Field(default="Người giám hộ chính", max_length=64)
    patient_name: Optional[str] = Field(default=None, max_length=120)


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=1, max_length=128)


class MedicationItem(BaseModel):
    name: str
    dosage: str = "Theo chỉ định"
    schedule: List[str] = Field(default_factory=list)

    @field_validator("schedule")
    @classmethod
    def validate_schedule(cls, values: List[str]) -> List[str]:
        normalized = [str(value).strip() for value in values]
        invalid = [value for value in normalized if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", value)]
        if invalid:
            raise ValueError("Giờ nhắc phải theo định dạng HH:MM, từ 00:00 đến 23:59.")
        if len(normalized) != len(set(normalized)):
            raise ValueError("Mỗi giờ nhắc chỉ được nhập một lần cho một thuốc.")
        return normalized


class MedicalProfileUpdateRequest(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=120)
    age: Optional[int] = Field(default=None, ge=1, le=125)
    blood_type: str = Field(default="Chưa rõ", max_length=16)
    chronic_conditions: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)
    current_medications: List[MedicationItem] = Field(default_factory=list)


class EmergencyContactCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    phone: str = Field(..., min_length=3, max_length=32)
    email: str = Field(default="", max_length=120)
    relationship: str = Field(default="", max_length=64)
    priority: int = Field(default=1, ge=1, le=10)


def _extract_session_token(request: Request) -> Optional[str]:
    token = request.cookies.get(SESSION_COOKIE_NAME)
    if token:
        return token
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return None


def _request_uses_https(request: Request) -> bool:
    """Recognize HTTPS terminated by the local tunnel/proxy as well as direct TLS."""
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
    return request.url.scheme == "https" or forwarded_proto == "https"


def get_optional_user(request: Request) -> Optional[Dict[str, Any]]:
    token = _extract_session_token(request)
    return auth_db.get_user_by_session(token)


def _get_websocket_user(websocket: WebSocket) -> Optional[Dict[str, Any]]:
    """Resolve the existing HTTP session cookie during a same-origin WS handshake."""
    headers = getattr(websocket, "headers", {})
    origin = headers.get("origin")
    host = headers.get("host", "").lower()
    if not origin or urlsplit(origin).netloc.lower() != host:
        return None
    token = websocket.cookies.get(SESSION_COOKIE_NAME)
    return auth_db.get_user_by_session(token) if token else None


async def _broadcast_websocket(
    sockets: Set[WebSocket], payload: Any, *, binary: bool = False
) -> None:
    """Send to peers concurrently and evict failed/slow sockets."""
    if not sockets:
        return

    async def _send(ws: WebSocket) -> Optional[WebSocket]:
        try:
            async with asyncio.timeout(WEBSOCKET_SEND_TIMEOUT_SECONDS):
                if binary:
                    await ws.send_bytes(payload)
                elif isinstance(payload, dict):
                    await ws.send_json(payload)
                else:
                    await ws.send_text(payload)
        except Exception:
            return ws
        return None

    results = await asyncio.gather(*(_send(ws) for ws in tuple(sockets)))
    sockets.difference_update(ws for ws in results if ws is not None)


def require_current_user(request: Request) -> Dict[str, Any]:
    user = get_optional_user(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Phiên đăng nhập không hợp lệ hoặc đã hết hạn. Vui lòng đăng nhập lại.",
        )
    return user


def _sync_pipeline_profile_for_user(user_id: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Đồng bộ hồ sơ y tế & danh bạ người thân từ SQLite vào pipeline đang chạy."""
    med_profile = auth_db.get_medical_profile(user_id)
    contacts = auth_db.list_contacts(user_id)
    pipeline.config["user_profile"] = med_profile
    pipeline.config["emergency_contacts_priority"] = contacts
    if hasattr(pipeline, "medicine_checker") and isinstance(getattr(pipeline.medicine_checker, "profile_data", None), dict):
        pipeline.medicine_checker.profile_data["user_profile"] = med_profile
    if hasattr(pipeline, "sos_engine") and isinstance(getattr(pipeline.sos_engine, "profile_data", None), dict):
        pipeline.sos_engine.profile_data["user_profile"] = med_profile
        pipeline.sos_engine.profile_data["emergency_contacts_priority"] = contacts
    return med_profile, contacts


def _mark_device_freshness(source: str) -> None:
    freshness = caregiver_state.setdefault("device_freshness", {})
    now_iso = datetime.now().isoformat()
    if source == "camera":
        freshness["last_camera_frame_at"] = now_iso
    elif source == "sensor":
        freshness["last_sensor_at"] = now_iso
    elif source == "gps":
        freshness["last_location_at"] = now_iso
    freshness["last_data_source"] = source


def _record_sos_escalation(result: Dict[str, Any]) -> None:
    routed = alert_router.route_alert(
        caregiver_state["alerts"], alert_type="SOS_ESCALATED",
        message=f"SMART SOS ĐÃ LEO THANG: {result.get('local_alarm_text')}",
        severity="CRITICAL", source="sos_engine",
        is_demo=bool(caregiver_state.get("is_demo_data", True)), notifier=None,
    )
    channels = (result.get("dispatched_payload") or {}).get("channels") or {}
    event = routed.get("event")
    if event and channels:
        event["channels"].update(channels)
    event_logger.log_event("sos_escalation", {
        "status": result.get("status"), "channels": channels,
    })
def build_dashboard_snapshot() -> Dict[str, Any]:
    """Tạo snapshot trạng thái hiện tại cho REST API và dashboard WebSocket."""
    sos_state = pipeline.sos_engine.get_state()
    if sos_state and sos_state.get("status") == "VERIFYING" and sos_state.get("is_expired"):
        escalated = pipeline.escalate_if_expired(force=False)
        if escalated.get("status") == "ESCALATED" and not escalated.get("already_escalated"):
            _record_sos_escalation(escalated)
            sos_state = pipeline.sos_engine.get_state()

    return {
        "is_demo_data": caregiver_state["is_demo_data"],
        "user_profile": pipeline.config.get("user_profile", {}),
        "emergency_contacts_priority": pipeline.config.get("emergency_contacts_priority", []),
        "step_counter": {
            "total_steps": pipeline.step_counter.total_steps,
        },
        "latest_lifestyle": caregiver_state["latest_lifestyle"],
        "latest_sensor": caregiver_state.get("latest_sensor"),
        "lifestyle_history_7d": caregiver_state["lifestyle_history_7d"],
        "latest_location": caregiver_state["latest_location"],
        "medicine_logs": caregiver_state["medicine_logs"][-10:],
        "recent_medicine_logs": caregiver_state["medicine_logs"][-10:],
        "alerts": caregiver_state["alerts"][-10:],
        "recent_alerts": caregiver_state["alerts"][-10:],
        "sos_state": sos_state,
        "device_freshness": caregiver_state.get("device_freshness", {}),
    }


async def broadcast_camera_reminder(medicine_name: str, voice_prompt: str) -> None:
    """Gửi nhắc thuốc tới dashboard camera và pipeline camera phụ."""
    payload = {
        "event": "MED_REMINDER",
        "medicine_name": medicine_name,
        "voice_prompt": voice_prompt,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    }
    await _broadcast_websocket(camera_ws_clients, payload)
    camera_payload = json.dumps({"type": "MED_REMINDER", **payload}, ensure_ascii=False)
    await _broadcast_websocket(dashboard_camera_sockets, camera_payload)


async def _persist_camera_insight(
    brain_state: Optional[str],
    details: Dict[str, Any],
    voice_prompt: str,
    haptic_alert: Optional[Dict[str, Any]] = None,
    source: str = "/ws/camera",
) -> None:
    """Ghi lại các phát hiện quan trọng từ camera (thuốc, tiền, vật cản nguy hiểm) vào JSONL & snapshot."""
    now_mono = time.monotonic()
    changed = False

    if brain_state == "MEDICINE_SCAN" and details.get("medicine_name"):
        last_t = _CAMERA_LOG_COOLDOWN.get("MEDICINE_SCAN", 0.0)
        if now_mono - last_t >= 4.0:
            _CAMERA_LOG_COOLDOWN["MEDICINE_SCAN"] = now_mono
            med_entry = dict(details)
            med_entry["timestamp"] = datetime.now().strftime("%H:%M:%S")
            caregiver_state["medicine_logs"].append(med_entry)
            if len(caregiver_state["medicine_logs"]) > 20:
                caregiver_state["medicine_logs"] = caregiver_state["medicine_logs"][-20:]
            caregiver_state["recent_medicine_logs"] = caregiver_state["medicine_logs"]
            caregiver_state["alerts"] = caregiver_state["alerts"][-50:]
            caregiver_state["is_demo_data"] = False
            event_logger.log_event(
                channel=source,
                payload={"brain_state": brain_state, "medicine_name": details.get("medicine_name")},
                response={"event": "MEDICINE_SCAN", "status": details.get("status"), "voice_prompt": voice_prompt},
            )
            changed = True

    elif brain_state == "CURRENCY_SCAN" and (details.get("denomination") or details.get("total_amount")):
        last_t = _CAMERA_LOG_COOLDOWN.get("CURRENCY_SCAN", 0.0)
        if now_mono - last_t >= 4.0:
            _CAMERA_LOG_COOLDOWN["CURRENCY_SCAN"] = now_mono
            caregiver_state["is_demo_data"] = False
            caregiver_state["alerts"].append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "level": "safe",
                "message": f"[Camera] {voice_prompt}",
            })
            if len(caregiver_state["alerts"]) > 50:
                caregiver_state["alerts"] = caregiver_state["alerts"][-50:]
            event_logger.log_event(
                channel=source,
                payload={"brain_state": brain_state},
                response={"event": "CURRENCY_SCAN", "denomination": details.get("denomination"), "voice_prompt": voice_prompt},
            )
            changed = True

    elif brain_state == "NAV_OBSTACLES" and haptic_alert and haptic_alert.get("level") in ("CRITICAL", "WARNING"):
        lvl = str(haptic_alert.get("level"))
        last_t = _CAMERA_LOG_COOLDOWN.get(f"NAV_{lvl}", 0.0)
        if now_mono - last_t >= 5.0:
            _CAMERA_LOG_COOLDOWN[f"NAV_{lvl}"] = now_mono
            caregiver_state["is_demo_data"] = False
            caregiver_state["alerts"].append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "level": "danger" if lvl == "CRITICAL" else "warn",
                "message": f"[Camera {lvl}] {voice_prompt}",
            })
            event_logger.log_event(
                channel=source,
                payload={"brain_state": brain_state, "level": lvl},
                response={"event": "NAV_OBSTACLES", "min_distance_m": details.get("min_distance_m"), "voice_prompt": voice_prompt},
            )
            changed = True

    if changed:
        if len(caregiver_state["alerts"]) > 50:
            caregiver_state["alerts"] = caregiver_state["alerts"][-50:]
        event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
        await broadcast_dashboard_update()


async def _medication_scheduler_loop() -> None:
    """Kiểm tra lịch uống thuốc theo phút; đến giờ tự động phát nhắc qua TTS & Camera WS."""
    while True:
        try:
            await asyncio.sleep(30.0)
            now = datetime.now()
            day_key = now.strftime("%Y-%m-%d")
            hhmm = now.strftime("%H:%M")
            meds = (pipeline.config.get("user_profile") or {}).get("current_medications") or (
                (caregiver_state.get("user_profile") or {}).get("current_medications") or []
            )
            for m in meds:
                name = str(m.get("name") or "").strip()
                if not name:
                    continue
                for slot in (m.get("schedule") or []):
                    slot_str = str(slot).strip()
                    if slot_str == hhmm:
                        uid = f"{day_key}|{hhmm}|{name}"
                        if uid not in _REMINDED_MED_SLOTS:
                            _REMINDED_MED_SLOTS.add(uid)
                            voice_msg = f"Đến giờ uống thuốc {name} lúc {hhmm} rồi."
                            pipeline.tts.speak(voice_msg)
                            caregiver_state["alerts"].append({
                                "time": now.strftime("%H:%M:%S"),
                                "level": "warn",
                                "message": f"[Lịch tự động] {voice_msg}",
                            })
                            event_logger.log_event(
                                channel="/scheduler/medicine",
                                payload={"medicine_name": name, "schedule": hhmm},
                                response={"event": "MED_REMINDER", "voice_prompt": voice_msg},
                            )
                            event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
                            await broadcast_dashboard_update()
                            await broadcast_camera_reminder(name, voice_msg)
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("Medication scheduler iteration failed")


@app.on_event("startup")
async def _start_background_schedulers() -> None:
    global _dashboard_ai_worker_task
    asyncio.create_task(_medication_scheduler_loop())
    asyncio.create_task(_sos_expiry_loop())
    if _dashboard_ai_worker_task is None:
        _dashboard_ai_worker_task = asyncio.create_task(_dashboard_ai_worker_loop())


async def _sos_expiry_loop() -> None:
    # Poll the authoritative backend state so a lost dashboard connection cannot stop SOS escalation.
    while True:
        try:
            await asyncio.sleep(0.5)
            state = pipeline.sos_engine.get_state()
            if state and state.get("status") == "VERIFYING" and state.get("is_expired"):
                result = await asyncio.to_thread(pipeline.escalate_if_expired, False)
                if result.get("status") == "ESCALATED" and not result.get("already_escalated"):
                    _record_sos_escalation(result)
                    await broadcast_dashboard_update()
                    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
        except asyncio.CancelledError:
            break
        except Exception:
            logger.exception("SOS expiry loop failed")


async def broadcast_dashboard_update() -> None:
    """Đẩy dữ liệu mới nhất sang toàn bộ trình duyệt Người giám hộ đang mở `/ws/caregiver`."""
    if not caregiver_ws_clients:
        return
    snapshot = build_dashboard_snapshot()
    await _broadcast_websocket(
        caregiver_ws_clients, {"event": "DASHBOARD_UPDATE", "data": snapshot}
    )


def process_sensor_message(raw_payload: Any, *, count_steps: bool = True) -> Dict[str, Any]:
    """
    Xử lý 1 mẫu JSON cảm biến nhận từ /ws/sensors (được tách khỏi vòng lặp WebSocket).
    Trả về một trong 3 sự kiện chuẩn: `INVALID_PAYLOAD`, `STEP_UPDATE`, `SOS_VERIFY`.
    """
    clean, err = validate_sensor_payload(raw_payload)
    if err or clean is None:
        return {"event": "INVALID_PAYLOAD", "error": err or "Payload không hợp lệ.", "data": None}

    caregiver_state["is_demo_data"] = False
    if clean["gps"] is not None:
        caregiver_state["latest_location"] = {
            **clean["gps"],
            "accuracy_m": None,
            "source": "phone_sensor",
            "updated_at": datetime.now().isoformat(),
        }
        _mark_device_freshness("gps")
    _mark_device_freshness("sensor")
    step_state = pipeline.step_counter.process_sample(
        ax=clean["ax"],
        ay=clean["ay"],
        az=clean["az"],
        # Arrival time is authoritative. A client clock in the far future can
        # otherwise poison the detector's fall and cadence windows.
        timestamp_sec=None,
        unit=clean["unit"],
        count_steps=count_steps,
    )

    sensor_scale = 9.80665 if clean["unit"] == "g" else 1.0
    ax_ms2, ay_ms2, az_ms2 = (clean[axis] * sensor_scale for axis in ("ax", "ay", "az"))
    caregiver_state["latest_sensor"] = {
        "ax": round(ax_ms2, 3), "ay": round(ay_ms2, 3), "az": round(az_ms2, 3),
        "magnitude_ms2": round(math.hypot(ax_ms2, ay_ms2, az_ms2), 3),
        "timestamp": datetime.now().isoformat(), "source": "phone_sensor",
    }

    caregiver_state["latest_lifestyle"]["distance_km"] = step_state["distance_km"]
    caregiver_state["latest_lifestyle"]["goal_progress_pct"] = round(
        step_state["distance_km"] / max(pipeline.lifestyle.daily_goal_km, 0.1) * 100, 1
    )
    caregiver_state["latest_lifestyle"]["timestamp"] = datetime.now().isoformat()
    caregiver_state["latest_lifestyle"]["source"] = "phone_sensor"

    if step_state["fall_suspected"]:
        pipeline.brain.set_emergency_mode(True)
        sos_state = pipeline.handle_fall_or_sos(
            trigger_reason="Cảm biến điện thoại phát hiện va đập nghi té ngã",
            gps=caregiver_state["latest_location"],
            force_escalate=False,
        )
        # Định tuyến cảnh báo té ngã qua AlertRouter để chuẩn hóa severity/dedupe/ack
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="FALL_SUSPECTED",
            message="Nghi té ngã từ cảm biến điện thoại — đang đếm ngược xác minh SOS.",
            severity="CRITICAL",
            source="phone_sensor",
            is_demo=bool(caregiver_state.get("is_demo_data", True)),
            notifier=None,
            extra={"gps": caregiver_state.get("latest_location")},
        )
        return {"event": "SOS_VERIFY", "data": sos_state}

    return {"event": "STEP_UPDATE", "data": step_state}


def _set_search_target(target: Optional[str]) -> None:
    """Start a fresh search session and clear any pin/anchor from the prior query."""
    global _active_search_target, _search_session_id
    _active_search_target = target
    _search_session_id += 1


def _position_xy(position: Optional[Dict[str, Any]]) -> Optional[Tuple[float, float]]:
    """Normalize localizer result to the coordinate pair expected by drift checks."""
    if not position or position.get("confidence") in (None, "none"):
        return None
    point = position.get("position_m")
    if point is None and position.get("x_m") is not None and position.get("y_m") is not None:
        point = (position["x_m"], position["y_m"])
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        return None
    try:
        x, y = float(point[0]), float(point[1])
    except (TypeError, ValueError):
        return None
    return (x, y) if math.isfinite(x) and math.isfinite(y) else None


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "mode": "demo_prototype",
        "is_demo_data": caregiver_state["is_demo_data"],
        "hardware": getattr(pipeline, "hardware", {}),
    }


_TTS_CACHE: "OrderedDict[str, bytes]" = OrderedDict()
_TTS_CACHE_MAX = 121
NEWS_RSS_URL = "https://vnexpress.net/rss/tin-moi-nhat.rss"
_NEWS_CACHE: List[Dict[str, str]] = []
_NEWS_CACHE_AT = 0.0


@app.get("/api/v1/tts")
async def synthesize_vietnamese_tts(text: str = Query(..., min_length=1, max_length=300)) -> Response:
    """Tổng hợp giọng nói tiếng Việt tự nhiên qua edge-tts (vi-VN-HoaiMyNeural) kèm cache bộ nhớ."""
    clean = " ".join(text.strip().split())
    if clean in _TTS_CACHE:
        _TTS_CACHE.move_to_end(clean)
        return Response(content=_TTS_CACHE[clean], media_type="audio/mpeg")
    try:
        import edge_tts

        communicate = edge_tts.Communicate(clean, "vi-VN-HoaiMyNeural", rate="+8%")
        chunks: List[bytes] = []
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                chunks.append(chunk["data"])
        audio_bytes = b"".join(chunks)
        if audio_bytes:
            _TTS_CACHE[clean] = audio_bytes
            _TTS_CACHE.move_to_end(clean)
            while len(_TTS_CACHE) > _TTS_CACHE_MAX:
                _TTS_CACHE.popitem(last=False)
            return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception:
        pass
    return Response(status_code=204)


@app.get("/api/v1/news/latest")
async def get_latest_news(limit: int = Query(3, ge=1, le=5)) -> Dict[str, Any]:
    """Read short, attributed headlines and summaries from VnExpress's official RSS feed."""
    global _NEWS_CACHE, _NEWS_CACHE_AT
    now = time.monotonic()
    if now - _NEWS_CACHE_AT >= 300 or not _NEWS_CACHE:
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(8.0, connect=3.0),
                follow_redirects=True,
                headers={"User-Agent": "EchoCaree RSS reader/1.0"},
            ) as client:
                response = await client.get(NEWS_RSS_URL)
                response.raise_for_status()
            root = ET.fromstring(response.content)
            items: List[Dict[str, str]] = []
            for item in root.findall(".//item"):
                values = {
                    node.tag.rsplit("}", 1)[-1]: (node.text or "")
                    for node in item
                }
                title = re.sub(r"\s+", " ", html_lib.unescape(values.get("title", ""))).strip()
                if not title:
                    continue
                summary = html_lib.unescape(re.sub(r"<[^>]*>", " ", values.get("description", "")))
                summary = re.sub(r"\s+", " ", summary).strip()
                items.append({
                    "title": title[:240],
                    "summary": summary[:500],
                    "link": values.get("link", ""),
                    "published_at": values.get("pubDate", ""),
                })
                if len(items) >= 5:
                    break
            if not items:
                raise ValueError("RSS không có tin hợp lệ")
            _NEWS_CACHE = items
            _NEWS_CACHE_AT = now
        except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
            logger.warning("Could not load VnExpress RSS feed: %s", exc)
            if not _NEWS_CACHE:
                raise HTTPException(status_code=502, detail="Chưa lấy được bản tin RSS. Thử lại sau.") from exc
    return {"source": "VnExpress RSS", "source_url": "https://vnexpress.net/rss", "items": _NEWS_CACHE[:limit]}


@app.post("/api/v1/alerts/{event_id}/ack")
async def acknowledge_alert(event_id: str, req: Optional[AlertAckRequest] = None) -> Dict[str, Any]:
    """Ghi nhận người giám hộ đã xác nhận xem/xử lý cảnh báo."""
    actor = req.actor if req is not None else "Caregiver"
    updated = alert_router.acknowledge_alert(caregiver_state["alerts"], event_id=event_id, actor=actor)
    if updated is None:
        return {"status": "not_found", "event_id": event_id}
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return {"status": "acknowledged", "alert": updated}


@app.get("/api/v1/logs/recent")
def get_recent_ws_logs(limit: int = 50) -> Dict[str, Any]:
    """Xem/xuất N dòng log WebSocket & sự kiện gần nhất trong ngày để phục vụ demo."""
    logs = event_logger.read_recent_logs(limit=limit)
    return {"count": len(logs), "logs": logs}


@app.post("/api/v1/medicine/scan")
async def scan_medicine(req: MedicineScanRequest) -> Dict[str, Any]:
    result = pipeline.handle_medicine_scan(raw_lines=req.ocr_lines, ocr_confidence=req.ocr_confidence)
    caregiver_state["medicine_logs"].append(result)
    caregiver_state["medicine_logs"] = caregiver_state["medicine_logs"][-20:]
    is_demo = bool(caregiver_state.get("is_demo_data", True))
    if result.get("status") in ("DANGER_ALLERGY", "EXPIRED"):
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="MEDICINE_SAFETY",
            message=result.get("voice_prompt", "Cảnh báo an toàn thuốc!"),
            severity="CRITICAL",
            source="medicine_ocr",
            is_demo=is_demo,
            notifier=pipeline.notifier,
        )
    elif result.get("status") == "NEEDS_VERIFICATION":
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="MEDICINE_VERIFY",
            message=result.get("voice_prompt", "Cần xác minh thông tin thuốc."),
            severity="WARNING",
            source="medicine_ocr",
            is_demo=is_demo,
        )
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return result


@app.post("/api/v1/medicine/remind")
async def remind_medicine(req: MedicineRemindRequest) -> Dict[str, Any]:
    voice_msg = f"Đến giờ uống thuốc {req.medicine_name} rồi."
    msg = f"[Nhắc uống thuốc] Đã phát lệnh nhắc ({req.medicine_name}) ra loa/camera."
    pipeline.tts.speak(voice_msg)
    alert_router.route_alert(
        caregiver_state["alerts"],
        alert_type="MED_REMINDER",
        message=msg,
        severity="INFO",
        source="medicine_reminder",
        is_demo=bool(caregiver_state.get("is_demo_data", True)),
    )
    event_logger.log_event(
        channel="/api/v1/medicine/remind",
        payload={"medicine_name": req.medicine_name},
        response={"status": "sent", "voice_prompt": voice_msg},
    )
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    await broadcast_dashboard_update()
    await broadcast_camera_reminder(req.medicine_name, voice_msg)
    return {"status": "sent", "message": msg, "voice_prompt": voice_msg}


@app.get("/api/v1/fast_medical_nearby")
@app.get("/api/v1/medical/nearby")
async def get_nearby_medical_facilities(
    lat: Optional[float] = Query(None),
    lng: Optional[float] = Query(None),
    radius_km: float = Query(3.0, ge=1.0, le=10.0),
) -> Dict[str, Any]:
    """Dò trực tiếp cơ sở y tế quanh tọa độ qua OpenStreetMap (Overpass/Nominatim)."""
    loc = caregiver_state.get("latest_location") or {}
    use_lat = float(lat) if lat is not None else loc.get("lat")
    use_lng = float(lng) if lng is not None else loc.get("lng")

    if use_lat is None or use_lng is None:
        return {
            "status": "no_location",
            "radius_km": radius_km,
            "source": "none",
            "facilities": [],
            "message": "Chưa có tọa độ GPS hiện tại để dò cơ sở y tế.",
        }

    radius_m = int(max(1000.0, min(10000.0, float(radius_km) * 1000.0)))
    center_address = await asyncio.to_thread(_reverse_geocode_address, float(use_lat), float(use_lng))
    try:
        facilities = await asyncio.to_thread(_fetch_overpass_medical, float(use_lat), float(use_lng), radius_m)
        return {
            "status": "ok",
            "center": {"lat": float(use_lat), "lng": float(use_lng)},
            "center_address": center_address,
            "radius_km": round(radius_m / 1000.0, 1),
            "source": "openstreetmap_live",
            "facilities": facilities,
            "message": "Không tìm thấy cơ sở y tế trong bán kính đã chọn." if not facilities else "",
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "center": {"lat": float(use_lat), "lng": float(use_lng)},
            "center_address": center_address,
            "radius_km": round(radius_m / 1000.0, 1),
            "source": "openstreetmap_live",
            "facilities": [],
            "message": f"Không thể dò dữ liệu trực tiếp lúc này: {exc}",
        }


_VISION_CACHE_MAX = 64
_VISION_MED_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_VISION_CUR_CACHE: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


def _lru_cache_get(cache: OrderedDict, key: Optional[str]) -> Optional[Dict[str, Any]]:
    if not key or key not in cache:
        return None
    cache.move_to_end(key)
    return dict(cache[key])


def _lru_cache_set(cache: OrderedDict, key: Optional[str], value: Dict[str, Any]) -> None:
    if not key:
        return
    cache[key] = dict(value)
    cache.move_to_end(key)
    while len(cache) > _VISION_CACHE_MAX:
        cache.popitem(last=False)


async def _extract_frame_from_request(
    request: Request,
    file: Optional[UploadFile] = None,
) -> Optional[np.ndarray]:
    frame, _ = await _extract_frame_and_bytes_from_request(request, file)
    return frame


async def _extract_frame_and_bytes_from_request(
    request: Request,
    file: Optional[UploadFile] = None,
) -> Tuple[Optional[np.ndarray], Optional[bytes]]:
    """Trích xuất mảng numpy BGR và raw bytes từ file multipart hoặc payload JSON {image_base64}."""
    raw_bytes: Optional[bytes] = None
    if file is not None:
        try:
            raw_bytes = await file.read(MAX_IMAGE_UPLOAD_BYTES + 1)
            if len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Ảnh vượt giới hạn 5 MiB.")
        except HTTPException:
            raise
        except Exception:
            raw_bytes = None
    if not raw_bytes:
        try:
            body_bytes = bytearray()
            async for chunk in request.stream():
                if len(body_bytes) + len(chunk) > MAX_IMAGE_JSON_BYTES:
                    raise HTTPException(status_code=413, detail="Payload ảnh vượt giới hạn 7 MiB.")
                body_bytes.extend(chunk)
            body = json.loads(body_bytes) if body_bytes else {}
            if isinstance(body, dict):
                b64_str = body.get("image_base64") or body.get("image") or ""
                if b64_str:
                    if "," in b64_str:
                        b64_str = b64_str.split(",", 1)[1]
                    raw_bytes = base64.b64decode(b64_str, validate=True)
                    if len(raw_bytes) > MAX_IMAGE_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="Ảnh vượt giới hạn 5 MiB.")
        except HTTPException:
            raise
        except (ValueError, json.JSONDecodeError, UnicodeDecodeError, RuntimeError):
            raw_bytes = None
    if not raw_bytes:
        return None, None
    try:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            height, width = img.shape[:2]
            if width > 4096 or height > 4096 or width * height > 16_000_000:
                raise HTTPException(status_code=413, detail="Kích thước ảnh giải mã vượt giới hạn 16 megapixel.")
            return img, raw_bytes
    except HTTPException:
        raise
    except Exception:
        pass
    return None, raw_bytes


@app.post("/api/v1/vision/medicine")
@app.post("/api/v1/medicine/scan-image")
async def vision_medicine(
    request: Request,
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    frame, raw_bytes = await _extract_frame_and_bytes_from_request(request, file)
    if frame is None or float(np.std(frame)) < 1.0:
        return {
            "status": "NEEDS_VERIFICATION",
            "medicine_name": "Không nhận diện được hình ảnh",
            "voice_prompt": "Hình ảnh không hợp lệ hoặc bị trống.",
            "source": "invalid_image",
            "prescribed": False,
            "details": {},
        }

    _mark_device_freshness("camera")
    b_hash = hashlib.md5(raw_bytes).hexdigest() if raw_bytes else None
    cached_res = _lru_cache_get(_VISION_MED_CACHE, b_hash)
    if cached_res is not None:
        result = cached_res
    else:
        result = await asyncio.to_thread(pipeline.medicine_checker.evaluate_medicine, image=frame)
        _lru_cache_set(_VISION_MED_CACHE, b_hash, result)

    caregiver_state["medicine_logs"].append(result)
    caregiver_state["medicine_logs"] = caregiver_state["medicine_logs"][-20:]
    is_demo = bool(caregiver_state.get("is_demo_data", True))
    if result.get("status") in ("DANGER_ALLERGY", "EXPIRED"):
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="MEDICINE_SAFETY",
            message=result.get("voice_prompt", "Cảnh báo an toàn thuốc!"),
            severity="CRITICAL",
            source="camera_medicine",
            is_demo=is_demo,
            notifier=pipeline.notifier,
        )
    elif result.get("status") == "NEEDS_VERIFICATION":
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="MEDICINE_VERIFY",
            message=result.get("voice_prompt", "Cần xác minh thông tin thuốc."),
            severity="WARNING",
            source="camera_medicine",
            is_demo=is_demo,
        )
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return result


@app.post("/api/v1/vision/obstacles")
async def vision_obstacles(
    request: Request,
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    frame = await _extract_frame_from_request(request, file)
    if frame is None or float(np.std(frame)) < 1.0:
        return {
            "status": "no_usable_frame",
            "objects": [],
            "min_distance_m": None,
            "depth_status": "UNKNOWN",
            "voice_prompt": "Không thể đánh giá lối đi: khung hình trống hoặc không có dữ liệu ảnh hữu ích.",
            "haptic_alert": {"level": "UNKNOWN", "should_alert": False, "voice_prompt": "Chưa đủ dữ liệu để đánh giá vật cản."},
        }
    _mark_device_freshness("camera")
    t_start = time.perf_counter()
    frame_h, frame_w = frame.shape[:2]

    t_vis_start = time.perf_counter()
    try:
        objects = pipeline.drift_detector.detect_objects(frame)
    except Exception:
        objects = []
    vision_ms = round((time.perf_counter() - t_vis_start) * 1000.0, 2)

    t_dep_start = time.perf_counter()
    try:
        dmap = pipeline.depth_estimator.predict_depth_map(frame)
        depth_is_fallback = bool(getattr(pipeline.depth_estimator, "last_depth_is_fallback", False))
    except Exception:
        dmap = None
        depth_is_fallback = True

    from context_brain.coordinator import _to_vi_label, _filter_face_only_objects

    objects = _filter_face_only_objects(objects)
    overlay_boxes: List[Dict[str, Any]] = []
    for obj in objects:
        if dmap is not None and not depth_is_fallback:
            try:
                obj["distance_m"] = pipeline.depth_estimator.estimate_object_distance_m(
                    dmap, obj["bbox"], use_pinhole_hybrid=True, label=obj.get("label")
                )
            except Exception:
                pass
        distance = obj.get("distance_m")
        if isinstance(distance, bool) or not isinstance(distance, (int, float)) or not np.isfinite(distance) or distance <= 0:
            obj["distance_m"] = None
        else:
            obj["distance_m"] = float(distance)
        obj["distance_status"] = "OK" if obj["distance_m"] is not None else "UNKNOWN"

        label_vi = _to_vi_label(obj.get("label"))
        obj["label_vi"] = label_vi
        dist = obj.get("distance_m")
        col = "#6b7280" if dist is None else ("#ef4444" if dist < 1.0 else ("#f59e0b" if dist < 2.0 else "#10b981"))
        raw_bbox = obj.get("bbox", [0, 0, 0, 0])
        if len(raw_bbox) == 4:
            b0, b1, b2, b3 = [float(v) for v in raw_bbox]
            if max(b0, b1, b2, b3) > 1.0:
                nx = max(0.0, min(1.0, b0 / max(1, frame_w)))
                ny = max(0.0, min(1.0, b1 / max(1, frame_h)))
                nw = max(0.02, min(1.0 - nx, (b2 - b0) / max(1, frame_w)))
                nh = max(0.02, min(1.0 - ny, (b3 - b1) / max(1, frame_h)))
            else:
                nx, ny, nw, nh = b1, b0, max(0.02, b3 - b1), max(0.02, b2 - b0)
            overlay_boxes.append({
                "x": round(nx, 4),
                "y": round(ny, 4),
                "w": round(nw, 4),
                "h": round(nh, 4),
                "label": f"{label_vi} ({obj.get('direction', 'Giữa')}): {dist:.1f}m" if dist is not None else f"{label_vi} ({obj.get('direction', 'Giữa')}): chưa rõ khoảng cách",
                "color": col,
                "distance_m": dist,
            })

    depth_ms = round((time.perf_counter() - t_dep_start) * 1000.0, 2)

    min_dist = None
    if dmap is not None and not depth_is_fallback:
        try:
            min_dist = pipeline.depth_estimator.estimate_min_distance_m(dmap)
        except Exception:
            pass
    if min_dist is None or not (isinstance(min_dist, (int, float)) and not isinstance(min_dist, bool) and np.isfinite(min_dist) and min_dist > 0):
        valid_distances = [o["distance_m"] for o in objects if o.get("distance_m") is not None]
        min_dist = min(valid_distances) if valid_distances else None

    haptic = haptic_alert_engine.evaluate_obstacles(objects)
    voice_prompt = haptic.get("voice_prompt") or "Chưa đủ dữ liệu để đánh giá vật cản."
    if not objects:
        voice_prompt = "Không ghi nhận được vật cản trong khung hình; chưa thể kết luận lối đi an toàn."
        haptic = {"level": "UNKNOWN", "should_alert": False, "voice_prompt": voice_prompt}
    elif not any(obj.get("distance_m") is not None for obj in objects):
        voice_prompt = "Phát hiện vật cản; chưa ước lượng được khoảng cách."
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "status": "ok",
        "brain_state": "NAV_OBSTACLES",
        "objects": objects,
        "min_distance_m": round(float(min_dist), 3) if min_dist is not None else None,
        "depth_status": "FALLBACK_UNAVAILABLE" if depth_is_fallback else ("UNKNOWN" if min_dist is None and objects else "OK"),
        "voice_prompt": voice_prompt,
        "haptic_alert": haptic,
        "overlay": {"boxes": overlay_boxes, "primary_alert": voice_prompt},
        "telemetry": {
            "fps": round(1000.0 / max(1.0, total_ms), 1),
            "latency_ms": total_ms,
            "breakdown": {"gatekeeper_ms": 0.0, "vision_ms": vision_ms, "depth_ms": depth_ms, "ocr_ms": 0.0, "total_ms": total_ms},
        },
    }


@app.post("/api/v1/vision/currency")
async def vision_currency(
    request: Request,
    file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    frame, raw_bytes = await _extract_frame_and_bytes_from_request(request, file)
    if frame is None or float(np.std(frame)) < 1.0:
        return {
            "denomination_vnd": None,
            "confidence": 0.0,
            "ocr_digits": None,
            "agreement": False,
            "voice_prompt": "Không nhận diện được tờ tiền. Vui lòng giữ camera ổn định và đủ sáng.",
        }

    _mark_device_freshness("camera")
    b_hash = hashlib.md5(raw_bytes).hexdigest() if raw_bytes else None
    cached_cur = _lru_cache_get(_VISION_CUR_CACHE, b_hash)
    if cached_cur is not None:
        return cached_cur

    rec = getattr(pipeline, "currency_recognizer", None)
    if rec is None:
        from vnd_currency.currency_recognizer import VNDCurrencyRecognizer
        rec = VNDCurrencyRecognizer(enable_ocr=True)
    res = await asyncio.to_thread(rec.predict, frame)
    _lru_cache_set(_VISION_CUR_CACHE, b_hash, res)
    return res


@app.post("/api/v1/brain/process_frame")
async def brain_process_frame(
    request: Request,
    file: Optional[UploadFile] = File(None),
    mode: Optional[str] = Query(None),
) -> Dict[str, Any]:
    """
    Endpoint Bộ não điều phối theo ngữ cảnh (Context-Aware Brain).
    Tự động phân tầng: Gatekeeper -> Branching chuyên biệt -> Trả kết quả + Telemetry.
    Hỗ trợ nhận diện chủ động liên tục (Active continuous perception).
    """
    frame, _ = await _extract_frame_and_bytes_from_request(request, file)
    if frame is None or float(np.std(frame)) < 1.0:
        return {
            "status": "EMPTY",
            "brain_state": "IDLE",
            "target_detected": None,
            "voice_prompt": "Khung hình không hợp lệ hoặc thiếu sáng.",
            "telemetry": {
                "fps": 0.0,
                "latency_ms": 0.1,
                "breakdown": {"gatekeeper_ms": 0.0, "vision_ms": 0.0, "depth_ms": 0.0, "ocr_ms": 0.0, "total_ms": 0.1},
                "cpu_contention_guarded": True,
            },
            "overlay": {"boxes": [], "primary_alert": "EMPTY_FRAME"},
            "details": {},
        }

    _mark_device_freshness("camera")
    f_mode = None if (mode in (None, "", "auto", "all")) else mode
    result = await asyncio.to_thread(pipeline.process_continuous_frame, frame, forced_mode=f_mode)

    await _persist_camera_insight(
        brain_state=result.get("brain_state"),
        details=result.get("details", {}),
        voice_prompt=result.get("voice_prompt", ""),
        haptic_alert=None,
        source="/api/v1/brain/process_frame",
    )

    return result


@app.post("/api/v1/lifestyle/log")
async def log_lifestyle(req: LifestyleLogRequest) -> Dict[str, Any]:
    if req.steps_override is not None:
        pipeline.step_counter.total_steps = req.steps_override
    result = pipeline.check_lifestyle_status(
        distance_km=req.distance_km,
        inactive_minutes=req.inactive_minutes,
        actual_wakeup_time=req.actual_wakeup_time,
        is_phone_charging=req.is_phone_charging,
        medication_adherence_rate=req.medication_adherence_rate,
    )
    result["source"] = "lifestyle_log"
    caregiver_state["is_demo_data"] = False
    if req.actual_wakeup_time:
        result["actual_wakeup_time"] = req.actual_wakeup_time
    caregiver_state["latest_lifestyle"] = result
    for alert_msg in result["alerts"]:
        level = "warn" if result["has_anomaly"] else "safe"
        caregiver_state["alerts"].append(
            {"time": datetime.now().strftime("%H:%M:%S"), "level": level, "message": alert_msg}
        )
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return result


@app.post("/api/v1/location")
async def update_location(req: LocationUpdateRequest) -> Dict[str, Any]:
    """Cập nhật tọa độ GPS mới nhất (kèm sai số, nguồn, thời điểm) và đẩy real-time lên Dashboard."""
    loc_data: Dict[str, Any] = {
        "lat": round(float(req.lat), 6),
        "lng": round(float(req.lng), 6),
        "accuracy_m": round(float(req.accuracy_m), 1) if req.accuracy_m is not None else None,
        "source": req.source,
        "updated_at": req.timestamp or datetime.now().isoformat(),
    }
    caregiver_state["is_demo_data"] = False
    caregiver_state["latest_location"] = loc_data
    _mark_device_freshness("gps")
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return {"status": "ok", "latest_location": loc_data}


@app.post("/api/v1/sos/trigger")
async def trigger_sos(req: SOSTriggerRequest) -> Dict[str, Any]:
    gps = {"lat": req.lat, "lng": req.lng} if (req.lat is not None and req.lng is not None) else None
    if gps:
        caregiver_state["latest_location"] = gps
    try:
        pipeline.brain.set_emergency_mode(True)
    except Exception:
        pass
    res = pipeline.handle_fall_or_sos(trigger_reason=req.reason, gps=gps, force_escalate=False)
    await broadcast_dashboard_update()
    return res


@app.post("/api/v1/sos/escalate")
async def escalate_sos(req: Optional[SOSEscalateRequest] = None) -> Dict[str, Any]:
    force = req.force if req is not None else False
    result = pipeline.escalate_if_expired(force=force)
    if result.get("status") == "ESCALATED" and not result.get("already_escalated"):
        _record_sos_escalation(result)
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return result


@app.post("/api/v1/sos/cancel")
async def cancel_sos() -> Dict[str, Any]:
    res = pipeline.sos_engine.cancel_sos()
    try:
        pipeline.brain.set_emergency_mode(False)
    except Exception:
        pass
    alert_router.route_alert(
        caregiver_state["alerts"],
        alert_type="SOS_CANCELLED",
        message=res["message"],
        severity="INFO",
        source="sos_engine",
        is_demo=bool(caregiver_state.get("is_demo_data", True)),
    )
    await broadcast_dashboard_update()
    return res


@app.get("/api/v1/caregiver/dashboard")
def get_caregiver_dashboard(user: Dict[str, Any] = Depends(require_current_user)) -> Dict[str, Any]:
    """Endpoint cung cấp chỉ số tổng hợp đồng bộ trạng thái thật từ backend cho UI Người giám hộ."""
    _sync_pipeline_profile_for_user(user["id"])
    snap = build_dashboard_snapshot()
    snap["current_user"] = user
    return snap


@app.post("/api/v1/auth/register")
async def register_account(req: RegisterRequest, request: Request) -> JSONResponse:
    try:
        user = auth_db.register_user(
            username=req.username,
            password=req.password,
            full_name=req.full_name,
            phone=req.phone,
            email=req.email,
            relationship=req.relationship,
            patient_name=req.patient_name,
        )
    except ValueError as exc:
        code = status.HTTP_409_CONFLICT if "đăng ký công khai đã đóng" in str(exc) else status.HTTP_400_BAD_REQUEST
        raise HTTPException(status_code=code, detail=str(exc)) from exc

    raw_token = auth_db.create_session(user["id"])
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()

    resp = JSONResponse(
        content={
            "status": "registered",
            "user": user,
            "medical_profile": med_profile,
            "contacts": contacts,
        }
    )
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=_request_uses_https(request),
        max_age=7 * 24 * 3600,
        path="/",
    )
    return resp


@app.post("/api/v1/auth/login")
async def login_account(req: LoginRequest, request: Request) -> JSONResponse:
    user = auth_db.authenticate_user(req.username, req.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Sai tên đăng nhập/email hoặc mật khẩu.",
        )

    raw_token = auth_db.create_session(user["id"])
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()

    resp = JSONResponse(
        content={
            "status": "ok",
            "user": user,
            "medical_profile": med_profile,
            "contacts": contacts,
        }
    )
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        samesite="lax",
        secure=_request_uses_https(request),
        max_age=7 * 24 * 3600,
        path="/",
    )
    return resp


@app.post("/api/v1/auth/logout")
def logout_account(request: Request) -> JSONResponse:
    token = _extract_session_token(request)
    auth_db.revoke_session(token)
    resp = JSONResponse(content={"status": "logged_out"})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return resp


@app.get("/api/v1/auth/me")
def get_current_account(user: Dict[str, Any] = Depends(require_current_user)) -> Dict[str, Any]:
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    return {
        "user": user,
        "medical_profile": med_profile,
        "contacts": contacts,
    }


@app.get("/api/v1/profile/medical")
def get_my_medical_profile(user: Dict[str, Any] = Depends(require_current_user)) -> Dict[str, Any]:
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    return {"medical_profile": med_profile, "contacts": contacts}


@app.post("/api/v1/profile/medical")
async def update_my_medical_profile(
    req: MedicalProfileUpdateRequest,
    user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    auth_db.update_medical_profile(
        user["id"],
        full_name=req.full_name,
        age=req.age,
        blood_type=req.blood_type,
        chronic_conditions=req.chronic_conditions,
        allergies=req.allergies,
        current_medications=[m.model_dump() for m in req.current_medications],
    )
    med_profile, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()
    return {"status": "updated", "medical_profile": med_profile, "contacts": contacts}


@app.post("/api/v1/profile/contacts")
async def add_my_emergency_contact(
    req: EmergencyContactCreateRequest,
    user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    try:
        contact = auth_db.add_contact(
            user["id"],
            name=req.name,
            phone=req.phone,
            email=req.email,
            relationship=req.relationship,
            priority=req.priority,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    _, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()
    return {"status": "created", "contact": contact, "contacts": contacts}


@app.delete("/api/v1/profile/contacts/{contact_id}")
async def delete_my_emergency_contact(
    contact_id: int,
    user: Dict[str, Any] = Depends(require_current_user),
) -> Dict[str, Any]:
    deleted = auth_db.delete_contact(user["id"], contact_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy liên hệ này.")
    _, contacts = _sync_pipeline_profile_for_user(user["id"])
    await broadcast_dashboard_update()
    return {"status": "deleted", "contacts": contacts}


@app.websocket("/ws/caregiver")
async def websocket_caregiver_dashboard(websocket: WebSocket):
    """WebSocket đẩy dữ liệu real-time về giao diện Web Người giám hộ."""
    if not _get_websocket_user(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    await websocket.accept()
    caregiver_ws_clients.add(websocket)
    try:
        await websocket.send_json({"event": "DASHBOARD_UPDATE", "data": build_dashboard_snapshot()})
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        caregiver_ws_clients.discard(websocket)


@app.websocket("/ws/sensors")
async def websocket_phone_sensors(websocket: WebSocket):
    """
    Nhận mẫu gia tốc từ web mobile; xử lý mọi mẫu, nhưng giới hạn log/snapshot/broadcast dashboard.
    """
    global _last_sensor_dashboard_broadcast_at, _last_sensor_snapshot_at, _last_sensor_event_log_at
    if not _get_websocket_user(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication required")
        return
    await websocket.accept()
    window_started = time.monotonic()
    messages_in_window = 0
    try:
        while True:
            raw_text = await websocket.receive_text()
            if len(raw_text.encode("utf-8")) > MAX_SENSOR_MESSAGE_BYTES:
                await websocket.close(code=1009, reason="Sensor message exceeds 8 KiB")
                break
            now_rate = time.monotonic()
            if now_rate - window_started >= 1.0:
                window_started = now_rate
                messages_in_window = 0
            messages_in_window += 1
            if messages_in_window > 100:
                await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Sensor rate limit exceeded")
                break
            try:
                raw_payload = json.loads(raw_text)
            except json.JSONDecodeError:
                await websocket.send_json(
                    {
                        "event": "INVALID_PAYLOAD",
                        "error": "Thông điệp không phải JSON hợp lệ.",
                        "data": None,
                    }
                )
                continue

            response = process_sensor_message(raw_payload)
            now = time.monotonic()
            event_name = response.get("event")
            if event_name == "INVALID_PAYLOAD":
                await websocket.send_json(response)
                continue
            if event_name == "SOS_VERIFY":
                event_logger.log_event(channel="/ws/sensors", payload=raw_payload, response=response)
                event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
                _last_sensor_snapshot_at = now
                await broadcast_dashboard_update()
                await websocket.send_json(response)
                continue

            # Sensor sampling can be 25 Hz. Persist and fan out at a slower cadence so
            # telemetry stays light while the server-side step/fall detector sees every sample.
            if now - _last_sensor_event_log_at >= 5.0:
                event_logger.log_event(channel="/ws/sensors", payload=raw_payload, response=response)
                _last_sensor_event_log_at = now
            if now - _last_sensor_snapshot_at >= 5.0:
                event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
                _last_sensor_snapshot_at = now
            if now - _last_sensor_dashboard_broadcast_at >= 0.5:
                await broadcast_dashboard_update()
                _last_sensor_dashboard_broadcast_at = now
            await websocket.send_json(response)
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/camera")
async def websocket_vision_camera(websocket: WebSocket):
    """
    Nhận frame ảnh camera qua WebSocket, phân tích đối tượng (MediaPipe),
    ước lượng độ sâu (Depth-Anything-V2), kiểm tra sai lệch bản đồ & cảnh báo rung Haptic.
    Tích hợp Bộ điều tiết giao thông C++ (Latest-Frame-Only) chống nghẽn & Context Brain.
    """
    if not _get_websocket_user(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication required")
        return
    await websocket.accept()
    camera_ws_clients.add(websocket)
    tc = TrafficController(cam_capacity=2, interactive_capacity=8)
    new_frame_ev = asyncio.Event()
    closed_ev = asyncio.Event()
    frame_seq = 0

    async def _receiver_loop() -> None:
        nonlocal frame_seq
        try:
            while not closed_ev.is_set():
                msg = await websocket.receive()
                _frame_bytes = None
                forced_mode = None

                if "bytes" in msg and msg["bytes"]:
                    _frame_bytes = msg["bytes"]
                elif "text" in msg and msg["text"]:
                    if len(msg["text"].encode("utf-8")) > MAX_IMAGE_JSON_BYTES:
                        await websocket.close(code=1009, reason="Camera message exceeds 7 MiB")
                        break
                    try:
                        payload = json.loads(msg["text"])
                        if "frame_base64" in payload:
                            b64 = payload["frame_base64"]
                            if "," in b64:
                                b64 = b64.split(",", 1)[1]
                            _frame_bytes = base64.b64decode(b64, validate=True)
                            if len(_frame_bytes) > MAX_CAMERA_FRAME_BYTES:
                                await websocket.close(code=1009, reason="Frame exceeds 2 MiB")
                                break
                        forced_mode = payload.get("mode")
                    except Exception:
                        _frame_bytes = None

                if not _frame_bytes:
                    await websocket.send_json({
                        "event": "INVALID_FRAME",
                        "error": "Khung hình trống.",
                        "data": None,
                    })
                    continue
                if len(_frame_bytes) > MAX_CAMERA_FRAME_BYTES:
                    await websocket.close(code=1009, reason="Frame exceeds 2 MiB")
                    break

                mode_bytes = (str(forced_mode) if forced_mode else "").encode("utf-8")
                packed = len(mode_bytes).to_bytes(2, "big") + mode_bytes + _frame_bytes
                lane = (
                    TrafficController.LANE_INTERACTIVE
                    if (forced_mode in ("medicine", "currency"))
                    else TrafficController.LANE_CAMERA_BG
                )
                frame_seq += 1
                tc.push(lane, frame_seq, packed)
                new_frame_ev.set()
        except WebSocketDisconnect:
            pass
        finally:
            closed_ev.set()
            new_frame_ev.set()

    async def _worker_loop() -> None:
        while not closed_ev.is_set():
            await new_frame_ev.wait()
            new_frame_ev.clear()

            while not closed_ev.is_set():
                item = tc.pop()
                if item is None:
                    break
                _, _, packed = item
                mode_len = int.from_bytes(packed[:2], "big")
                forced_mode = packed[2 : 2 + mode_len].decode("utf-8") if mode_len > 0 else None
                _frame_bytes = packed[2 + mode_len :]

                try:
                    raw_arr = np.frombuffer(_frame_bytes, dtype=np.uint8)
                    frame_bgr = cv2.imdecode(raw_arr, cv2.IMREAD_COLOR)
                except Exception:
                    frame_bgr = None

                if frame_bgr is None or frame_bgr.size == 0:
                    await websocket.send_json({
                        "event": "INVALID_FRAME",
                        "error": "Không thể giải mã hình ảnh từ stream byte.",
                        "data": None,
                    })
                    continue
                frame_h, frame_w = frame_bgr.shape[:2]
                if frame_w > 4096 or frame_h > 4096 or frame_w * frame_h > 16_000_000:
                    await websocket.send_json({
                        "event": "INVALID_FRAME",
                        "error": "Kích thước khung hình vượt giới hạn 16 megapixel.",
                        "data": None,
                    })
                    continue

                t0 = time.perf_counter()
                _mark_device_freshness("camera")
                f_mode = None if (forced_mode in (None, "", "auto", "all")) else forced_mode
                req_emergency_generation = pipeline.brain.emergency_generation()
                brain_res = await asyncio.to_thread(pipeline.process_continuous_frame, frame_bgr, forced_mode=f_mode)
                if pipeline.brain.emergency_generation() != req_emergency_generation:
                    continue
                sos_state = pipeline.sos_engine.get_state()
                if sos_state and sos_state.get("status") in {"VERIFYING", "ESCALATED"}:
                    pipeline.brain.set_emergency_mode(True)
                    continue

                b_state = brain_res.get("brain_state")
                details = brain_res.get("details", {})
                objects = details.get("objects", []) if b_state == "NAV_OBSTACLES" else []
                min_dist = details.get("min_distance_m") if b_state == "NAV_OBSTACLES" else None

                if b_state == "NAV_OBSTACLES":
                    haptic_alert = haptic_alert_engine.evaluate_obstacles(objects)
                    if haptic_alert.get("level") == "UNKNOWN" and min_dist is not None and details.get("depth_status") != "FALLBACK_UNAVAILABLE":
                        haptic_alert = haptic_alert_engine.evaluate(min_dist)

                    try:
                        pos = pipeline.localizer.estimate_user_position(objects)
                    except Exception:
                        pos = None

                    user_xy = _position_xy(pos)
                    if user_xy is not None:
                        try:
                            drift = pipeline.drift_detector.check_drift(detected_objects=objects, user_position=user_xy)
                        except Exception:
                            drift = {"has_drift": False, "status": "ERROR", "drift_distance_m": 0.0, "message": "Lỗi kiểm tra sai lệch bản đồ."}
                    else:
                        drift = {"has_drift": False, "status": "NOT_EVALUATED", "drift_distance_m": 0.0, "message": "Chưa đủ mốc định vị để đánh giá sai lệch bản đồ."}
                else:
                    haptic_alert = {"level": "SAFE", "should_alert": False, "voice_prompt": ""}
                    pos = None
                    drift = {"has_drift": False, "status": "SKIPPED", "drift_distance_m": 0.0, "message": ""}

                voice_prompt = brain_res.get("voice_prompt") or "Chưa đủ dữ liệu để đánh giá lối đi."
                latency_ms = brain_res.get("telemetry", {}).get("latency_ms", round((time.perf_counter() - t0) * 1000.0, 2))

                response = {
                    "event": "VISION_GUIDANCE",
                    "objects": objects,
                    "min_distance_m": round(float(min_dist), 3) if min_dist is not None else None,
                    "haptic_alert": haptic_alert,
                    "position": pos,
                    "drift": drift,
                    "voice_prompt": voice_prompt,
                    "latency_ms": latency_ms,
                    "brain_state": brain_res.get("brain_state"),
                    "target_detected": brain_res.get("target_detected"),
                    "telemetry": brain_res.get("telemetry"),
                    "overlay": brain_res.get("overlay"),
                    "dropped_frames": tc.stats().get("dropped_camera", 0),
                }
                await _persist_camera_insight(
                    brain_state=b_state,
                    details=details,
                    voice_prompt=voice_prompt,
                    haptic_alert=haptic_alert,
                    source="/ws/camera",
                )
                if closed_ev.is_set():
                    break
                await websocket.send_json(response)

    recv_task = asyncio.create_task(_receiver_loop())
    work_task = asyncio.create_task(_worker_loop())
    try:
        await asyncio.gather(recv_task, work_task)
    except WebSocketDisconnect:
        pass
    finally:
        camera_ws_clients.discard(websocket)
        closed_ev.set()
        for t in (recv_task, work_task):
            if not t.done():
                t.cancel()


async def _broadcast_dashboard_camera(payload: dict) -> None:
    """Gửi thông điệp điều khiển camera tới dashboard và dashboard feed."""
    txt = json.dumps(payload, ensure_ascii=False)
    await asyncio.gather(
        _broadcast_websocket(dashboard_camera_sockets, txt),
        _broadcast_websocket(dashboard_feed_sockets, txt),
    )


async def _dashboard_ai_worker_loop() -> None:
    """Chạy UnifiedVisionEngine nền cho camera dashboard mà không chặn WebSocket."""
    global _last_dashboard_ai_time, _latest_dashboard_frame
    while True:
        await asyncio.sleep(0.03)
        if _latest_dashboard_frame is None or len(dashboard_camera_sockets) == 0:
            continue
        now = time.perf_counter()
        if now - _last_dashboard_ai_time < 0.20:
            continue

        frame_bytes = _latest_dashboard_frame
        _latest_dashboard_frame = None
        _last_dashboard_ai_time = now

        req_mode = _dashboard_camera_mode
        req_target = _active_search_target
        req_sess_id = _search_session_id
        req_camera_generation = _dashboard_camera_generation
        req_emergency_generation = pipeline.brain.emergency_generation()

        sos_state = pipeline.sos_engine.get_state()
        if sos_state and sos_state.get("status") in {"VERIFYING", "ESCALATED"}:
            pipeline.brain.set_emergency_mode(True)
            _latest_dashboard_frame = None
            continue

        try:
            def _infer(b: bytes, mode: str, target: Optional[str]):
                arr = np.frombuffer(b, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None or img.size == 0:
                    return None, None
                frame_h, frame_w = img.shape[:2]
                if frame_w > 4096 or frame_h > 4096 or frame_w * frame_h > 16_000_000:
                    return None, None
                ai_r = unified_ai.process_frame_auto(img, forced_mode=mode if mode != "auto" else None)
                ai_r["frame_width"] = int(img.shape[1])
                ai_r["frame_height"] = int(img.shape[0])
                raw_obs = ai_r.pop("_raw_obstacles", None)
                search_r = None
                if target:
                    search_r = unified_ai.search_target_object(
                        img,
                        target,
                        precomputed_obstacles=raw_obs if mode == "auto" else None,
                        search_session_id=req_sess_id,
                    )
                return ai_r, search_r

            ai_res, search_res = await asyncio.to_thread(_infer, frame_bytes, req_mode, req_target)
            if pipeline.brain.emergency_generation() != req_emergency_generation:
                continue
            if (
                not ai_res
                or len(dashboard_camera_sockets) == 0
                or not _dashboard_camera_active
                or req_camera_generation != _dashboard_camera_generation
            ):
                continue

            _mark_device_freshness("camera")
            session_still_valid = req_sess_id == _search_session_id
            valid_search = bool(search_res and _active_search_target and session_still_valid)
            if valid_search:
                search_res["search_id"] = req_sess_id
                ai_res["search_result"] = search_res
            else:
                ai_res.pop("search_result", None)
                search_res = None

            ai_payload = json.dumps({"type": "AI_DETECTION", "data": ai_res}, ensure_ascii=False)
            await _broadcast_websocket(dashboard_feed_sockets, ai_payload)

            if valid_search and search_res:
                search_target = _active_search_target
                s_payload = json.dumps(
                    {
                        "type": "OBJECT_FOUND" if search_res["status"] == "FOUND" else "SEARCH_STATUS",
                        "search_id": req_sess_id,
                        "target": search_target,
                        "status": search_res.get("status"),
                        "direction": search_res.get("direction"),
                        "direction_vi": search_res.get("direction_vi"),
                        "distance": search_res.get("distance_m"),
                        "earcon": search_res.get("earcon"),
                        "text": search_res.get("speech_text"),
                    },
                    ensure_ascii=False,
                )
                await _broadcast_websocket(dashboard_camera_sockets, s_payload)
            elif session_still_valid and not _active_search_target:
                curr_item = ai_res.get("currency_detected") or next(
                    (b for b in ai_res.get("boxes", []) if b.get("type") == "CURRENCY"), None
                )
                d_item = ai_res.get("danger_item", {})
                if curr_item:
                    alert_key = f"currency:{curr_item.get('denomination') or curr_item.get('text_vi') or 'unknown'}"
                    cooldown = 12.0
                elif ai_res.get("danger_proximity"):
                    alert_key = f"proximity:{d_item.get('label_vi') or d_item.get('label') or 'obstacle'}"
                    cooldown = 12.0
                else:
                    alert_key = None
                    cooldown = 0.0

                now_mono = time.monotonic()
                for old_key, last_seen in list(_CAMERA_ANNOUNCEMENT_LAST_SEEN.items()):
                    if now_mono - last_seen > 60.0:
                        _CAMERA_ANNOUNCEMENT_LAST_SEEN.pop(old_key, None)
                last_seen = _CAMERA_ANNOUNCEMENT_LAST_SEEN.get(alert_key, 0.0) if alert_key else 0.0
                should_announce = bool(alert_key and now_mono - last_seen >= cooldown)
                if alert_key and should_announce:
                    _CAMERA_ANNOUNCEMENT_LAST_SEEN[alert_key] = now_mono

                if curr_item and should_announce:
                    c_payload = json.dumps(
                        {
                            "type": "CURRENCY_ALERT",
                            "denomination": curr_item.get("denomination"),
                            "text": curr_item.get("text_vi", "Tiền VNĐ"),
                            "distance": curr_item.get("distance_m", 0.5),
                            "direction": curr_item.get("direction", "ngay phía trước"),
                            "confidence": curr_item.get("confidence", 0.8),
                        },
                        ensure_ascii=False,
                    )
                    await _broadcast_websocket(dashboard_camera_sockets, c_payload)
                elif ai_res.get("danger_proximity") and should_announce:
                    prox_payload = json.dumps(
                        {
                            "type": "PROXIMITY_ALERT",
                            "text": ai_res.get("primary_announcement", "Chú ý: Có vật cản rất gần!"),
                            "label": d_item.get("label_vi", "Vật cản"),
                            "distance": d_item.get("distance_m", 0.8),
                            "direction": d_item.get("direction", "ngay phía trước"),
                        },
                        ensure_ascii=False,
                    )
                    await _broadcast_websocket(dashboard_camera_sockets, prox_payload)
        except Exception:
            logger.exception("Dashboard camera AI worker iteration failed")


@app.get("/phone")
async def get_phone_client_page():
    """Phục vụ giao diện Mobile Phone Client cho người khiếm thị."""
    from fastapi.responses import HTMLResponse

    phone_path = WEB_DIR / "phone_client.html"
    if phone_path.exists():
        return HTMLResponse(
            phone_path.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )
    return HTMLResponse("<h1>Chưa tìm thấy web_caregiver/phone_client.html</h1>", status_code=404)


@app.websocket("/ws/dashboard_camera")
async def ws_dashboard_camera_endpoint(websocket: WebSocket):
    """Kênh camera đơn chủ từ browser dashboard máy tính tới AI backend."""
    global _dashboard_camera_mode, _active_search_target, _search_session_id, _latest_dashboard_frame
    global _dashboard_camera_active, _dashboard_camera_generation
    if not _get_websocket_user(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Authentication required")
        return
    async with _dashboard_camera_lock:
        if dashboard_camera_sockets:
            await websocket.accept()
            await websocket.send_json({
                "type": "CAMERA_REJECTED",
                "reason": "Đã có dashboard camera khác đang dùng luồng AI. Hãy đóng phiên đó rồi thử lại.",
            })
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Dashboard camera slot is occupied")
            return
        await websocket.accept()
        dashboard_camera_sockets.add(websocket)
        _dashboard_camera_generation += 1
        _dashboard_camera_active = False
        _latest_dashboard_frame = None

    st_msg = json.dumps({"type": "CAMERA_CONNECTION", "connected": True, "count": len(dashboard_camera_sockets)})
    for db in list(dashboard_feed_sockets):
        try:
            await db.send_text(st_msg)
        except Exception:
            pass

    try:
        await websocket.send_json({"type": "CAMERA_CONNECTED", "count": 1})
        if _active_search_target:
            await websocket.send_text(
                json.dumps({"type": "SEARCH_STARTED", "target": _active_search_target, "search_id": _search_session_id}, ensure_ascii=False)
            )
        else:
            await websocket.send_text(json.dumps({"type": "SEARCH_CANCELLED", "search_id": _search_session_id}))
    except Exception:
        pass

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if "bytes" in msg and msg["bytes"]:
                if not _dashboard_camera_active:
                    continue
                raw_bytes = msg["bytes"]
                if len(raw_bytes) > MAX_DASHBOARD_FRAME_BYTES:
                    await websocket.close(code=1009, reason="Frame vượt quá giới hạn 2 MiB.")
                    break
                _latest_dashboard_frame = raw_bytes
                _dashboard_camera_active = True
                caregiver_state["is_demo_data"] = False
                _mark_device_freshness("camera")
                # Dashboard preview lấy trực tiếp từ MediaStream cục bộ; không echo frame qua mạng.


            elif "text" in msg and msg["text"]:
                text_data = msg["text"]
                handled_search = False
                command_type = None
                parsed = None
                try:
                    parsed = json.loads(text_data)
                    p_type = parsed.get("type")
                    command_type = p_type
                    if p_type == "SET_MODE":
                        _dashboard_camera_mode = parsed.get("mode", "auto")
                    elif p_type == "CAMERA_STATUS":
                        next_camera_state = bool(parsed.get("active"))
                        if next_camera_state != _dashboard_camera_active:
                            _dashboard_camera_generation += 1
                            _dashboard_camera_active = next_camera_state
                            _latest_dashboard_frame = None
                        if not _dashboard_camera_active:
                            _latest_dashboard_frame = None
                    elif p_type == "VOICE_SEARCH_OBJECT":
                        _set_search_target(parsed.get("target"))
                        handled_search = True
                        await _broadcast_dashboard_camera(
                            {"type": "SEARCH_STARTED", "target": _active_search_target, "search_id": _search_session_id}
                        )
                    elif p_type == "CANCEL_SEARCH":
                        _set_search_target(None)
                        handled_search = True
                        await _broadcast_dashboard_camera({"type": "SEARCH_CANCELLED", "search_id": _search_session_id})
                except Exception:
                    logger.exception("Dashboard camera message processing failed")

                if not handled_search and command_type not in {
                    "SET_MODE", "CAMERA_STATUS", "CMD_VIBRATE", "CMD_VOICE"
                }:
                    dead = set()
                    for db in list(dashboard_feed_sockets):
                        try:
                            await db.send_text(text_data)
                        except Exception:
                            dead.add(db)
                    dashboard_feed_sockets.difference_update(dead)

    except (WebSocketDisconnect, Exception):
        pass
    finally:
        dashboard_camera_sockets.discard(websocket)
        if len(dashboard_camera_sockets) == 0:
            _dashboard_camera_generation += 1
            _latest_dashboard_frame = None
            _dashboard_camera_active = False
            _active_search_target = None
            _dashboard_camera_mode = "auto"
            _search_session_id += 1
        st_disc = json.dumps({"type": "CAMERA_CONNECTION", "connected": len(dashboard_camera_sockets) > 0, "count": len(dashboard_camera_sockets)})
        cancel_msg = json.dumps({"type": "SEARCH_CANCELLED", "search_id": _search_session_id}) if len(dashboard_camera_sockets) == 0 else None
        for db in list(dashboard_feed_sockets):
            try:
                await db.send_text(st_disc)
                if cancel_msg:
                    await db.send_text(cancel_msg)
            except Exception:
                pass


@app.websocket("/ws/dashboard_feed")
async def ws_dashboard_feed_endpoint(websocket: WebSocket):
    """Kênh phát trạng thái cảm biến và kết quả AI tới Dashboard Người giám hộ."""
    global _dashboard_camera_mode, _active_search_target, _search_session_id
    if not _get_websocket_user(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return
    await websocket.accept()
    dashboard_feed_sockets.add(websocket)

    init_st = json.dumps({"type": "CAMERA_CONNECTION", "connected": len(dashboard_camera_sockets) > 0, "count": len(dashboard_camera_sockets)})
    try:
        await websocket.send_text(init_st)
        await websocket.send_json({"type": "CAMERA_STATUS", "active": _dashboard_camera_active})
        if _active_search_target:
            await websocket.send_text(
                json.dumps({"type": "SEARCH_STARTED", "target": _active_search_target, "search_id": _search_session_id}, ensure_ascii=False)
            )
        else:
            await websocket.send_text(json.dumps({"type": "SEARCH_CANCELLED", "search_id": _search_session_id}))
    except Exception:
        pass

    try:
        while True:
            data = await websocket.receive_text()
            try:
                cmd = json.loads(data)
                c_type = cmd.get("type")
                if c_type == "SET_MODE":
                    _dashboard_camera_mode = cmd.get("mode", "auto")
                    continue
                if c_type == "VOICE_SEARCH_OBJECT":
                    _set_search_target(cmd.get("target"))
                    await _broadcast_dashboard_camera(
                        {"type": "SEARCH_STARTED", "target": _active_search_target, "search_id": _search_session_id}
                    )
                    continue
                if c_type == "CANCEL_SEARCH":
                    _set_search_target(None)
                    await _broadcast_dashboard_camera({"type": "SEARCH_CANCELLED", "search_id": _search_session_id})
                    continue

                if c_type not in {"CMD_VIBRATE", "CMD_VOICE"}:
                    continue

                for p in list(dashboard_camera_sockets):
                    try:
                        if c_type == "CMD_VIBRATE":
                            await p.send_text(json.dumps({"type": "HAPTIC_VIBRATE", "pattern": cmd.get("pattern", [200, 100, 200])}))
                        elif c_type == "CMD_VOICE":
                            await p.send_text(json.dumps({"type": "VOICE_PROMPT", "text": cmd.get("text", "")}))
                        else:
                            continue
                    except Exception:
                        try:
                            await p.close(code=1011, reason="Dashboard camera is not responding")
                        except Exception:
                            pass
            except Exception:
                pass
    except (WebSocketDisconnect, Exception):
        pass
    finally:
        dashboard_feed_sockets.discard(websocket)


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web_caregiver")


# Warm-up các bộ nhận diện Vision khi khởi động server (không phụ thuộc tests_e2e)
try:
    _warmup_arr = np.full((120, 160, 3), 240, dtype=np.uint8)
    _ = pipeline.medicine_checker.evaluate_medicine(image=_warmup_arr)
    _rec = getattr(pipeline, "currency_recognizer", None)
    if _rec is None:
        from vnd_currency.currency_recognizer import VNDCurrencyRecognizer
        _rec = VNDCurrencyRecognizer(enable_ocr=True)
        pipeline.currency_recognizer = _rec
    _ = _rec.predict(_warmup_arr)
except Exception:
    pass
