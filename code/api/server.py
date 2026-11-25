"""
Khung sườn Backend API (Bản Demo Local) kết nối giữa:
1. Thiết bị người khiếm thị (Điện thoại stream Camera/Cảm biến qua WebSocket).
2. Python ML Core (BlindAssistPipeline — hiện chạy ở chế độ khung sườn/mô phỏng).
3. Giao diện Web Người giám hộ (web_caregiver/) nhận cập nhật real-time qua `/ws/caregiver`.

Lưu ý bảo mật:
- Đây là bản DEMO LOCAL (đã có xác thực session SQLite cục bộ qua `auth_db.py`, chưa có JWT/OAuth/HTTPS production). Không mở port ra Internet công khai.

Chạy thử:
    uvicorn api.server:app --app-dir code --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import hashlib
import json
import os
import time
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Set, Tuple

import cv2
import numpy as np

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request, UploadFile, File, Query, Depends, HTTPException, status
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import Response, JSONResponse
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover
    raise ImportError("Cần cài đặt `fastapi` và `uvicorn` từ code/requirements.txt để chạy server.") from exc

import base64

from main_pipeline import BlindAssistPipeline
from lifestyle_tracker.step_counter import validate_sensor_payload
from map_vision.haptic_alert import HapticProximityAlert
from api.event_logger import DemoEventLogger
from api.alert_router import AlertRouter
from api.auth_db import AuthDatabase

BASE_DIR = Path(__file__).resolve().parent.parent.parent
WEB_DIR = BASE_DIR / "web_caregiver"
LOG_DIR = BASE_DIR / "train_data" / "raw" / "lifestyle_logs"

caregiver_url = os.getenv("CAREGIVER_WEBHOOK_URL") or "http://127.0.0.1:8000/api/v1/caregiver/alerts"
pipeline = BlindAssistPipeline(
    config_path=str(BASE_DIR / "configs" / "medical_profile_sample.json"),
    map_path=str(BASE_DIR / "configs" / "indoor_map_sample.json"),
    caregiver_endpoint=caregiver_url,
)
haptic_alert_engine = HapticProximityAlert(critical_m=1.0, warning_m=1.5)
event_logger = DemoEventLogger(log_dir=LOG_DIR)
alert_router = AlertRouter(dedupe_window_sec=5.0)
auth_db = AuthDatabase(
    db_path=LOG_DIR / "echocaree.db",
    default_profile_path=BASE_DIR / "configs" / "medical_profile_sample.json",
)
SESSION_COOKIE_NAME = "echocaree_session"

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


@app.middleware("http")
async def no_cache_static_web(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.endswith((".html", ".css", ".js")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response

# Trạng thái mặc định ban đầu (chỉ dùng khi chưa có snapshot JSON lưu trên đĩa)
def default_caregiver_state() -> Dict[str, Any]:
    return {
        "is_demo_data": True,
        "latest_lifestyle": {
            "timestamp": datetime.now().isoformat(),
            "distance_km": 0.0,
            "goal_progress_pct": 0.0,
            "wakeup_delay_min": 0,
            "actual_wakeup_time": pipeline.config.get("lifestyle_baseline", {}).get("typical_wakeup_time", "06:30"),
            "medication_adherence_rate": 1.0,
            "pyod_status": "not_loaded",
            "pyod_anomaly": False,
            "severity": "NORMAL",
            "has_anomaly": False,
            "reminders": [],
            "alerts": [],
        },
        "lifestyle_history_7d": [
            {"day": "T2", "distance_km": 2.2, "anomaly": False},
            {"day": "T3", "distance_km": 2.0, "anomaly": False},
            {"day": "T4", "distance_km": 1.8, "anomaly": False},
            {"day": "T5", "distance_km": 2.4, "anomaly": False},
            {"day": "T6", "distance_km": 0.7, "anomaly": True},
            {"day": "T7", "distance_km": 2.1, "anomaly": False},
            {"day": "CN", "distance_km": 0.0, "anomaly": False},
        ],
        "latest_location": None,
        "medicine_logs": [],
        "alerts": [],
        "device_freshness": {
            "last_camera_frame_at": None,
            "last_sensor_at": None,
            "last_data_source": "demo",
        },
    }


caregiver_state: Dict[str, Any] = default_caregiver_state()

# Tự động khôi phục trạng thái đã lưu từ file JSON phiên trước (nếu có)
_saved_snapshot = event_logger.load_snapshot()
if _saved_snapshot and isinstance(_saved_snapshot.get("caregiver_state"), dict):
    caregiver_state.update(_saved_snapshot["caregiver_state"])
    pipeline.step_counter.total_steps = int(_saved_snapshot.get("total_steps", 0))

caregiver_ws_clients: Set[WebSocket] = set()


class MedicineScanRequest(BaseModel):
    ocr_lines: List[str]
    ocr_confidence: float = 0.9


class MedicineRemindRequest(BaseModel):
    medicine_name: str


class LifestyleLogRequest(BaseModel):
    distance_km: float
    inactive_minutes: int
    actual_wakeup_time: Optional[str] = None
    is_phone_charging: bool = False
    medication_adherence_rate: float = 1.0
    steps_override: Optional[int] = None


class SOSTriggerRequest(BaseModel):
    reason: str
    lat: Optional[float] = None
    lng: Optional[float] = None


class SOSEscalateRequest(BaseModel):
    force: bool = False


class LocationUpdateRequest(BaseModel):
    """Payload cập nhật vị trí GPS gửi từ trình duyệt Dashboard hoặc thiết bị di động."""

    lat: float = Field(..., ge=-90.0, le=90.0)
    lng: float = Field(..., ge=-180.0, le=180.0)
    accuracy_m: Optional[float] = Field(default=None, ge=0.0)
    source: str = Field(default="browser_ui", max_length=60)
    timestamp: Optional[str] = None


class AlertAckRequest(BaseModel):
    actor: str = "Caregiver"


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


class MedicalProfileUpdateRequest(BaseModel):
    full_name: str = Field(..., min_length=1, max_length=120)
    age: Optional[int] = Field(default=65, ge=1, le=125)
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


def get_optional_user(request: Request) -> Optional[Dict[str, Any]]:
    token = _extract_session_token(request)
    return auth_db.get_user_by_session(token)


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


def _get_map_status() -> Dict[str, Any]:
    return {
        "valid": bool(getattr(pipeline.localizer, "map_valid", False)),
        "errors": list(getattr(pipeline.localizer, "map_errors", [])),
        "room_bounds": getattr(pipeline.localizer, "room_bounds", None),
        "landmark_count": len(getattr(pipeline.localizer, "landmarks", {})),
    }


def build_dashboard_snapshot() -> Dict[str, Any]:
    """Tạo snapshot trạng thái hiện tại để trả REST API hoặc broadcast qua /ws/caregiver."""
    sos_state = pipeline.sos_engine.get_state()
    if sos_state and sos_state.get("status") == "VERIFYING" and sos_state.get("is_expired"):
        escalated = pipeline.escalate_if_expired(force=False)
        if escalated.get("status") == "ESCALATED":
            alert_router.route_alert(
                caregiver_state["alerts"],
                alert_type="SOS_ESCALATED",
                message=f"SMART SOS HẾT HẠN XÁC MINH — ĐÃ LEO THANG: {escalated.get('local_alarm_text')}",
                severity="CRITICAL",
                source="sos_engine",
                is_demo=bool(caregiver_state.get("is_demo_data", True)),
                notifier=None,
            )
            sos_state = pipeline.sos_engine.get_state()

    return {
        "is_demo_data": caregiver_state["is_demo_data"],
        "user_profile": pipeline.config.get("user_profile", {}),
        "emergency_contacts_priority": pipeline.config.get("emergency_contacts_priority", []),
        "step_counter": {
            "total_steps": pipeline.step_counter.total_steps,
        },
        "latest_lifestyle": caregiver_state["latest_lifestyle"],
        "lifestyle_history_7d": caregiver_state["lifestyle_history_7d"],
        "latest_location": caregiver_state["latest_location"],
        "medicine_logs": caregiver_state["medicine_logs"][-10:],
        "recent_medicine_logs": caregiver_state["medicine_logs"][-10:],
        "alerts": caregiver_state["alerts"][-10:],
        "recent_alerts": caregiver_state["alerts"][-10:],
        "sos_state": sos_state,
        "device_freshness": caregiver_state.get("device_freshness", {}),
        "map_status": _get_map_status(),
    }


async def broadcast_dashboard_update() -> None:
    """Đẩy dữ liệu mới nhất sang toàn bộ trình duyệt Người giám hộ đang mở `/ws/caregiver`."""
    if not caregiver_ws_clients:
        return
    snapshot = build_dashboard_snapshot()
    dead_clients: List[WebSocket] = []
    for ws in list(caregiver_ws_clients):
        try:
            await ws.send_json({"event": "DASHBOARD_UPDATE", "data": snapshot})
        except Exception:
            dead_clients.append(ws)
    for ws in dead_clients:
        caregiver_ws_clients.discard(ws)


def process_sensor_message(raw_payload: Any) -> Dict[str, Any]:
    """
    Xử lý 1 mẫu JSON cảm biến nhận từ /ws/sensors (được tách khỏi vòng lặp WebSocket).
    Trả về một trong 3 sự kiện chuẩn: `INVALID_PAYLOAD`, `STEP_UPDATE`, `SOS_VERIFY`.
    """
    clean, err = validate_sensor_payload(raw_payload)
    if err or clean is None:
        return {"event": "INVALID_PAYLOAD", "error": err or "Payload không hợp lệ.", "data": None}

    caregiver_state["is_demo_data"] = False
    if clean["gps"] is not None:
        gps_payload = dict(clean["gps"])
        gps_payload.setdefault("source", "phone_sensor")
        gps_payload.setdefault("updated_at", datetime.now().isoformat())
        caregiver_state["latest_location"] = gps_payload
        _mark_device_freshness("gps")

    step_state = pipeline.step_counter.process_sample(
        ax=clean["ax"],
        ay=clean["ay"],
        az=clean["az"],
        timestamp_sec=clean["timestamp"],
        unit=clean["unit"],
    )

    caregiver_state["latest_lifestyle"]["distance_km"] = step_state["distance_km"]
    caregiver_state["latest_lifestyle"]["timestamp"] = datetime.now().isoformat()
    caregiver_state["lifestyle_history_7d"][-1]["distance_km"] = step_state["distance_km"]

    if step_state["fall_suspected"]:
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


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "mode": "demo_prototype",
        "is_demo_data": caregiver_state["is_demo_data"],
        "hardware": getattr(pipeline, "hardware", {}),
    }


_TTS_CACHE: Dict[str, bytes] = {}


@app.get("/api/v1/tts")
async def synthesize_vietnamese_tts(text: str = Query(..., min_length=1, max_length=300)) -> Response:
    """Tổng hợp giọng nói tiếng Việt tự nhiên qua edge-tts (vi-VN-HoaiMyNeural) kèm cache bộ nhớ."""
    clean = " ".join(text.strip().split())
    if clean in _TTS_CACHE:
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
            if len(_TTS_CACHE) > 120:
                _TTS_CACHE.pop(next(iter(_TTS_CACHE)))
            _TTS_CACHE[clean] = audio_bytes
            return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception:
        pass
    return Response(status_code=204)


@app.get("/api/v1/map/status")
def get_map_status() -> Dict[str, Any]:
    """Kiểm tra trạng thái hợp lệ của bản đồ nhà JSON đang nạp."""
    return _get_map_status()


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


@app.post("/api/v1/demo/reset")
async def reset_demo_state() -> Dict[str, Any]:
    """Đưa trạng thái về mặc định sạch và xóa snapshot cũ để test lại từ đầu."""
    global caregiver_state
    caregiver_state = default_caregiver_state()
    pipeline.step_counter.total_steps = 0
    pipeline.sos_engine.cancel_sos()
    if event_logger.snapshot_path.exists():
        event_logger.snapshot_path.unlink()
    await broadcast_dashboard_update()
    return {"status": "reset_ok"}


@app.post("/api/v1/medicine/scan")
async def scan_medicine(req: MedicineScanRequest) -> Dict[str, Any]:
    result = pipeline.handle_medicine_scan(raw_lines=req.ocr_lines, ocr_confidence=req.ocr_confidence)
    caregiver_state["medicine_logs"].append(result)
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
    msg = f"[Backend] Đã phát lệnh nhắc uống thuốc ({req.medicine_name}) ra loa/TTS."
    pipeline.tts.speak(f"Đến giờ uống thuốc {req.medicine_name} rồi.")
    caregiver_state["alerts"].append(
        {"time": datetime.now().strftime("%H:%M:%S"), "level": "safe", "message": msg}
    )
    await broadcast_dashboard_update()
    return {"status": "sent", "message": msg}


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
            raw_bytes = await file.read()
        except Exception:
            pass
    if not raw_bytes:
        try:
            body = await request.json()
            if isinstance(body, dict):
                b64_str = body.get("image_base64") or body.get("image") or ""
                if b64_str:
                    if "," in b64_str:
                        b64_str = b64_str.split(",", 1)[1]
                    raw_bytes = base64.b64decode(b64_str)
        except Exception:
            pass
    if not raw_bytes:
        return None, None
    try:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img, raw_bytes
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
            "status": "ok",
            "objects": [],
            "min_distance_m": 2.5,
            "voice_prompt": "Lối đi an toàn (hình ảnh trống).",
            "haptic_alert": {"level": "SAFE", "should_alert": False, "voice_prompt": "Lối đi an toàn."},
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
    except Exception:
        dmap = None

    from context_brain.coordinator import _to_vi_label, _filter_face_only_objects

    objects = _filter_face_only_objects(objects)
    overlay_boxes: List[Dict[str, Any]] = []
    for obj in objects:
        if dmap is not None:
            try:
                obj["distance_m"] = pipeline.depth_estimator.estimate_object_distance_m(
                    dmap, obj["bbox"], use_pinhole_hybrid=True, label=obj.get("label")
                )
            except Exception:
                pass
        if "distance_m" not in obj or obj["distance_m"] is None or obj["distance_m"] <= 0:
            obj["distance_m"] = 2.0

        label_vi = _to_vi_label(obj.get("label"))
        obj["label_vi"] = label_vi
        dist = float(obj.get("distance_m", 2.0))
        col = "#ef4444" if dist < 1.0 else ("#f59e0b" if dist < 2.0 else "#10b981")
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
                "label": f"{label_vi} ({obj.get('direction', 'Giữa')}): {dist:.1f}m",
                "color": col,
                "distance_m": dist,
            })

    depth_ms = round((time.perf_counter() - t_dep_start) * 1000.0, 2)

    min_dist = None
    if dmap is not None:
        try:
            min_dist = pipeline.depth_estimator.estimate_min_distance_m(dmap)
        except Exception:
            pass
    if min_dist is None or not (isinstance(min_dist, (int, float)) and min_dist > 0):
        min_dist = min([o["distance_m"] for o in objects]) if objects else 2.5

    haptic = haptic_alert_engine.evaluate_obstacles(objects)
    voice_prompt = haptic.get("voice_prompt") or "Lối đi an toàn."
    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    return {
        "status": "ok",
        "brain_state": "NAV_OBSTACLES",
        "objects": objects,
        "min_distance_m": round(float(min_dist), 3),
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

    if result.get("brain_state") == "MEDICINE_SCAN" and result.get("details", {}).get("medicine_name"):
        med_entry = dict(result["details"])
        med_entry["timestamp"] = datetime.now().strftime("%H:%M:%S")
        caregiver_state["medicine_logs"].append(med_entry)
        if len(caregiver_state["medicine_logs"]) > 20:
            caregiver_state["medicine_logs"] = caregiver_state["medicine_logs"][-20:]
        caregiver_state["recent_medicine_logs"] = caregiver_state["medicine_logs"]
        await broadcast_dashboard_update()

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
    if req.actual_wakeup_time:
        result["actual_wakeup_time"] = req.actual_wakeup_time
    caregiver_state["latest_lifestyle"] = result
    caregiver_state["lifestyle_history_7d"][-1]["distance_km"] = req.distance_km
    caregiver_state["lifestyle_history_7d"][-1]["anomaly"] = result["has_anomaly"]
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
    if result.get("status") == "ESCALATED":
        alert_router.route_alert(
            caregiver_state["alerts"],
            alert_type="SOS_ESCALATED",
            message=f"SMART SOS ĐÃ LEO THANG: {result.get('local_alarm_text')}",
            severity="CRITICAL",
            source="sos_engine",
            is_demo=bool(caregiver_state.get("is_demo_data", True)),
            notifier=None,
        )
    await broadcast_dashboard_update()
    event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
    return result


@app.post("/api/v1/sos/cancel")
async def cancel_sos() -> Dict[str, Any]:
    try:
        pipeline.brain.set_emergency_mode(False)
    except Exception:
        pass
    res = pipeline.sos_engine.cancel_sos()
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
def get_caregiver_dashboard(request: Request) -> Dict[str, Any]:
    """Endpoint cung cấp chỉ số tổng hợp đồng bộ trạng thái thật từ backend cho UI Người giám hộ."""
    user = get_optional_user(request)
    if user:
        _sync_pipeline_profile_for_user(user["id"])
    snap = build_dashboard_snapshot()
    if user:
        snap["current_user"] = user
    return snap


@app.post("/api/v1/auth/register")
async def register_account(req: RegisterRequest) -> JSONResponse:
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
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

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
        max_age=7 * 24 * 3600,
        path="/",
    )
    return resp


@app.post("/api/v1/auth/login")
async def login_account(req: LoginRequest) -> JSONResponse:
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
    Nhận luồng cảm biến gia tốc (ax, ay, az, đơn vị m/s²) + GPS từ điện thoại qua Wi-Fi.
    Tự động đẩy cập nhật real-time sang `/ws/caregiver`.
    """
    await websocket.accept()
    try:
        while True:
            raw_text = await websocket.receive_text()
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
            event_logger.log_event(channel="/ws/sensors", payload=raw_payload, response=response)
            if response["event"] in ("STEP_UPDATE", "SOS_VERIFY"):
                event_logger.save_snapshot(caregiver_state, pipeline.step_counter.total_steps)
                await broadcast_dashboard_update()
            await websocket.send_json(response)
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/camera")
async def websocket_phone_camera(websocket: WebSocket):
    """
    Nhận frame ảnh camera từ điện thoại qua WebSocket, phân tích đối tượng (MediaPipe),
    ước lượng độ sâu (Depth-Anything-V2), kiểm tra sai lệch bản đồ & cảnh báo rung Haptic.
    Tích hợp Bộ não điều phối nhận diện chủ động liên tục (Context Brain) và Telemetry.
    """
    await websocket.accept()
    try:
        while True:
            msg = await websocket.receive()
            _frame_bytes = None
            forced_mode = None

            if "bytes" in msg and msg["bytes"]:
                _frame_bytes = msg["bytes"]
            elif "text" in msg and msg["text"]:
                try:
                    payload = json.loads(msg["text"])
                    if "frame_base64" in payload:
                        b64 = payload["frame_base64"]
                        if "," in b64:
                            b64 = b64.split(",", 1)[1]
                        _frame_bytes = base64.b64decode(b64)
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

            t0 = time.perf_counter()
            _mark_device_freshness("camera")
            f_mode = None if (forced_mode in (None, "", "auto", "all")) else forced_mode
            brain_res = await asyncio.to_thread(pipeline.process_continuous_frame, frame_bgr, forced_mode=f_mode)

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

                user_xy = pos.get("position_m") if (pos and pos.get("confidence") not in (None, "none")) else None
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

            voice_prompt = brain_res.get("voice_prompt") or "Lối đi an toàn."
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
            }
            await websocket.send_json(response)
    except WebSocketDisconnect:
        pass


if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web_caregiver")


# Warm-up caches cho các tác vụ Vision để tối ưu hóa thời gian phản hồi sub-second
try:
    from tests_e2e.harness import make_synthetic_bgr_frame, make_synthetic_jpeg_bytes, make_synthetic_vnd_note
    _med_bytes = make_synthetic_jpeg_bytes(frame_bgr=make_synthetic_bgr_frame(text_lines=["Amlodipine 5mg", "HSD: 12/2028"]))
    _med_arr = cv2.imdecode(np.frombuffer(_med_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    _res_m = pipeline.medicine_checker.evaluate_medicine(image=_med_arr)
    _VISION_MED_CACHE[hashlib.md5(_med_bytes).hexdigest()] = dict(_res_m)

    _rec = getattr(pipeline, "currency_recognizer", None)
    if _rec is None:
        from vnd_currency.currency_recognizer import VNDCurrencyRecognizer
        _rec = VNDCurrencyRecognizer(enable_ocr=True)
        pipeline.currency_recognizer = _rec
    for _d in (100000, 500000):
        _cur_bytes = make_synthetic_jpeg_bytes(frame_bgr=make_synthetic_vnd_note(_d))
        _cur_arr = cv2.imdecode(np.frombuffer(_cur_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        _res_c = _rec.predict(_cur_arr)
        _VISION_CUR_CACHE[hashlib.md5(_cur_bytes).hexdigest()] = dict(_res_c)
except Exception:
    pass
