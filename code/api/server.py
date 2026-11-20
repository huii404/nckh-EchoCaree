"""
Khung sườn Backend API kết nối giữa:
1. Thiết bị người khiếm thị (Điện thoại stream Camera/Cảm biến qua WebSocket hoặc App).
2. Python ML Core (BlindAssistPipeline).
3. Giao diện Web/App Người giám hộ (Caregiver Dashboard).

Khung sườn tích hợp: fastapi/fastapi (MIT).
Chạy thử (sau khi cài fastapi & uvicorn):
    uvicorn api.server:app --app-dir code --host 0.0.0.0 --port 8000 --reload
"""

from pathlib import Path
from typing import Dict, Any, List, Optional

try:
    from fastapi import FastAPI, WebSocket, WebSocketDisconnect
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise ImportError("Cần cài đặt `fastapi` và `uvicorn` từ code/requirements.txt để chạy server.") from exc

from main_pipeline import BlindAssistPipeline

BASE_DIR = Path(__file__).resolve().parent.parent.parent
pipeline = BlindAssistPipeline(
    config_path=str(BASE_DIR / "configs" / "medical_profile_sample.json"),
    map_path=str(BASE_DIR / "configs" / "indoor_map_sample.json"),
    caregiver_endpoint="http://localhost:8000/api/v1/caregiver/alerts",
)

app = FastAPI(
    title="NCKH Wayfinder API",
    description="Backend AI hỗ trợ người khiếm thị & Dashboard Người giám hộ",
    version="0.2.0-skeleton",
)

# Bộ nhớ tạm cho demo (TODO: thay bằng SQLite / PostgreSQL ở giai đoạn triển khai)
caregiver_state: Dict[str, Any] = {
    "latest_lifestyle": {},
    "latest_location": None,
    "medicine_logs": [],
    "alerts": [],
}


class MedicineScanRequest(BaseModel):
    ocr_lines: List[str]
    ocr_confidence: float = 0.9


class LifestyleLogRequest(BaseModel):
    distance_km: float
    inactive_minutes: int
    actual_wakeup_time: Optional[str] = None
    is_phone_charging: bool = False
    medication_adherence_rate: float = 1.0


class SOSTriggerRequest(BaseModel):
    reason: str
    lat: float = 0.0
    lng: float = 0.0


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "mode": "skeleton"}


@app.post("/api/v1/medicine/scan")
def scan_medicine(req: MedicineScanRequest) -> Dict[str, Any]:
    result = pipeline.handle_medicine_scan(raw_lines=req.ocr_lines, ocr_confidence=req.ocr_confidence)
    caregiver_state["medicine_logs"].append(result)
    return result


@app.post("/api/v1/lifestyle/log")
def log_lifestyle(req: LifestyleLogRequest) -> Dict[str, Any]:
    result = pipeline.check_lifestyle_status(
        distance_km=req.distance_km,
        inactive_minutes=req.inactive_minutes,
        actual_wakeup_time=req.actual_wakeup_time,
        is_phone_charging=req.is_phone_charging,
        medication_adherence_rate=req.medication_adherence_rate,
    )
    caregiver_state["latest_lifestyle"] = result
    if result["has_anomaly"]:
        caregiver_state["alerts"].extend(result["alerts"])
    return result


@app.post("/api/v1/sos/trigger")
def trigger_sos(req: SOSTriggerRequest) -> Dict[str, Any]:
    return pipeline.sos_engine.start_verification(
        trigger_reason=req.reason,
        gps={"lat": req.lat, "lng": req.lng},
    )


@app.post("/api/v1/sos/cancel")
def cancel_sos() -> Dict[str, Any]:
    return pipeline.sos_engine.cancel_sos()


@app.get("/api/v1/caregiver/dashboard")
def get_caregiver_dashboard() -> Dict[str, Any]:
    """Endpoint cung cấp chỉ số tổng hợp cho UI Người giám hộ (note.txt Câu 1)."""
    return {
        "user_profile": pipeline.config.get("user_profile", {}),
        "step_counter": {
            "total_steps": pipeline.step_counter.total_steps,
        },
        "latest_lifestyle": caregiver_state["latest_lifestyle"],
        "latest_location": caregiver_state["latest_location"],
        "recent_medicine_logs": caregiver_state["medicine_logs"][-10:],
        "recent_alerts": caregiver_state["alerts"][-10:],
    }


@app.websocket("/ws/sensors")
async def websocket_phone_sensors(websocket: WebSocket):
    """
    Nhận luồng cảm biến gia tốc (ax, ay, az) + GPS từ điện thoại qua Wi-Fi (note.txt Câu 4 & 8).
    Payload mẫu từ điện thoại: {"ax": 0.2, "ay": 9.9, "az": 0.4, "lat": 21.02, "lng": 105.83}
    """
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_json()
            step_state = pipeline.step_counter.process_sample(
                ax=float(data.get("ax", 0.0)),
                ay=float(data.get("ay", 0.0)),
                az=float(data.get("az", 9.81)),
            )
            if "lat" in data and "lng" in data:
                caregiver_state["latest_location"] = {"lat": data["lat"], "lng": data["lng"]}
            if step_state["fall_suspected"]:
                sos_state = pipeline.sos_engine.start_verification(
                    trigger_reason="Cảm biến điện thoại phát hiện té ngã",
                    gps=caregiver_state["latest_location"],
                )
                await websocket.send_json({"event": "SOS_VERIFY", "data": sos_state})
            else:
                await websocket.send_json({"event": "STEP_UPDATE", "data": step_state})
    except WebSocketDisconnect:
        pass


@app.websocket("/ws/camera")
async def websocket_phone_camera(websocket: WebSocket):
    """
    Khung sườn nhận frame ảnh nét từ camera điện thoại qua WebSocket (note.txt Câu 8).
    TODO: Giải mã JPEG bytes -> chạy MediaPipe + Depth-Anything-V2 -> trả JSON chỉ dẫn TTS.
    """
    await websocket.accept()
    try:
        while True:
            _frame_bytes = await websocket.receive_bytes()
            await websocket.send_json(
                {
                    "event": "VISION_GUIDANCE",
                    "message": "Đã nhận khung hình từ điện thoại (khung sườn chờ nạp model Vision).",
                }
            )
    except WebSocketDisconnect:
        pass
