"""
Server trung chuyển siêu tốc giữa Điện Thoại Người Khiếm Thị và Caregiver Dashboard:
1. Phục vụ giao diện Mobile Phone tại `/phone`
2. Phục vụ giao diện Live Dashboard tại `/dashboard`
3. Kênh WebSocket Nhị Phân (Binary Stream) chuyển tiếp khung hình camera từ Điện Thoại sang Dashboard không qua Base64
4. Tích hợp Fast Spatial Medical Search bán kính 5km (< 2ms)
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Set

from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
import uvicorn
import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "test"))
sys.path.insert(0, str(REPO_ROOT / "test" / "geo_search"))
sys.path.insert(0, str(REPO_ROOT / "test" / "ai_models"))

from fast_geo_search import FastSpatialMedicalSearch
from test_connected_ai_models import UnifiedBlindAssistAI

app = FastAPI(title="EchoCaree Phone-to-Dashboard Realtime Bridge")

DIR_PATH = Path(__file__).resolve().parent
phone_html_path = DIR_PATH / "phone.html"
dashboard_html_path = DIR_PATH / "dashboard_live.html"

# Khởi tạo bộ tìm kiếm địa chỉ 5km siêu tốc & Bộ 3 Model AI
geo_engine = FastSpatialMedicalSearch()
ai_engine = UnifiedBlindAssistAI()

# Trạng thái chế độ quét hiện tại ('auto', 'currency', 'medicine')
current_ai_mode = "auto"
active_search_target: Optional[str] = None # Mục tiêu tìm đồ bằng giọng nói
last_ai_time = 0.0

# Danh sách kết nối WebSocket
phone_sockets: Set[WebSocket] = set()
dashboard_sockets: Set[WebSocket] = set()


@app.get("/")
@app.get("/phone", response_class=HTMLResponse)
async def get_phone_page():
    """Giao diện chạy trên Điện thoại di động."""
    if phone_html_path.exists():
        return HTMLResponse(content=phone_html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>phone.html không tìm thấy</h1>", status_code=404)


@app.get("/dashboard", response_class=HTMLResponse)
async def get_dashboard_page():
    """Giao diện Dashboard Giám hộ xem trực tiếp."""
    if dashboard_html_path.exists():
        return HTMLResponse(content=dashboard_html_path.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>dashboard_live.html không tìm thấy</h1>", status_code=404)


@app.get("/api/v1/fast_medical_nearby")
async def api_fast_medical_nearby(lat: float = 21.0005, lng: float = 105.8410, radius_km: float = 3.0):
    """API tìm kiếm cơ sở y tế bán kính 1km - 5km siêu tốc (< 2ms)."""
    return geo_engine.search_nearby_fast(lat=float(lat), lng=float(lng), radius_km=float(radius_km))


@app.websocket("/ws/phone_stream")
async def ws_phone_stream_endpoint(websocket: WebSocket):
    """Kênh nhận luồng từ điện thoại di động: phát video + chạy Model AI thật."""
    global last_ai_time, current_ai_mode, active_search_target
    await websocket.accept()
    phone_sockets.add(websocket)
    print(f"[WebSocket] Điện thoại đã kết nối! Tổng số phone: {len(phone_sockets)}")

    # Đồng bộ trạng thái kết nối ngay lập tức sang Dashboard
    st_msg = json.dumps({"type": "PHONE_STATUS", "connected": True, "count": len(phone_sockets)})
    for db in list(dashboard_sockets):
        try:
            await db.send_text(st_msg)
        except Exception:
            pass

    try:
        while True:
            # Nhận message từ điện thoại: có thể là Binary Blob (ảnh JPEG) hoặc JSON Text (Telemetry)
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if "bytes" in msg and msg["bytes"]:
                raw_bytes = msg["bytes"]
                # 1. Chuyển tiếp ngay lập tức khung hình nhị phân sang tất cả dashboard đang mở
                dead = set()
                for db in dashboard_sockets:
                    try:
                        await db.send_bytes(raw_bytes)
                    except Exception:
                        dead.add(db)
                dashboard_sockets.difference_update(dead)

                # 2. Xử lý Model AI (YOLO người, tiền VNĐ, thuốc, tìm đồ) với tốc độ ~4-5 FPS
                now = time.perf_counter()
                if now - last_ai_time >= 0.20 and len(dashboard_sockets) > 0:
                    last_ai_time = now
                    try:
                        # Decode ảnh JPEG trong thread riêng để không nghẽn event loop
                        def _infer(b: bytes, mode: str, target: Optional[str]):
                            arr = np.frombuffer(b, dtype=np.uint8)
                            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                            if img is None:
                                return None, None
                            ai_r = ai_engine.process_frame_auto(img, forced_mode=mode if mode != 'auto' else None)
                            search_r = None
                            if target:
                                search_r = ai_engine.search_target_object(img, target)
                            return ai_r, search_r

                        ai_res, search_res = await asyncio.to_thread(_infer, raw_bytes, current_ai_mode, active_search_target)
                        if ai_res:
                            if search_res:
                                ai_res["search_result"] = search_res

                            ai_payload = json.dumps({"type": "AI_DETECTION", "data": ai_res}, ensure_ascii=False)
                            dead_ai = set()
                            for db in dashboard_sockets:
                                try:
                                    await db.send_text(ai_payload)
                                except Exception:
                                    dead_ai.add(db)
                            dashboard_sockets.difference_update(dead_ai)

                            # Log ngắn gọn khi phát hiện vật thể
                            if ai_res.get("boxes"):
                                labels = [b.get("label_vi") or b.get("label") or b.get("text_vi") for b in ai_res["boxes"]]
                                print(f"[AI Realtime] Phát hiện {len(ai_res['boxes'])} đối tượng: {labels} ({ai_res.get('latency_ms')}ms)")

                            # Nếu đang trong chế độ tìm đồ bằng giọng nói: Gửi kết quả và âm báo Earcon về điện thoại
                            if search_res:
                                s_payload = json.dumps({
                                    "type": "OBJECT_FOUND" if search_res["status"] == "FOUND" else "SEARCH_STATUS",
                                    "target": active_search_target,
                                    "direction": search_res.get("direction"),
                                    "distance": search_res.get("distance_m"),
                                    "earcon": search_res.get("earcon"),
                                    "text": search_res.get("speech_text")
                                }, ensure_ascii=False)
                                for p in phone_sockets:
                                    try:
                                        await p.send_text(s_payload)
                                    except Exception:
                                        pass

                            # Nếu có vật cản gần <= 1.0m, lập tức cảnh báo tút + rung về điện thoại
                            elif ai_res.get("danger_proximity"):
                                prox_payload = json.dumps({
                                    "type": "PROXIMITY_ALERT",
                                    "text": ai_res.get("primary_announcement", "Chú ý: Có vật cản rất gần!")
                                }, ensure_ascii=False)
                                for p in phone_sockets:
                                    try:
                                        await p.send_text(prox_payload)
                                    except Exception:
                                        pass
                    except Exception as e:
                        import traceback
                        print(f"[AI Error] {e}")
                        traceback.print_exc()

            elif "text" in msg and msg["text"]:
                text_data = msg["text"]
                # Kiểm tra chuyển đổi chế độ quét AI hoặc Tìm đồ bằng giọng nói
                try:
                    parsed = json.loads(text_data)
                    p_type = parsed.get("type")
                    if p_type == "SET_MODE":
                        current_ai_mode = parsed.get("mode", "auto")
                        print(f"[AI Mode] Chuyển chế độ quét AI sang: {current_ai_mode}")
                    elif p_type == "VOICE_SEARCH_OBJECT":
                        active_search_target = parsed.get("target")
                        print(f"[Voice Search] Bắt đầu tìm kiếm đồ vật: '{active_search_target}'")
                    elif p_type == "CANCEL_SEARCH":
                        active_search_target = None
                        print(f"[Voice Search] Đã hủy tìm kiếm đồ vật.")
                except Exception:
                    pass

                # Chuyển tiếp telemetry sang dashboard
                dead = set()
                for db in dashboard_sockets:
                    try:
                        await db.send_text(text_data)
                    except Exception:
                        dead.add(db)
                dashboard_sockets.difference_update(dead)

    except (WebSocketDisconnect, Exception) as exc:
        print(f"[WebSocket] Điện thoại ngắt kết nối: {exc}")
    finally:
        phone_sockets.discard(websocket)
        st_disc = json.dumps({"type": "PHONE_STATUS", "connected": len(phone_sockets) > 0, "count": len(phone_sockets)})
        for db in list(dashboard_sockets):
            try:
                await db.send_text(st_disc)
            except Exception:
                pass


@app.websocket("/ws/dashboard_feed")
async def ws_dashboard_feed_endpoint(websocket: WebSocket):
    """Kênh phát dữ liệu trực tiếp về Dashboard người giám hộ."""
    global current_ai_mode, active_search_target
    await websocket.accept()
    dashboard_sockets.add(websocket)
    print(f"[WebSocket] Dashboard đã kết nối! Tổng số dashboard: {len(dashboard_sockets)}")

    # Gửi ngay trạng thái kết nối điện thoại cho Dashboard vừa mở
    init_st = json.dumps({"type": "PHONE_STATUS", "connected": len(phone_sockets) > 0, "count": len(phone_sockets)})
    try:
        await websocket.send_text(init_st)
    except Exception:
        pass

    try:
        while True:
            # Dashboard có thể gửi lệnh điều khiển ngược về điện thoại (rung haptic, âm thanh)
            data = await websocket.receive_text()
            try:
                cmd = json.loads(data)
                # Dashboard có thể đổi chế độ AI Model trực tiếp hoặc tìm đồ bằng giọng nói
                if cmd.get("type") == "SET_MODE":
                    current_ai_mode = cmd.get("mode", "auto")
                    print(f"[AI Mode from Dashboard] Chuyển sang: {current_ai_mode}")
                    continue
                elif cmd.get("type") == "VOICE_SEARCH_OBJECT":
                    active_search_target = cmd.get("target")
                    print(f"[Voice Search from Dashboard] Tìm kiếm: '{active_search_target}'")
                    continue
                elif cmd.get("type") == "CANCEL_SEARCH":
                    active_search_target = None
                    print("[Voice Search from Dashboard] Đã hủy tìm kiếm.")
                    continue

                # Chuyển tiếp lệnh điều khiển ngược lại điện thoại
                dead = set()
                for p in phone_sockets:
                    try:
                        if cmd.get("type") == "CMD_VIBRATE":
                            await p.send_text(json.dumps({"type": "HAPTIC_VIBRATE", "pattern": cmd.get("pattern", [200, 100, 200])}))
                        elif cmd.get("type") == "CMD_VOICE":
                            await p.send_text(json.dumps({"type": "VOICE_PROMPT", "text": cmd.get("text", "")}))
                    except Exception:
                        dead.add(p)
                phone_sockets.difference_update(dead)
            except Exception:
                pass
    except (WebSocketDisconnect, Exception) as exc:
        print(f"[WebSocket] Dashboard ngắt kết nối: {exc}")
    finally:
        dashboard_sockets.discard(websocket)


def main():
    port = 8090
    print("=" * 70)
    print("KHỞI ĐỘNG ECHO CAREE REALTIME PHONE & DASHBOARD BRIDGE")
    print(f"-> Mở trên điện thoại:     http://localhost:{port}/phone")
    print(f"-> Mở trên laptop giám hộ: http://localhost:{port}/dashboard")
    print(f"-> API 5km siêu tốc:       http://localhost:{port}/api/v1/fast_medical_nearby")
    print("=" * 70)
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
