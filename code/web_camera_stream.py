"""
MÁY CHỦ PHÁT STREAM CAMERA AI LÊN TRÌNH DUYỆT (WEB CAMERA STREAMER).
Chạy luồng MediaPipe Object Detection + Đo khoảng cách theo mét.
Phát trực tiếp lên http://localhost:8000 để xem ngay trên trình duyệt Chrome/Edge
(hoặc điện thoại trong cùng mạng WiFi).
"""

import sys
import time
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
import threading

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

sys.path.insert(0, str(Path(__file__).resolve().parent))

OBJECT_METRICS = {
    "person": {"name": "Nguoi", "real_w": 0.48},
    "chair": {"name": "Ghe", "real_w": 0.50},
    "couch": {"name": "Ghe sofa", "real_w": 1.40},
    "dining table": {"name": "Ban an", "real_w": 1.10},
    "table": {"name": "Ban", "real_w": 1.00},
    "bottle": {"name": "Chai nuoc", "real_w": 0.08},
    "cup": {"name": "Coc nuoc", "real_w": 0.09},
    "cell phone": {"name": "Dien thoai", "real_w": 0.08},
    "laptop": {"name": "May tinh", "real_w": 0.35},
    "backpack": {"name": "Balo", "real_w": 0.35},
    "book": {"name": "Hop thuoc", "real_w": 0.18},
    "tv": {"name": "TV/Man hinh", "real_w": 0.90},
    "door": {"name": "Cua", "real_w": 0.85},
}
FOCAL_LENGTH = 750.0

current_jpeg = None
lock = threading.Lock()


class StreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global current_jpeg
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <title>WAYFINDER - Live Camera AI</title>
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <style>
                    body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #0f172a; color: #fff; text-align: center; margin: 0; padding: 20px; }
                    h1 { color: #38bdf8; margin-bottom: 5px; font-size: 24px; }
                    .badge { display: inline-block; background: #22c55e; color: #000; padding: 4px 10px; border-radius: 999px; font-weight: bold; font-size: 13px; margin-bottom: 15px; }
                    .container { max-width: 850px; margin: 0 auto; background: #1e293b; border-radius: 12px; overflow: hidden; box-shadow: 0 10px 25px rgba(0,0,0,0.5); }
                    img { width: 100%; height: auto; display: block; }
                    .info { padding: 15px; font-size: 14px; color: #94a3b8; text-align: left; }
                </style>
            </head>
            <body>
                <h1>WAYFINDER AI - Live Camera Stream</h1>
                <div class="badge">● LIVE ĐANG PHÁT</div>
                <div class="container">
                    <img src="/video_feed" alt="Live Stream Camera">
                    <div class="info">
                        <strong>Công nghệ tích hợp:</strong> Google MediaPipe Object Detection + Đo khoảng cách vùng lõi BBox theo mét (Metric Depth) + Nhận diện phương hướng theo thời gian thực.
                    </div>
                </div>
            </body>
            </html>
            """
            self.wfile.write(html.encode("utf-8"))

        elif self.path == "/video_feed":
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            while True:
                with lock:
                    if current_jpeg is None:
                        time.sleep(0.03)
                        continue
                    frame_bytes = current_jpeg

                try:
                    self.wfile.write(b"--frame\r\n")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame_bytes)))
                    self.end_headers()
                    self.wfile.write(frame_bytes)
                    self.wfile.write(b"\r\n")
                    time.sleep(0.04)  # ~25 FPS
                except (BrokenPipeError, ConnectionResetError):
                    break


def capture_and_process():
    global current_jpeg
    base_dir = Path(__file__).resolve().parent.parent
    model_path = str(base_dir / "models" / "efficientdet_lite0.tflite")

    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        score_threshold=0.35,
        max_results=6,
    )
    detector = vision.ObjectDetector.create_from_options(options)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Lỗi: Không thể mở Webcam vật lý!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("✅ Camera đã mở. Đang xử lý AI và truyền lên web...")

    frame_count = 0
    fps = 0.0
    fps_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        frame_count += 1
        if time.time() - fps_time >= 1.0:
            fps = frame_count / (time.time() - fps_time)
            frame_count = 0
            fps_time = time.time()

        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        closest_dist = float("inf")
        closest_info = None

        for det in detection_result.detections:
            bbox = det.bounding_box
            x1, y1 = max(0, bbox.origin_x), max(0, bbox.origin_y)
            bw, bh = min(w - x1, bbox.width), min(h - y1, bbox.height)
            x2, y2 = x1 + bw, y1 + bh

            category = det.categories[0]
            cat_name = category.category_name.lower()
            metric_data = OBJECT_METRICS.get(cat_name, {"name": cat_name.capitalize(), "real_w": 0.40})
            vn_name = metric_data["name"]
            real_w = metric_data["real_w"]

            est_dist = round((real_w * FOCAL_LENGTH) / float(max(10, bw)), 1)
            cx = x1 + bw / 2.0
            direction = "Trai" if cx < w * 0.35 else ("Phai" if cx > w * 0.65 else "Giua")

            if est_dist < closest_dist:
                closest_dist = est_dist
                closest_info = (vn_name, est_dist, direction)

            box_color = (0, 255, 255) if est_dist > 1.2 else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            core_w, core_h = int(bw * 0.35), int(bh * 0.35)
            cx_int, cy_int = int(cx), int(y1 + bh / 2.0)
            cv2.rectangle(
                frame,
                (cx_int - core_w // 2, cy_int - core_h // 2),
                (cx_int + core_w // 2, cy_int + core_h // 2),
                (255, 200, 0),
                1,
            )

            tag = f"{vn_name}: {est_dist}m ({direction})"
            cv2.putText(frame, tag, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame, tag, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        # HUD Top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        guidance = f"Vat can: {closest_info[0]} cach {closest_info[1]}m ({closest_info[2]})" if closest_info else "Loi di an toan"
        cv2.putText(frame, f"WAYFINDER AI | FPS: {fps:.1f}", (15, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, guidance, (15, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)

        ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            with lock:
                current_jpeg = buffer.tobytes()


def run_web_server(port=8000):
    t = threading.Thread(target=capture_and_process, daemon=True)
    t.start()
    server = HTTPServer(("0.0.0.0", port), StreamHandler)
    print(f"\n🌐 Web Stream Server đã khởi động tại: http://localhost:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()


if __name__ == "__main__":
    run_web_server()
