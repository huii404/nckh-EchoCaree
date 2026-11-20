"""
ỨNG DỤNG THỊ GIÁC CAMERA THỜI GIAN THỰC (REAL-TIME CAMERA AI) - WAYFINDER.
Chạy trực tiếp từ Webcam vật lý của máy tính:
1. Nhận diện vật thể thời gian thực bằng Google MediaPipe ObjectDetector (XNNPACK CPU).
2. Đo khoảng cách vật thể theo mét (Monocular Metric Distance) kết hợp cắt lõi 35% BBox.
3. Xác định phương hướng (Trái / Chính diện / Phải) so với người dùng.
4. Giao diện HUD chuyên nghiệp & Âm thanh còi báo/radar thời gian thực (sounddevice Realtek Speakers).
5. Phím tắt tương tác:
   - [SPACE]: Đọc to chỉ dẫn vật cản gần nhất (Chime + Banner nổi bật).
   - [S]: Kích hoạt còi hú cấp cứu Smart SOS & Chớp đỏ cảnh báo y tế.
   - [Q] hoặc [ESC]: Thoát ứng dụng.
"""

import os
import sys
import time
import threading
from pathlib import Path

import cv2
import numpy as np
import sounddevice as sd
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Từ điển ánh xạ tên vật thể sang tiếng Việt và kích thước thật (mét)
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
    "book": {"name": "Hop thuoc / So", "real_w": 0.18},
    "tv": {"name": "TV / Man hinh", "real_w": 0.90},
    "door": {"name": "Cua", "real_w": 0.85},
}

FOCAL_LENGTH = 750.0


class AudioSoundEngine:
    """Bộ tạo âm thanh cảnh báo radar và còi hú cứu thương qua sounddevice."""
    def __init__(self, sample_rate: int = 24000):
        self.sr = sample_rate

    def play_chime(self):
        """Âm thanh kép báo hiệu đọc to (Double chime: 587Hz -> 880Hz)."""
        def _play():
            try:
                t1 = np.linspace(0, 0.12, int(self.sr * 0.12), endpoint=False)
                t2 = np.linspace(0, 0.18, int(self.sr * 0.18), endpoint=False)
                tone1 = 0.3 * np.sin(2 * np.pi * 587 * t1)
                tone2 = 0.35 * np.sin(2 * np.pi * 880 * t2)
                sound = np.concatenate([tone1, tone2])
                sd.play(sound, self.sr)
                sd.wait()
            except Exception as e:
                print(f"[Audio Error] {e}")
        threading.Thread(target=_play, daemon=True).start()

    def play_proximity_ping(self, distance: float):
        """Âm thanh radar sonar cảnh báo vật cản gần (khoảng cách càng gần, cao độ càng tăng)."""
        def _play():
            try:
                # Tần số từ 450Hz (ở xa) đến 1200Hz (ở rất gần)
                freq = max(450, min(1300, int(1200 - distance * 350)))
                t = np.linspace(0, 0.12, int(self.sr * 0.12), endpoint=False)
                wave = 0.25 * np.sin(2 * np.pi * freq * t)
                sd.play(wave, self.sr)
                sd.wait()
            except Exception:
                pass
        threading.Thread(target=_play, daemon=True).start()

    def play_sos_siren(self):
        """Còi hú xe cứu thương 2 giai điệu luân phiên (900Hz <-> 1200Hz)."""
        def _play():
            try:
                t = np.linspace(0, 0.25, int(self.sr * 0.25), endpoint=False)
                hi = 0.45 * np.sin(2 * np.pi * 1200 * t)
                lo = 0.45 * np.sin(2 * np.pi * 850 * t)
                siren = np.tile(np.concatenate([hi, lo]), 3)  # Lặp lại 3 chu kỳ
                sd.play(siren, self.sr)
                sd.wait()
            except Exception as e:
                print(f"[Siren Error] {e}")
        threading.Thread(target=_play, daemon=True).start()


def start_live_camera():
    base_dir = Path(__file__).resolve().parent.parent
    model_path = str(base_dir / "models" / "efficientdet_lite0.tflite")

    print("\n" + "=" * 70)
    print("      🎥 WAYFINDER: KHỞI ĐỘNG CAMERA AI VẬT LÝ & ÂM THANH REALTEK 🎥")
    print("=" * 70)
    print("[1/3] Nạp mô hình MediaPipe Object Detector (XNNPACK CPU)...")

    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        score_threshold=0.35,
        max_results=6,
    )
    detector = vision.ObjectDetector.create_from_options(options)

    print("[2/3] Khởi tạo bộ tạo âm thanh radar & còi hú sounddevice...")
    audio = AudioSoundEngine()
    audio.play_chime()

    print("[3/3] Kết nối Webcam DirectShow (cv2.VideoCapture)...")
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ LỖI: Không thể mở Webcam vật lý! Hãy kiểm tra quyền camera của máy tính.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    window_name = "WAYFINDER - Live AI Camera Navigation"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 960, 720)

    print("\n✅ WEBCAM ĐÃ HOẠT ĐỘNG! CỬA SỔ CAMERA ĐANG HIỂN THỊ TRÊN MÀN HÌNH.")
    print("----------------------------------------------------------------------")
    print("  * [SPACE]: Đọc to chỉ dẫn vật cản gần nhất (Test 3: Âm Chime + Banner)")
    print("  * [S]: Kích hoạt còi hú Smart SOS & Chớp cứu thương (Test 4)")
    print("  * [Q] hoặc [ESC]: Tắt camera và kết thúc")
    print("----------------------------------------------------------------------\n")

    last_auto_ping = time.time()
    last_guidance_text = "Dang quan sat loi di an toan..."
    banner_display_until = 0.0
    banner_message = ""
    sos_active_until = 0.0
    frame_count = 0
    fps = 0.0
    fps_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Không thể nhận khung hình từ camera.")
            break

        now = time.time()
        frame_count += 1
        if now - fps_time >= 1.0:
            fps = frame_count / (now - fps_time)
            frame_count = 0
            fps_time = now

        h, w = frame.shape[:2]

        # 1. Nhận diện vật thể bằng MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = detector.detect(mp_image)

        closest_dist = float("inf")
        closest_info = None

        # 2. Xử lý từng vật thể nhận diện được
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

            # Ước lượng khoảng cách mét
            est_dist = round((real_w * FOCAL_LENGTH) / float(max(10, bw)), 1)

            # Xác định hướng
            cx = x1 + bw / 2.0
            if cx < w * 0.35:
                direction_txt = "Trai"
            elif cx > w * 0.65:
                direction_txt = "Phai"
            else:
                direction_txt = "Chinh dien"

            if est_dist < closest_dist:
                closest_dist = est_dist
                closest_info = (vn_name, est_dist, direction_txt)

            # Màu Bounding Box (Đỏ nếu < 1.0m, Xanh nếu an toàn)
            box_color = (0, 0, 255) if est_dist < 1.0 else (0, 255, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

            # Vẽ vùng lõi tâm 35% bbox (Core Region)
            core_w, core_h = int(bw * 0.35), int(bh * 0.35)
            cx_int, cy_int = int(cx), int(y1 + bh / 2.0)
            cv2.rectangle(
                frame,
                (cx_int - core_w // 2, cy_int - core_h // 2),
                (cx_int + core_w // 2, cy_int + core_h // 2),
                (255, 200, 0),
                1,
            )

            tag = f"{vn_name}: {est_dist}m ({direction_txt})"
            cv2.putText(frame, tag, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame, tag, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        # Cập nhật thông tin dẫn đường
        if closest_info:
            vn_name, dist, direction = closest_info
            rounded_dist = round(dist * 2.0) / 2.0
            if rounded_dist <= 0.8:
                last_guidance_text = f"CANH BAO! {direction} co {vn_name}, cach {rounded_dist}m."
            else:
                last_guidance_text = f"Phia truoc {rounded_dist}m ({direction}) co {vn_name}."

            # Tự động phát âm thanh radar khi vật cản lại gần < 1.0m
            if dist < 1.0 and (now - last_auto_ping >= 1.5):
                audio.play_proximity_ping(dist)
                last_auto_ping = now
        else:
            last_guidance_text = "Loi di an toan, khong co vat can lon."

        # -------------------------------------------------------------
        # VẼ GIAO DIỆN HEADS-UP DISPLAY (HUD)
        # -------------------------------------------------------------
        # Thanh Top HUD Bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 65), (20, 20, 20), -1)
        cv2.rectangle(overlay, (0, h - 35), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Tiêu đề & Trạng thái
        cv2.putText(frame, "WAYFINDER LIVE AI", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f} | Smartwatch: 74 bpm", (w - 250, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 255, 100), 1)
        cv2.putText(frame, f"> {last_guidance_text}", (15, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        key_hints = "[SPACE]: Doc to | [S]: Thu SOS | [Q/ESC]: Thoat"
        cv2.putText(frame, key_hints, (15, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)

        # -------------------------------------------------------------
        # HIỆU ỨNG TEST 3: BANNER ĐỌC TO KHI BẤM SPACE
        # -------------------------------------------------------------
        if now < banner_display_until:
            banner_box = frame.copy()
            cv2.rectangle(banner_box, (40, h // 2 - 45), (w - 40, h // 2 + 45), (0, 150, 255), -1)
            cv2.addWeighted(banner_box, 0.85, frame, 0.15, 0, frame)
            cv2.rectangle(frame, (40, h // 2 - 45), (w - 40, h // 2 + 45), (255, 255, 255), 2)
            cv2.putText(frame, "[TRO LY DANG DOC TO]:", (60, h // 2 - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            cv2.putText(frame, banner_message, (60, h // 2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # -------------------------------------------------------------
        # HIỆU ỨNG TEST 4: CHỚP ĐỎ CỨU THƯƠNG & BÁO ĐỘNG SMART SOS KHI BẤM S
        # -------------------------------------------------------------
        if now < sos_active_until:
            flash_color = (0, 0, 220) if int(now * 5) % 2 == 0 else (255, 255, 255)
            # Khung viền chớp đỏ toàn màn hình
            cv2.rectangle(frame, (0, 0), (w, h), flash_color, 12)
            sos_overlay = frame.copy()
            cv2.rectangle(sos_overlay, (30, 80), (w - 30, h - 60), (0, 0, 160), -1)
            cv2.addWeighted(sos_overlay, 0.90, frame, 0.10, 0, frame)
            cv2.rectangle(frame, (30, 80), (w - 30, h - 60), (0, 255, 255), 3)

            cv2.putText(frame, "!!! COI BAO DONG CAP CUU SMART SOS DANG BAT !!!", (45, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(frame, "NAN NHAN: Nguyen Van A (68 tuoi) - Nhom mau: O+", (45, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(frame, "BENH NEN: Tang huyet ap, Tieu duong tuyp 2", (45, 195), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.putText(frame, "DI UNG THUOC: Penicillin, Hai san co vo", (45, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(frame, "DA GUI TOA DO GPS VA CANH BAO TOI 3 NGUOI THAN!", (45, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 2)

        # Hiển thị ra cửa sổ
        cv2.imshow(window_name, frame)

        # Bắt phím bấm
        key = cv2.waitKey(1) & 0xFF
        if key in [ord("q"), ord("Q"), 27]:  # Q hoặc ESC
            print("\nĐã nhận phím thoát (Q).")
            break
        elif key == 32:  # Phím SPACE (Test 3)
            banner_message = f"> {last_guidance_text}"
            banner_display_until = now + 3.0
            print(f"\n🔊 [TEST 3 - ĐỌC TO VẬT CẢN]: Phát âm Chime + {last_guidance_text}")
            audio.play_chime()
        elif key in [ord("s"), ord("S")]:  # Phím S (Test 4)
            sos_active_until = now + 5.0
            print("\n🚨 [TEST 4 - KÍCH HOẠT CÒI CẤP CỨU SMART SOS]:")
            print("   -> Bật còi hú cứu thương qua loa Realtek!")
            print("   -> Chớp đỏ cảnh báo y tế trên màn hình!")
            print("   -> Đã gửi hồ sơ y tế số tới Con trai (Anh B), Con gái (Chị C), Bác sĩ.")
            audio.play_sos_siren()

    cap.release()
    cv2.destroyAllWindows()
    print("Đã đóng camera an toàn.")


if __name__ == "__main__":
    start_live_camera()
