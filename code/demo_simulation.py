"""
KỊCH BẢN CHẠY THỬ NGHIỆM THỰC TẾ (LIVE DEMO SIMULATION) - WAYFINDER.
Mô phỏng 5 tình huống thực tế người khiếm thị gặp phải trong sinh hoạt:
1. Định hướng không gian & Ước lượng khoảng cách mét bằng camera.
2. Cảnh báo chướng ngại vật mới xuất hiện (Map Drift).
3. Kiểm tra an toàn hộp thuốc (Chặn dị ứng & Đọc liều dùng).
4. Theo dõi chỉ số sinh tồn liên tục qua Smartwatch BLE.
5. Sự cố té ngã & Kích hoạt quy trình Smart SOS đa tầng.
"""

import sys
import time
from pathlib import Path

# Đảm bảo đường dẫn import
sys.path.insert(0, str(Path(__file__).resolve().parent))

from main_pipeline import BlindAssistPipeline


def run_live_demonstration():
    base_dir = Path(__file__).resolve().parent.parent
    map_file = str(base_dir / "train_data" / "raw" / "indoor_maps" / "sample_map.json")
    profile_file = str(base_dir / "configs" / "medical_profile_sample.json")

    print("\n" + "=" * 75)
    print("      🚀 CHƯƠNG TRÌNH TRÌNH DIỄN HỆ THỐNG WAYFINDER ĐA PHƯƠNG THỨC 🚀")
    print("=" * 75)

    # Khởi tạo Pipeline
    pipeline = BlindAssistPipeline(
        map_path=map_file,
        profile_path=profile_file,
        caregiver_endpoint="https://api.wayfinder.local/alerts",
    )
    pipeline.start()
    time.sleep(1.0)

    # ---------------------------------------------------------
    # TÌNH HUỐNG 1: ĐỊNH HƯỚNG BẰNG GIỌNG NÓI & ĐO KHOẢNG CÁCH MÉT
    # ---------------------------------------------------------
    print("\n" + "-" * 75)
    print("👉 [TÌNH HUỐNG 1] Người khiếm thị hỏi đường ra cửa chính bằng giọng nói")
    print("-" * 75)
    user_voice = "Tìm đường ra cửa chính giúp tôi"
    print(f"👤 [Người dùng nói]: \"{user_voice}\"")
    pipeline.handle_voice_command(user_voice)
    time.sleep(1.0)

    # ---------------------------------------------------------
    # TÌNH HUỐNG 2: PHÁT HIỆN ĐỒ VẬT XÊ DỊCH / CHƯỚNG NGẠI VẬT MỚI
    # ---------------------------------------------------------
    print("\n" + "-" * 75)
    print("👉 [TÌNH HUỐNG 2] Camera phát hiện bàn ăn bị kéo lệch 1.8m cản lối đi")
    print("-" * 75)
    drift_alert = pipeline.drift_detector.detect_drift([
        {"id": "dining_table", "name": "Bàn ăn", "coords": (4.3, 2.5)}
    ])
    pipeline.tts.speak(drift_alert["message"], priority="ALERT")
    time.sleep(1.0)

    # ---------------------------------------------------------
    # TÌNH HUỐNG 3: QUÉT HỘP THUỐC BẰNG CAMERA & BẢO VỆ DỊ ỨNG
    # ---------------------------------------------------------
    print("\n" + "-" * 75)
    print("👉 [TÌNH HUỐNG 3] Người dùng cầm nhầm hộp thuốc có thành phần DỊ ỨNG")
    print("-" * 75)
    print("📷 [Camera OCR quét hộp thuốc]: ['Penicillin V 500mg', 'Kháng sinh', 'HSD: 12/2026']")
    pipeline.scan_medicine_box(["Penicillin V 500mg", "Kháng sinh", "HSD: 12/2026"])
    time.sleep(1.0)

    print("\n📷 [Camera OCR quét hộp thuốc đúng đơn]: ['Amlodipine 5mg', 'HSD: 08/2027']")
    pipeline.scan_medicine_box(["Amlodipine 5mg", "1 viên sau ăn sáng", "HSD: 08/2027"])
    time.sleep(1.0)

    # ---------------------------------------------------------
    # TÌNH HUỐNG 4: GIÁM SÁT SINH TỒN SMARTWATCH BLE
    # ---------------------------------------------------------
    print("\n" + "-" * 75)
    print("👉 [TÌNH HUỐNG 4] Đồng hồ thông minh ghi nhận chỉ số nhịp tim & huyết áp")
    print("-" * 75)
    normal_vitals = pipeline.vitals_monitor.evaluate_vitals({"heart_rate_bpm": 75, "systolic_bp_mmhg": 122, "spo2_percent": 98})
    print(f"⌚ [Smartwatch BLE Telemetry]: {normal_vitals['message']}")
    time.sleep(1.0)

    # ---------------------------------------------------------
    # TÌNH HUỐNG 5: PHÁT HIỆN TÉ NGÃ & QUY TRÌNH SMART SOS 2 TẦNG
    # ---------------------------------------------------------
    print("\n" + "-" * 75)
    print("👉 [TÌNH HUỐNG 5] Cảm biến phát hiện xung lực va chạm 3.8g (Té ngã)")
    print("-" * 75)
    pipeline.handle_vibration_interrupt(3.8)

    print("\n⏳ [Smart SOS Level 1]: Đang đếm ngược xác minh 20s để lọc báo động giả...")
    print("   (Giả định: Nạn nhân bị bất tỉnh, không có phản hồi 'Tôi an toàn')")
    time.sleep(1.5)

    print("\n🚨 [Smart SOS Level 2]: HẾT THỜI GIAN XÁC MINH -> LEO THANG CẤP CỨU TOÀN DIỆN:")
    pipeline.sos_engine.escalate_emergency()

    # Dừng hệ thống
    pipeline.stop()
    print("\n" + "=" * 75)
    print("           ✅ BUỔI TRÌNH DIỄN HOÀN TẤT VỚI KẾT QUẢ XUẤT SẮC! ✅")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    run_live_demonstration()
