"""
Script chạy thử luồng dữ liệu cảm biến điện thoại giả lập (Bước 5):
1. Đứng yên (0 bước).
2. Đi bộ 10 bước chuẩn (m/s²).
3. Nhiễu rung tay tần số cao + 1 xung va đập đơn lẻ (không được kích hoạt SOS).
4. Các mẫu lỗi (thiếu trường, NaN, GPS ngoài phạm vi) -> bị từ chối có thông báo rõ.
5. Cú té ngã thực tế (va đập mạnh >= 25 m/s² + bất động ngay sau đó) kèm GPS hợp lệ -> kích hoạt SOS_VERIFY.

Chạy độc lập (không cần bật server):
    python code/lifestyle_tracker/simulate_phone_sensors.py
"""

import math
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lifestyle_tracker.step_counter import PhoneSensorStepCounter, validate_sensor_payload


def build_simulation_stream():
    samples = []
    t = 0.0

    # 1. Đứng yên 2 giây (20 mẫu @ 10Hz)
    for _ in range(20):
        samples.append({"timestamp": round(t, 2), "ax": 0.05, "ay": 9.81, "az": -0.04})
        t += 0.1

    # 2. Đi bộ đúng 10 bước (mỗi bước cách nhau 0.6s, đỉnh ~13.0 m/s²)
    for _ in range(10):
        # Đỉnh bước (2 mẫu liên tiếp để qua bộ lọc EMA)
        samples.append({"timestamp": round(t, 2), "ax": 1.2, "ay": 13.0, "az": 0.5, "lat": 21.0285, "lng": 105.8542})
        t += 0.1
        samples.append({"timestamp": round(t, 2), "ax": 1.0, "ay": 12.6, "az": 0.4})
        t += 0.1
        # Pha hạ chân về gần trọng lực
        for _ in range(4):
            samples.append({"timestamp": round(t, 2), "ax": 0.1, "ay": 9.5, "az": 0.1})
            t += 0.1

    # 3. Các mẫu lỗi (phải bị từ chối với thông báo rõ)
    samples.append({"timestamp": round(t, 2), "ax": float("nan"), "ay": 9.81, "az": 0.0})
    samples.append({"timestamp": round(t, 2), "ax": 0.1, "ay": 9.81})  # thiếu az
    samples.append({"timestamp": round(t, 2), "ax": 0.1, "ay": 9.81, "az": 0.0, "lat": 120.0, "lng": 105.8})  # GPS lỗi

    # 4. Một xung nhiễu va đập đơn lẻ nhưng sau đó vẫn đi lại (không phải té ngã)
    samples.append({"timestamp": round(t, 2), "ax": 2.0, "ay": 26.0, "az": 1.0})
    t += 0.2
    samples.append({"timestamp": round(t, 2), "ax": 0.5, "ay": 13.2, "az": 0.5})
    t += 2.6
    samples.append({"timestamp": round(t, 2), "ax": 0.2, "ay": 12.0, "az": 0.2})
    t += 0.2

    # 5. Té ngã thực tế: Va đập mạnh (28.5 m/s²) + bất động 0.8s ngay sau đó + GPS hợp lệ
    samples.append({"timestamp": round(t, 2), "ax": 3.0, "ay": 28.5, "az": 2.0, "lat": 21.0291, "lng": 105.8550})
    t += 0.2
    for _ in range(5):
        samples.append({"timestamp": round(t, 2), "ax": 0.05, "ay": 9.80, "az": 0.05})
        t += 0.2

    return samples


def main():
    counter = PhoneSensorStepCounter()
    stream = build_simulation_stream()

    rejected = []
    fall_events = []
    latest_gps = None

    for idx, raw in enumerate(stream):
        clean, err = validate_sensor_payload(raw)
        if err or clean is None:
            rejected.append((idx, err))
            continue
        if clean["gps"]:
            latest_gps = clean["gps"]
        state = counter.process_sample(
            ax=clean["ax"],
            ay=clean["ay"],
            az=clean["az"],
            timestamp_sec=clean["timestamp"],
            unit=clean["unit"],
        )
        if state["fall_suspected"]:
            fall_events.append((clean["timestamp"], state))

    print("=== KẾT QUẢ MÔ PHỎNG CẢM BIẾN ĐIỆN THOẠI ===")
    print(f"- Tổng mẫu gửi: {len(stream)}")
    print(f"- Mẫu lỗi bị từ chối: {len(rejected)}")
    for idx, msg in rejected:
        print(f"    + Mẫu #{idx}: {msg}")
    print(f"- Số bước đếm được: {counter.total_steps} (dự kiến ~10–12 bước do có pha cử động sau nhiễu)")
    print(f"- Quãng đường ước lượng: {round((counter.total_steps * counter.stride_length_m) / 1000.0, 3)} km")
    print(f"- Số lần kích hoạt nghi té ngã (SOS_VERIFY): {len(fall_events)} (dự kiến: 1)")
    print(f"- GPS hợp lệ gần nhất: {latest_gps}")


if __name__ == "__main__":
    main()
