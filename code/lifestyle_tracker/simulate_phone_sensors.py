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
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from lifestyle_tracker.step_counter import GRAVITY_MS2, PhoneSensorStepCounter, validate_sensor_payload


def _to_unit_sample(timestamp: float, ay_ms2: float, ax_ms2: float = 0.0, az_ms2: float = 0.0, unit: str = "m/s2") -> Dict[str, Any]:
    scale = (1.0 / GRAVITY_MS2) if unit == "g" else 1.0
    return {
        "timestamp": round(timestamp, 4),
        "ax": round(ax_ms2 * scale, 5),
        "ay": round(ay_ms2 * scale, 5),
        "az": round(az_ms2 * scale, 5),
        "unit": unit,
    }


def generate_noisy_standing_trace(
    duration_sec: float = 6.0,
    hz: float = 20.0,
    jitter_amp: float = 2.0,
    tremor_hz: float = 6.0,
    unit: str = "m/s2",
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Đứng yên kèm nhiễu rung tay tần số cao quanh trọng lực (0 bước, không té ngã)."""
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("hz must be > 0")
    rng = random.Random(seed)
    dt = 1.0 / hz
    n_samples = int(round(duration_sec * hz))
    samples: List[Dict[str, Any]] = []
    for i in range(n_samples):
        t = i * dt
        tremor = jitter_amp * math.sin(2.0 * math.pi * tremor_hz * t) + rng.uniform(-0.25, 0.25)
        samples.append(_to_unit_sample(t, GRAVITY_MS2 + tremor, ax_ms2=0.15 * math.cos(t * 7.0), az_ms2=0.1, unit=unit))
    return samples


def generate_gentle_walking_trace(
    duration_sec: float = 10.0,
    hz: float = 20.0,
    cadence_hz: float = 1.6,
    amp: float = 1.35,
    unit: str = "m/s2",
) -> List[Dict[str, Any]]:
    """Đi bộ chậm nhẹ của người cao tuổi (~1.6 Hz, biên độ nhỏ 1.3–1.4 m/s²)."""
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("hz must be > 0")
    dt = 1.0 / hz
    n_samples = int(round(duration_sec * hz))
    samples: List[Dict[str, Any]] = []
    for i in range(n_samples):
        t = i * dt
        ay = GRAVITY_MS2 + amp * math.sin(2.0 * math.pi * cadence_hz * t)
        samples.append(_to_unit_sample(t, ay, ax_ms2=0.25, az_ms2=0.15, unit=unit))
    return samples


def generate_noisy_walking_trace(
    steps: int = 12,
    hz: float = 20.0,
    cadence_hz: float = 1.7,
    jitter_amp: float = 1.4,
    unit: str = "m/s2",
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Đi bộ kèm nhiễu rung tay tần số cao trên nhiều tần số lấy mẫu (10/20/50 Hz)."""
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("hz must be > 0")
    rng = random.Random(seed)
    duration_sec = steps / cadence_hz
    dt = 1.0 / hz
    n_samples = int(round(duration_sec * hz))
    # Giữ tần số rung dưới ngưỡng Nyquist (0.42 * hz) khi test ở tốc độ lấy mẫu thấp 10 Hz
    tremor_freq = min(8.0, 0.42 * hz)
    samples: List[Dict[str, Any]] = []
    for i in range(n_samples):
        t = i * dt
        stride_wave = 2.4 * math.sin(2.0 * math.pi * cadence_hz * t)
        hf_jitter = jitter_amp * math.sin(2.0 * math.pi * tremor_freq * t) + rng.uniform(-0.2, 0.2)
        samples.append(_to_unit_sample(t, GRAVITY_MS2 + stride_wave + hf_jitter, ax_ms2=0.3, az_ms2=0.2, unit=unit))
    return samples


def generate_running_stairs_trace(
    duration_sec: float = 10.0,
    hz: float = 20.0,
    cadence_hz: float = 2.8,
    include_landing_spikes: bool = True,
    unit: str = "m/s2",
) -> List[Dict[str, Any]]:
    """Chạy bộ hoặc leo cầu thang nhịp nhanh (~2.8 Hz, nền cao ~14.5 m/s²) kèm xung tiếp đất."""
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("hz must be > 0")
    dt = 1.0 / hz
    n_samples = int(round(duration_sec * hz))
    samples: List[Dict[str, Any]] = []
    spike_indices = {int(n_samples * 0.35), int(n_samples * 0.72)} if include_landing_spikes else set()
    for i in range(n_samples):
        t = i * dt
        if i in spike_indices:
            ay = 26.5
        else:
            ay = 14.5 + 4.5 * math.sin(2.0 * math.pi * cadence_hz * t)
        samples.append(_to_unit_sample(t, ay, ax_ms2=0.8, az_ms2=0.6, unit=unit))
    return samples


def generate_phone_drop_trace(
    mode: str = "pickup_and_rest",
    unit: str = "m/s2",
) -> List[Dict[str, Any]]:
    """
    Mô phỏng rơi điện thoại (KHÔNG phải té ngã):
    - `pickup_and_rest`: va đập >= 28 m/s² -> nhặt lên cử động -> đặt yên xuống bàn.
    - `resume_walking`: va đập >= 26 m/s² -> tiếp tục bước đi.
    """
    samples: List[Dict[str, Any]] = [
        _to_unit_sample(0.0, 9.81, unit=unit),
        _to_unit_sample(0.2, 9.85, unit=unit),
        _to_unit_sample(0.5, 29.0, ax_ms2=2.0, az_ms2=1.5, unit=unit),
    ]
    if mode == "pickup_and_rest":
        samples.extend(
            [
                _to_unit_sample(0.7, 13.5, ax_ms2=1.0, unit=unit),
                _to_unit_sample(0.9, 12.4, ax_ms2=0.6, unit=unit),
                _to_unit_sample(1.1, 9.81, unit=unit),
                _to_unit_sample(1.4, 9.80, unit=unit),
                _to_unit_sample(1.7, 9.81, unit=unit),
            ]
        )
    elif mode == "resume_walking":
        t = 0.7
        for i in range(12):
            ay = 10.2 + 2.6 * math.sin(2.0 * math.pi * 1.7 * (i * 0.15))
            samples.append(_to_unit_sample(t, ay, ax_ms2=0.4, unit=unit))
            t += 0.15
    else:
        raise ValueError(f"Chế độ '{mode}' không hợp lệ ('pickup_and_rest' hoặc 'resume_walking').")
    return samples


def generate_fall_stillness_trace(
    unit: str = "m/s2",
    impact_ms2: float = 28.5,
    stillness_sec: float = 1.0,
    hz: float = 10.0,
    pre_walk_steps: int = 3,
) -> List[Dict[str, Any]]:
    """Mô phỏng té ngã thật: đi vài bước -> mất thăng bằng -> va đập mạnh -> bất động >= 0.6s."""
    if not math.isfinite(hz) or hz <= 0:
        raise ValueError("hz must be > 0")
    samples: List[Dict[str, Any]] = []
    t = 0.0
    dt = 1.0 / hz
    for i in range(int(round(pre_walk_steps * 0.6 * hz))):
        ay = GRAVITY_MS2 + 2.5 * math.sin(2.0 * math.pi * 1.6 * t)
        samples.append(_to_unit_sample(t, ay, ax_ms2=0.3, unit=unit))
        t += dt
    # Pha rơi tự do ngắn + va đập mạnh
    samples.append(_to_unit_sample(t, 4.2, unit=unit))
    t += dt
    samples.append(_to_unit_sample(t, impact_ms2, ax_ms2=2.5, az_ms2=1.8, unit=unit))
    t += dt
    # Pha bất động sau va đập
    n_still = max(4, int(round(stillness_sec * hz)))
    for _ in range(n_still):
        samples.append(_to_unit_sample(t, 9.80, ax_ms2=0.05, az_ms2=0.05, unit=unit))
        t += dt
    return samples


def build_labeled_scenarios(seed: int = 42) -> List[Dict[str, Any]]:
    """Tập kịch bản có nhãn phục vụ unit test và benchmark Độ chính xác / FPR / Độ trễ."""
    return [
        {
            "name": "noisy_standing",
            "samples": generate_noisy_standing_trace(duration_sec=6.0, hz=20.0, jitter_amp=2.0, unit="m/s2", seed=seed),
            "expected_fall": False,
            "expected_steps_min": 0,
            "expected_steps_max": 0,
            "unit": "m/s2",
        },
        {
            "name": "gentle_walking",
            "samples": generate_gentle_walking_trace(duration_sec=10.0, hz=20.0, cadence_hz=1.6, amp=1.35, unit="m/s2"),
            "expected_fall": False,
            "expected_steps_min": 14,
            "expected_steps_max": 17,
            "unit": "m/s2",
        },
        {
            "name": "noisy_walking_20hz",
            "samples": generate_noisy_walking_trace(steps=12, hz=20.0, cadence_hz=1.7, jitter_amp=1.4, unit="m/s2", seed=seed),
            "expected_fall": False,
            "expected_steps_min": 10,
            "expected_steps_max": 13,
            "unit": "m/s2",
        },
        {
            "name": "running_stairs",
            "samples": generate_running_stairs_trace(duration_sec=10.0, hz=20.0, cadence_hz=2.8, include_landing_spikes=True, unit="m/s2"),
            "expected_fall": False,
            "expected_steps_min": 24,
            "expected_steps_max": 30,
            "unit": "m/s2",
        },
        {
            "name": "phone_drop_pickup_and_rest",
            "samples": generate_phone_drop_trace(mode="pickup_and_rest", unit="m/s2"),
            "expected_fall": False,
            "expected_steps_min": 0,
            "expected_steps_max": 2,
            "unit": "m/s2",
        },
        {
            "name": "phone_drop_resume_walking",
            "samples": generate_phone_drop_trace(mode="resume_walking", unit="m/s2"),
            "expected_fall": False,
            "expected_steps_min": 1,
            "expected_steps_max": 5,
            "unit": "m/s2",
        },
        {
            "name": "fall_stillness_ms2",
            "samples": generate_fall_stillness_trace(unit="m/s2", impact_ms2=28.5, stillness_sec=1.0, hz=10.0),
            "expected_fall": True,
            "expected_steps_min": 1,
            "expected_steps_max": 5,
            "unit": "m/s2",
        },
        {
            "name": "fall_stillness_g",
            "samples": generate_fall_stillness_trace(unit="g", impact_ms2=29.5, stillness_sec=1.0, hz=10.0),
            "expected_fall": True,
            "expected_steps_min": 1,
            "expected_steps_max": 5,
            "unit": "g",
        },
    ]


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
