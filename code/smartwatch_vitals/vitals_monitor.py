"""
Bộ giám sát chỉ số sinh tồn cá nhân hóa (Vitals Monitor).
Theo dõi nhịp tim, huyết áp và nồng độ oxy trong máu (SpO2).
Đối chiếu liên tục với ngưỡng cảnh báo trong Hồ sơ y tế số (configs/medical_profile_sample.json).
"""

import json
from pathlib import Path
from typing import Dict, Any, Optional
from .ble_client import SmartwatchBLEClient


class VitalsSafetyMonitor:
    def __init__(self, profile_path: str, simulate_ble: bool = True):
        self.profile_path = Path(profile_path)
        self.thresholds = self._load_thresholds()
        self.ble_client = SmartwatchBLEClient(simulate=simulate_ble)
        self.ble_client.connect()

    def _load_thresholds(self) -> Dict[str, Any]:
        if not self.profile_path.exists():
            return {
                "heart_rate_min_bpm": 50,
                "heart_rate_max_bpm": 120,
                "systolic_bp_min_mmhg": 90,
                "systolic_bp_max_mmhg": 150,
            }
        with open(self.profile_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data.get("vitals_thresholds", {})

    def evaluate_vitals(self, telemetry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Đánh giá độ an toàn của các chỉ số sinh tồn hiện tại.
        Trả về mức rủi ro: NORMAL, WARNING, CRITICAL.
        """
        if telemetry is None:
            telemetry = self.ble_client.read_vitals_telemetry()

        hr = telemetry.get("heart_rate_bpm", 72)
        sys_bp = telemetry.get("systolic_bp_mmhg", 120)
        spo2 = telemetry.get("spo2_percent", 98)

        hr_min = self.thresholds.get("heart_rate_min_bpm", 50)
        hr_max = self.thresholds.get("heart_rate_max_bpm", 120)
        bp_min = self.thresholds.get("systolic_bp_min_mmhg", 90)
        bp_max = self.thresholds.get("systolic_bp_max_mmhg", 150)

        risk_level = "NORMAL"
        alerts = []

        if hr < hr_min:
            risk_level = "CRITICAL"
            alerts.append(f"Nhịp tim quá chậm ({hr} bpm < {hr_min} bpm) - Nguy cơ ngất xỉu!")
        elif hr > hr_max:
            risk_level = "CRITICAL"
            alerts.append(f"Nhịp tim đập quá nhanh ({hr} bpm > {hr_max} bpm) - Nhịp tim nhanh kịch phát!")

        if sys_bp < bp_min:
            risk_level = "CRITICAL"
            alerts.append(f"Tụt huyết áp nghiêm trọng ({sys_bp} mmHg < {bp_min} mmHg)!")
        elif sys_bp > bp_max:
            risk_level = "CRITICAL"
            alerts.append(f"Cơn tăng huyết áp khẩn cấp ({sys_bp} mmHg > {bp_max} mmHg)!")

        if spo2 < 92:
            risk_level = "CRITICAL"
            alerts.append(f"Thiếu oxy máu nghiêm trọng (SpO2 {spo2}% < 92%)!")
        elif spo2 < 95:
            if risk_level != "CRITICAL":
                risk_level = "WARNING"
            alerts.append(f"Nồng độ oxy SpO2 hơi thấp ({spo2}%).")

        return {
            "risk_level": risk_level,
            "telemetry": telemetry,
            "is_emergency": risk_level == "CRITICAL",
            "alerts": alerts,
            "message": "; ".join(alerts) if alerts else f"Chỉ số sinh tồn ổn định (HR: {hr} bpm, BP: {sys_bp} mmHg, SpO2: {spo2}%).",
        }
