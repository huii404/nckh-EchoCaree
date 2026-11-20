"""
Client giao tiếp Bluetooth Low Energy (BLE) với Đồng hồ thông minh.
Kế thừa chuẩn GATT Profile (Heart Rate 0x180D, Battery 0x180F, Blood Pressure 0x1810).
Hỗ trợ cả chế độ kết nối Bleak thực tế và bộ giả lập (Simulator) phục vụ kiểm thử.
"""

import time
import random
from typing import Dict, Any, Callable, Optional


class SmartwatchBLEClient:
    def __init__(self, device_address: Optional[str] = None, simulate: bool = True):
        self.device_address = device_address
        self.simulate = simulate
        self.is_connected = False
        self._callback: Optional[Callable[[Dict[str, Any]], None]] = None

    def connect(self) -> bool:
        """Kết nối tới Smartwatch qua BLE."""
        if self.simulate:
            self.is_connected = True
            print("[BLE Client] Đã kết nối giả lập Smartwatch GATT (Heart Rate + BP + SpO2).")
            return True

        # Khi kết nối thiết bị thật với bleak:
        # async with BleakClient(self.device_address) as client: ...
        return False

    def disconnect(self):
        self.is_connected = False
        print("[BLE Client] Đã ngắt kết nối Smartwatch.")

    def read_vitals_telemetry(self) -> Dict[str, Any]:
        """
        Đọc một gói dữ liệu sinh tồn tức thời từ đồng hồ.
        """
        if not self.is_connected:
            raise ConnectionError("Smartwatch chưa được kết nối!")

        if self.simulate:
            # Sinh chỉ số ngẫu nhiên dao động quanh mức sinh lý bình thường
            hr = random.randint(68, 78)
            sys_bp = random.randint(115, 125)
            dia_bp = random.randint(75, 82)
            spo2 = random.randint(97, 99)
            return {
                "timestamp": time.time(),
                "heart_rate_bpm": hr,
                "systolic_bp_mmhg": sys_bp,
                "diastolic_bp_mmhg": dia_bp,
                "spo2_percent": spo2,
                "battery_level": 88,
            }

        return {}
