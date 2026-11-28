"""
Bộ công cụ chuyển đổi & kiểm định bản đồ nhà (Indoor Map Converter & Validator).
Hỗ trợ:
- Kiểm tra tính hợp lệ toàn diện của cấu trúc Map JSON (kích thước dương, tọa độ nằm trong phòng, nhãn hợp lệ).
- Chuyển đổi dữ liệu bảng tính (CSV / Excel format) sang đúng schema JSON của hệ thống.
- Sinh mẫu bảng tính CSV thân thiện với người dùng để điền trên Excel.
"""

from __future__ import annotations

import csv
import io
import math
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union


def canonicalize_landmark_label(label: str) -> str:
    """Chuẩn hóa nhãn mốc vật thể về dạng snake_case chữ thường."""
    if not label:
        return "unknown"
    normalized = str(label).strip().lower().replace(" ", "_").replace("-", "_")
    return normalized


def validate_indoor_map(data: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Kiểm định toàn diện cấu trúc dữ liệu bản đồ phòng.
    Trả về (is_valid, danh_sách_lỗi).
    """
    errors: List[str] = []

    if not isinstance(data, dict):
        return False, ["Dữ liệu map phải là một đối tượng JSON (dictionary)."]

    # 1. Kiểm tra room_name
    room_name = data.get("room_name")
    if not room_name or not isinstance(room_name, str) or not room_name.strip():
        errors.append("Thiếu hoặc không hợp lệ trường 'room_name' (phải là chuỗi ký tự không rỗng).")

    # 2. Kiểm tra room_size_m
    room_size = data.get("room_size_m")
    width = 0.0
    length = 0.0
    if not isinstance(room_size, dict):
        errors.append("Thiếu trường 'room_size_m' hoặc sai định dạng (phải là dictionary chứa width và length).")
    else:
        raw_w = room_size.get("width")
        raw_l = room_size.get("length")
        try:
            if isinstance(raw_w, bool) or isinstance(raw_l, bool):
                raise ValueError("boolean room dimension")
            width = float(raw_w)
            length = float(raw_l)
            if not math.isfinite(width) or not math.isfinite(length) or width <= 0 or length <= 0:
                errors.append(f"Kích thước phòng phải lớn hơn 0 (hiện tại: width={width}, length={length}).")
        except (ValueError, TypeError):
            errors.append(f"Giá trị width ({raw_w}) hoặc length ({raw_l}) không phải là số hợp lệ.")

    # 3. Kiểm tra static_landmarks (Mốc cố định)
    landmarks = data.get("static_landmarks")
    if not isinstance(landmarks, list) or len(landmarks) == 0:
        errors.append("Cần tối thiểu 1 mốc cố định trong danh sách 'static_landmarks'.")
    else:
        for idx, lm in enumerate(landmarks):
            if not isinstance(lm, dict):
                errors.append(f"Mốc số {idx + 1} trong static_landmarks phải là một dictionary.")
                continue

            lbl = lm.get("label")
            if not lbl or not isinstance(lbl, str) or not lbl.strip():
                errors.append(f"Mốc số {idx + 1} thiếu trường 'label' hợp lệ.")

            pos = lm.get("position_m")
            if not isinstance(pos, (list, tuple)) or len(pos) != 2:
                errors.append(f"Mốc '{lbl or idx}' có tọa độ position_m không đúng định dạng [x, y].")
            else:
                try:
                    if isinstance(pos[0], bool) or isinstance(pos[1], bool):
                        raise ValueError("boolean coordinate")
                    x, y = float(pos[0]), float(pos[1])
                    if not math.isfinite(x) or not math.isfinite(y):
                        raise ValueError("non-finite coordinate")
                    if width > 0 and (x < 0.0 or x > width + 0.5):
                        errors.append(f"Mốc '{lbl}' có tọa độ X={x} vượt ra ngoài biên phòng (0 đến {width}m).")
                    if length > 0 and (y < 0.0 or y > length + 0.5):
                        errors.append(f"Mốc '{lbl}' có tọa độ Y={y} vượt ra ngoài biên phòng (0 đến {length}m).")
                except (ValueError, TypeError):
                    errors.append(f"Mốc '{lbl}' có tọa độ position_m không phải là số thực hợp lệ.")

    # 4. Kiểm tra movable_objects nếu có
    movables = data.get("movable_objects", [])
    if movables is not None and not isinstance(movables, list):
        errors.append("Trường 'movable_objects' nếu có phải là một danh sách.")
    elif isinstance(movables, list):
        for idx, mo in enumerate(movables):
            if not isinstance(mo, dict):
                errors.append(f"Vật thể số {idx + 1} trong movable_objects phải là dictionary.")
                continue
            pos = mo.get("position_m")
            if pos is not None:
                if not isinstance(pos, (list, tuple)) or len(pos) != 2:
                    errors.append(f"Vật thể số {idx + 1} có position_m không đúng định dạng [x, y].")
                else:
                    try:
                        if any(isinstance(value, bool) for value in pos):
                            raise ValueError("boolean coordinate")
                        x, y = float(pos[0]), float(pos[1])
                        if not math.isfinite(x) or not math.isfinite(y):
                            raise ValueError("non-finite coordinate")
                        if width > 0 and not 0.0 <= x <= width + 0.5:
                            errors.append(f"Vật thể số {idx + 1} có tọa độ X vượt biên phòng.")
                        if length > 0 and not 0.0 <= y <= length + 0.5:
                            errors.append(f"Vật thể số {idx + 1} có tọa độ Y vượt biên phòng.")
                    except (ValueError, TypeError):
                        errors.append(f"Vật thể số {idx + 1} có position_m không phải số thực hữu hạn.")

    return (len(errors) == 0), errors


def parse_map_from_csv(csv_content: str) -> Dict[str, Any]:
    """
    Chuyển đổi nội dung bảng tính CSV sang schema Map JSON chuẩn.
    
    Quy ước định dạng dòng CSV:
    - ROOM, <Ten_phong>, <chieu_rong_m>, <chieu_dai_m>, <ghi_chu>
    - LANDMARK, <label>, <x>, <y>, <ghi_chu>
    - MOVABLE, <label>, <x>, <y>, <ghi_chu>
    """
    reader = csv.reader(io.StringIO(csv_content.strip()))
    
    room_name = "Phòng cấu hình"
    width = 5.0
    length = 5.0
    landmarks: List[Dict[str, Any]] = []
    movables: List[Dict[str, Any]] = []

    for row in reader:
        if not row or not any(field.strip() for field in row):
            continue
        row_type = row[0].strip().upper()
        if row_type.startswith("#"):
            continue  # Bỏ qua dòng comment

        if row_type == "ROOM":
            if len(row) >= 2 and row[1].strip():
                room_name = row[1].strip()
            if len(row) >= 3 and row[2].strip():
                try:
                    width = float(row[2].strip())
                except ValueError as exc:
                    raise ValueError("ROOM width không phải số hợp lệ") from exc
            if len(row) >= 4 and row[3].strip():
                try:
                    length = float(row[3].strip())
                except ValueError as exc:
                    raise ValueError("ROOM length không phải số hợp lệ") from exc
            if not math.isfinite(width) or not math.isfinite(length) or width <= 0 or length <= 0:
                raise ValueError("ROOM width và length phải là số hữu hạn lớn hơn 0")

        elif row_type in ("LANDMARK", "STATIC", "STATIC_LANDMARK"):
            if len(row) >= 4:
                lbl = canonicalize_landmark_label(row[1].strip())
                try:
                    x = float(row[2].strip())
                    y = float(row[3].strip())
                    note = row[4].strip() if len(row) >= 5 else ""
                    landmarks.append({
                        "label": lbl,
                        "position_m": [x, y],
                        "note": note
                    })
                except ValueError:
                    continue

        elif row_type in ("MOVABLE", "MOVABLE_OBJECT", "OBJECT"):
            if len(row) >= 4:
                lbl = canonicalize_landmark_label(row[1].strip())
                try:
                    x = float(row[2].strip())
                    y = float(row[3].strip())
                    note = row[4].strip() if len(row) >= 5 else ""
                    movables.append({
                        "label": lbl,
                        "position_m": [x, y],
                        "note": note
                    })
                except ValueError:
                    continue

    map_dict = {
        "room_name": room_name,
        "room_size_m": {
            "width": round(width, 2),
            "length": round(length, 2)
        },
        "static_landmarks": landmarks,
        "movable_objects": movables
    }

    return map_dict


def generate_sample_csv_template() -> str:
    """Sinh chuỗi CSV mẫu có chú thích để người dùng chỉnh sửa trên Excel/Bảng tính."""
    return (
        "# ==============================================================================\n"
        "# BẢNG CẤU HÌNH MỐC PHÒNG CHO NGƯỜI KHIẾM THỊ (MẪU DÙNG CHO EXCEL / CSV)\n"
        "# ==============================================================================\n"
        "# Dòng 1 quy định phòng: ROOM, <Tên phòng>, <Chiều rộng mét>, <Chiều dài mét>, <Ghi chú>\n"
        "ROOM,Phong khach mau (Demo 30/11),5.0,6.0,Phong khach co dien tich 30m2\n"
        "#\n"
        "# Các dòng quy định mốc cố định: LANDMARK, <nhãn>, <Tọa độ X (mét)>, <Tọa độ Y (mét)>, <Ghi chú>\n"
        "# (Nhãn hỗ trợ: door, dining_table, coffee_table, desk, sofa, bed, clock, window, stairs, tv)\n"
        "LANDMARK,door,2.5,6.0,Cua chinh ra vao\n"
        "LANDMARK,dining_table,4.0,3.0,Ban an co dinh ben phai\n"
        "LANDMARK,sofa,1.0,2.5,Ghe sofa sat tuong ben trai\n"
        "#\n"
        "# Các dòng quy định vật cản di động (tùy chọn): MOVABLE, <nhãn>, <X>, <Y>, <Ghi chú>\n"
        "MOVABLE,chair,3.5,3.0,Ghe tua quanh ban an\n"
        "MOVABLE,fan,1.8,4.0,Quat cay dung\n"
    )


def save_map_to_json(data: Dict[str, Any], target_path: Union[str, Path]) -> Tuple[bool, str]:
    """Kiểm tra và lưu cấu trúc map sang file JSON."""
    is_valid, errors = validate_indoor_map(data)
    if not is_valid:
        return False, f"Bản đồ không hợp lệ: {'; '.join(errors)}"

    path = Path(target_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return True, str(path.resolve())
    except Exception as e:
        return False, f"Lỗi khi ghi file JSON: {e}"
