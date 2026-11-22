"""
Mô-đun tích hợp bộ dữ liệu dược phẩm VAIPE (VinUni-Illinois Smart Health Center & VinIF)
vào phân hệ nhận diện an toàn thuốc nckh-EchoCaree.

Cung cấp:
- Bảng ánh xạ 108 lớp dược phẩm chuẩn của VAIPE sang hồ sơ bệnh nhân.
- Đặc tả quy chuẩn bao bì, vỉ thuốc, viên thuốc thực tế lưu hành tại thị trường Việt Nam
  (Vỉ nhôm Alu-Alu, vỉ bấm nhựa PVC trong suốt thấy viên, hộp thuốc theo thông tư Bộ Y Tế).
"""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent.parent
VAIPE_METADATA_DIR = BASE_DIR / "train_data" / "raw" / "vaipe" / "metadata"
VAIPE_MAPPING_FILE = VAIPE_METADATA_DIR / "mapping_standard.json"
VAIPE_NAMES_FILE = VAIPE_METADATA_DIR / "class_names.txt"

# Ánh xạ từ các lớp thuốc trong VAIPE sang 6 nhóm thuốc trong hồ sơ bệnh nhân mẫu
VAIPE_PROFILE_MAPPING: Dict[str, Dict[str, Any]] = {
    "amlodipine_5mg": {
        "slug": "amlodipine_5mg",
        "display_name": "Amlodipine 5mg",
        "active_ingredient": "Amlodipine besylate",
        "dosage": "5mg",
        "vaipe_ids": [8],
        "brand_names": ["KAVASDIN 5", "Amcardia-5", "Cardilopin 5mg", "Amlor 5mg", "Amlodipin DHG"],
        "manufacturers": ["DHG PHARMA", "STADA - PYMEPHARCO", "DƯỢC HẬU GIANG", "EG PHARMA"],
        "sdk": "VD-24158-16",
        "blister_type": "alu_alu",
        "pill_shape": "round_flat",
        "pill_color": (252, 248, 220),  # Vàng nhạt / trắng ngà
        "box_colors": {
            "bg": (246, 250, 255),
            "primary": (26, 88, 172),  # Xanh dương DHG
            "accent": (62, 154, 230),
        },
        "description": "Thuốc điều trị tăng huyết áp phổ biến tại Việt Nam (Kavasdin 5, Amlodipine)",
    },
    "paracetamol_500mg": {
        "slug": "paracetamol_500mg",
        "display_name": "Paracetamol 500mg",
        "active_ingredient": "Paracetamol",
        "dosage": "500mg",
        "vaipe_ids": [0, 89, 90, 91, 99],
        "brand_names": ["HAPACOL 500", "PANADOL EXTRA", "Partamol Tab 500mg", "Efferalgan", "Mypara 500"],
        "manufacturers": ["DHG PHARMA", "GSK CONSUMER", "STADA PHARMA", "IMEXPHARM"],
        "sdk": "VD-21589-14",
        "blister_type": "clear_pvc_white",
        "pill_shape": "caplet_scored",
        "pill_color": (255, 255, 255),  # Viên nén dài trắng có vạch bẻ đôi
        "box_colors": {
            "bg": (255, 246, 246),
            "primary": (196, 32, 42),  # Đỏ Panadol / Hapacol
            "accent": (238, 80, 60),
        },
        "description": "Thuốc giảm đau hạ sốt thiết yếu, có mặt tại mọi gia đình Việt Nam",
    },
    "amoxicillin_500mg": {
        "slug": "amoxicillin_500mg",
        "display_name": "Amoxicillin 500mg",
        "active_ingredient": "Amoxicillin trihydrate",
        "dosage": "500mg",
        "vaipe_ids": [10],
        "brand_names": ["FABAMOX 500", "Amoxicilin DHG", "Novoxim-500", "Clamoxyl 500", "Amox 500"],
        "manufacturers": ["IMEXPHARM", "DHG PHARMA", "CENTRAL PHARMA (CPC1)", "HATAPHAR"],
        "sdk": "VD-18452-13",
        "blister_type": "clear_pvc_capsule",
        "pill_shape": "capsule_two_tone",
        "pill_color": ((224, 40, 40), (252, 218, 54)),  # Viên nang đỏ - vàng truyền thống
        "box_colors": {
            "bg": (255, 250, 238),
            "primary": (216, 110, 18),  # Cam vàng kháng sinh
            "accent": (246, 164, 44),
        },
        "description": "Kháng sinh phổ rộng dạng viên nang 2 màu (đỏ-vàng hoặc xanh-trắng)",
    },
    "metformin_500mg": {
        "slug": "metformin_500mg",
        "display_name": "Metformin 500mg",
        "active_ingredient": "Metformin hydrochloride",
        "dosage": "500mg",
        "vaipe_ids": [54],
        "brand_names": ["GLUCOFAST 500", "Glucophage 500", "Metformin Stada 500", "Panfor SR 500"],
        "manufacturers": ["MERCK SANTE", "STADA - PYMEPHARCO", "DHG PHARMA", "MEBIPHAR"],
        "sdk": "VN-16524-13",
        "blister_type": "alu_alu",
        "pill_shape": "oblong_film_coated",
        "pill_color": (250, 250, 252),  # Viên nén bao phim trắng bóng
        "box_colors": {
            "bg": (244, 252, 246),
            "primary": (24, 134, 76),  # Xanh lá tiểu đường
            "accent": (66, 188, 116),
        },
        "description": "Thuốc kiểm soát đường huyết tuýp 2, viên bao phim vỉ nhôm",
    },
    "penicillin_v": {
        "slug": "penicillin_v",
        "display_name": "Penicillin V",
        "active_ingredient": "Phenoxymethylpenicillin potassium",
        "dosage": "500mg",
        "vaipe_ids": [26],  # Thuộc nhóm beta-lactam trong danh mục VAIPE
        "brand_names": ["OSPEN 500", "Penicillin V Kali 500", "V-Phar 500", "Megacillin"],
        "manufacturers": ["SANDOZ PHARMA", "DƯỢC HÀ TÂY (HATAPHAR)", "MEBIPHAR"],
        "sdk": "VN-12450-10",
        "blister_type": "alu_alu",
        "pill_shape": "round_scored",
        "pill_color": (255, 255, 255),
        "box_colors": {
            "bg": (250, 244, 255),
            "primary": (120, 44, 166),  # Tím cảnh báo dị ứng
            "accent": (178, 88, 218),
        },
        "description": "Kháng sinh nhóm Penicillin - CẢNH BÁO DỊ ỨNG ĐỎ trong hồ sơ bệnh nhân",
    },
    "vitamin_c_500mg": {
        "slug": "vitamin_c_500mg",
        "display_name": "Vitamin C 500mg",
        "active_ingredient": "Acid ascorbic",
        "dosage": "500mg",
        "vaipe_ids": [105],
        "brand_names": ["VITAMIN C STADA", "Upsavit C 500", "C1000 Floode", "Laroscorbine", "C-Rutine"],
        "manufacturers": ["STADA PHARMA", "BAYER CONSUMER", "DHG PHARMA", "OPC PHARMA"],
        "sdk": "VD-28491-17",
        "blister_type": "clear_pvc_round",
        "pill_shape": "round_orange",
        "pill_color": (252, 160, 36),  # Viên nén tròn màu cam / vàng cam
        "box_colors": {
            "bg": (255, 252, 230),
            "primary": (234, 158, 14),  # Vàng cam Vitamin C
            "accent": (250, 202, 44),
        },
        "description": "Vitamin tăng cường đề kháng, viên màu cam vỉ nhựa hoặc viên sủi",
    },
}


def load_vaipe_standard_mapping() -> Dict[str, List[str]]:
    """Đọc file mapping chuẩn 107 lớp của VAIPE nếu có."""
    if not VAIPE_MAPPING_FILE.exists():
        return {}
    try:
        return json.loads(VAIPE_MAPPING_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_profile_for_slug(slug: str) -> Optional[Dict[str, Any]]:
    return VAIPE_PROFILE_MAPPING.get(slug)


def find_vaipe_match(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Khớp tên thuốc hoặc hoạt chất người dùng cầm vào lớp thuốc VAIPE gần nhất."""
    if not text or not str(text).strip():
        return None
    cleaned = re.sub(r"[^\w\s]", " ", str(text).lower()).strip()
    if len(cleaned) < 3:
        return None
    for slug, info in VAIPE_PROFILE_MAPPING.items():
        candidates = [info["display_name"].lower(), info["active_ingredient"].lower()] + [
            b.lower() for b in info["brand_names"]
        ]
        for cand in candidates:
            cand_clean = re.sub(r"[^\w\s]", " ", cand).strip()
            if not cand_clean or len(cand_clean) < 3:
                continue
            if cand_clean in cleaned or cleaned in cand_clean:
                return slug, info
            if difflib.SequenceMatcher(None, cand_clean, cleaned).ratio() > 0.75:
                return slug, info
    return None
