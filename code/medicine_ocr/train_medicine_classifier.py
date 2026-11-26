"""
Sinh dữ liệu mẫu bao bì & vỉ thuốc Việt Nam (theo chuẩn thực tế & bộ dữ liệu VAIPE)
và huấn luyện mô hình phân loại bao bì Lớp 2 (PyTorch offline, MobileLiteDW)
kèm đo benchmark Precision/Recall/F1/Latency.

Đặc điểm bao bì Việt Nam:
- Vỉ nhôm Alu-Alu dập nổi rãnh, viền ép caro chống ẩm, in chữ dọc/ngang phản quang kim loại.
- Vỉ bấm nhựa PVC trong suốt thấy viên nén dài vạch bẻ đôi hoặc viên nang gelatin 2 màu.
- Hộp thuốc quy chuẩn Bộ Y Tế: Rx Thuốc kê đơn, SĐK: VD-xxxxx-xx, Nhà sản xuất (DHG, Imexpharm, Traphaco, Stada).
- Đa dạng bối cảnh bàn gỗ, gạch men, đá granite, góc nghiêng -35° đến +35°, bóng đổ và ánh sáng đèn.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET_DIR = BASE_DIR / "train_data" / "raw" / "medicine_boxes"
DEFAULT_SPLITS_CSV = DEFAULT_DATASET_DIR / "splits.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "medicine_box_classifier.pth"

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]
VALID_IMAGE_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# 6 nhóm dược phẩm đồng bộ với configs/medical_profile_sample.json & chuẩn VAIPE
MEDICINE_CLASSES: List[Dict[str, Any]] = [
    {
        "slug": "amlodipine_5mg",
        "display_name": "Amlodipine 5mg",
        "brand_name": "KAVASDIN 5",
        "active_ingredient": "Amlodipine 5mg",
        "dosage": "5mg",
        "subtitle": "Vien nen - Huyet ap",
        "manufacturer": "DHG PHARMA",
        "sdk": "VD-24158-16",
        "expiry": "HSD: 12/2027",
        "bg_rgb": (244, 248, 255),
        "band_rgb": (24, 84, 168),
        "accent_rgb": (58, 146, 226),
        "default_blister": "alu_alu",
        "pill_type": "round_small",
        "pill_color": (250, 248, 230),
    },
    {
        "slug": "paracetamol_500mg",
        "display_name": "Paracetamol 500mg",
        "brand_name": "HAPACOL 500",
        "active_ingredient": "Paracetamol 500mg",
        "dosage": "500mg",
        "subtitle": "Giam dau - Ha sot",
        "manufacturer": "DHG PHARMA",
        "sdk": "VD-21589-14",
        "expiry": "HSD: 10/2028",
        "bg_rgb": (255, 245, 245),
        "band_rgb": (196, 34, 46),
        "accent_rgb": (236, 84, 66),
        "default_blister": "clear_pvc",
        "pill_type": "caplet_white",
        "pill_color": (255, 255, 255),
    },
    {
        "slug": "amoxicillin_500mg",
        "display_name": "Amoxicillin 500mg",
        "brand_name": "FABAMOX 500",
        "active_ingredient": "Amoxicillin 500mg",
        "dosage": "500mg",
        "subtitle": "Khang sinh pho rong",
        "manufacturer": "IMEXPHARM",
        "sdk": "VD-18452-13",
        "expiry": "HSD: 08/2027",
        "bg_rgb": (255, 250, 238),
        "band_rgb": (216, 110, 18),
        "accent_rgb": (246, 160, 42),
        "default_blister": "clear_pvc",
        "pill_type": "capsule_two_tone",
        "pill_color": ((220, 36, 36), (252, 212, 48)),  # Đỏ - Vàng
    },
    {
        "slug": "metformin_500mg",
        "display_name": "Metformin 500mg",
        "brand_name": "GLUCOFAST 500",
        "active_ingredient": "Metformin HCl 500mg",
        "dosage": "500mg",
        "subtitle": "Ho tro tieu duong",
        "manufacturer": "STADA - PYMEPHARCO",
        "sdk": "VN-16524-13",
        "expiry": "HSD: 06/2028",
        "bg_rgb": (242, 252, 246),
        "band_rgb": (24, 134, 76),
        "accent_rgb": (66, 186, 116),
        "default_blister": "alu_alu",
        "pill_type": "oblong_film",
        "pill_color": (250, 250, 254),
    },
    {
        "slug": "penicillin_v",
        "display_name": "Penicillin V",
        "brand_name": "OSPEN 500",
        "active_ingredient": "Penicillin V 500mg",
        "dosage": "500mg",
        "subtitle": "Khang sinh - Chu y di ung",
        "manufacturer": "HATAPHAR",
        "sdk": "VN-12450-10",
        "expiry": "HSD: 12/2028",
        "bg_rgb": (250, 244, 255),
        "band_rgb": (118, 42, 164),
        "accent_rgb": (178, 88, 216),
        "default_blister": "alu_alu",
        "pill_type": "round_scored",
        "pill_color": (255, 255, 255),
    },
    {
        "slug": "vitamin_c_500mg",
        "display_name": "Vitamin C 500mg",
        "brand_name": "VITAMIN C STADA",
        "active_ingredient": "Acid ascorbic 500mg",
        "dosage": "500mg",
        "subtitle": "Tang suc de khang",
        "manufacturer": "STADA PHARMA",
        "sdk": "VD-28491-17",
        "expiry": "HSD: 11/2028",
        "bg_rgb": (255, 252, 228),
        "band_rgb": (234, 156, 14),
        "accent_rgb": (248, 200, 44),
        "default_blister": "clear_pvc",
        "pill_type": "round_orange",
        "pill_color": (252, 164, 38),
    },
]

SLUG_TO_DISPLAY_NAME: Dict[str, str] = {
    spec["slug"]: spec["display_name"] for spec in MEDICINE_CLASSES
}


def slug_to_display_name(slug: str) -> str:
    """Chuyển tên thư mục slug sang tên hiển thị; giữ nguyên 6 lớp chuẩn và format động lớp mới."""
    if slug in SLUG_TO_DISPLAY_NAME:
        return SLUG_TO_DISPLAY_NAME[slug]
    tokens = [tok for tok in slug.replace("-", "_").split("_") if tok]
    if not tokens:
        return slug
    formatted: List[str] = []
    for tok in tokens:
        if any(ch.isdigit() for ch in tok):
            formatted.append(tok)
        elif len(tok) == 1:
            formatted.append(tok.upper())
        else:
            formatted.append(tok.capitalize())
    return " ".join(formatted)


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch, momentum=0.2),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_ch, momentum=0.2),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MobileLiteDW(nn.Module):
    """CNN nhẹ kiểu MobileNet (depthwise-separable) hội tụ nhanh trên CPU không cần pretrained weights."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32, momentum=0.2),
            nn.ReLU(inplace=True),
            DepthwiseSeparableBlock(32, 64, stride=2),
            DepthwiseSeparableBlock(64, 128, stride=2),
            DepthwiseSeparableBlock(128, 192, stride=2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_medicine_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "mobile_lite_dw":
        return MobileLiteDW(num_classes=num_classes)
    if arch == "mobilenet_v3_small_gn":
        return models.mobilenet_v3_small(
            weights=None,
            num_classes=num_classes,
            norm_layer=lambda c: nn.GroupNorm(min(8, c), c),
        )
    raise ValueError(f"Unsupported architecture: {arch}")


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    font_candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/tahomabd.ttf", "C:/Windows/Fonts/segoeuib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    for path in font_candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ==============================================================================
# BỘ RENDER VỈ THUỐC & BAO BÌ THỰC TẾ VIỆT NAM (ALU-ALU, PVC TRONG SUỐT, HỘP THUỐC)
# ==============================================================================

def _create_metallic_foil_canvas(w: int, h: int, rng: random.Random) -> Image.Image:
    """Tạo mảng nhôm ánh kim Alu-Alu đặc trưng với gân dập caro và hiệu ứng phản quang."""
    base_val = rng.randint(210, 230)
    canvas = np.full((h, w, 3), base_val, dtype=np.float32)
    # Gradient phản xạ ánh kim
    grad = np.linspace(-15.0, 18.0, w)[None, :, None]
    canvas = np.clip(canvas + grad, 160, 255)
    # Vân xước xát kim loại micro
    noise = np.fromiter(
        (rng.gauss(0.0, 3.5) for _ in range(h * w * 3)),
        dtype=np.float32,
        count=h * w * 3,
    ).reshape(h, w, 3)
    foil_arr = np.clip(canvas + noise, 0, 255).astype(np.uint8)
    foil_img = Image.fromarray(foil_arr, mode="RGB")
    draw = ImageDraw.Draw(foil_img)

    # Hoa văn dập nổi caro ở viền mép vỉ nhôm (sealing pattern)
    grid_step = 6
    for x in range(0, w, grid_step):
        draw.line([(x, 0), (x, 10)], fill=(185, 190, 200), width=1)
        draw.line([(x, h - 10), (x, h)], fill=(185, 190, 200), width=1)
    for y in range(0, h, grid_step):
        draw.line([(0, y), (10, y)], fill=(185, 190, 200), width=1)
        draw.line([(w - 10, y), (w, y)], fill=(185, 190, 200), width=1)

    return foil_img


def _render_alu_alu_blister(spec: Dict[str, Any], rng: random.Random) -> Image.Image:
    """Render mặt trước vỉ nhôm Alu-Alu với dải màu nhận diện thương hiệu, viền dập caro và các hốc 3D."""
    rows, cols = (2, 5) if rng.random() > 0.20 else (1, 10)
    w = 230 if rows == 2 else 260
    h = 130 if rows == 2 else 76
    img = _create_metallic_foil_canvas(w, h, rng)
    draw = ImageDraw.Draw(img)

    band = spec["band_rgb"]
    accent = spec["accent_rgb"]

    # Dải màu thương hiệu in trên màng nhôm (Đặc trưng bao bì dược phẩm Việt Nam)
    band_h = 24 if rows == 2 else 16
    draw.rectangle([0, 0, w, band_h], fill=band)
    draw.rectangle([0, band_h, w, band_h + 3], fill=accent)
    draw.text((10, 4), spec["brand_name"], fill=(255, 255, 255), font=_load_font(11, bold=True))
    draw.text((w - 76, 4), spec["dosage"], fill=(255, 255, 255), font=_load_font(11, bold=True))

    # Rãnh dập ranh giới giữa 2 hàng
    cavity_y_start = band_h + 6
    if rows == 2:
        mid_y = cavity_y_start + (h - cavity_y_start) // 2
        draw.line([(10, mid_y), (w - 10, mid_y)], fill=(165, 170, 180), width=2)

    # Vẽ từng hốc dập nổi viên thuốc (blister cavity)
    cell_w = (w - 20) // cols
    cell_h = (h - cavity_y_start - 16) // rows
    cavity_w = int(cell_w * 0.74)
    cavity_h = int(cell_h * 0.70)

    is_oblong = (spec["pill_type"] in ("oblong_film", "caplet_white"))
    cavity_color = tuple(min(255, c + 20) for c in spec["band_rgb"]) if rng.random() < 0.4 else (238, 242, 248)

    for r in range(rows):
        for c in range(cols):
            cx = 10 + c * cell_w + cell_w // 2
            cy = cavity_y_start + r * cell_h + cell_h // 2
            x0, y0 = cx - cavity_w // 2, cy - cavity_h // 2
            x1, y1 = cx + cavity_w // 2, cy + cavity_h // 2

            if is_oblong:
                draw.rounded_rectangle([x0 + 1, y0 + 1, x1 + 1, y1 + 1], radius=6, fill=(160, 165, 175))
                draw.rounded_rectangle([x0, y0, x1, y1], radius=6, fill=cavity_color, outline=(145, 150, 160), width=2)
                draw.ellipse([x0 + 3, y0 + 2, x0 + cavity_w // 3, y0 + cavity_h // 2], fill=(255, 255, 255))
            else:
                draw.ellipse([x0 + 1, y0 + 1, x1 + 1, y1 + 1], fill=(160, 165, 175))
                draw.ellipse([x0, y0, x1, y1], fill=cavity_color, outline=(145, 150, 160), width=2)
                draw.ellipse([x0 + 3, y0 + 3, x0 + cavity_w // 3, y0 + cavity_h // 3], fill=(255, 255, 255))

    f_mini = _load_font(9, bold=True)
    draw.text((10, h - 14), f"{spec['manufacturer']} • {spec['sdk']}", fill=(80, 85, 95), font=f_mini)
    draw.text((w - 74, h - 14), spec["expiry"].replace("HSD: ", ""), fill=(110, 60, 60), font=f_mini)
    return img


def _render_clear_pvc_blister(spec: Dict[str, Any], rng: random.Random) -> Image.Image:
    """Render vỉ nhựa PVC trong suốt thấy rõ viên nén dài hoặc viên nang 2 màu kèm dải màu hãng."""
    rows, cols = (2, 5)
    w, h = 230, 134
    img = _create_metallic_foil_canvas(w, h, rng)
    draw = ImageDraw.Draw(img)

    band = spec["band_rgb"]
    accent = spec["accent_rgb"]

    # Dải màu thương hiệu hãng dược
    band_h = 24
    draw.rectangle([0, 0, w, band_h], fill=band)
    draw.rectangle([0, band_h, w, band_h + 3], fill=accent)
    draw.text((10, 4), spec["brand_name"], fill=(255, 255, 255), font=_load_font(11, bold=True))
    draw.text((w - 76, 4), spec["dosage"], fill=(255, 255, 255), font=_load_font(11, bold=True))

    cavity_y_start = band_h + 6
    cell_w = (w - 20) // cols
    cell_h = (h - cavity_y_start - 16) // rows
    pill_type = spec["pill_type"]

    for r in range(rows):
        for c in range(cols):
            cx = 10 + c * cell_w + cell_w // 2
            cy = cavity_y_start + r * cell_h + cell_h // 2

            # Bong bóng nhựa trong suốt (dome bubble)
            bw, bh = int(cell_w * 0.80), int(cell_h * 0.76)
            bx0, by0 = cx - bw // 2, cy - bh // 2
            draw.rounded_rectangle([bx0, by0, bx0 + bw, by0 + bh], radius=7, fill=(232, 238, 246), outline=(175, 180, 190))

            if pill_type == "capsule_two_tone":
                pw, ph = int(bw * 0.80), int(bh * 0.60)
                px0, py0 = cx - pw // 2, cy - ph // 2
                c_top, c_bot = spec["pill_color"]
                draw.rounded_rectangle([px0, py0, px0 + pw // 2, py0 + ph], radius=5, fill=c_top)
                draw.rounded_rectangle([px0 + pw // 2 - 2, py0, px0 + pw, py0 + ph], radius=5, fill=c_bot)
                draw.line([(px0 + pw // 2, py0), (px0 + pw // 2, py0 + ph)], fill=(50, 50, 50), width=1)
                draw.ellipse([px0 + 4, py0 + 2, px0 + 12, py0 + 5], fill=(255, 255, 255))
            elif pill_type == "caplet_white":
                pw, ph = int(bw * 0.80), int(bh * 0.54)
                px0, py0 = cx - pw // 2, cy - ph // 2
                draw.rounded_rectangle([px0, py0, px0 + pw, py0 + ph], radius=6, fill=(255, 255, 255), outline=(165, 165, 170))
                draw.line([(cx, py0 + 2), (cx, py0 + ph - 2)], fill=(180, 180, 185), width=2)
            else:
                pr = min(bw, bh) // 2 - 2
                fill_color = spec["pill_color"] if isinstance(spec["pill_color"], tuple) else (255, 255, 255)
                draw.ellipse([cx - pr, cy - pr, cx + pr, cy + pr], fill=fill_color, outline=(170, 170, 175), width=1)
                draw.line([(cx - pr + 3, cy), (cx + pr - 3, cy)], fill=(185, 185, 190), width=1)

    f_mini = _load_font(9, bold=True)
    draw.text((10, h - 14), f"{spec['display_name']} • {spec['manufacturer']}", fill=(75, 80, 90), font=f_mini)
    return img


def _render_foil_backing(spec: Dict[str, Any], rng: random.Random) -> Image.Image:
    """Render mặt sau màng nhôm in chữ chạy dọc/ngang nhiều dòng (lô, HSD, tên thuốc)."""
    w, h = 230, 130
    img = _create_metallic_foil_canvas(w, h, rng)
    draw = ImageDraw.Draw(img)

    band = spec["band_rgb"]
    accent = spec["accent_rgb"]
    draw.rectangle([0, 0, w, 20], fill=band)
    draw.rectangle([0, 20, w, 23], fill=accent)
    draw.text((10, 3), f"{spec['brand_name']} - {spec['dosage']}", fill=(255, 255, 255), font=_load_font(11, bold=True))

    f_bold = _load_font(12, bold=True)
    f_sub = _load_font(10, bold=False)
    band_color = tuple(max(20, min(180, c)) for c in spec["band_rgb"])

    y_pos = 28
    for i in range(2):
        draw.text((12, y_pos), spec["brand_name"], fill=band_color, font=f_bold)
        draw.text((12, y_pos + 14), f"{spec['active_ingredient']} • SĐK: {spec['sdk']}", fill=(60, 65, 75), font=f_sub)
        draw.text((12, y_pos + 26), f"{spec['manufacturer']} • {spec['expiry']}", fill=(90, 50, 50), font=f_sub)
        draw.line([(10, y_pos + 38), (w - 10, y_pos + 38)], fill=(185, 190, 200), width=1)
        y_pos += 42

    return img


def _render_carton_box_front(spec: Dict[str, Any], rng: random.Random) -> Image.Image:
    """Render mặt trước hộp thuốc Việt Nam chuẩn Bộ Y Tế (dải màu, logo Rx, hoạt chất, số lượng)."""
    w, h = 240, 150
    img = Image.new("RGB", (w, h), spec["bg_rgb"])
    draw = ImageDraw.Draw(img)

    band = spec["band_rgb"]
    accent = spec["accent_rgb"]

    # Dải màu nhận diện thương hiệu hãng
    draw.rectangle([0, 0, w, 32], fill=band)
    draw.rectangle([0, 32, w, 38], fill=accent)

    # Ký hiệu Rx thuốc kê đơn
    draw.text((12, 6), "Rx Thuốc kê đơn", fill=(255, 255, 255), font=_load_font(13, bold=True))

    # Tên thương mại & hoạt chất
    draw.text((14, 46), spec["brand_name"], fill=(20, 25, 35), font=_load_font(19, bold=True))
    draw.text((14, 72), spec["active_ingredient"], fill=(70, 75, 85), font=_load_font(12, bold=False))
    draw.text((14, 90), "Hộp 3 vỉ x 10 viên nén", fill=(100, 105, 115), font=_load_font(11, bold=False))

    # Huy hiệu hàm lượng (Dosage badge)
    badge_w, badge_h = 56, 26
    bx, by = w - badge_w - 14, 48
    draw.rounded_rectangle([bx, by, bx + badge_w, by + badge_h], radius=7, fill=band)
    draw.text((bx + 8, by + 4), spec["dosage"], fill=(255, 255, 255), font=_load_font(14, bold=True))

    # Cảnh báo an toàn chuẩn Bộ Y Tế
    draw.text((14, 110), "ĐỂ XA TẦM TAY TRẺ EM", fill=(140, 40, 40), font=_load_font(9, bold=True))
    draw.text((14, 122), "Đọc kỹ hướng dẫn sử dụng trước khi dùng", fill=(80, 80, 90), font=_load_font(9, bold=False))

    # Thanh đáy hãng sản xuất
    draw.rectangle([0, h - 18, w, h], fill=(230, 235, 245))
    draw.text((14, h - 15), f"{spec['manufacturer']} • SĐK: {spec['sdk']}", fill=(60, 65, 75), font=_load_font(9, bold=True))

    draw.rectangle([0, 0, w - 1, h - 1], outline=(160, 165, 175), width=1)
    return img


def _render_box_flap(spec: Dict[str, Any], rng: random.Random) -> Image.Image:
    """Render mặt nắp/hông hộp thuốc có mã vạch barcode, số lô, NSX, HSD."""
    w, h = 220, 120
    img = Image.new("RGB", (w, h), (250, 250, 252))
    draw = ImageDraw.Draw(img)

    band = spec["band_rgb"]
    accent = spec["accent_rgb"]
    draw.rectangle([0, 0, w, 18], fill=band)
    draw.rectangle([0, 18, w, 21], fill=accent)
    draw.text((10, 2), spec["brand_name"], fill=(255, 255, 255), font=_load_font(10, bold=True))

    f_bold = _load_font(11, bold=True)
    f_txt = _load_font(10, bold=False)

    draw.text((14, 26), f"Số lô: {rng.randint(100000, 999999)}", fill=(50, 50, 50), font=f_txt)
    draw.text((14, 40), "NSX: 12/2024", fill=(50, 50, 50), font=f_txt)
    draw.text((14, 54), spec["expiry"], fill=(150, 30, 30), font=f_bold)
    draw.text((14, 68), f"SĐK: {spec['sdk']}", fill=(60, 60, 60), font=f_txt)

    # Barcode vạch đen EAN-13
    bx = w - 86
    for i in range(16):
        bw = 2 if i % 3 == 0 else 1
        draw.rectangle([bx, 28, bx + bw, 74], fill=(20, 20, 20))
        bx += 4
    draw.text((w - 86, 78), "8 934567 120482", fill=(40, 40, 40), font=_load_font(8, bold=False))

    draw.rectangle([0, 0, w - 1, h - 1], outline=(180, 185, 190), width=1)
    return img


def _render_medicine_sample(spec: Dict[str, Any], rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Sinh ảnh hoàn chỉnh: chọn 1 trong các kiểu bao bì thực tế rồi dán lên nền gia đình đa dạng."""
    canvas_w, canvas_h = 280, 220

    # 1. Bối cảnh chụp thực tế (gỗ, đá hoa cương, gạch men bếp, kính, vải trải bàn)
    bg_style = rng.choice(["wood", "marble", "tile", "counter", "cloth"])
    if bg_style == "wood":
        base = np.array([rng.randint(145, 185), rng.randint(110, 145), rng.randint(75, 105)], dtype=np.float32)
        canvas = np.tile(base, (canvas_h, canvas_w, 1))
        stripes = np.sin(np.linspace(0, 14, canvas_h))[:, None, None] * 12.0
        canvas = np.clip(canvas + stripes + np_rng.normal(0, 5, canvas.shape), 0, 255).astype(np.uint8)
    elif bg_style == "marble":
        canvas = np.full((canvas_h, canvas_w, 3), rng.randint(215, 235), dtype=np.float32)
        veins = np.sin(np.linspace(0, 8, canvas_w))[None, :, None] * 8.0 + np.cos(np.linspace(0, 6, canvas_h))[:, None, None] * 6.0
        canvas = np.clip(canvas + veins + np_rng.normal(0, 6, canvas.shape), 0, 255).astype(np.uint8)
    elif bg_style == "tile":
        val = rng.randint(200, 235)
        canvas = np.full((canvas_h, canvas_w, 3), val, dtype=np.uint8)
        canvas[::48, :, :] = max(110, val - 40)
        canvas[:, ::48, :] = max(110, val - 40)
    else:
        base = np.array([rng.randint(180, 225), rng.randint(185, 225), rng.randint(190, 230)], dtype=np.float32)
        canvas = np.clip(np.tile(base, (canvas_h, canvas_w, 1)) + np_rng.normal(0, 6, (canvas_h, canvas_w, 3)), 0, 255).astype(np.uint8)

    # 2. Chọn kiểu bao bì theo đúng đặc thù lưu hành tại Việt Nam
    if spec.get("default_blister") == "alu_alu":
        pkg_type = rng.choices(
            ["alu_blister", "foil_back", "carton_front", "box_flap"],
            weights=[0.50, 0.20, 0.20, 0.10],
            k=1,
        )[0]
    else:
        pkg_type = rng.choices(
            ["clear_pvc_blister", "foil_back", "carton_front", "box_flap"],
            weights=[0.50, 0.20, 0.20, 0.10],
            k=1,
        )[0]

    if pkg_type == "alu_blister":
        pkg_img = _render_alu_alu_blister(spec, rng)
    elif pkg_type == "clear_pvc_blister":
        pkg_img = _render_clear_pvc_blister(spec, rng)
    elif pkg_type == "foil_back":
        pkg_img = _render_foil_backing(spec, rng)
    elif pkg_type == "carton_front":
        pkg_img = _render_carton_box_front(spec, rng)
    else:
        pkg_img = _render_box_flap(spec, rng)

    box_w, box_h = pkg_img.size
    box_arr = np.asarray(pkg_img, dtype=np.uint8)

    # 3. Biến dạng phối cảnh & xoay tự nhiên khi bệnh nhân cầm chụp (-32° đến +32°)
    scale = rng.uniform(0.72, 1.04)
    angle = rng.uniform(-32.0, 32.0)
    center = (canvas_w / 2.0 + rng.uniform(-14, 14), canvas_h / 2.0 + rng.uniform(-12, 12))
    rad = math.radians(angle)
    hw, hh = (box_w * scale) / 2.0, (box_h * scale) / 2.0

    src_pts = np.float32([[0, 0], [box_w, 0], [box_w, box_h], [0, box_h]])
    corners = np.float32([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    rot_m = np.float32([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    dst_pts = corners @ rot_m.T + np.float32(center)
    dst_pts += np_rng.uniform(-7.0, 7.0, size=(4, 2)).astype(np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(box_arr, M, (canvas_w, canvas_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((box_h, box_w), 255, dtype=np.uint8), M, (canvas_w, canvas_h))
    mask_3 = (mask[:, :, None] > 127)

    composed = np.where(mask_3, warped, canvas)

    # 4. Hiệu ứng ánh sáng đèn phòng / flash điện thoại
    alpha = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-14, 14)
    composed = np.clip(composed.astype(np.float32) * alpha + beta + np_rng.normal(0, 3.5, composed.shape), 0, 255).astype(np.uint8)

    return composed


def _stratified_split_labels(n: int, rng: random.Random) -> List[str]:
    if n <= 0:
        return []
    if n == 1:
        return ["train"]
    if n == 2:
        labels = ["train", "val"]
        rng.shuffle(labels)
        return labels
    n_val = max(1, int(round(n * 0.15)))
    n_test = max(1, int(round(n * 0.15)))
    n_train = n - n_val - n_test
    while n_train < 1 and (n_test > 1 or n_val > 1):
        if n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        n_train = n - n_val - n_test
    labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test
    rng.shuffle(labels)
    return labels


def _format_split_filepath(img_path: Path, dataset_dir: Path) -> str:
    try:
        return img_path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        pass
    try:
        return img_path.relative_to(dataset_dir).as_posix()
    except ValueError:
        return str(img_path)


def generate_medicine_dataset(
    output_dir: Path = DEFAULT_DATASET_DIR,
    samples_per_class: int = 80,
    seed: int = 42,
) -> Path:
    """Sinh bộ ảnh vỉ/hộp thuốc Việt Nam thực tế + file splits.csv (70/15/15) trong train_data/raw/medicine_boxes/."""
    if samples_per_class < 3:
        raise ValueError("samples_per_class must be >= 3")
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    for spec in MEDICINE_CLASSES:
        cls_dir = output_dir / spec["slug"]
        cls_dir.mkdir(parents=True, exist_ok=True)
        cls_splits = _stratified_split_labels(samples_per_class, rng)

        for idx in range(samples_per_class):
            rgb = _render_medicine_sample(spec, rng, np_rng)
            img_path = cls_dir / f"{spec['slug']}_{idx:03d}.png"
            Image.fromarray(rgb, mode="RGB").save(img_path, format="PNG")
            rows.append(
                {
                    "filepath": _format_split_filepath(img_path, output_dir),
                    "class_slug": spec["slug"],
                    "display_name": spec["display_name"],
                    "split": cls_splits[idx],
                }
            )

    splits_csv = output_dir / "splits.csv"
    with splits_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "class_slug", "display_name", "split"])
        writer.writeheader()
        writer.writerows(rows)

    return splits_csv


def discover_and_validate_medicine_dataset(dataset_dir: Path) -> Dict[str, Any]:
    """Quét động các thư mục <class_slug>/ và kiểm tra khả năng đọc ảnh bằng Pillow."""
    dataset_dir = Path(dataset_dir)
    errors: List[str] = []
    corrupt_files: List[Tuple[str, str]] = []
    images_by_slug: Dict[str, List[Path]] = {}
    class_counts: Dict[str, int] = {}

    if not dataset_dir.exists() or not dataset_dir.is_dir():
        errors.append(
            f"Thư mục dataset không tồn tại: {dataset_dir}. "
            "Hãy đặt các thư mục <class_slug>/*.jpg|png vào đây hoặc chạy với --regenerate-synthetic."
        )
        return {
            "valid": False,
            "dataset_dir": str(dataset_dir),
            "classes": [],
            "class_counts": {},
            "images_by_slug": {},
            "total_images": 0,
            "corrupt_files": [],
            "errors": errors,
        }

    subdirs = sorted(
        [p for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))],
        key=lambda p: p.name,
    )
    for cls_dir in subdirs:
        slug = cls_dir.name
        valid_imgs: List[Path] = []
        for item in sorted(cls_dir.rglob("*")):
            if not item.is_file() or item.name.startswith((".", "__")):
                continue
            if item.suffix.lower() not in VALID_IMAGE_EXTS:
                continue
            try:
                if item.stat().st_size <= 0:
                    raise ValueError("0-byte image file")
                with Image.open(item) as img:
                    img.load()
                    w, h = img.size
                if w < 2 or h < 2:
                    raise ValueError(f"Image too small ({w}x{h})")
                valid_imgs.append(item.resolve())
            except Exception as exc:
                corrupt_files.append((str(item), str(exc)))
                errors.append(f"Ảnh lỗi '{item}': {exc}")

        if valid_imgs:
            images_by_slug[slug] = valid_imgs
            class_counts[slug] = len(valid_imgs)
        else:
            class_counts[slug] = 0
            errors.append(
                f"Thư mục lớp thuốc '{slug}' không có ảnh hợp lệ nào trong {cls_dir} "
                "(hãy thêm ảnh hoặc xóa thư mục rỗng)."
            )

    if len(images_by_slug) < 2:
        errors.append(
            f"Cần ít nhất 2 thư mục lớp thuốc có ảnh hợp lệ trong {dataset_dir} "
            f"(hiện có {len(images_by_slug)}). Hãy đặt thêm thư mục <class_slug>/ hoặc truyền --regenerate-synthetic."
        )

    return {
        "valid": len(errors) == 0,
        "dataset_dir": str(dataset_dir),
        "classes": list(images_by_slug.keys()),
        "class_counts": class_counts,
        "images_by_slug": images_by_slug,
        "total_images": sum(class_counts.values()),
        "corrupt_files": corrupt_files,
        "errors": errors,
    }


def _resolve_sample_path(raw_path: str, dataset_dir: Optional[Path] = None) -> Path:
    p = Path(raw_path.strip())
    if p.is_absolute():
        return p
    if dataset_dir is not None:
        cand_ds = Path(dataset_dir) / p
        if cand_ds.exists():
            return cand_ds
    return BASE_DIR / p


def _is_splits_csv_in_sync(
    splits_csv: Path,
    dataset_dir: Path,
    images_by_slug: Dict[str, List[Path]],
) -> bool:
    if not splits_csv.exists():
        return False
    expected_paths: Dict[Path, str] = {}
    for slug, paths in images_by_slug.items():
        for p in paths:
            expected_paths[p.resolve()] = slug

    try:
        with splits_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            if "filepath" not in fields or "split" not in fields:
                return False
            if "class_slug" not in fields and "display_name" not in fields:
                return False
            seen: Set[Path] = set()
            for row in reader:
                sp = (row.get("split") or "").strip()
                if sp not in ("train", "val", "test"):
                    return False
                resolved = _resolve_sample_path(row["filepath"], dataset_dir=dataset_dir)
                if not resolved.exists():
                    return False
                resolved_abs = resolved.resolve()
                if resolved_abs not in expected_paths or resolved_abs in seen:
                    return False
                if "class_slug" in fields:
                    slug = (row.get("class_slug") or "").strip()
                    if slug and slug != expected_paths[resolved_abs]:
                        return False
                seen.add(resolved_abs)
            return seen == set(expected_paths.keys())
    except Exception:
        return False


def _generate_splits_csv_from_folders(
    dataset_dir: Path,
    images_by_slug: Dict[str, List[Path]],
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    rows: List[Dict[str, str]] = []
    for slug in sorted(images_by_slug.keys()):
        paths = list(images_by_slug[slug])
        rng.shuffle(paths)
        split_labels = _stratified_split_labels(len(paths), rng)
        display_name = slug_to_display_name(slug)
        for img_path, split_name in zip(paths, split_labels):
            rows.append(
                {
                    "filepath": _format_split_filepath(img_path, dataset_dir),
                    "class_slug": slug,
                    "display_name": display_name,
                    "split": split_name,
                }
            )
    splits_csv = dataset_dir / "splits.csv"
    with splits_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "class_slug", "display_name", "split"])
        writer.writeheader()
        writer.writerows(rows)
    return splits_csv


def _derive_medicine_classes_from_splits(splits_csv: Path) -> List[str]:
    seen: List[str] = []
    with splits_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            disp = (row.get("display_name") or "").strip()
            if not disp:
                slug = (row.get("class_slug") or "").strip()
                disp = slug_to_display_name(slug) if slug else ""
            if disp and disp not in seen:
                seen.append(disp)
    return seen


class _CSVImageDataset(Dataset):
    def __init__(self, rows: List[Tuple[Path, int]], transform: Any):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.rows[idx]
        with Image.open(path) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, label


def _load_split_rows(
    splits_csv: Path,
    class_to_idx: Dict[str, int],
    label_key: str = "display_name",
    dataset_dir: Optional[Path] = None,
) -> Dict[str, List[Tuple[Path, int]]]:
    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    ds_dir = dataset_dir if dataset_dir is not None else splits_csv.parent
    with splits_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            split_name = (row.get("split") or "").strip()
            raw_label = (row.get(label_key) or "").strip()
            slug_label = (row.get("class_slug") or "").strip()
            idx = class_to_idx.get(raw_label)
            if idx is None and slug_label:
                idx = class_to_idx.get(slug_label)
                if idx is None:
                    idx = class_to_idx.get(slug_to_display_name(slug_label))
            if split_name in splits and idx is not None:
                splits[split_name].append((_resolve_sample_path(row["filepath"], dataset_dir=ds_dir), idx))
    return splits


def _set_batchnorm_eval(module: nn.Module, eval_mode: bool) -> None:
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            if eval_mode:
                m.eval()
            else:
                m.train()


def train_medicine_classifier(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    arch: str = "mobile_lite_dw",
    epochs: int = 30,
    batch_size: int = 16,
    samples_per_class: int = 80,
    seed: int = 42,
    regenerate_data: bool = False,
    lr: Optional[float] = None,
    resplit: bool = False,
) -> Dict[str, Any]:
    """Huấn luyện mô hình phân loại bao bì thuốc Lớp 2 và lưu trực tiếp vào models/medicine_box_classifier.pth."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset_dir = Path(dataset_dir)
    if regenerate_data:
        generate_medicine_dataset(output_dir=dataset_dir, samples_per_class=samples_per_class, seed=seed)

    info = discover_and_validate_medicine_dataset(dataset_dir)
    if not info["valid"]:
        raise ValueError("; ".join(info["errors"]))

    splits_csv = dataset_dir / "splits.csv"
    if regenerate_data or resplit or not _is_splits_csv_in_sync(splits_csv, dataset_dir, info["images_by_slug"]):
        splits_csv = _generate_splits_csv_from_folders(dataset_dir, info["images_by_slug"], seed=seed)

    class_names = _derive_medicine_classes_from_splits(splits_csv)
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    split_rows = _load_split_rows(splits_csv, class_to_idx, label_key="display_name", dataset_dir=dataset_dir)
    if not split_rows["train"]:
        raise ValueError(f"Không có mẫu train hợp lệ trong {splits_csv}")

    input_size = (128, 128)
    train_tf = transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
            transforms.RandomRotation(degrees=8),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ]
    )

    train_count = len(split_rows["train"])
    drop_last = train_count > batch_size and (train_count % batch_size == 1)
    train_loader = DataLoader(
        _CSVImageDataset(split_rows["train"], train_tf),
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
    )
    val_rows = split_rows["val"] if split_rows["val"] else split_rows["train"]
    val_loader = DataLoader(_CSVImageDataset(val_rows, eval_tf), batch_size=batch_size, shuffle=False)

    model = build_medicine_model(arch=arch, num_classes=len(class_names))
    effective_lr = float(lr) if lr is not None else (3.0e-3 if arch == "mobile_lite_dw" else 1.5e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=effective_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_state = None

    t0 = time.perf_counter()
    for _epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            if xb.shape[0] < 2:
                _set_batchnorm_eval(model, True)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            if xb.shape[0] < 2:
                _set_batchnorm_eval(model, False)
        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                preds = model(xb).argmax(dim=1)
                correct += int((preds == yb).sum().item())
                total += int(yb.numel())
        val_acc = correct / max(1, total)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_sec = round(time.perf_counter() - t0, 2)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "arch": arch,
        "input_size": list(input_size),
        "class_names": class_names,
        "norm_mean": NORM_MEAN,
        "norm_std": NORM_STD,
        "best_val_acc": round(best_val_acc, 4),
        "train_seconds": train_sec,
        "state_dict": best_state if best_state is not None else model.state_dict(),
    }
    torch.save(checkpoint, model_path)

    test_metrics = evaluate_medicine_benchmark(model_path=model_path, splits_csv=splits_csv, split="test")
    return {
        "model_path": str(model_path),
        "splits_csv": str(splits_csv),
        "arch": arch,
        "class_names": class_names,
        "best_val_acc": round(best_val_acc, 4),
        "train_seconds": train_sec,
        "test_metrics": test_metrics,
    }


def compute_classification_metrics(
    y_true: Sequence[Any],
    y_pred: Sequence[Any],
    labels: Optional[Sequence[Any]] = None,
    latencies_ms: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Tính Accuracy, Macro Precision/Recall/F1, Weighted F1, Confusion Matrix và Latency."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    total = len(y_true)
    if labels is None:
        seen: List[Any] = []
        for item in list(y_true) + list(y_pred):
            if item not in seen:
                seen.append(item)
        label_list = seen
    else:
        label_list = list(labels)

    label_to_idx = {lbl: i for i, lbl in enumerate(label_list)}
    k = len(label_list)
    cm = [[0 for _ in range(k)] for _ in range(k)]
    correct = 0
    for yt, yp in zip(y_true, y_pred):
        if yt == yp:
            correct += 1
        if yt in label_to_idx and yp in label_to_idx:
            cm[label_to_idx[yt]][label_to_idx[yp]] += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []
    supports: List[int] = []

    for i, lbl in enumerate(label_list):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k) if r != i)
        fn = sum(cm[i][c] for c in range(k) if c != i)
        support = sum(cm[i])
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[str(lbl)] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": int(support),
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

    macro_precision = sum(precisions) / k if k > 0 else 0.0
    macro_recall = sum(recalls) / k if k > 0 else 0.0
    macro_f1 = sum(f1s) / k if k > 0 else 0.0
    total_support = sum(supports)
    weighted_f1 = (sum(f * s for f, s in zip(f1s, supports)) / total_support) if total_support > 0 else 0.0

    lat_list = [float(x) for x in (latencies_ms or [])]
    avg_latency = (sum(lat_list) / len(lat_list)) if lat_list else 0.0
    p95_latency = float(np.percentile(lat_list, 95)) if lat_list else 0.0

    return {
        "accuracy": round(correct / total, 4) if total > 0 else 0.0,
        "macro_precision": round(macro_precision, 4),
        "macro_recall": round(macro_recall, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm,
        "avg_latency_ms": round(avg_latency, 3),
        "p95_latency_ms": round(p95_latency, 3),
        "total_samples": total,
    }


def evaluate_medicine_benchmark(
    model_path: Optional[Path] = None,
    splits_csv: Optional[Path] = None,
    split: str = "test",
) -> Dict[str, Any]:
    """Đánh giá hiệu năng bộ phân loại bao bì thuốc Lớp 2 trên tập test giữ lại."""
    m_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    csv_path = Path(splits_csv) if splits_csv else DEFAULT_SPLITS_CSV
    if not m_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {m_path}")
    if not csv_path.exists():
        raise FileNotFoundError(f"Splits CSV not found: {csv_path}")

    ckpt = torch.load(str(m_path), map_location="cpu", weights_only=False)
    class_names: List[str] = list(ckpt["class_names"])
    arch: str = str(ckpt.get("arch", "mobile_lite_dw"))
    input_size = tuple(ckpt.get("input_size", [128, 128]))
    norm_mean = ckpt.get("norm_mean", NORM_MEAN)
    norm_std = ckpt.get("norm_std", NORM_STD)

    model = build_medicine_model(arch=arch, num_classes=len(class_names))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tf = transforms.Compose(
        [
            transforms.Resize((int(input_size[0]), int(input_size[1]))),
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std),
        ]
    )

    y_true: List[str] = []
    y_pred: List[str] = []
    latencies_ms: List[float] = []

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if (row.get("split") or "").strip() == split]

    class_set = set(class_names)
    with torch.no_grad():
        for row in rows:
            img_path = _resolve_sample_path(row["filepath"], dataset_dir=csv_path.parent)
            with Image.open(img_path) as img:
                rgb = img.convert("RGB")
                t0 = time.perf_counter()
                tensor = tf(rgb).unsqueeze(0)
                logits = model(tensor)
                pred_idx = int(logits.argmax(dim=1).item())
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            disp = (row.get("display_name") or "").strip()
            if disp not in class_set:
                slug = (row.get("class_slug") or "").strip()
                if slug:
                    disp = slug if slug in class_set else slug_to_display_name(slug)
            if disp not in class_set:
                raise ValueError(
                    f"Unknown ground-truth class {disp!r} in {csv_path} for sample {row.get('filepath')!r}"
                )
            y_true.append(disp)
            y_pred.append(class_names[pred_idx])

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        labels=class_names,
        latencies_ms=latencies_ms,
    )
    metrics["model_path"] = str(m_path)
    metrics["arch"] = arch
    metrics["split"] = split
    return metrics


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kiểm tra dữ liệu ảnh vỉ/hộp thuốc và huấn luyện mô hình phân loại Lớp 2."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR, help="Thư mục chứa các folder <class_slug>/")
    parser.add_argument(
        "--output-model",
        "--model-path",
        dest="output_model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Đường dẫn lưu checkpoint .pth",
    )
    parser.add_argument("--arch", choices=["mobile_lite_dw", "mobilenet_v3_small_gn"], default="mobile_lite_dw")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--samples-per-class", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate-only", action="store_true", help="Chỉ kiểm tra dữ liệu đầu vào rồi thoát.")
    parser.add_argument("--resplit", action="store_true", help="Tạo lại splits.csv 70/15/15 từ các thư mục ảnh.")
    parser.add_argument(
        "--regenerate-synthetic",
        "--regenerate",
        dest="regenerate_synthetic",
        action="store_true",
        help="Sinh lại bộ ảnh giả lập vào --dataset-dir (ghi đè ảnh giả lập).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.validate_only:
        info = discover_and_validate_medicine_dataset(args.dataset_dir)
        splits_csv = args.dataset_dir / "splits.csv"
        in_sync = _is_splits_csv_in_sync(splits_csv, args.dataset_dir, info["images_by_slug"]) if info["valid"] else False
        print(
            f"[VALIDATE MEDICINE] dir={info['dataset_dir']} valid={info['valid']} "
            f"classes={len(info['classes'])} images={info['total_images']} splits_in_sync={in_sync}"
        )
        for cls_slug, cnt in info["class_counts"].items():
            print(f"  - {cls_slug} ({slug_to_display_name(cls_slug)}): {cnt} images")
        for err in info["errors"]:
            print(f"  [ERR] {err}", file=sys.stderr)
        return 0 if info["valid"] else 1

    try:
        res = train_medicine_classifier(
            dataset_dir=args.dataset_dir,
            model_path=args.output_model,
            arch=args.arch,
            epochs=args.epochs,
            batch_size=args.batch_size,
            samples_per_class=args.samples_per_class,
            seed=args.seed,
            regenerate_data=args.regenerate_synthetic,
            lr=args.lr,
            resplit=args.resplit,
        )
    except Exception as exc:
        print(f"[ERR] Huấn luyện mô hình thuốc thất bại: {exc}", file=sys.stderr)
        return 1

    print(f"Saved medicine classifier: {res['model_path']} ({res['arch']}, {res['train_seconds']}s)")
    print(f"Classes ({len(res['class_names'])}): {res['class_names']}")
    print(f"Val acc: {res['best_val_acc']} | Test metrics: {res['test_metrics']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
