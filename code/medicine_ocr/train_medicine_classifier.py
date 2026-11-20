"""
Sinh dữ liệu mẫu hộp/vỉ thuốc tiếng Việt và huấn luyện mô hình phân loại bao bì
Lớp 2 (PyTorch offline, weights=None) + hàm benchmark Precision/Recall/F1/Latency.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATASET_DIR = BASE_DIR / "train_data" / "raw" / "medicine_boxes"
DEFAULT_SPLITS_CSV = DEFAULT_DATASET_DIR / "splits.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "medicine_box_classifier.pth"

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# 6 lớp thuốc đồng bộ với configs/medical_profile_sample.json và test_skeleton.py
MEDICINE_CLASSES: List[Dict[str, Any]] = [
    {
        "slug": "amlodipine_5mg",
        "display_name": "Amlodipine 5mg",
        "dosage": "5mg",
        "subtitle": "Vien nen - Huyet ap",
        "expiry": "HSD: 12/2027",
        "bg_rgb": (244, 248, 255),
        "band_rgb": (26, 86, 168),
        "accent_rgb": (56, 148, 224),
        "motif": "blister_circles",
        "layout": "top_band",
    },
    {
        "slug": "paracetamol_500mg",
        "display_name": "Paracetamol 500mg",
        "dosage": "500mg",
        "subtitle": "Giam dau - Ha sot",
        "expiry": "HSD: 10/2028",
        "bg_rgb": (255, 246, 246),
        "band_rgb": (192, 36, 48),
        "accent_rgb": (235, 86, 68),
        "motif": "capsule",
        "layout": "side_band",
    },
    {
        "slug": "amoxicillin_500mg",
        "display_name": "Amoxicillin 500mg",
        "dosage": "500mg",
        "subtitle": "Khang sinh pho rong",
        "expiry": "HSD: 08/2027",
        "bg_rgb": (255, 250, 238),
        "band_rgb": (214, 108, 18),
        "accent_rgb": (244, 158, 42),
        "motif": "oval_pills",
        "layout": "diagonal_stripe",
    },
    {
        "slug": "metformin_500mg",
        "display_name": "Metformin 500mg",
        "dosage": "500mg",
        "subtitle": "Ho tro tieu duong",
        "expiry": "HSD: 06/2028",
        "bg_rgb": (242, 252, 246),
        "band_rgb": (24, 132, 74),
        "accent_rgb": (64, 184, 114),
        "motif": "tablet_grid",
        "layout": "split_header",
    },
    {
        "slug": "penicillin_v",
        "display_name": "Penicillin V",
        "dosage": "500mg",
        "subtitle": "Khang sinh - Chu y di ung",
        "expiry": "HSD: 12/2028",
        "bg_rgb": (249, 244, 255),
        "band_rgb": (118, 42, 162),
        "accent_rgb": (176, 86, 214),
        "motif": "warning_triangle",
        "layout": "top_bottom_band",
    },
    {
        "slug": "vitamin_c_500mg",
        "display_name": "Vitamin C 500mg",
        "dosage": "500mg",
        "subtitle": "Tang suc de khang",
        "expiry": "HSD: 11/2028",
        "bg_rgb": (255, 252, 228),
        "band_rgb": (232, 156, 12),
        "accent_rgb": (248, 198, 42),
        "motif": "citrus_circle",
        "layout": "corner_badge",
    },
]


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


def _draw_motif(draw: ImageDraw.ImageDraw, motif: str, x0: int, y0: int, band: Tuple[int, int, int], accent: Tuple[int, int, int]) -> None:
    if motif == "blister_circles":
        for r in range(2):
            for c in range(3):
                cx = x0 + c * 22
                cy = y0 + r * 22
                draw.ellipse([cx, cy, cx + 16, cy + 16], fill=(255, 255, 255), outline=band, width=2)
    elif motif == "capsule":
        draw.rounded_rectangle([x0, y0 + 8, x0 + 60, y0 + 30], radius=11, fill=accent, outline=band, width=2)
        draw.rectangle([x0 + 30, y0 + 8, x0 + 60, y0 + 30], fill=(255, 255, 255), outline=band, width=2)
    elif motif == "oval_pills":
        for i in range(3):
            ox = x0 + i * 20
            oy = y0 + (i % 2) * 14
            draw.ellipse([ox, oy, ox + 22, oy + 12], fill=accent, outline=band, width=2)
    elif motif == "tablet_grid":
        for r in range(2):
            for c in range(2):
                tx = x0 + c * 26
                ty = y0 + r * 20
                draw.rounded_rectangle([tx, ty, tx + 20, ty + 14], radius=5, fill=(255, 255, 255), outline=band, width=2)
                draw.line([tx + 10, ty + 2, tx + 10, ty + 12], fill=band, width=1)
    elif motif == "warning_triangle":
        pts = [(x0 + 28, y0), (x0 + 56, y0 + 44), (x0, y0 + 44)]
        draw.polygon(pts, fill=accent, outline=band)
        draw.text((x0 + 24, y0 + 18), "!", fill=(255, 255, 255), font=_load_font(20, bold=True))
    elif motif == "citrus_circle":
        draw.ellipse([x0 + 4, y0, x0 + 52, y0 + 48], fill=accent, outline=band, width=3)
        draw.line([x0 + 28, y0 + 4, x0 + 28, y0 + 44], fill=(255, 255, 255), width=2)
        draw.line([x0 + 8, y0 + 24, x0 + 48, y0 + 24], fill=(255, 255, 255), width=2)


def _render_medicine_sample(spec: Dict[str, Any], rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Sinh ảnh hộp/vỉ thuốc giả lập đa dạng bối cảnh, góc nghiêng, ánh sáng."""
    canvas_w, canvas_h = 280, 220
    bg_type = rng.choice(["wood", "tile", "matte"])
    if bg_type == "wood":
        base = np.array([rng.randint(155, 195), rng.randint(120, 155), rng.randint(85, 120)], dtype=np.float32)
        canvas = np.tile(base, (canvas_h, canvas_w, 1))
        stripes = np.sin(np.linspace(0, 18, canvas_h))[:, None, None] * 10.0
        canvas = np.clip(canvas + stripes + np_rng.normal(0, 6, canvas.shape), 0, 255).astype(np.uint8)
    elif bg_type == "tile":
        val = rng.randint(190, 232)
        canvas = np.full((canvas_h, canvas_w, 3), val, dtype=np.uint8)
        canvas[::44, :, :] = max(120, val - 35)
        canvas[:, ::44, :] = max(120, val - 35)
    else:
        base = np.array([rng.randint(170, 225), rng.randint(175, 225), rng.randint(180, 230)], dtype=np.float32)
        canvas = np.clip(np.tile(base, (canvas_h, canvas_w, 1)) + np_rng.normal(0, 8, (canvas_h, canvas_w, 3)), 0, 255).astype(np.uint8)

    box_w, box_h = 220, 140
    box_img = Image.new("RGB", (box_w, box_h), spec["bg_rgb"])
    draw = ImageDraw.Draw(box_img)

    band = tuple(max(0, min(255, c + rng.randint(-12, 12))) for c in spec["band_rgb"])
    accent = tuple(max(0, min(255, c + rng.randint(-12, 12))) for c in spec["accent_rgb"])
    layout = spec["layout"]

    if layout == "top_band":
        draw.rectangle([0, 0, box_w, 34], fill=band)
        draw.rectangle([0, 34, box_w, 40], fill=accent)
    elif layout == "side_band":
        draw.rectangle([0, 0, 32, box_h], fill=band)
        draw.rectangle([32, 0, 38, box_h], fill=accent)
    elif layout == "diagonal_stripe":
        draw.polygon([(0, 0), (140, 0), (95, 42), (0, 42)], fill=band)
        draw.polygon([(140, 0), (170, 0), (125, 42), (95, 42)], fill=accent)
    elif layout == "split_header":
        draw.rectangle([0, 0, box_w, 28], fill=band)
        draw.rectangle([0, box_h - 18, box_w, box_h], fill=accent)
    elif layout == "top_bottom_band":
        draw.rectangle([0, 0, box_w, 24], fill=band)
        draw.rectangle([0, box_h - 22, box_w, box_h], fill=band)
    else:
        draw.rectangle([0, 0, box_w, 26], fill=accent)
        draw.rectangle([box_w - 64, 0, box_w, 42], fill=band)

    draw.rectangle([0, 0, box_w - 1, box_h - 1], outline=(80, 80, 80), width=2)

    title_font = _load_font(17, bold=True)
    sub_font = _load_font(12, bold=False)
    badge_font = _load_font(14, bold=True)

    text_x = 46 if layout == "side_band" else 14
    draw.text((text_x, 46), spec["display_name"], fill=(25, 25, 30), font=title_font)
    draw.text((text_x, 70), spec["subtitle"], fill=(70, 75, 85), font=sub_font)
    draw.text((text_x, 92), spec["expiry"], fill=(90, 40, 40), font=sub_font)

    # Dosage pill badge
    badge_x0 = box_w - 66
    badge_y0 = 46 if layout != "corner_badge" else 8
    draw.rounded_rectangle([badge_x0, badge_y0, badge_x0 + 54, badge_y0 + 24], radius=8, fill=band)
    draw.text((badge_x0 + 8, badge_y0 + 4), spec["dosage"], fill=(255, 255, 255), font=badge_font)

    # Visual motif
    _draw_motif(draw, spec["motif"], box_w - 68, box_h - 56, band, accent)

    # Simple barcode stripes
    bx = text_x
    for i in range(14):
        bw = 2 if i % 3 == 0 else 1
        draw.rectangle([bx, box_h - 28, bx + bw, box_h - 12], fill=(40, 40, 40))
        bx += 4

    # Optional blur / rotation before pasting onto canvas
    if rng.random() < 0.45:
        box_img = box_img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.9)))

    box_arr = np.asarray(box_img, dtype=np.uint8)

    # Perspective / affine warp onto canvas
    scale = rng.uniform(0.76, 1.02)
    angle = rng.uniform(-16.0, 16.0)
    center = (canvas_w / 2.0 + rng.uniform(-12, 12), canvas_h / 2.0 + rng.uniform(-10, 10))
    rad = math.radians(angle)
    hw, hh = (box_w * scale) / 2.0, (box_h * scale) / 2.0
    src_pts = np.float32([[0, 0], [box_w, 0], [box_w, box_h], [0, box_h]])
    corners = np.float32([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    rot_m = np.float32([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    dst_pts = corners @ rot_m.T + np.float32(center)
    dst_pts += np_rng.uniform(-10.0, 10.0, size=(4, 2)).astype(np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(box_arr, M, (canvas_w, canvas_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = cv2.warpPerspective(np.full((box_h, box_w), 255, dtype=np.uint8), M, (canvas_w, canvas_h))
    mask_3 = (mask[:, :, None] > 127)
    composed = np.where(mask_3, warped, canvas)

    # Lighting / contrast / sensor noise
    alpha = rng.uniform(0.84, 1.16)
    beta = rng.uniform(-16, 16)
    composed = np.clip(composed.astype(np.float32) * alpha + beta + np_rng.normal(0, 4.0, composed.shape), 0, 255).astype(np.uint8)
    return composed


def generate_medicine_dataset(
    output_dir: Path = DEFAULT_DATASET_DIR,
    samples_per_class: int = 80,
    seed: int = 42,
) -> Path:
    """Sinh bộ ảnh hộp thuốc giả lập + file splits.csv (70/15/15) trong train_data/raw/medicine_boxes/."""
    if samples_per_class < 70:
        raise ValueError("samples_per_class must be >= 70")
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    n_train = int(round(samples_per_class * 0.70))
    n_val = int(round(samples_per_class * 0.15))
    n_test = samples_per_class - n_train - n_val
    split_labels = ["train"] * n_train + ["val"] * n_val + ["test"] * n_test

    rows: List[Dict[str, str]] = []
    for spec in MEDICINE_CLASSES:
        cls_dir = output_dir / spec["slug"]
        cls_dir.mkdir(parents=True, exist_ok=True)
        cls_splits = list(split_labels)
        rng.shuffle(cls_splits)

        for idx in range(samples_per_class):
            rgb = _render_medicine_sample(spec, rng, np_rng)
            img_path = cls_dir / f"{spec['slug']}_{idx:03d}.png"
            Image.fromarray(rgb, mode="RGB").save(img_path, format="PNG")
            try:
                rel_path = img_path.relative_to(BASE_DIR).as_posix()
            except ValueError:
                rel_path = str(img_path)
            rows.append(
                {
                    "filepath": rel_path,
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


def _resolve_sample_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (BASE_DIR / p)


def _load_split_rows(
    splits_csv: Path,
    class_to_idx: Dict[str, int],
    label_key: str = "display_name",
) -> Dict[str, List[Tuple[Path, int]]]:
    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    with splits_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            split_name = row["split"].strip()
            label_name = row[label_key].strip()
            if split_name in splits and label_name in class_to_idx:
                splits[split_name].append((_resolve_sample_path(row["filepath"]), class_to_idx[label_name]))
    return splits


def train_medicine_classifier(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    arch: str = "mobile_lite_dw",
    epochs: int = 24,
    batch_size: int = 16,
    samples_per_class: int = 80,
    seed: int = 42,
    regenerate_data: bool = False,
) -> Dict[str, Any]:
    """Huấn luyện mô hình phân loại bao bì thuốc Lớp 2 và lưu trực tiếp vào models/medicine_box_classifier.pth."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    splits_csv = dataset_dir / "splits.csv"
    if regenerate_data or not splits_csv.exists():
        splits_csv = generate_medicine_dataset(output_dir=dataset_dir, samples_per_class=samples_per_class, seed=seed)

    class_names = [spec["display_name"] for spec in MEDICINE_CLASSES]
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    split_rows = _load_split_rows(splits_csv, class_to_idx, label_key="display_name")

    input_size = (128, 128)
    train_tf = transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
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

    train_loader = DataLoader(_CSVImageDataset(split_rows["train"], train_tf), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_CSVImageDataset(split_rows["val"], eval_tf), batch_size=batch_size, shuffle=False)

    model = build_medicine_model(arch=arch, num_classes=len(class_names))
    lr = 2.5e-3 if arch == "mobile_lite_dw" else 1.5e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = -1.0
    best_state = None

    t0 = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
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

    with csv_path.open("r", encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["split"].strip() == split]

    with torch.no_grad():
        for row in rows:
            img_path = _resolve_sample_path(row["filepath"])
            with Image.open(img_path) as img:
                rgb = img.convert("RGB")
                t0 = time.perf_counter()
                tensor = tf(rgb).unsqueeze(0)
                logits = model(tensor)
                pred_idx = int(logits.argmax(dim=1).item())
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            y_true.append(row["display_name"].strip())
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic medicine boxes dataset and train Layer 2 classifier.")
    parser.add_argument("--arch", choices=["mobile_lite_dw", "mobilenet_v3_small_gn"], default="mobile_lite_dw")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--samples-per-class", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()

    res = train_medicine_classifier(
        arch=args.arch,
        epochs=args.epochs,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
        regenerate_data=args.regenerate,
    )
    print(f"Saved medicine classifier: {res['model_path']} ({res['arch']}, {res['train_seconds']}s)")
    print(f"Val acc: {res['best_val_acc']} | Test metrics: {res['test_metrics']}")


if __name__ == "__main__":
    main()
