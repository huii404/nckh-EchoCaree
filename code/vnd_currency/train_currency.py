"""
Sinh dữ liệu mẫu tiền polymer Việt Nam (6 mệnh giá: 10.000 - 500.000 VNĐ)
và huấn luyện mô hình MobileNetV3-Small (GroupNorm, weights=None) lưu trực tiếp
vào `models/vnd_currency_mobilenet.pth`, kèm hàm benchmark Precision/Recall/F1/Latency.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from medicine_ocr.train_medicine_classifier import (
    MobileLiteDW,
    NORM_MEAN,
    NORM_STD,
    compute_classification_metrics,
)

BASE_DIR = CODE_DIR.parent
DEFAULT_DATASET_DIR = BASE_DIR / "train_data" / "raw" / "vnd_currency"
DEFAULT_SPLITS_CSV = DEFAULT_DATASET_DIR / "splits.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "vnd_currency_mobilenet.pth"

VND_DENOMINATIONS: List[Dict[str, Any]] = [
    {
        "denom": "10000",
        "formatted": "10.000",
        "text_vi": "MƯỜI NGHÌN ĐỒNG",
        "base_rgb": (214, 186, 115),
        "dark_rgb": (124, 92, 46),
        "accent_rgb": (182, 146, 72),
    },
    {
        "denom": "20000",
        "formatted": "20.000",
        "text_vi": "HAI MƯƠI NGHÌN ĐỒNG",
        "base_rgb": (142, 193, 230),
        "dark_rgb": (43, 106, 163),
        "accent_rgb": (96, 158, 206),
    },
    {
        "denom": "50000",
        "formatted": "50.000",
        "text_vi": "NĂM MƯƠI NGHÌN ĐỒNG",
        "base_rgb": (224, 154, 176),
        "dark_rgb": (161, 56, 90),
        "accent_rgb": (198, 106, 138),
    },
    {
        "denom": "100000",
        "formatted": "100.000",
        "text_vi": "MỘT TRĂM NGHÌN ĐỒNG",
        "base_rgb": (163, 203, 154),
        "dark_rgb": (62, 122, 57),
        "accent_rgb": (112, 168, 102),
    },
    {
        "denom": "200000",
        "formatted": "200.000",
        "text_vi": "HAI TRĂM NGHÌN ĐỒNG",
        "base_rgb": (236, 164, 132),
        "dark_rgb": (186, 78, 42),
        "accent_rgb": (214, 120, 82),
    },
    {
        "denom": "500000",
        "formatted": "500.000",
        "text_vi": "NĂM TRĂM NGHÌN ĐỒNG",
        "base_rgb": (130, 188, 198),
        "dark_rgb": (34, 93, 105),
        "accent_rgb": (78, 146, 158),
    },
]


def build_currency_model(arch: str, num_classes: int) -> nn.Module:
    if arch == "mobilenet_v3_small_gn":
        return models.mobilenet_v3_small(
            weights=None,
            num_classes=num_classes,
            norm_layer=lambda c: nn.GroupNorm(min(8, c), c),
        )
    if arch == "mobile_lite_dw":
        return MobileLiteDW(num_classes=num_classes)
    raise ValueError(f"Unsupported architecture: {arch}")


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/tahomabd.ttf", "C:/Windows/Fonts/segoeuib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _render_banknote_sample(spec: Dict[str, Any], rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Sinh ảnh tờ tiền polymer VNĐ giả lập với tỷ lệ ~2.15:1, cửa sổ polymer, số mệnh giá và biến dạng thực tế."""
    canvas_w, canvas_h = 440, 224
    bg_choice = rng.choice(["wood", "dark_desk", "neutral"])
    if bg_choice == "wood":
        base_bg = np.array([rng.randint(145, 185), rng.randint(112, 145), rng.randint(80, 110)], dtype=np.float32)
    elif bg_choice == "dark_desk":
        base_bg = np.array([rng.randint(50, 85), rng.randint(55, 90), rng.randint(60, 95)], dtype=np.float32)
    else:
        v = rng.randint(175, 225)
        base_bg = np.array([v, v - 4, v - 8], dtype=np.float32)
    canvas = np.clip(np.tile(base_bg, (canvas_h, canvas_w, 1)) + np_rng.normal(0, 6.0, (canvas_h, canvas_w, 3)), 0, 255).astype(np.uint8)

    note_w, note_h = 344, 160  # 2.15:1 aspect ratio
    base_rgb = tuple(max(0, min(255, c + rng.randint(-10, 10))) for c in spec["base_rgb"])
    dark_rgb = tuple(max(0, min(255, c + rng.randint(-10, 10))) for c in spec["dark_rgb"])
    accent_rgb = tuple(max(0, min(255, c + rng.randint(-10, 10))) for c in spec["accent_rgb"])

    note = Image.new("RGB", (note_w, note_h), base_rgb)
    draw = ImageDraw.Draw(note)

    # Hoa văn guilloche và dải bảo an
    for y in range(12, note_h - 10, 14):
        pts = [(x, y + int(4 * math.sin((x + y) * 0.05))) for x in range(10, note_w - 10, 16)]
        if len(pts) >= 2:
            draw.line(pts, fill=accent_rgb, width=1)
    draw.rectangle([0, 0, note_w - 1, note_h - 1], outline=dark_rgb, width=3)
    draw.rectangle([6, 6, note_w - 7, note_h - 7], outline=accent_rgb, width=1)

    is_front = rng.random() < 0.65
    if is_front:
        # Quốc huy / huy hiệu + chân dung cách điệu bên phải
        draw.ellipse([note_w - 92, 34, note_w - 28, 98], fill=accent_rgb, outline=dark_rgb, width=2)
        draw.ellipse([note_w - 72, 46, note_w - 48, 70], fill=base_rgb, outline=dark_rgb, width=2)
        # Cửa sổ polymer trong suốt ở góc dưới phải
        draw.rounded_rectangle([note_w - 106, note_h - 46, note_w - 24, note_h - 16], radius=10, fill=(235, 240, 244), outline=dark_rgb, width=2)
        # Quốc hiệu
        draw.text((78, 12), "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM", fill=dark_rgb, font=_load_font(10, bold=True))
    else:
        # Mặt sau: họa tiết kiến trúc / cảnh quan cách điệu ở giữa + cửa sổ polymer bên trái
        draw.rounded_rectangle([24, note_h - 46, 98, note_h - 16], radius=10, fill=(235, 240, 244), outline=dark_rgb, width=2)
        draw.rectangle([108, 42, 248, 108], fill=accent_rgb, outline=dark_rgb, width=2)
        draw.polygon([(115, 106), (160, 56), (205, 106)], fill=dark_rgb)
        draw.polygon([(170, 106), (208, 64), (242, 106)], fill=base_rgb)

    # Số mệnh giá lớn ở góc trên trái & dưới phải (hoặc trên phải)
    num_font_lg = _load_font(28, bold=True)
    num_font_md = _load_font(22, bold=True)
    text_font = _load_font(13, bold=True)

    digit_str = spec["formatted"] if rng.random() < 0.85 else spec["denom"]
    draw.text((16, 14), digit_str, fill=dark_rgb, font=num_font_lg)
    draw.text((note_w - 118, note_h - 42), digit_str, fill=dark_rgb, font=num_font_md)
    draw.text((18, note_h - 28), spec["text_vi"], fill=dark_rgb, font=text_font)

    # Nếp gấp polymer nhẹ
    if rng.random() < 0.5:
        fold_x = rng.randint(note_w // 3, 2 * note_w // 3)
        draw.line([(fold_x, 0), (fold_x + rng.randint(-8, 8), note_h)], fill=(245, 245, 245), width=2)

    # Che khuất nhẹ một cạnh/góc (giữ nguyên ít nhất 1 góc số mệnh giá)
    if rng.random() < 0.25:
        occ_w = rng.randint(24, 42)
        draw.rectangle([note_w - occ_w, 0, note_w, 42], fill=(210, 175, 145))

    if rng.random() < 0.40:
        note = note.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.8)))

    note_arr = np.asarray(note, dtype=np.uint8)

    # Perspective & rotation trên nền
    scale = rng.uniform(0.80, 1.02)
    angle = rng.uniform(-12.0, 12.0)
    center = (canvas_w / 2.0 + rng.uniform(-14, 14), canvas_h / 2.0 + rng.uniform(-10, 10))
    rad = math.radians(angle)
    hw, hh = (note_w * scale) / 2.0, (note_h * scale) / 2.0
    src_pts = np.float32([[0, 0], [note_w, 0], [note_w, note_h], [0, note_h]])
    corners = np.float32([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]])
    rot_m = np.float32([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    dst_pts = corners @ rot_m.T + np.float32(center)
    dst_pts += np_rng.uniform(-8.0, 8.0, size=(4, 2)).astype(np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(note_arr, M, (canvas_w, canvas_h))
    mask = cv2.warpPerspective(np.full((note_h, note_w), 255, dtype=np.uint8), M, (canvas_w, canvas_h))
    composed = np.where(mask[:, :, None] > 127, warped, canvas)

    alpha = rng.uniform(0.85, 1.15)
    beta = rng.uniform(-14, 14)
    composed = np.clip(composed.astype(np.float32) * alpha + beta + np_rng.normal(0, 3.5, composed.shape), 0, 255).astype(np.uint8)
    return composed


def generate_vnd_dataset(
    output_dir: Path = DEFAULT_DATASET_DIR,
    samples_per_class: int = 80,
    seed: int = 42,
) -> Path:
    """Sinh bộ ảnh tiền polymer VNĐ giả lập + file splits.csv (70/15/15) trong train_data/raw/vnd_currency/."""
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
    for spec in VND_DENOMINATIONS:
        denom = spec["denom"]
        cls_dir = output_dir / denom
        cls_dir.mkdir(parents=True, exist_ok=True)
        cls_splits = list(split_labels)
        rng.shuffle(cls_splits)

        for idx in range(samples_per_class):
            rgb = _render_banknote_sample(spec, rng, np_rng)
            img_path = cls_dir / f"vnd_{denom}_{idx:03d}.png"
            Image.fromarray(rgb, mode="RGB").save(img_path, format="PNG")
            try:
                rel_path = img_path.relative_to(BASE_DIR).as_posix()
            except ValueError:
                rel_path = str(img_path)
            rows.append(
                {
                    "filepath": rel_path,
                    "denomination_vnd": denom,
                    "split": cls_splits[idx],
                }
            )

    splits_csv = output_dir / "splits.csv"
    with splits_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filepath", "denomination_vnd", "split"])
        writer.writeheader()
        writer.writerows(rows)

    return splits_csv


class _VNDSplitDataset(Dataset):
    def __init__(self, rows: List[Tuple[Path, int]], transform: Any):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.rows[idx]
        with Image.open(path) as img:
            return self.transform(img.convert("RGB")), label


def _resolve_sample_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (BASE_DIR / p)


def _load_vnd_splits(splits_csv: Path, class_to_idx: Dict[str, int]) -> Dict[str, List[Tuple[Path, int]]]:
    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    with splits_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sp = row["split"].strip()
            denom = row["denomination_vnd"].strip()
            if sp in splits and denom in class_to_idx:
                splits[sp].append((_resolve_sample_path(row["filepath"]), class_to_idx[denom]))
    return splits


def train_currency_model(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    model_path: Path = DEFAULT_MODEL_PATH,
    arch: str = "mobilenet_v3_small_gn",
    epochs: int = 24,
    batch_size: int = 16,
    samples_per_class: int = 80,
    seed: int = 42,
    regenerate_data: bool = False,
) -> Dict[str, Any]:
    """Huấn luyện mô hình nhận diện mệnh giá tiền VNĐ và lưu vào models/vnd_currency_mobilenet.pth."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    splits_csv = dataset_dir / "splits.csv"
    if regenerate_data or not splits_csv.exists():
        splits_csv = generate_vnd_dataset(output_dir=dataset_dir, samples_per_class=samples_per_class, seed=seed)

    class_names = [spec["denom"] for spec in VND_DENOMINATIONS]
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    split_rows = _load_vnd_splits(splits_csv, class_to_idx)

    input_size = (112, 224)  # Giữ tỷ lệ ~2:1 của tờ tiền polymer VNĐ
    train_tf = transforms.Compose(
        [
            transforms.Resize(input_size),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
            transforms.RandomRotation(degrees=6),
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

    train_loader = DataLoader(_VNDSplitDataset(split_rows["train"], train_tf), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_VNDSplitDataset(split_rows["val"], eval_tf), batch_size=batch_size, shuffle=False)

    model = build_currency_model(arch=arch, num_classes=len(class_names))
    lr = 1.5e-3 if arch == "mobilenet_v3_small_gn" else 2.5e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = -1.0
    best_state = None
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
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

    test_metrics = evaluate_vnd_currency_benchmark(model_path=model_path, splits_csv=splits_csv, split="test")
    return {
        "model_path": str(model_path),
        "splits_csv": str(splits_csv),
        "arch": arch,
        "best_val_acc": round(best_val_acc, 4),
        "train_seconds": train_sec,
        "test_metrics": test_metrics,
    }


def evaluate_vnd_currency_benchmark(
    model_path: Optional[Path] = None,
    splits_csv: Optional[Path] = None,
    split: str = "test",
) -> Dict[str, Any]:
    """Đánh giá hiệu năng mô hình nhận diện tiền VNĐ trên tập test giữ lại."""
    m_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    csv_path = Path(splits_csv) if splits_csv else DEFAULT_SPLITS_CSV
    if not m_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {m_path}")
    if not csv_path.exists():
        raise FileNotFoundError(f"Splits CSV not found: {csv_path}")

    ckpt = torch.load(str(m_path), map_location="cpu", weights_only=False)
    class_names: List[str] = [str(c) for c in ckpt["class_names"]]
    arch: str = str(ckpt.get("arch", "mobilenet_v3_small_gn"))
    input_size = tuple(ckpt.get("input_size", [112, 224]))
    norm_mean = ckpt.get("norm_mean", NORM_MEAN)
    norm_std = ckpt.get("norm_std", NORM_STD)

    model = build_currency_model(arch=arch, num_classes=len(class_names))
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
            y_true.append(row["denomination_vnd"].strip())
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
    parser = argparse.ArgumentParser(description="Generate synthetic VND polymer banknote dataset and train MobileNetV3.")
    parser.add_argument("--arch", choices=["mobilenet_v3_small_gn", "mobile_lite_dw"], default="mobilenet_v3_small_gn")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--samples-per-class", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()

    res = train_currency_model(
        arch=args.arch,
        epochs=args.epochs,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
        regenerate_data=args.regenerate,
    )
    print(f"Saved VND currency model: {res['model_path']} ({res['arch']}, {res['train_seconds']}s)")
    print(f"Val acc: {res['best_val_acc']} | Test metrics: {res['test_metrics']}")


if __name__ == "__main__":
    main()
