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
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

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
    VALID_IMAGE_EXTS,
    _set_batchnorm_eval,
    _stratified_split_labels,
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


def _format_vnd_split_filepath(img_path: Path, dataset_dir: Path) -> str:
    try:
        return img_path.relative_to(BASE_DIR).as_posix()
    except ValueError:
        pass
    try:
        return img_path.relative_to(dataset_dir).as_posix()
    except ValueError:
        return str(img_path)


def generate_vnd_dataset(
    output_dir: Path = DEFAULT_DATASET_DIR,
    samples_per_class: int = 80,
    seed: int = 42,
) -> Path:
    """Sinh bộ ảnh tiền polymer VNĐ giả lập + file splits.csv (70/15/15) trong train_data/raw/vnd_currency/."""
    if samples_per_class < 3:
        raise ValueError("samples_per_class must be >= 3")
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, str]] = []
    for spec in VND_DENOMINATIONS:
        denom = spec["denom"]
        cls_dir = output_dir / denom
        cls_dir.mkdir(parents=True, exist_ok=True)
        cls_splits = _stratified_split_labels(samples_per_class, rng)

        for idx in range(samples_per_class):
            rgb = _render_banknote_sample(spec, rng, np_rng)
            img_path = cls_dir / f"vnd_{denom}_{idx:03d}.png"
            Image.fromarray(rgb, mode="RGB").save(img_path, format="PNG")
            rows.append(
                {
                    "filepath": _format_vnd_split_filepath(img_path, output_dir),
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


def _sort_denom_key(name: str) -> Tuple[int, Any]:
    return (0, int(name)) if name.isdigit() else (1, name)


def discover_and_validate_currency_dataset(dataset_dir: Path) -> Dict[str, Any]:
    """Quét động các thư mục <denomination>/ và kiểm tra ảnh bằng Pillow."""
    dataset_dir = Path(dataset_dir)
    errors: List[str] = []
    corrupt_files: List[Tuple[str, str]] = []
    images_by_denom: Dict[str, List[Path]] = {}
    class_counts: Dict[str, int] = {}

    if not dataset_dir.exists() or not dataset_dir.is_dir():
        errors.append(
            f"Thư mục dataset tiền VNĐ không tồn tại: {dataset_dir}. "
            "Hãy đặt các thư mục <menh_gia>/*.jpg|png vào đây hoặc chạy với --regenerate-synthetic."
        )
        return {
            "valid": False,
            "dataset_dir": str(dataset_dir),
            "classes": [],
            "class_counts": {},
            "images_by_denom": {},
            "total_images": 0,
            "corrupt_files": [],
            "errors": errors,
        }

    subdirs = sorted(
        [p for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))],
        key=lambda p: _sort_denom_key(p.name),
    )
    for cls_dir in subdirs:
        denom = cls_dir.name
        if not denom.isascii() or not denom.isdigit() or int(denom) <= 0:
            errors.append(
                f"Tên thư mục mệnh giá tiền không hợp lệ '{denom}': phải là số nguyên dương "
                f"(ví dụ: 10000, 20000, 50000, 100000, 200000, 500000)."
            )
            continue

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
            images_by_denom[denom] = valid_imgs
            class_counts[denom] = len(valid_imgs)
        else:
            class_counts[denom] = 0
            errors.append(
                f"Thư mục mệnh giá '{denom}' không có ảnh hợp lệ nào trong {cls_dir} "
                "(hãy thêm ảnh hoặc xóa thư mục rỗng)."
            )

    if len(images_by_denom) < 2:
        errors.append(
            f"Cần ít nhất 2 thư mục mệnh giá có ảnh hợp lệ trong {dataset_dir} "
            f"(hiện có {len(images_by_denom)}). Hãy đặt thêm thư mục <menh_gia>/ hoặc truyền --regenerate-synthetic."
        )

    return {
        "valid": len(errors) == 0,
        "dataset_dir": str(dataset_dir),
        "classes": list(images_by_denom.keys()),
        "class_counts": class_counts,
        "images_by_denom": images_by_denom,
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


def _is_vnd_splits_csv_in_sync(
    splits_csv: Path,
    dataset_dir: Path,
    images_by_denom: Dict[str, List[Path]],
) -> bool:
    if not splits_csv.exists():
        return False
    expected_paths: Dict[Path, str] = {}
    for denom, paths in images_by_denom.items():
        for p in paths:
            expected_paths[p.resolve()] = denom

    try:
        with splits_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            if not {"filepath", "denomination_vnd", "split"}.issubset(fields):
                return False
            seen: Set[Path] = set()
            for row in reader:
                sp = (row.get("split") or "").strip()
                denom = (row.get("denomination_vnd") or "").strip()
                if sp not in ("train", "val", "test"):
                    return False
                resolved = _resolve_sample_path(row["filepath"], dataset_dir=dataset_dir)
                if not resolved.exists():
                    return False
                resolved_abs = resolved.resolve()
                if resolved_abs not in expected_paths or resolved_abs in seen:
                    return False
                if denom != expected_paths[resolved_abs]:
                    return False
                seen.add(resolved_abs)
            return seen == set(expected_paths.keys())
    except Exception:
        return False


def _generate_vnd_splits_csv_from_folders(
    dataset_dir: Path,
    images_by_denom: Dict[str, List[Path]],
    seed: int = 42,
) -> Path:
    rng = random.Random(seed)
    rows: List[Dict[str, str]] = []
    for denom in sorted(images_by_denom.keys(), key=_sort_denom_key):
        paths = list(images_by_denom[denom])
        rng.shuffle(paths)
        split_labels = _stratified_split_labels(len(paths), rng)
        for img_path, split_name in zip(paths, split_labels):
            rows.append(
                {
                    "filepath": _format_vnd_split_filepath(img_path, dataset_dir),
                    "denomination_vnd": denom,
                    "split": split_name,
                }
            )
    splits_csv = dataset_dir / "splits.csv"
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


def _load_vnd_splits(
    splits_csv: Path,
    class_to_idx: Dict[str, int],
    dataset_dir: Optional[Path] = None,
) -> Dict[str, List[Tuple[Path, int]]]:
    splits: Dict[str, List[Tuple[Path, int]]] = {"train": [], "val": [], "test": []}
    ds_dir = dataset_dir if dataset_dir is not None else splits_csv.parent
    with splits_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sp = (row.get("split") or "").strip()
            denom = (row.get("denomination_vnd") or "").strip()
            if sp in splits and denom in class_to_idx:
                splits[sp].append((_resolve_sample_path(row["filepath"], dataset_dir=ds_dir), class_to_idx[denom]))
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
    lr: Optional[float] = None,
    resplit: bool = False,
) -> Dict[str, Any]:
    """Huấn luyện mô hình nhận diện mệnh giá tiền VNĐ và lưu vào models/vnd_currency_mobilenet.pth."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset_dir = Path(dataset_dir)
    if regenerate_data:
        generate_vnd_dataset(output_dir=dataset_dir, samples_per_class=samples_per_class, seed=seed)

    info = discover_and_validate_currency_dataset(dataset_dir)
    if not info["valid"]:
        raise ValueError("; ".join(info["errors"]))

    splits_csv = dataset_dir / "splits.csv"
    if regenerate_data or resplit or not _is_vnd_splits_csv_in_sync(splits_csv, dataset_dir, info["images_by_denom"]):
        splits_csv = _generate_vnd_splits_csv_from_folders(dataset_dir, info["images_by_denom"], seed=seed)

    class_names = list(info["classes"])
    class_to_idx = {name: i for i, name in enumerate(class_names)}
    split_rows = _load_vnd_splits(splits_csv, class_to_idx, dataset_dir=dataset_dir)
    if not split_rows["train"]:
        raise ValueError(f"Không có mẫu train hợp lệ trong {splits_csv}")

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

    train_count = len(split_rows["train"])
    drop_last = train_count > batch_size and (train_count % batch_size == 1)
    train_loader = DataLoader(
        _VNDSplitDataset(split_rows["train"], train_tf),
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
    )
    val_rows = split_rows["val"] if split_rows["val"] else split_rows["train"]
    val_loader = DataLoader(_VNDSplitDataset(val_rows, eval_tf), batch_size=batch_size, shuffle=False)

    model = build_currency_model(arch=arch, num_classes=len(class_names))
    effective_lr = float(lr) if lr is not None else (1.5e-3 if arch == "mobilenet_v3_small_gn" else 2.5e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=effective_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_acc = -1.0
    best_state = None
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            if xb.shape[0] < 2:
                _set_batchnorm_eval(model, True)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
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

    test_metrics = evaluate_vnd_currency_benchmark(model_path=model_path, splits_csv=splits_csv, split="test")
    return {
        "model_path": str(model_path),
        "splits_csv": str(splits_csv),
        "arch": arch,
        "class_names": class_names,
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

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if (row.get("split") or "").strip() == split]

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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kiểm tra dữ liệu ảnh tiền polymer VNĐ và huấn luyện mô hình phân loại."
    )
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR, help="Thư mục chứa các folder <menh_gia>/")
    parser.add_argument(
        "--output-model",
        "--model-path",
        dest="output_model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Đường dẫn lưu checkpoint .pth",
    )
    parser.add_argument("--arch", choices=["mobilenet_v3_small_gn", "mobile_lite_dw"], default="mobilenet_v3_small_gn")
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
        info = discover_and_validate_currency_dataset(args.dataset_dir)
        splits_csv = args.dataset_dir / "splits.csv"
        in_sync = _is_vnd_splits_csv_in_sync(splits_csv, args.dataset_dir, info["images_by_denom"]) if info["valid"] else False
        print(
            f"[VALIDATE CURRENCY] dir={info['dataset_dir']} valid={info['valid']} "
            f"classes={len(info['classes'])} images={info['total_images']} splits_in_sync={in_sync}"
        )
        for denom, cnt in info["class_counts"].items():
            print(f"  - {denom}: {cnt} images")
        for err in info["errors"]:
            print(f"  [ERR] {err}", file=sys.stderr)
        return 0 if info["valid"] else 1

    try:
        res = train_currency_model(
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
        print(f"[ERR] Huấn luyện mô hình tiền VNĐ thất bại: {exc}", file=sys.stderr)
        return 1

    print(f"Saved VND currency model: {res['model_path']} ({res['arch']}, {res['train_seconds']}s)")
    print(f"Classes ({len(res['class_names'])}): {res['class_names']}")
    print(f"Val acc: {res['best_val_acc']} | Test metrics: {res['test_metrics']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
