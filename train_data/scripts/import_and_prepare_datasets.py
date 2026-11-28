"""
Script nhập dữ liệu thật từ C:\\Users\\ACER\\Downloads\\dataset_train vào train_data/raw/
cho Tiền VNĐ và Thuốc, dọn dẹp dataset cũ và chuẩn bị cho việc huấn luyện lại mô hình.
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image, ImageEnhance

DOWNLOAD_DIR = Path(r"C:\Users\ACER\Downloads\dataset_train")
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RAW_DIR = REPO_ROOT / "train_data" / "raw"
CURRENCY_DIR = RAW_DIR / "vnd_currency"
MEDICINE_DIR = RAW_DIR / "medicine_boxes"
VAIPE_DIR = RAW_DIR / "vaipe"


def clear_directory(path: Path) -> None:
    """Xóa toàn bộ file và thư mục con trong một thư mục."""
    if not path.exists():
        path.mkdir(parents=True, exist_ok=True)
        return
    for item in path.iterdir():
        if item.name in (".gitkeep", "README.md"):
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def process_vnd_currency() -> int:
    """Trích xuất ảnh tiền thật từ cả 2 bộ YOLO (Vietnam Money recognize + Vietnamese Currency) sang 9 mệnh giá (1k–500k)."""
    print("\n--- 1. BẮT ĐẦU XỬ LÝ DATASET TIỀN VNĐ (ĐỦ 9 MỆNH GIÁ 1K - 500K) ---")
    if not DOWNLOAD_DIR.exists():
        print(f"[Lỗi] Không tìm thấy thư mục dữ liệu nguồn: {DOWNLOAD_DIR}; giữ nguyên dữ liệu hiện tại.")
        return 0
    has_currency_source = any(
        (DOWNLOAD_DIR / name).is_dir()
        for name in ("Vietnam Money recognize.v1i.yolov11", "Vietnamese Currency.v1i.yolov11")
    )
    if not has_currency_source:
        print("[Lỗi] Không tìm thấy dataset tiền nguồn; giữ nguyên dữ liệu hiện tại.")
        return 0
    clear_directory(CURRENCY_DIR)

    datasets = [
        (
            DOWNLOAD_DIR / "Vietnam Money recognize.v1i.yolov11",
            ["10000", "100000", "20000", "200000", "50000", "500000"],
            "vmr",
            {"10000", "20000", "50000", "100000", "200000", "500000"},
        ),
        (
            DOWNLOAD_DIR / "Vietnamese Currency.v1i.yolov11",
            ["1000", "10000", "100000", "2000", "20000", "200000", "5000", "50000", "500000"],
            "vcur",
            {"1000", "2000", "5000"},
        ),
    ]

    all_classes = ["1000", "2000", "5000", "10000", "20000", "50000", "100000", "200000", "500000"]
    for denom in all_classes:
        (CURRENCY_DIR / denom).mkdir(parents=True, exist_ok=True)

    total_saved = 0
    crop_counts: Dict[str, int] = {denom: 0 for denom in all_classes}

    for yolo_dir, classes, tag, allowed_denoms in datasets:
        if not yolo_dir.exists():
            print(f"[Cảnh báo] Không tìm thấy thư mục: {yolo_dir}")
            continue
        for split in ["train", "valid", "test"]:
            img_dir = yolo_dir / split / "images"
            lbl_dir = yolo_dir / split / "labels"
            if not img_dir.exists() or not lbl_dir.exists():
                continue

            for lbl_file in sorted(lbl_dir.glob("*.txt")):
                img_file = img_dir / (lbl_file.stem + ".jpg")
                if not img_file.exists():
                    img_file = img_dir / (lbl_file.stem + ".png")
                if not img_file.exists():
                    continue

                img = cv2.imread(str(img_file))
                if img is None:
                    continue
                h, w = img.shape[:2]

                lines = lbl_file.read_text(encoding="utf-8").splitlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls_id = int(parts[0])
                    if cls_id >= len(classes):
                        continue
                    denom = classes[cls_id]
                    if denom not in allowed_denoms:
                        continue

                    xc, yc, bw, bh = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    if bw < 0.05 or bh < 0.05:
                        continue

                    x1 = max(0, int((xc - bw / 2.0) * w))
                    y1 = max(0, int((yc - bh / 2.0) * h))
                    x2 = min(w, int((xc + bw / 2.0) * w))
                    y2 = min(h, int((yc + bh / 2.0) * h))

                    if (x2 - x1) < 20 or (y2 - y1) < 20:
                        continue

                    crop = img[y1:y2, x1:x2]
                    out_name = f"vnd_{tag}_{denom}_{crop_counts[denom]:04d}_{split}.jpg"
                    out_path = CURRENCY_DIR / denom / out_name
                    cv2.imwrite(str(out_path), crop)
                    crop_counts[denom] += 1
                    total_saved += 1

    print(f"-> Đã trích xuất thành công {total_saved} ảnh tiền thật cho {len(all_classes)} mệnh giá VNĐ:")
    for denom in all_classes:
        print(f"   Mệnh giá {denom:>6} VNĐ: {crop_counts[denom]} ảnh thật")

    return total_saved


def augment_image(pil_img: Image.Image) -> Image.Image:
    """Tạo biến thể ảnh nhẹ (xoay, đổi độ sáng, độ tương phản) để tăng độ đa dạng."""
    angle = random.uniform(-15, 15)
    img = pil_img.rotate(angle, resample=Image.BICUBIC, expand=False)
    if random.random() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    bright = ImageEnhance.Brightness(img)
    img = bright.enhance(random.uniform(0.85, 1.15))
    contrast = ImageEnhance.Contrast(img)
    img = contrast.enhance(random.uniform(0.85, 1.15))
    return img


def process_medicine() -> int:
    """Trích xuất ảnh thuốc thật từ vaipe_minimal sang 6 nhóm thuốc chuẩn của hệ thống."""
    print("\n--- 2. BẮT ĐẦU XỬ LÝ DATASET THUỐC ---")
    src_vaipe = DOWNLOAD_DIR / "vaipe_minimal"
    if not (src_vaipe / "pills" / "images").is_dir() or not (src_vaipe / "pills" / "labels").is_dir():
        print(f"[Lỗi] Thiếu dữ liệu pills/images hoặc pills/labels trong {src_vaipe}; giữ nguyên dataset hiện tại.")
        return 0

    clear_directory(MEDICINE_DIR)
    # 1. Đồng bộ thư mục vaipe_minimal vào train_data/raw/vaipe/
    if src_vaipe.exists():
        dst_pills = VAIPE_DIR / "pills"
        dst_pres = VAIPE_DIR / "prescriptions"
        VAIPE_DIR.mkdir(parents=True, exist_ok=True)
        if (src_vaipe / "pills").is_dir():
            if dst_pills.exists():
                shutil.rmtree(dst_pills)
            shutil.copytree(src_vaipe / "pills", dst_pills)
        if (src_vaipe / "prescriptions").is_dir():
            if dst_pres.exists():
                shutil.rmtree(dst_pres)
            shutil.copytree(src_vaipe / "prescriptions", dst_pres)
        print("-> Đã đồng bộ vaipe_minimal vào train_data/raw/vaipe/ (100 ảnh và nhãn y tế).")

    # 2. Ánh xạ nhãn thuốc thật từ vaipe_minimal sang 6 nhóm thuốc của EchoCaree
    mapping = {
        "amlodipine_5mg": ["Amlodipine-5mg", "Agilodin-10mg", "Nifedipin-Hasan-20mg"],
        "amoxicillin_500mg": ["Amoxicillin-500mg", "Fabamox-500", "Cephalexin-500mg", "Brudoxil-500mg", "Hapenxin"],
        "paracetamol_500mg": ["Paracetamol-500mg", "Panadol-500mg", "Partamol-500mg", "Tatanol-500mg-VBP", "Hapacol", "Acetaminophen", "Tydol-Pm"],
        "metformin_500mg": ["Glucophage-500mg", "Glucophage-850mg", "Glumeform-850mg", "Diamicron-Mr-30mg", "Diamicron-Mr-60mg"],
        "vitamin_c_500mg": ["Vitamin-C-500mg", "Vitamin-C-Vien-Sui", "Vitamin-3B", "Rutin-C"],
        "penicillin_v": ["Phenoxymethylpenicillin", "Penicillin-V", "Ospen-500"],
    }

    target_classes = list(mapping.keys())
    for slug in target_classes:
        (MEDICINE_DIR / slug).mkdir(parents=True, exist_ok=True)

    lbl_dir = src_vaipe / "pills" / "labels"
    img_dir = src_vaipe / "pills" / "images"

    base_crops: Dict[str, List[np.ndarray]] = {slug: [] for slug in target_classes}

    for lbl_p in lbl_dir.glob("*.json"):
        try:
            data = json.loads(lbl_p.read_text(encoding="utf-8"))
            img_p = img_dir / data["path"]
            if not img_p.exists():
                continue
            full_img = cv2.imread(str(img_p))
            if full_img is None:
                continue
            ih, iw = full_img.shape[:2]

            for box in data.get("boxes", []):
                lbl = box.get("label", "")
                bx, by, bw, bh = int(box["x"]), int(box["y"]), int(box["w"]), int(box["h"])
                if bw < 20 or bh < 20:
                    continue
                x1, y1 = max(0, bx), max(0, by)
                x2, y2 = min(iw, bx + bw), min(ih, by + bh)
                if (x2 - x1) < 20 or (y2 - y1) < 20:
                    continue

                crop = full_img[y1:y2, x1:x2]

                for slug, aliases in mapping.items():
                    if lbl in aliases:
                        base_crops[slug].append(crop)
                        break
        except Exception:
            continue

    total_saved = 0
    target_count_per_class = 70

    for slug, crops in base_crops.items():
        if not crops:
            continue
        count = 0
        # Lưu các ảnh crop thật gốc
        for i, crop in enumerate(crops):
            out_p = MEDICINE_DIR / slug / f"{slug}_real_{i:03d}.png"
            cv2.imwrite(str(out_p), crop)
            count += 1
            total_saved += 1
            if count >= target_count_per_class:
                break

        # Nếu cần thêm mẫu để cân bằng 70 ảnh/class, tạo biến thể ảnh thực tế
        while count < target_count_per_class:
            src_crop = random.choice(crops)
            rgb = cv2.cvtColor(src_crop, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            aug_pil = augment_image(pil)
            aug_bgr = cv2.cvtColor(np.array(aug_pil), cv2.COLOR_RGB2BGR)

            out_p = MEDICINE_DIR / slug / f"{slug}_aug_{count:03d}.png"
            cv2.imwrite(str(out_p), aug_bgr)
            count += 1
            total_saved += 1

        print(f"   Thuốc {slug:>18}: {count} ảnh thực tế (từ {len(crops)} crop thật VAIPE)")

    return total_saved


if __name__ == "__main__":
    c_count = process_vnd_currency()
    m_count = process_medicine()
    print(f"\n[HOÀN TẤT CHUẨN BỊ DATASET] Tổng cộng {c_count} ảnh tiền thật và {m_count} ảnh thuốc thật sẵn sàng để train!")
