"""
Script tải và đồng bộ metadata, nhãn và ảnh mẫu từ bộ dữ liệu y tế VAIPE
(VinUni-Illinois Smart Health Center & VinIF) phục vụ nhận diện thuốc tiếng Việt.

Nguồn học thuật:
- VinUni-Illinois Smart Health Center (VISHC) - VAIPE Project: https://vaipe.health/
- Kaggle vaipepill2022 / Roboflow Universe vaipe-108 / GitHub VAIPE-Challenge-2022
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent.parent
VAIPE_DIR = BASE_DIR / "train_data" / "raw" / "vaipe"
METADATA_DIR = VAIPE_DIR / "metadata"
SAMPLE_DIR = VAIPE_DIR / "sample_images"
TESTSET_DIR = VAIPE_DIR / "testset"

VAIPE_URLS = {
    "mapping_standard": "https://raw.githubusercontent.com/lynguyenminh/VAIPE2022.Medicine-Pill-Image-Recognition/master/data/mapping_standard.json",
    "class_names": "https://raw.githubusercontent.com/hungcao0402/UIT4meow_VAIPE/main/yolov7/class.txt",
    "pill_pres_map": "https://raw.githubusercontent.com/lynguyenminh/VAIPE2022.Medicine-Pill-Image-Recognition/master/data/testset/pill_pres_map.json",
    "sample_1": "https://raw.githubusercontent.com/VAIPE-Challenge-2022/ai4vn-vaipe-baseline/main/data/images/image1.jpg",
    "sample_2": "https://raw.githubusercontent.com/VAIPE-Challenge-2022/ai4vn-vaipe-baseline/main/data/images/image2.jpg",
    "sample_3": "https://raw.githubusercontent.com/VAIPE-Challenge-2022/ai4vn-vaipe-baseline/main/data/images/image3.jpg",
    "pres_sample_0": "https://raw.githubusercontent.com/lynguyenminh/VAIPE2022.Medicine-Pill-Image-Recognition/master/data/testset/prescription/image/VAIPE_P_TEST_NEW_0.png",
    "pres_sample_1": "https://raw.githubusercontent.com/lynguyenminh/VAIPE2022.Medicine-Pill-Image-Recognition/master/data/testset/prescription/image/VAIPE_P_TEST_NEW_1.png",
}


def download_file(url: str, dest_path: Path, timeout: int = 30) -> bool:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Wayfinder-VAIPE-Ingest/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read()
            dest_path.write_bytes(data)
        print(f"  [OK] Đã tải: {dest_path.name} ({len(data)} bytes)")
        return True
    except Exception as e:
        print(f"  [WARN] Không thể tải {url}: {e}", file=sys.stderr)
        return False


def sync_vaipe_metadata(force: bool = False) -> Dict[str, Any]:
    """Tải và lưu cấu trúc metadata chuẩn 108 lớp của VAIPE."""
    METADATA_DIR.mkdir(parents=True, exist_ok=True)
    print("--> Bắt đầu đồng bộ Metadata VAIPE (VinUni/VinIF)...")

    map_path = METADATA_DIR / "mapping_standard.json"
    names_path = METADATA_DIR / "class_names.txt"
    pres_map_path = METADATA_DIR / "pill_pres_map.json"

    if force:
        for p in (map_path, names_path, pres_map_path):
            if p.exists():
                p.unlink()

    download_file(VAIPE_URLS["mapping_standard"], map_path)
    download_file(VAIPE_URLS["class_names"], names_path)
    download_file(VAIPE_URLS["pill_pres_map"], pres_map_path)

    stats: Dict[str, Any] = {"num_classes": 0, "categories": []}
    if map_path.exists():
        try:
            mapping = json.loads(map_path.read_text(encoding="utf-8"))
            stats["num_classes"] = len(mapping)
            stats["categories"] = list(mapping.keys())
            print(f"  -> Đã xác thực metadata: {len(mapping)} lớp thuốc chuẩn VAIPE.")
        except Exception as e:
            print(f"  [ERR] Lỗi đọc mapping_standard.json: {e}")

    return stats


def sync_vaipe_sample_images(force: bool = False) -> List[Path]:
    """Tải ảnh mẫu thực tế từ các nguồn công khai của VAIPE."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    TESTSET_DIR.mkdir(parents=True, exist_ok=True)
    pres_dir = TESTSET_DIR / "prescription"
    pres_dir.mkdir(parents=True, exist_ok=True)

    print("--> Bắt đầu đồng bộ ảnh mẫu thực tế VAIPE...")
    saved: List[Path] = []

    targets = [
        (VAIPE_URLS["sample_1"], SAMPLE_DIR / "vaipe_sample_1.jpg"),
        (VAIPE_URLS["sample_2"], SAMPLE_DIR / "vaipe_sample_2.jpg"),
        (VAIPE_URLS["sample_3"], SAMPLE_DIR / "vaipe_sample_3.jpg"),
        (VAIPE_URLS["pres_sample_0"], pres_dir / "VAIPE_P_TEST_NEW_0.png"),
        (VAIPE_URLS["pres_sample_1"], pres_dir / "VAIPE_P_TEST_NEW_1.png"),
    ]

    for url, path in targets:
        if force and path.exists():
            path.unlink()
        if download_file(url, path):
            saved.append(path)

    print(f"  -> Đã lưu {len(saved)} ảnh mẫu thực tế vào {VAIPE_DIR.relative_to(BASE_DIR)}.")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Tải metadata và ảnh mẫu từ VAIPE (VinUni/VinIF).")
    parser.add_argument("--force", action="store_true", help="Ghi đè dữ liệu cũ nếu đã tồn tại.")
    parser.add_argument("--metadata-only", action="store_true", help="Chỉ tải file metadata và nhãn.")
    args = parser.parse_args()

    meta_stats = sync_vaipe_metadata(force=args.force)
    if not args.metadata_only:
        sync_vaipe_sample_images(force=args.force)

    print("\n[HOÀN TẤT] Đồng bộ dataset VAIPE hoàn thành thành công.")
    print(f"Số lượng lớp thuốc chuẩn VAIPE: {meta_stats.get('num_classes', 0)}")


if __name__ == "__main__":
    main()
