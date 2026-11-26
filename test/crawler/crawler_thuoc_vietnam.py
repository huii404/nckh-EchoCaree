"""
Script cào và xây dựng tập dữ liệu thuốc Việt Nam:
1. Thuốc dạng kem bôi da / thuốc mỡ (Silkron, Gentrisone, Fucidin, Bepanthen, Kedermfa, Yoosun, Flucinar...)
2. Vỉ thuốc to (Vỉ Panadol Extra đỏ, Vỉ Augmentin 1g, Vỉ Berocca viên sủi, Vỉ Boganic, Vỉ Klamentin, Vỉ Alphachoay...)

Dữ liệu được lưu trữ trực tiếp vào test/dataset_thuoc/ kèm file metadata.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import ssl
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT_BASE = REPO_ROOT / "test" / "crawler" / "dataset_thuoc"
KEM_BOI_DIR = OUTPUT_BASE / "kem_boi"
VI_TO_DIR = OUTPUT_BASE / "vi_thuoc_to"

ctx = ssl._create_unverified_context()
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8",
}

# Danh mục thuốc dạng kem bôi tiêu biểu tại Việt Nam
KEM_BOI_QUERIES = [
    ("gentrisone", "Thuốc kem bôi da Gentrisone 10g điều trị viêm da, nấm da"),
    ("silkron", "Thuốc bôi da Silkron tuýp 10g trị nấm và dị ứng"),
    ("fucidin", "Thuốc mỡ kháng sinh Fucidin / Fucicort bôi ngoài da"),
    ("bepanthen", "Kem bôi da trị hăm ngứa Bepanthen Balm"),
    ("kedermfa", "Thuốc kem bôi nấm ngứa Kedermfa mỡ trăn"),
    ("yoosun rau ma", "Kem bôi da Yoosun rau má làm dịu mẩn ngứa"),
    ("flucinar", "Thuốc mỡ tra da Flucinar 15g"),
    ("canesten kem", "Kem bôi Canesten trị nấm da"),
    ("kem boi da", "Các loại kem bôi da da liễu phổ biến"),
]

# Danh mục vỉ thuốc to tiêu biểu tại Việt Nam
VI_TO_QUERIES = [
    ("panadol extra", "Vỉ thuốc Panadol Extra đỏ giảm đau hạ sốt"),
    ("augmentin 1g", "Vỉ thuốc kháng sinh Augmentin 1g vỉ nhôm to"),
    ("klamentin", "Vỉ thuốc Klamentin 875/125 vỉ nhôm cỡ lớn"),
    ("berocca vien sui", "Vỉ viên sủi Berocca Performance to"),
    ("boganic nang mem", "Vỉ thuốc bổ gan Boganic viên nang mềm to"),
    ("alphachoay", "Vỉ thuốc kháng viêm chống phù nề Alphachoay"),
    ("efferalgan sui", "Vỉ viên sủi Efferalgan 500mg cỡ lớn"),
    ("vi thuoc tay", "Vỉ thuốc tây dạng tấm to nhiều viên"),
]


def search_ngocanh_catalog(keyword: str) -> List[Tuple[str, str]]:
    """Tìm kiếm sản phẩm trên hệ thống danh mục nhathuocngocanh.com."""
    encoded = urllib.parse.quote(keyword)
    url = f"https://nhathuocngocanh.com/?s={encoded}&post_type=product"
    req = urllib.request.Request(url, headers=HEADERS)
    results: List[Tuple[str, str]] = []
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        print(f"  [Lỗi kết nối Ngọc Anh] {keyword}: {exc}")
        return results

    matches = re.findall(
        r'<img[^>]+src=["\']([^"\']+\.(?:jpg|png|webp|jpeg))["\'][^>]*alt=["\']([^"\']+)["\']',
        html,
    )
    for src, alt in matches:
        if any(skip in src.lower() for skip in ["logo", "banner", "icon", "slider", "avatar"]):
            continue
        alt_clean = alt.strip()
        if len(alt_clean) >= 3 and src.startswith("http"):
            results.append((alt_clean, src))
    return results


def search_thuocbietduoc_catalog(keyword: str) -> List[Tuple[str, str]]:
    """Tìm kiếm sản phẩm trên cổng thông tin thuốc thuocbietduoc.com.vn."""
    encoded = urllib.parse.quote(keyword)
    url = f"https://www.thuocbietduoc.com.vn/thuoc/drgsearch.aspx?opt=all&val={encoded}"
    req = urllib.request.Request(url, headers=HEADERS)
    results: List[Tuple[str, str]] = []
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=10) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
    except Exception as exc:
        return results

    matches = re.findall(
        r'<img[^>]+src=["\']([^"\']+\.(?:jpg|png|webp|jpeg))["\'][^>]*alt=["\']([^"\']+)["\']',
        html,
    )
    for src, alt in matches:
        if any(skip in src.lower() for skip in ["logo", "banner", "icon", "adv", "footer"]):
            continue
        alt_clean = alt.strip()
        full_url = src if src.startswith("http") else f"https://www.thuocbietduoc.com.vn{src}"
        if len(alt_clean) >= 3:
            results.append((alt_clean, full_url))
    return results


def download_and_validate_image(
    img_url: str,
    dest_path: Path,
    min_size: int = 120,
) -> Optional[Dict[str, Any]]:
    """Tải và kiểm tra tính toàn vẹn của ảnh qua thư viện Pillow."""
    try:
        req = urllib.request.Request(img_url, headers=HEADERS)
        with urllib.request.urlopen(req, context=ctx, timeout=12) as response:
            data = response.read()
        if not data or len(data) < 1024:
            return None

        # Ghi tạm ra file
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(data)

        # Kiểm định bằng Pillow
        with Image.open(dest_path) as im:
            w, h = im.size
            fmt = im.format
            mode = im.mode
            if w < min_size or h < min_size:
                dest_path.unlink(missing_ok=True)
                return None
            # Chuyển đổi và lưu lại dạng JPEG chuẩn để loại bỏ WebP lỗi
            rgb = im.convert("RGB")
            rgb.save(dest_path, "JPEG", quality=92)

        return {
            "width": w,
            "height": h,
            "format": fmt,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest()[:16],
        }
    except Exception:
        dest_path.unlink(missing_ok=True)
        return None


def run_crawler(max_images_per_category: int = 25) -> Dict[str, Any]:
    """Chạy toàn bộ tiến trình thu thập dữ liệu thuốc Việt Nam."""
    print("=" * 70)
    print("KHỞI CHẠY BỘ CÀO DATASET THUỐC VIỆT NAM (KEM BÔI & VỈ THUỐC TO)")
    print(f"Thư mục đích: {OUTPUT_BASE}")
    print("=" * 70)

    KEM_BOI_DIR.mkdir(parents=True, exist_ok=True)
    VI_TO_DIR.mkdir(parents=True, exist_ok=True)

    metadata: List[Dict[str, Any]] = []
    seen_urls: set[str] = set()

    # 1. Cào nhóm thuốc kem bôi
    print("\n[PHẦN 1] Bắt đầu cào nhóm THUỐC DẠNG KEM BÔI DA...")
    kem_count = 0
    for query, description in KEM_BOI_QUERIES:
        if kem_count >= max_images_per_category:
            break
        print(f"-> Truy vấn: '{query}'...")
        items = search_ngocanh_catalog(query) + search_thuocbietduoc_catalog(query)
        for alt_title, img_url in items:
            if img_url in seen_urls:
                continue
            seen_urls.add(img_url)

            filename = f"kem_boi_{kem_count:03d}.jpg"
            save_path = KEM_BOI_DIR / filename
            val = download_and_validate_image(img_url, save_path)
            if val:
                meta_item = {
                    "id": f"kem_boi_{kem_count:03d}",
                    "filename": filename,
                    "filepath": str(save_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "category": "kem_boi",
                    "drug_name": alt_title,
                    "query_term": query,
                    "description": description,
                    "source_url": img_url,
                    "image_meta": val,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                metadata.append(meta_item)
                kem_count += 1
                print(f"   [ĐÃ LƯU] #{kem_count:02d}: {alt_title[:45]} ({val['width']}x{val['height']})")
                if kem_count >= max_images_per_category:
                    break
        time.sleep(0.5)

    # 2. Cào nhóm vỉ thuốc to
    print("\n[PHẦN 2] Bắt đầu cào nhóm VỈ THUỐC TO...")
    vi_count = 0
    for query, description in VI_TO_QUERIES:
        if vi_count >= max_images_per_category:
            break
        print(f"-> Truy vấn: '{query}'...")
        items = search_ngocanh_catalog(query) + search_thuocbietduoc_catalog(query)
        for alt_title, img_url in items:
            if img_url in seen_urls:
                continue
            seen_urls.add(img_url)

            filename = f"vi_to_{vi_count:03d}.jpg"
            save_path = VI_TO_DIR / filename
            val = download_and_validate_image(img_url, save_path)
            if val:
                meta_item = {
                    "id": f"vi_to_{vi_count:03d}",
                    "filename": filename,
                    "filepath": str(save_path.relative_to(REPO_ROOT)).replace("\\", "/"),
                    "category": "vi_thuoc_to",
                    "drug_name": alt_title,
                    "query_term": query,
                    "description": description,
                    "source_url": img_url,
                    "image_meta": val,
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                metadata.append(meta_item)
                vi_count += 1
                print(f"   [ĐÃ LƯU] #{vi_count:02d}: {alt_title[:45]} ({val['width']}x{val['height']})")
                if vi_count >= max_images_per_category:
                    break
        time.sleep(0.5)

    # 3. Ghi file metadata.json
    meta_path = OUTPUT_BASE / "metadata.json"
    summary_report = {
        "dataset_name": "EchoCaree Vietnam Medicines Dataset (Creams & Large Blisters)",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_images": len(metadata),
        "categories": {
            "kem_boi": kem_count,
            "vi_thuoc_to": vi_count,
        },
        "items": metadata,
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(summary_report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("HOÀN TẤT TIẾN TRÌNH THU THẬP DỮ LIỆU THUỐC!")
    print(f"- Thuốc dạng kem bôi: {kem_count} ảnh lưu tại {KEM_BOI_DIR}")
    print(f"- Vỉ thuốc to:         {vi_count} ảnh lưu tại {VI_TO_DIR}")
    print(f"- File metadata:       {meta_path}")
    print("=" * 70)

    return summary_report


if __name__ == "__main__":
    run_crawler(max_images_per_category=20)
