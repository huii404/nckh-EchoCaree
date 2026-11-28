"""
Script tải và đồng bộ metadata, nhãn và ảnh mẫu từ bộ dữ liệu y tế VAIPE
(VinUni-Illinois Smart Health Center & VinIF) phục vụ nhận diện thuốc tiếng Việt.

Nguồn học thuật:
- VinUni-Illinois Smart Health Center (VISHC) - VAIPE Project: https://vaipe.health/
- Kaggle vaipepill2022 / Roboflow Universe vaipe-108 / GitHub VAIPE-Challenge-2022
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional image integrity verification
    Image = None  # type: ignore[assignment]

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


def _is_valid_image_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size <= 0:
        return False
    if Image is None:
        return True
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def _is_valid_mapping_json(path: Path) -> bool:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(obj, dict) and len(obj) > 0
    except Exception:
        return False


def _is_valid_json_file(path: Path) -> bool:
    try:
        json.loads(path.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def _is_valid_class_names_file(path: Path) -> bool:
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return len(lines) > 0
    except Exception:
        return False


def download_file(
    url: str,
    dest_path: Path,
    timeout: int = 30,
    force: bool = False,
    validator: Optional[Callable[[Path], bool]] = None,
) -> bool:
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest_path.exists() and dest_path.stat().st_size > 0:
        return validator is None or bool(validator(dest_path))
    tmp_path = dest_path.with_name(dest_path.name + ".tmp")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "nckh-EchoCaree-VAIPE-Ingest/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            if status is not None and int(status) >= 400:
                print(f"  [WARN] HTTP {status} khi tải {url}", file=sys.stderr)
                return False
            data = response.read()
        if not data:
            print(f"  [WARN] Phản hồi rỗng khi tải {url}", file=sys.stderr)
            return False
        tmp_path.write_bytes(data)
        if validator is not None and not validator(tmp_path):
            print(f"  [WARN] Nội dung tải từ {url} không hợp lệ cho {dest_path.name}", file=sys.stderr)
            try:
                tmp_path.unlink()
            except OSError:
                pass
            return False
        tmp_path.replace(dest_path)
        print(f"  [OK] Đã tải: {dest_path.name} ({len(data)} bytes)")
        return True
    except Exception as e:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        print(f"  [WARN] Không thể tải {url}: {e}", file=sys.stderr)
        return False


def _call_download_file(
    url: str,
    dest_path: Path,
    force: bool = False,
    validator: Optional[Callable[[Path], bool]] = None,
) -> bool:
    side_effect = getattr(download_file, "side_effect", None)
    fn_to_inspect = side_effect if callable(side_effect) else download_file
    try:
        sig = inspect.signature(fn_to_inspect)
        params = sig.parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        accepts_force = has_varkw or "force" in params
        accepts_validator = has_varkw or "validator" in params
    except (TypeError, ValueError):
        accepts_force = False
        accepts_validator = False

    kwargs: Dict[str, Any] = {}
    if accepts_force:
        kwargs["force"] = force
    if accepts_validator and validator is not None:
        kwargs["validator"] = validator
    try:
        return bool(download_file(url, dest_path, **kwargs))
    except TypeError as exc:
        if kwargs and "unexpected keyword argument" in str(exc):
            return bool(download_file(url, dest_path))
        raise


def sync_vaipe_metadata(force: bool = False, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Tải và lưu cấu trúc metadata chuẩn 108 lớp của VAIPE."""
    meta_dir = (Path(output_dir) / "metadata") if output_dir is not None else METADATA_DIR
    meta_dir.mkdir(parents=True, exist_ok=True)
    print("--> Bắt đầu đồng bộ Metadata VAIPE (VinUni/VinIF)...")

    map_path = meta_dir / "mapping_standard.json"
    names_path = meta_dir / "class_names.txt"
    pres_map_path = meta_dir / "pill_pres_map.json"

    downloaded_or_cached: List[str] = []
    failed_downloads: List[str] = []
    errors: List[str] = []

    for key, dest, validator in (
        ("mapping_standard", map_path, _is_valid_mapping_json),
        ("class_names", names_path, _is_valid_class_names_file),
        ("pill_pres_map", pres_map_path, _is_valid_json_file),
    ):
        ok = _call_download_file(VAIPE_URLS[key], dest, force=force, validator=validator)
        if ok:
            downloaded_or_cached.append(dest.name)
        else:
            failed_downloads.append(dest.name)

    stats: Dict[str, Any] = {
        "ok": False,
        "num_classes": 0,
        "num_class_lines": 0,
        "categories": [],
        "downloaded_or_cached": downloaded_or_cached,
        "failed_downloads": failed_downloads,
        "errors": errors,
        "metadata_dir": str(meta_dir),
    }

    if not map_path.exists() or map_path.stat().st_size == 0:
        msg = f"Thiếu file bắt buộc: {map_path}"
        errors.append(msg)
        print(f"  [ERR] {msg}", file=sys.stderr)
    else:
        try:
            mapping = json.loads(map_path.read_text(encoding="utf-8"))
            if not isinstance(mapping, dict) or len(mapping) == 0:
                msg = f"{map_path.name} phải là JSON dict không rỗng."
                errors.append(msg)
                print(f"  [ERR] {msg}", file=sys.stderr)
            else:
                stats["num_classes"] = len(mapping)
                stats["categories"] = list(mapping.keys())
                print(f"  -> Đã xác thực metadata: {len(mapping)} lớp thuốc chuẩn VAIPE.")
        except Exception as e:
            msg = f"Lỗi đọc {map_path.name}: {e}"
            errors.append(msg)
            print(f"  [ERR] {msg}", file=sys.stderr)

    if not names_path.exists() or names_path.stat().st_size == 0:
        msg = f"Thiếu file bắt buộc: {names_path}"
        errors.append(msg)
        print(f"  [ERR] {msg}", file=sys.stderr)
    else:
        try:
            lines = [ln.strip() for ln in names_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            stats["num_class_lines"] = len(lines)
            if not lines:
                msg = f"{names_path.name} không có dòng nhãn hợp lệ nào."
                errors.append(msg)
                print(f"  [ERR] {msg}", file=sys.stderr)
        except Exception as e:
            msg = f"Lỗi đọc {names_path.name}: {e}"
            errors.append(msg)
            print(f"  [ERR] {msg}", file=sys.stderr)

    if pres_map_path.exists():
        try:
            json.loads(pres_map_path.read_text(encoding="utf-8"))
        except Exception as e:
            msg = f"Lỗi đọc {pres_map_path.name}: {e}"
            errors.append(msg)
            print(f"  [ERR] {msg}", file=sys.stderr)

    stats["ok"] = len(errors) == 0 and stats["num_classes"] > 0 and stats["num_class_lines"] > 0
    return stats


def sync_vaipe_sample_images(force: bool = False, output_dir: Optional[Path] = None) -> List[Path]:
    """Tải ảnh mẫu thực tế từ các nguồn công khai của VAIPE."""
    if output_dir is not None:
        vaipe_root = Path(output_dir)
        sample_dir = vaipe_root / "sample_images"
        testset_dir = vaipe_root / "testset"
    else:
        vaipe_root = VAIPE_DIR
        sample_dir = SAMPLE_DIR
        testset_dir = TESTSET_DIR

    sample_dir.mkdir(parents=True, exist_ok=True)
    testset_dir.mkdir(parents=True, exist_ok=True)
    pres_dir = testset_dir / "prescription"
    pres_dir.mkdir(parents=True, exist_ok=True)

    print("--> Bắt đầu đồng bộ ảnh mẫu thực tế VAIPE...")
    saved: List[Path] = []

    targets = [
        (VAIPE_URLS["sample_1"], sample_dir / "vaipe_sample_1.jpg"),
        (VAIPE_URLS["sample_2"], sample_dir / "vaipe_sample_2.jpg"),
        (VAIPE_URLS["sample_3"], sample_dir / "vaipe_sample_3.jpg"),
        (VAIPE_URLS["pres_sample_0"], pres_dir / "VAIPE_P_TEST_NEW_0.png"),
        (VAIPE_URLS["pres_sample_1"], pres_dir / "VAIPE_P_TEST_NEW_1.png"),
    ]

    for url, path in targets:
        if _call_download_file(url, path, force=force, validator=_is_valid_image_file) and _is_valid_image_file(path):
            saved.append(path)

    try:
        display_root = str(vaipe_root.relative_to(BASE_DIR))
    except ValueError:
        display_root = str(vaipe_root)
    print(f"  -> Đã lưu {len(saved)} ảnh mẫu thực tế vào {display_root}.")
    return saved


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Tải metadata và ảnh mẫu từ VAIPE (VinUni/VinIF).")
    parser.add_argument("--force", action="store_true", help="Ghi đè dữ liệu cũ nếu tải mới thành công.")
    parser.add_argument("--metadata-only", action="store_true", help="Chỉ tải file metadata và nhãn.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Thư mục đích VAIPE tùy chỉnh.")
    parser.add_argument("--strict", action="store_true", help="Thất bại nếu bất kỳ file tải về nào lỗi.")
    args = parser.parse_args(argv)

    meta_stats = sync_vaipe_metadata(force=args.force, output_dir=args.output_dir)
    saved_images: List[Path] = []
    if not args.metadata_only:
        saved_images = sync_vaipe_sample_images(force=args.force, output_dir=args.output_dir)

    if not meta_stats["ok"]:
        print("\n[LỖI] Đồng bộ metadata VAIPE thất bại.", file=sys.stderr)
        return 1

    if not args.metadata_only and len(saved_images) == 0:
        print("\n[LỖI] Không có ảnh mẫu VAIPE hợp lệ nào được tải hoặc lưu.", file=sys.stderr)
        return 1

    if args.strict:
        if meta_stats["failed_downloads"]:
            print(
                f"\n[LỖI STRICT] Một số file metadata tải thất bại: {meta_stats['failed_downloads']}",
                file=sys.stderr,
            )
            return 1
        if not args.metadata_only and len(saved_images) < 5:
            print(
                f"\n[LỖI STRICT] Chỉ tải được {len(saved_images)}/5 ảnh mẫu VAIPE.",
                file=sys.stderr,
            )
            return 1

    print("\n[HOÀN TẤT] Đồng bộ dataset VAIPE hoàn thành thành công.")
    print(f"Số lượng lớp thuốc chuẩn VAIPE: {meta_stats.get('num_classes', 0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
