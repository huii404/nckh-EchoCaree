"""
Script độc lập kiểm tra cấu trúc, định dạng và tính hợp lệ của toàn bộ dataset huấn luyện
trong `train_data/` (medicine_boxes, vnd_currency, lifestyle_features/lifestyle_logs, vaipe)
trước khi chạy huấn luyện.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import cv2
    import numpy as np
    from PIL import Image
    _IMAGE_LIBS_ERROR: Optional[str] = None
except ImportError as exc:  # pragma: no cover - surfaced with actionable CLI error
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    _IMAGE_LIBS_ERROR = str(exc)

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_DIR = BASE_DIR / "train_data"

VALID_IMAGE_EXTS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
STANDARD_VND_6: Set[str] = {"10000", "20000", "50000", "100000", "200000", "500000"}
VALID_VND_SET: Set[int] = {1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000}
LIFESTYLE_COLUMNS: List[str] = [
    "date",
    "distance_km",
    "steps",
    "wakeup_time",
    "sleep_time",
    "max_inactive_min",
    "med_adherence_rate",
    "is_anomaly",
]
_HHMM_RE = re.compile(r"^(?:[01]\d|2[0-3]):[0-5]\d$")


def _is_hidden_name(name: str) -> bool:
    return name.startswith(".") or name.startswith("__")


def _check_image_readable(path: Path) -> Optional[str]:
    if _IMAGE_LIBS_ERROR is not None:
        return f"Thiếu thư viện đọc ảnh (PIL/cv2/numpy): {_IMAGE_LIBS_ERROR}"
    if not path.exists() or not path.is_file():
        return f"File ảnh không tồn tại: {path}"
    try:
        if path.stat().st_size <= 0:
            return f"File ảnh rỗng (0 bytes): {path}"
    except OSError as exc:
        return f"Không thể đọc metadata ảnh {path}: {exc}"

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
        if w < 2 or h < 2:
            return f"Kích thước ảnh quá nhỏ ({w}x{h}): {path}"
    except Exception as exc:
        return f"PIL không thể giải mã ảnh {path}: {exc}"

    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        arr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if arr is None or arr.size == 0:
            return f"OpenCV không thể giải mã ảnh {path}"
    except Exception as exc:
        return f"Lỗi OpenCV khi đọc ảnh {path}: {exc}"

    return None


def _resolve_split_filepath(
    raw_path: str,
    dataset_dir: Path,
    repo_root: Optional[Path] = None,
) -> Path:
    p = Path(raw_path.strip())
    if p.is_absolute():
        return p
    cand_ds = dataset_dir / p
    if cand_ds.exists():
        return cand_ds
    if repo_root is not None:
        cand_repo = repo_root / p
        if cand_repo.exists():
            return cand_repo
    cand_base = BASE_DIR / p
    if cand_base.exists():
        return cand_base
    return cand_ds


def _validate_image_folder_dataset(
    dataset_name: str,
    dataset_dir: Path,
    strict: bool = False,
    min_samples_per_class: Optional[int] = None,
    repo_root: Optional[Path] = None,
    is_currency: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    class_counts: Dict[str, int] = {}
    disk_images_by_class: Dict[str, List[Path]] = {}
    all_disk_paths: Set[Path] = set()

    dataset_dir = Path(dataset_dir)
    min_req = min_samples_per_class if min_samples_per_class is not None else (15 if strict else 1)

    if not dataset_dir.exists() or not dataset_dir.is_dir():
        errors.append(f"Thư mục dataset {dataset_name} không tồn tại: {dataset_dir}")
        return {
            "dataset": dataset_name,
            "path": str(dataset_dir),
            "valid": False,
            "split_mode": "missing",
            "num_classes": 0,
            "total_images": 0,
            "class_counts": {},
            "errors": errors,
            "warnings": warnings,
        }

    subdirs = sorted(
        [p for p in dataset_dir.iterdir() if p.is_dir() and not _is_hidden_name(p.name)],
        key=lambda p: ((0, int(p.name)) if is_currency and p.name.isascii() and p.name.isdigit() else (1, p.name)),
    )

    if len(subdirs) < 2:
        errors.append(
            f"{dataset_name}: cần ít nhất 2 thư mục lớp (tìm thấy {len(subdirs)} trong {dataset_dir})."
        )

    for cls_dir in subdirs:
        cls_name = cls_dir.name
        if is_currency:
            if not cls_name.isascii() or not cls_name.isdigit() or int(cls_name) <= 0:
                errors.append(f"Tên thư mục mệnh giá tiền không hợp lệ (phải là số nguyên dương): '{cls_name}'")
            else:
                denom_val = int(cls_name)
                if cls_name not in STANDARD_VND_6:
                    msg = f"Mệnh giá '{cls_name}' nằm ngoài 6 mệnh giá polymer phổ biến {sorted(STANDARD_VND_6)}."
                    if strict and denom_val not in VALID_VND_SET:
                        errors.append(msg + " (Không thuộc tập mệnh giá VNĐ hợp lệ).")
                    else:
                        warnings.append(msg)

        cls_images: List[Path] = []
        for item in sorted(cls_dir.rglob("*")):
            if not item.is_file() or _is_hidden_name(item.name):
                continue
            if item.suffix.lower() not in VALID_IMAGE_EXTS:
                warnings.append(f"File không phải định dạng ảnh được hỗ trợ trong '{cls_name}': {item.name}")
                continue
            img_err = _check_image_readable(item)
            if img_err is not None:
                errors.append(img_err)
            else:
                resolved = item.resolve()
                cls_images.append(resolved)
                all_disk_paths.add(resolved)

        count = len(cls_images)
        class_counts[cls_name] = count
        disk_images_by_class[cls_name] = cls_images

        if count < min_req:
            errors.append(
                f"{dataset_name}/{cls_name}: có {count} ảnh hợp lệ, nhỏ hơn mức tối thiểu {min_req}."
            )
        elif min_samples_per_class is None and not strict and count < 15:
            warnings.append(
                f"{dataset_name}/{cls_name}: chỉ có {count} ảnh (khuyến nghị >= 15 ảnh/lớp)."
            )

    splits_csv = dataset_dir / "splits.csv"
    split_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}
    split_mode = "auto_split_ready"

    if splits_csv.exists():
        split_mode = "splits_csv"
        try:
            with splits_csv.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = set(reader.fieldnames or [])
                if "filepath" not in fieldnames or "split" not in fieldnames:
                    errors.append(f"{splits_csv}: thiếu cột bắt buộc 'filepath' hoặc 'split'.")
                elif not is_currency and "class_slug" not in fieldnames and "display_name" not in fieldnames:
                    errors.append(f"{splits_csv}: thiếu cột 'class_slug' hoặc 'display_name'.")
                elif is_currency and "denomination_vnd" not in fieldnames:
                    errors.append(f"{splits_csv}: thiếu cột 'denomination_vnd'.")
                else:
                    seen_paths: Set[Path] = set()
                    for idx, row in enumerate(reader, start=2):
                        sp = (row.get("split") or "").strip()
                        raw_fp = (row.get("filepath") or "").strip()
                        if sp not in split_counts:
                            errors.append(f"{splits_csv}:{idx}: split không hợp lệ '{sp}'.")
                            continue
                        if not raw_fp:
                            errors.append(f"{splits_csv}:{idx}: filepath rỗng.")
                            continue
                        resolved = _resolve_split_filepath(raw_fp, dataset_dir=dataset_dir, repo_root=repo_root)
                        resolved_abs = resolved.resolve() if resolved.exists() else resolved
                        if resolved_abs in seen_paths:
                            errors.append(f"{splits_csv}:{idx}: trùng lặp filepath '{raw_fp}'.")
                            continue
                        seen_paths.add(resolved_abs)

                        if not resolved.exists():
                            errors.append(f"{splits_csv}:{idx}: ảnh không tồn tại trên đĩa: {resolved}")
                        else:
                            img_err = _check_image_readable(resolved)
                            if img_err is not None:
                                errors.append(f"{splits_csv}:{idx}: {img_err}")

                        try:
                            rel_parts = resolved.resolve().relative_to(dataset_dir.resolve()).parts
                            folder_name = rel_parts[0] if len(rel_parts) >= 2 else resolved.parent.name
                        except ValueError:
                            folder_name = resolved.parent.name

                        if not is_currency and "class_slug" in fieldnames:
                            slug = (row.get("class_slug") or "").strip()
                            if slug and folder_name != slug:
                                errors.append(
                                    f"{splits_csv}:{idx}: class_slug '{slug}' không khớp thư mục '{folder_name}'."
                                )
                        if is_currency:
                            denom = (row.get("denomination_vnd") or "").strip()
                            if denom and folder_name != denom:
                                errors.append(
                                    f"{splits_csv}:{idx}: denomination_vnd '{denom}' không khớp thư mục '{folder_name}'."
                                )

                        split_counts[sp] += 1

                    for sp_name, sp_cnt in split_counts.items():
                        if sp_cnt == 0:
                            errors.append(f"{splits_csv}: tập '{sp_name}' bị rỗng (0 dòng).")

                    untracked = sorted(str(p) for p in (all_disk_paths - seen_paths))
                    if untracked:
                        msg = (
                            f"{dataset_name}: có {len(untracked)} ảnh trên đĩa chưa có trong splits.csv "
                            f"(ví dụ: {Path(untracked[0]).name}); cần --resplit khi train."
                        )
                        if strict:
                            errors.append(msg)
                        else:
                            warnings.append(msg)
        except Exception as exc:
            errors.append(f"Không thể đọc {splits_csv}: {exc}")
    else:
        for cls_name, count in class_counts.items():
            if 0 < count < 3:
                msg = (
                    f"{dataset_name}/{cls_name}: có {count} ảnh (< 3) nên chưa đủ tách đủ cả train/val/test 70/15/15."
                )
                if strict:
                    errors.append(msg)
                else:
                    warnings.append(msg)

    return {
        "dataset": dataset_name,
        "path": str(dataset_dir),
        "valid": len(errors) == 0,
        "split_mode": split_mode,
        "split_counts": split_counts if splits_csv.exists() else None,
        "num_classes": len(subdirs),
        "total_images": sum(class_counts.values()),
        "class_counts": class_counts,
        "errors": errors,
        "warnings": warnings,
    }


def validate_medicine_dataset(
    dataset_dir: Path,
    strict: bool = False,
    min_samples_per_class: Optional[int] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    return _validate_image_folder_dataset(
        dataset_name="medicine",
        dataset_dir=dataset_dir,
        strict=strict,
        min_samples_per_class=min_samples_per_class,
        repo_root=repo_root,
        is_currency=False,
    )


def validate_currency_dataset(
    dataset_dir: Path,
    strict: bool = False,
    min_samples_per_class: Optional[int] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    return _validate_image_folder_dataset(
        dataset_name="currency",
        dataset_dir=dataset_dir,
        strict=strict,
        min_samples_per_class=min_samples_per_class,
        repo_root=repo_root,
        is_currency=True,
    )


def _validate_single_lifestyle_csv(
    csv_path: Path,
    strict: bool = False,
) -> Tuple[List[str], List[str], Dict[str, Any]]:
    errors: List[str] = []
    warnings: List[str] = []
    info: Dict[str, Any] = {"file": str(csv_path), "rows": 0, "anomaly_count": 0, "normal_count": 0}

    if not csv_path.exists() or not csv_path.is_file():
        errors.append(f"File CSV lối sống không tồn tại: {csv_path}")
        return errors, warnings, info
    if csv_path.stat().st_size <= 0:
        errors.append(f"File CSV lối sống rỗng: {csv_path}")
        return errors, warnings, info

    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            missing = [c for c in LIFESTYLE_COLUMNS if c not in fieldnames]
            if missing:
                extra = [c for c in fieldnames if c not in LIFESTYLE_COLUMNS]
                errors.append(
                    f"{csv_path}: thiếu cột bắt buộc {missing}. Cần có {LIFESTYLE_COLUMNS}; thừa={extra}."
                )
                return errors, warnings, info
            if fieldnames != LIFESTYLE_COLUMNS:
                warnings.append(
                    f"{csv_path}: thứ tự/danh sách cột khác chuẩn {LIFESTYLE_COLUMNS} (nhận {fieldnames}), nhưng đã đủ 8 cột bắt buộc."
                )

            rows = list(reader)
    except Exception as exc:
        errors.append(f"Không thể đọc CSV lối sống {csv_path}: {exc}")
        return errors, warnings, info

    info["rows"] = len(rows)
    if len(rows) < 7:
        errors.append(f"{csv_path}: chỉ có {len(rows)} dòng (yêu cầu tối thiểu >= 7 dòng).")
    elif len(rows) < 14:
        msg = f"{csv_path}: chỉ có {len(rows)} dòng (khuyến nghị >= 14 dòng cho baseline ổn định)."
        if strict:
            errors.append(msg)
        else:
            warnings.append(msg)

    seen_dates: Set[str] = set()
    anomaly_count = 0
    normal_count = 0

    for row_idx, row in enumerate(rows, start=2):
        # date
        date_val = (row.get("date") or "").strip()
        try:
            date.fromisoformat(date_val)
            if date_val in seen_dates:
                warnings.append(f"{csv_path}:{row_idx}:date: ngày bị trùng lặp '{date_val}'.")
            seen_dates.add(date_val)
        except Exception:
            errors.append(f"{csv_path}:{row_idx}:date: giá trị ngày không hợp lệ '{date_val}' (cần YYYY-MM-DD).")

        # wakeup_time & sleep_time
        for tcol in ("wakeup_time", "sleep_time"):
            tval = (row.get(tcol) or "").strip()
            if not _HHMM_RE.match(tval):
                errors.append(f"{csv_path}:{row_idx}:{tcol}: định dạng giờ không hợp lệ '{tval}' (cần HH:MM 00:00-23:59).")

        # distance_km
        raw_dist = (row.get("distance_km") or "").strip()
        try:
            dist = float(raw_dist)
            if not math.isfinite(dist) or dist < 0.0:
                errors.append(f"{csv_path}:{row_idx}:distance_km: phải >= 0 và hữu hạn (nhận '{raw_dist}').")
        except Exception:
            errors.append(f"{csv_path}:{row_idx}:distance_km: không phải số hợp lệ '{raw_dist}'.")

        # steps
        raw_steps = (row.get("steps") or "").strip()
        try:
            steps_f = float(raw_steps)
            if not math.isfinite(steps_f) or not steps_f.is_integer() or steps_f < 0:
                errors.append(f"{csv_path}:{row_idx}:steps: phải là số nguyên >= 0 (nhận '{raw_steps}').")
        except Exception:
            errors.append(f"{csv_path}:{row_idx}:steps: không phải số nguyên hợp lệ '{raw_steps}'.")

        # max_inactive_min
        raw_inact = (row.get("max_inactive_min") or "").strip()
        try:
            inact = float(raw_inact)
            if not math.isfinite(inact) or inact < 0.0 or inact > 1440.0:
                errors.append(
                    f"{csv_path}:{row_idx}:max_inactive_min: phải nằm trong [0, 1440] (nhận '{raw_inact}')."
                )
        except Exception:
            errors.append(f"{csv_path}:{row_idx}:max_inactive_min: không phải số hợp lệ '{raw_inact}'.")

        # med_adherence_rate
        raw_med = (row.get("med_adherence_rate") or "").strip()
        try:
            med = float(raw_med)
            if not math.isfinite(med) or med < 0.0 or med > 1.0:
                errors.append(
                    f"{csv_path}:{row_idx}:med_adherence_rate: phải nằm trong [0.0, 1.0] (nhận '{raw_med}')."
                )
        except Exception:
            errors.append(f"{csv_path}:{row_idx}:med_adherence_rate: không phải số hợp lệ '{raw_med}'.")

        # is_anomaly
        raw_anom = (row.get("is_anomaly") or "").strip()
        try:
            anom_f = float(raw_anom)
            if not math.isfinite(anom_f) or not anom_f.is_integer() or int(anom_f) not in (0, 1):
                errors.append(f"{csv_path}:{row_idx}:is_anomaly: phải là 0 hoặc 1 (nhận '{raw_anom}').")
            else:
                if int(anom_f) == 1:
                    anomaly_count += 1
                else:
                    normal_count += 1
        except Exception:
            errors.append(f"{csv_path}:{row_idx}:is_anomaly: không phải số nguyên {0, 1} hợp lệ ('{raw_anom}').")

    info["anomaly_count"] = anomaly_count
    info["normal_count"] = normal_count

    if anomaly_count < 2:
        msg = f"{csv_path}: có {anomaly_count} dòng bất thường (is_anomaly=1); cần >= 2 cho StratifiedKFold CV."
        if strict:
            errors.append(msg)
        else:
            warnings.append(msg)
    if normal_count == 0:
        msg = f"{csv_path}: có 0 dòng bình thường (is_anomaly=0)."
        if strict:
            errors.append(msg)
        else:
            warnings.append(msg)

    return errors, warnings, info


def _is_raw_accel_csv(csv_path: Path) -> bool:
    if csv_path.name.startswith("accel_"):
        return True
    try:
        with csv_path.open("r", encoding="utf-8") as f:
            first_line = f.readline().strip().lower().replace(" ", "")
        return first_line.startswith("timestamp,ax,ay,az")
    except Exception:
        return False


def validate_lifestyle_dataset(
    data_dir: Optional[Path] = None,
    csv_path: Optional[Path] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    files_info: List[Dict[str, Any]] = []

    if csv_path is not None:
        target_csvs = [Path(csv_path)]
        checked_root = str(csv_path)
    else:
        root = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
        checked_root = str(root)
        candidates: List[Path] = []
        for sub in (root / "processed" / "lifestyle_features", root / "raw" / "lifestyle_logs"):
            if sub.exists() and sub.is_dir():
                for p in sorted(sub.glob("*.csv")):
                    if not _is_raw_accel_csv(p):
                        candidates.append(p)
        target_csvs = candidates

    if not target_csvs:
        errors.append(
            f"Không tìm thấy file CSV lối sống nào trong {checked_root} "
            "(cần ở processed/lifestyle_features/*.csv hoặc raw/lifestyle_logs/*.csv)."
        )
    else:
        for p in target_csvs:
            f_errs, f_warns, f_info = _validate_single_lifestyle_csv(p, strict=strict)
            errors.extend(f_errs)
            warnings.extend(f_warns)
            files_info.append(f_info)

    return {
        "dataset": "lifestyle",
        "path": checked_root,
        "valid": len(errors) == 0,
        "num_files": len(files_info),
        "files": files_info,
        "errors": errors,
        "warnings": warnings,
    }


def validate_vaipe_dataset(
    vaipe_dir: Path,
    strict: bool = False,
    require_full: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = []
    warnings: List[str] = []
    vaipe_dir = Path(vaipe_dir)

    num_mapping_classes = 0
    num_class_lines = 0
    num_sample_images = 0
    num_testset_images = 0

    if not vaipe_dir.exists() or not vaipe_dir.is_dir():
        errors.append(f"Thư mục VAIPE không tồn tại: {vaipe_dir}")
        return {
            "dataset": "vaipe",
            "path": str(vaipe_dir),
            "valid": False,
            "num_mapping_classes": 0,
            "num_class_lines": 0,
            "num_sample_images": 0,
            "num_testset_images": 0,
            "errors": errors,
            "warnings": warnings,
        }

    meta_dir = vaipe_dir / "metadata"
    map_path = meta_dir / "mapping_standard.json"
    names_path = meta_dir / "class_names.txt"
    pres_map_path = meta_dir / "pill_pres_map.json"
    sample_dir = vaipe_dir / "sample_images"
    testset_dir = vaipe_dir / "testset"

    # Required: mapping_standard.json
    if not map_path.exists():
        errors.append(f"Thiếu file bắt buộc VAIPE: {map_path}")
    else:
        try:
            mapping = json.loads(map_path.read_text(encoding="utf-8"))
            if not isinstance(mapping, dict) or len(mapping) == 0:
                errors.append(f"{map_path}: phải là JSON dict không rỗng.")
            else:
                num_mapping_classes = len(mapping)
                for k, v in mapping.items():
                    if not isinstance(v, list):
                        errors.append(f"{map_path}: khóa '{k}' có giá trị không phải list.")
                        break
        except Exception as exc:
            errors.append(f"Lỗi parse JSON {map_path}: {exc}")

    # Required: class_names.txt
    if not names_path.exists():
        errors.append(f"Thiếu file bắt buộc VAIPE: {names_path}")
    else:
        try:
            lines = [ln.strip() for ln in names_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            num_class_lines = len(lines)
            if num_class_lines == 0:
                errors.append(f"{names_path}: rỗng (0 dòng nhãn).")
        except Exception as exc:
            errors.append(f"Không thể đọc UTF-8 {names_path}: {exc}")

    # Optional in metadata-only/default mode; required under strict/require_full: sample_images/
    if not sample_dir.exists() or not sample_dir.is_dir():
        msg = f"Thư mục ảnh mẫu VAIPE chưa có (metadata-only/offline): {sample_dir}"
        if require_full or strict:
            errors.append(msg)
        else:
            warnings.append(msg)
    else:
        imgs = [p for p in sorted(sample_dir.iterdir()) if p.is_file() and not _is_hidden_name(p.name)]
        readable_imgs: List[Path] = []
        for p in imgs:
            if p.suffix.lower() not in VALID_IMAGE_EXTS:
                warnings.append(f"File không phải ảnh trong VAIPE sample_images: {p.name}")
                continue
            img_err = _check_image_readable(p)
            if img_err is not None:
                errors.append(img_err)
            else:
                readable_imgs.append(p)
        num_sample_images = len(readable_imgs)
        if num_sample_images == 0:
            errors.append(f"{sample_dir}: không có ảnh mẫu hợp lệ nào (>= 1 yêu cầu).")

    # Optional: pill_pres_map.json
    if not pres_map_path.exists():
        msg = f"File tùy chọn VAIPE chưa có (offline-safe): {pres_map_path}"
        if require_full:
            errors.append(msg)
        else:
            warnings.append(msg)
    else:
        try:
            json.loads(pres_map_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Lỗi parse JSON {pres_map_path}: {exc}")

    # Optional: testset/
    if not testset_dir.exists():
        msg = f"Thư mục tùy chọn VAIPE chưa có (offline-safe): {testset_dir}"
        if require_full:
            errors.append(msg)
        else:
            warnings.append(msg)
    else:
        test_imgs = [
            p
            for p in sorted(testset_dir.rglob("*"))
            if p.is_file() and not _is_hidden_name(p.name) and p.suffix.lower() in VALID_IMAGE_EXTS
        ]
        for p in test_imgs:
            img_err = _check_image_readable(p)
            if img_err is not None:
                errors.append(img_err)
            else:
                num_testset_images += 1

    return {
        "dataset": "vaipe",
        "path": str(vaipe_dir),
        "valid": len(errors) == 0,
        "num_mapping_classes": num_mapping_classes,
        "num_class_lines": num_class_lines,
        "num_sample_images": num_sample_images,
        "num_testset_images": num_testset_images,
        "errors": errors,
        "warnings": warnings,
    }


def _resolve_target_dir(
    data_dir: Path,
    explicit_dir: Optional[Path],
    standard_rel: Path,
    dataset: str,
    selected_dataset: str,
) -> Path:
    if explicit_dir is not None:
        return Path(explicit_dir)
    if selected_dataset == dataset and not (data_dir / "raw").exists() and not (data_dir / "processed").exists():
        if dataset == "vaipe" and (data_dir / "metadata").exists():
            return data_dir
        if dataset in ("medicine", "currency"):
            has_splits = (data_dir / "splits.csv").exists()
            has_subdirs = any(p.is_dir() and not _is_hidden_name(p.name) for p in data_dir.iterdir()) if data_dir.exists() else False
            if has_splits or has_subdirs:
                return data_dir
    return data_dir / standard_rel


def validate_all_datasets(
    dataset: str = "all",
    data_dir: Path = DEFAULT_DATA_DIR,
    medicine_dir: Optional[Path] = None,
    currency_dir: Optional[Path] = None,
    lifestyle_csv: Optional[Path] = None,
    vaipe_dir: Optional[Path] = None,
    strict: bool = False,
    min_samples_per_class: Optional[int] = None,
    require_vaipe_full: bool = False,
) -> Dict[str, Any]:
    data_dir = Path(data_dir)
    repo_root = data_dir.parent
    results: Dict[str, Any] = {}

    if dataset in ("all", "medicine"):
        med_path = _resolve_target_dir(data_dir, medicine_dir, Path("raw/medicine_boxes"), "medicine", dataset)
        results["medicine"] = validate_medicine_dataset(
            med_path,
            strict=strict,
            min_samples_per_class=min_samples_per_class,
            repo_root=repo_root,
        )

    if dataset in ("all", "currency"):
        cur_path = _resolve_target_dir(data_dir, currency_dir, Path("raw/vnd_currency"), "currency", dataset)
        results["currency"] = validate_currency_dataset(
            cur_path,
            strict=strict,
            min_samples_per_class=min_samples_per_class,
            repo_root=repo_root,
        )

    if dataset in ("all", "lifestyle"):
        results["lifestyle"] = validate_lifestyle_dataset(
            data_dir=data_dir,
            csv_path=lifestyle_csv,
            strict=strict,
        )

    if dataset in ("all", "vaipe"):
        vp_path = _resolve_target_dir(data_dir, vaipe_dir, Path("raw/vaipe"), "vaipe", dataset)
        results["vaipe"] = validate_vaipe_dataset(
            vp_path,
            strict=strict,
            require_full=require_vaipe_full,
        )

    total_errors = sum(len(r["errors"]) for r in results.values())
    total_warnings = sum(len(r["warnings"]) for r in results.values())
    valid = all(r["valid"] for r in results.values()) and total_errors == 0

    return {
        "valid": valid,
        "strict": strict,
        "data_dir": str(data_dir),
        "datasets": results,
        "summary": {
            "checked": list(results.keys()),
            "total_errors": total_errors,
            "total_warnings": total_warnings,
        },
    }


def _print_human_report(report: Dict[str, Any]) -> None:
    print(f"=== KIỂM TRA DATASET ECHOCAREE (strict={report['strict']}) ===")
    print(f"Data root: {report['data_dir']}")
    for name, res in report["datasets"].items():
        status = "OK" if res["valid"] else "FAIL"
        print(f"\n[{status}] {name.upper()} ({res['path']})")
        if name in ("medicine", "currency"):
            print(
                f"  - Lớp: {res['num_classes']} | Tổng ảnh hợp lệ: {res['total_images']} | "
                f"Chế độ split: {res['split_mode']}"
            )
        elif name == "lifestyle":
            print(f"  - Số file CSV: {res['num_files']}")
            for f_info in res["files"]:
                print(
                    f"    + {Path(f_info['file']).name}: {f_info['rows']} dòng "
                    f"(bình thường={f_info['normal_count']}, bất thường={f_info['anomaly_count']})"
                )
        elif name == "vaipe":
            print(
                f"  - Mapping classes: {res['num_mapping_classes']} | "
                f"Class lines: {res['num_class_lines']} | Sample images: {res['num_sample_images']}"
            )

        for w in res["warnings"]:
            print(f"  [WARN] {w}")
        for e in res["errors"]:
            print(f"  [ERR]  {e}")

    s = report["summary"]
    print(
        f"\nKết luận: {'HỢP LỆ' if report['valid'] else 'KHÔNG HỢP LỆ'} "
        f"(errors={s['total_errors']}, warnings={s['total_warnings']})"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra tính hợp lệ của các dataset trong train_data/.")
    parser.add_argument(
        "--dataset",
        choices=["all", "medicine", "currency", "lifestyle", "vaipe"],
        default="all",
        help="Nhóm dataset cần kiểm tra.",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Thư mục gốc train_data/.")
    parser.add_argument("--medicine-dir", type=Path, default=None, help="Đường dẫn tùy chỉnh cho medicine_boxes/.")
    parser.add_argument("--currency-dir", type=Path, default=None, help="Đường dẫn tùy chỉnh cho vnd_currency/.")
    parser.add_argument("--lifestyle-csv", type=Path, default=None, help="File CSV lối sống cụ thể để kiểm tra.")
    parser.add_argument("--vaipe-dir", type=Path, default=None, help="Đường dẫn tùy chỉnh cho vaipe/.")
    parser.add_argument("--strict", action="store_true", help="Chế độ nghiêm ngặt cho huấn luyện production.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Xuất báo cáo JSON ra stdout.")
    parser.add_argument("--min-samples-per-class", type=int, default=None, help="Số ảnh tối thiểu mỗi lớp.")
    parser.add_argument(
        "--require-vaipe-full",
        action="store_true",
        help="Bắt buộc có pill_pres_map.json và testset/ trong VAIPE.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    report = validate_all_datasets(
        dataset=args.dataset,
        data_dir=args.data_dir,
        medicine_dir=args.medicine_dir,
        currency_dir=args.currency_dir,
        lifestyle_csv=args.lifestyle_csv,
        vaipe_dir=args.vaipe_dir,
        strict=args.strict,
        min_samples_per_class=args.min_samples_per_class,
        require_vaipe_full=args.require_vaipe_full,
    )

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_human_report(report)

    return 0 if report["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
