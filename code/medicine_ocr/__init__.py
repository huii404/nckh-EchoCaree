"""Phân hệ Nhận diện & Kiểm tra An toàn Thuốc (Medicine OCR + Hybrid Visual/API + VAIPE Integration)."""

from .medicine_checker import MedicineSafetyChecker
from .ocr_engine import MedicineOCREngine, normalize_vi_ascii, prepare_image_bgr
from .train_medicine_classifier import (
    compute_classification_metrics,
    evaluate_medicine_benchmark,
    generate_medicine_dataset,
    train_medicine_classifier,
)
from .vaipe_dataset import (
    VAIPE_PROFILE_MAPPING,
    find_vaipe_match,
    get_profile_for_slug,
    load_vaipe_standard_mapping,
)

__all__ = [
    "MedicineOCREngine",
    "MedicineSafetyChecker",
    "normalize_vi_ascii",
    "prepare_image_bgr",
    "compute_classification_metrics",
    "evaluate_medicine_benchmark",
    "generate_medicine_dataset",
    "train_medicine_classifier",
    "VAIPE_PROFILE_MAPPING",
    "find_vaipe_match",
    "get_profile_for_slug",
    "load_vaipe_standard_mapping",
]
