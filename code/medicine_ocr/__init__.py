"""Phân hệ Nhận diện & Kiểm tra An toàn Thuốc (Medicine OCR + Hybrid Visual/API)."""

from .medicine_checker import MedicineSafetyChecker
from .ocr_engine import MedicineOCREngine, normalize_vi_ascii, prepare_image_bgr
from .train_medicine_classifier import (
    compute_classification_metrics,
    evaluate_medicine_benchmark,
    generate_medicine_dataset,
    train_medicine_classifier,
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
]
