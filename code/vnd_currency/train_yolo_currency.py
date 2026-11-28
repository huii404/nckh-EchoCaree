"""Huấn luyện mô hình YOLOv8 phát hiện và phân loại tiền giấy Việt Nam (VNĐ).

Sử dụng kiến trúc YOLOv8 nano (yolov8n) được fine-tune từ pre-trained weights
trên tập dữ liệu đa góc độ gồm 9 mệnh giá tiền:
['100k', '10k', '1k', '200k', '20k', '2k', '500k', '50k', '5k']
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import torch
from ultralytics import YOLO

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_yolo_currency")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DATA_YAML = PROJECT_ROOT / "train_data" / "raw" / "vnd_currency_yolo" / "data.yaml"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
TARGET_MODEL_NAME = "vnd_currency_yolo.pt"


def train_yolo_currency(
    data_yaml: Path = DEFAULT_DATA_YAML,
    base_model: str = "yolov8n.pt",
    epochs: int = 15,
    imgsz: int = 416,
    batch: int = 16,
    workers: int = 4,
    device: str = "cpu",
    output_model_path: Optional[Path] = None,
    project_dir: Optional[Path] = None,
    name: str = "vnd_currency_run",
) -> Path:
    """Chạy quy trình huấn luyện YOLOv8 cho tiền VNĐ."""
    data_yaml = Path(data_yaml)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình dữ liệu: {data_yaml}")

    if output_model_path is None:
        output_model_path = DEFAULT_MODELS_DIR / TARGET_MODEL_NAME
    output_model_path = Path(output_model_path)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)

    if project_dir is None:
        project_dir = PROJECT_ROOT / "runs" / "currency"
    project_dir = Path(project_dir)

    # Khởi tạo mô hình cơ sở
    base_model_path = PROJECT_ROOT / base_model if Path(PROJECT_ROOT / base_model).exists() else base_model
    logger.info("Nạp base model: %s", base_model_path)
    model = YOLO(str(base_model_path))

    # Cấu hình huấn luyện
    logger.info(
        "Bắt đầu huấn luyện YOLOv8 Currency: epochs=%d, imgsz=%d, batch=%d, workers=%d, device=%s",
        epochs,
        imgsz,
        batch,
        workers,
        device,
    )

    start_time = time.time()
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        device=device,
        project=str(project_dir),
        name=name,
        exist_ok=True,
        pretrained=True,
        verbose=True,
        plots=True,
        save=True,
        save_period=5,
        patience=8,
    )
    elapsed = time.time() - start_time
    logger.info("Huấn luyện hoàn tất sau %.2f phút (%.2f giây)", elapsed / 60, elapsed)

    # Tìm file trọng số tốt nhất (best.pt)
    run_dir = project_dir / name
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"

    source_weights = best_pt if best_pt.exists() else last_pt
    if not source_weights.exists():
        raise FileNotFoundError(f"Không tìm thấy trọng số đầu ra tại: {run_dir / 'weights'}")

    logger.info("Sao chép mô hình tối ưu từ %s sang %s", source_weights, output_model_path)
    shutil.copy2(source_weights, output_model_path)

    # Đánh giá trên tập validation / test
    logger.info("Chạy đánh giá mô hình trên tập validation...")
    val_model = YOLO(str(output_model_path))
    val_metrics = val_model.val(data=str(data_yaml), imgsz=imgsz, device=device)

    # Trích xuất mAP50, mAP50-95
    map50 = getattr(val_metrics.box, "map50", None)
    map_all = getattr(val_metrics.box, "map", None)
    logger.info("Kết quả Validation: mAP50 = %s, mAP50-95 = %s", map50, map_all)

    return output_model_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình YOLOv8 nhận diện tiền VNĐ")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_YAML), help="Đường dẫn data.yaml")
    parser.add_argument("--base-model", type=str, default="yolov8n.pt", help="Mô hình base (yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=10, help="Số lượng epoch")
    parser.add_argument("--imgsz", type=int, default=416, help="Kích thước ảnh đầu vào")
    parser.add_argument("--batch", type=int, default=16, help="Kích thước batch")
    parser.add_argument("--workers", type=int, default=4, help="Số luồng nạp dữ liệu")
    parser.add_argument("--device", type=str, default="cpu", help="Thiết bị (cpu hoặc 0)")
    parser.add_argument("--output", type=str, default=str(DEFAULT_MODELS_DIR / TARGET_MODEL_NAME))

    args = parser.parse_args()

    # Kiểm tra GPU tự động nếu người dùng để mặc định cpu nhưng máy có cuda
    device = args.device
    if device == "cpu" and torch.cuda.is_available():
        device = "0"
        logger.info("Đã phát hiện CUDA GPU, tự động chuyển device sang GPU: %s", torch.cuda.get_device_name(0))

    try:
        train_yolo_currency(
            data_yaml=Path(args.data),
            base_model=args.base_model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            workers=args.workers,
            device=device,
            output_model_path=Path(args.output),
        )
        return 0
    except Exception as exc:
        logger.error("Lỗi khi huấn luyện: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
