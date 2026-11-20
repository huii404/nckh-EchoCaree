"""
Script mẫu huấn luyện mô hình phân loại tiếng ho (Cough Classifier Model Training).
Kiến trúc: Nhẹ 2D-CNN (Keras/PyTorch tương thích ONNX) phục vụ chạy cục bộ trên Edge/CPU.
"""

from pathlib import Path
import numpy as np


def train_toy_classifier():
    print("[Training] Đọc dữ liệu ma trận Spectrogram từ train_data/processed/spectrograms/...")
    base_dir = Path(__file__).resolve().parent.parent
    processed_dir = base_dir / "processed" / "spectrograms"

    print(f"[Training] Kiểm tra thư mục: {processed_dir}")
    # Pipeline huấn luyện chuẩn:
    # 1. Nạp các file .npy từ processed/spectrograms/cough và normal
    # 2. Xây dựng mạng Conv2D (16 -> 32 -> 64 filters) + GlobalAvgPool + Dense(1, sigmoid)
    # 3. Đánh giá Recall & Precision
    # 4. Xuất mô hình cough_model.onnx sang thư mục models/
    models_dir = base_dir.parent / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Training] Sẵn sàng xuất model ONNX vào: {models_dir}")


if __name__ == "__main__":
    train_toy_classifier()
