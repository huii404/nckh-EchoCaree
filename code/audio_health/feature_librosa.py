"""
Trích xuất đặc trưng âm thanh (Mel-Spectrogram & MFCC) bằng Librosa (ISC License)
phục vụ bài toán nhận diện tiếng ho và âm thanh y tế.
"""

import os
from pathlib import Path

# Cấu hình Numba lưu cache trong thư mục dự án để tránh lỗi phân quyền trên Windows
_cache_dir = Path(__file__).resolve().parent.parent.parent / ".cache" / "numba"
_cache_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("NUMBA_CACHE_DIR", str(_cache_dir))

import numpy as np
import librosa


def extract_mel_spectrogram(
    audio: np.ndarray,
    sr: int = 16000,
    n_mels: int = 64,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> np.ndarray:
    """Chuyển mảng âm thanh 1D thành Mel-Spectrogram chuẩn hóa (dB)."""
    mel_spec = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    # Chuẩn hóa về [0, 1] để đưa vào CNN / GRU
    mel_norm = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-6)
    return mel_norm.astype(np.float32)
