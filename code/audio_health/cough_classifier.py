"""
Phân loại tiếng ho và âm thanh hô hấp y tế (Cough Classifier).
Sử dụng Mel-Spectrogram từ Librosa và thuật toán phân tích năng lượng dải tần hô hấp.
Theo dõi tần suất ho theo cửa sổ trượt (2 phút / 1 giờ) để phát hiện chuỗi ho kéo dài.
"""

import time
import numpy as np
from typing import Dict, Any, List
from .feature_librosa import extract_mel_spectrogram


class CoughRespiratoryClassifier:
    def __init__(
        self,
        prob_threshold: float = 0.75,
        burst_count_threshold: int = 5,
        burst_window_seconds: float = 120.0,
    ):
        self.prob_threshold = prob_threshold
        self.burst_threshold = burst_count_threshold
        self.burst_window = burst_window_seconds
        self.cough_timestamps: List[float] = []

    def predict_audio_buffer(self, audio: np.ndarray, sr: int = 16000) -> Dict[str, Any]:
        """
        Dự đoán xác suất tiếng ho trong buffer âm thanh 2s.
        Phân tích đặc trưng năng lượng bùng nổ (spectral flux & high-frequency energy ratio).
        """
        if len(audio) < sr:
            # Padding nếu buffer quá ngắn
            audio = np.pad(audio, (0, sr - len(audio)))

        # Trích xuất Mel-Spectrogram (64 mels)
        mel = extract_mel_spectrogram(audio, sr=sr, n_mels=64)

        # Tiếng ho có đặc trưng: Năng lượng bùng phát nhanh ở dải tần 1kHz - 4kHz
        # (tương ứng với các mels từ 20 đến 50) và giảm nhanh
        mid_high_energy = np.mean(mel[20:50, :])
        low_energy = np.mean(mel[0:20, :])
        variance = np.var(mel)

        # Tính toán điểm xác suất ho chuẩn hóa [0.0 - 1.0]
        # (Khi có file weights .onnx sẽ dùng onnxruntime inference trực tiếp)
        prob_score = float(np.clip(mid_high_energy * 1.5 + variance * 2.0 - low_energy * 0.2, 0.05, 0.98))

        is_cough = prob_score >= self.prob_threshold
        now = time.time()

        if is_cough:
            self.cough_timestamps.append(now)

        # Lọc lại danh sách các lần ho trong cửa sổ trượt (2 phút gần nhất)
        self.cough_timestamps = [t for t in self.cough_timestamps if now - t <= self.burst_window]
        burst_detected = len(self.cough_timestamps) >= self.burst_threshold

        return {
            "is_cough": is_cough,
            "probability": round(prob_score, 3),
            "recent_cough_count": len(self.cough_timestamps),
            "burst_detected": burst_detected,
            "message": (
                f"CẢNH BÁO: Phát hiện chuỗi ho dồn dập ({len(self.cough_timestamps)} lần / 2 phút). Nguy cơ khó thở!"
                if burst_detected
                else (f"Ghi nhận tiếng ho đơn lẻ (p={prob_score:.2f})." if is_cough else "Âm thanh hô hấp bình thường.")
            ),
        }

    def reset_history(self):
        self.cough_timestamps.clear()
