"""
Script tiền xử lý dữ liệu âm thanh thô từ train_data/raw/ sang train_data/processed/spectrograms/.
Cắt từng file .wav thành các đoạn 2 giây (16kHz) và lưu Mel-Spectrogram (.npy).
"""

from pathlib import Path
import numpy as np
import librosa


TARGET_SR = 16000
CHUNK_SECONDS = 2.0
CHUNK_SAMPLES = int(TARGET_SR * CHUNK_SECONDS)


def process_folder(raw_dir: Path, out_dir: Path, label: str):
    out_label_dir = out_dir / label
    out_label_dir.mkdir(parents=True, exist_ok=True)

    wav_files = list(raw_dir.glob("*.wav"))
    print(f"[{label}] Tìm thấy {len(wav_files)} file .wav trong {raw_dir}")

    for wav_path in wav_files:
        y, _ = librosa.load(wav_path, sr=TARGET_SR, mono=True)
        num_chunks = max(1, len(y) // CHUNK_SAMPLES)
        for idx in range(num_chunks):
            chunk = y[idx * CHUNK_SAMPLES : (idx + 1) * CHUNK_SAMPLES]
            if len(chunk) < CHUNK_SAMPLES:
                chunk = np.pad(chunk, (0, CHUNK_SAMPLES - len(chunk)))
            mel = librosa.feature.melspectrogram(y=chunk, sr=TARGET_SR, n_mels=64)
            mel_db = librosa.power_to_db(mel, ref=np.max)
            out_file = out_label_dir / f"{wav_path.stem}_chunk{idx}.npy"
            np.save(out_file, mel_db.astype(np.float32))


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    process_folder(base / "raw" / "cough_audio", base / "processed" / "spectrograms", "cough")
    process_folder(base / "raw" / "normal_audio", base / "processed" / "spectrograms", "normal")
