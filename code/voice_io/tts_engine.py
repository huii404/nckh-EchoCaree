"""
Phát giọng nói phản hồi (Text-to-Speech) và còi báo động tại chỗ.
An toàn trong môi trường headless/unittest (mặc định không khóa luồng hoặc đòi thiết bị âm thanh).
"""

import io
import math
import struct
import sys
import threading
import wave
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional


class VoiceTTSEngine:
    """Bộ điều phối phát giọng nói tiếng Việt và còi báo động khẩn cấp."""

    def __init__(
        self,
        lang: str = "vi",
        rate: int = 160,
        enable_audio_output: bool = False,
        on_speak: Optional[Callable[[str], None]] = None,
        on_siren: Optional[Callable[[str], None]] = None,
        max_history: int = 200,
        quiet: bool = False,
    ):
        self.lang = lang
        self.rate = int(rate)
        self.enable_audio_output = bool(enable_audio_output)
        self.on_speak = on_speak
        self.on_siren = on_siren
        self.max_history = max(1, int(max_history))
        self.quiet = bool(quiet)

        self._lock = threading.Lock()
        self.spoken_history: List[Dict[str, Any]] = []
        self.siren_history: List[Dict[str, Any]] = []

    def _append_bounded(self, target: List[Dict[str, Any]], entry: Dict[str, Any]) -> None:
        with self._lock:
            target.append(entry)
            if len(target) > self.max_history:
                del target[: len(target) - self.max_history]

    @staticmethod
    def _dispatch_async(callback: Optional[Callable[[str], None]], payload: str) -> None:
        if callback is None:
            return

        def _runner() -> None:
            try:
                callback(payload)
            except Exception:
                pass

        thread = threading.Thread(target=_runner, daemon=True)
        thread.start()

    @staticmethod
    def build_siren_wav_bytes(duration_sec: float = 0.6, sample_rate: int = 16000) -> bytes:
        """Tạo buffer WAV 16kHz mono cho âm thanh còi báo động khẩn cấp."""
        n_samples = max(1, int(round(max(0.05, duration_sec) * sample_rate)))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            frames = bytearray()
            for i in range(n_samples):
                t = i / sample_rate
                freq = 880.0 if int(t * 6) % 2 == 0 else 1320.0
                sample = int(16000 * math.sin(2.0 * math.pi * freq * t))
                frames.extend(struct.pack("<h", max(-32768, min(32767, sample))))
            wf.writeframes(bytes(frames))
        return buf.getvalue()

    def _play_windows_siren_async(self) -> None:
        if not self.enable_audio_output or not sys.platform.startswith("win"):
            return

        def _beep_worker() -> None:
            try:
                import winsound

                for freq in (1000, 1400, 1000):
                    winsound.Beep(freq, 150)
            except Exception:
                pass

        thread = threading.Thread(target=_beep_worker, daemon=True)
        thread.start()

    def speak(self, text: str) -> str:
        """Đọc to câu chỉ dẫn, tên thuốc hoặc hồ sơ y tế số."""
        clean = ("" if text is None else str(text)).strip()
        if not clean:
            return ""

        self._append_bounded(
            self.spoken_history,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "text": clean,
                "lang": self.lang,
            },
        )
        if not self.quiet:
            print(f"[TTS -> Speaker] {clean}")
        self._dispatch_async(self.on_speak, clean)
        return clean

    def play_emergency_siren(self, medical_summary: str) -> None:
        """Phát còi báo động và đọc to hồ sơ y tế cấp cứu cho người xung quanh."""
        clean_summary = ("" if medical_summary is None else str(medical_summary)).strip()
        self._append_bounded(
            self.siren_history,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "medical_summary": clean_summary,
                "alert": True,
            },
        )
        if not self.quiet:
            print("[SIREN] !!! CẢNH BÁO KHẨN CẤP !!!")
        self._dispatch_async(self.on_siren, clean_summary)
        self._play_windows_siren_async()
        if clean_summary:
            self.speak(clean_summary)

    def get_history(self) -> Dict[str, List[Dict[str, Any]]]:
        """Trả bản sao lịch sử phát giọng nói và còi báo động."""
        with self._lock:
            return {
                "spoken_history": [dict(item) for item in self.spoken_history],
                "siren_history": [dict(item) for item in self.siren_history],
            }

    def clear_history(self) -> None:
        """Xóa lịch sử đã ghi nhận."""
        with self._lock:
            self.spoken_history.clear()
            self.siren_history.clear()
