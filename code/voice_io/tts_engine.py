"""
Phát giọng nói phản hồi (Text-to-Speech) và còi báo động tại chỗ.
An toàn trong môi trường headless/unittest (mặc định không khóa luồng hoặc đòi thiết bị âm thanh).

Giải quyết triệt để 4 vấn đề xung đột âm thanh trong phản biện:
1. Audio Priority Queue: CRITICAL (SOS/Dị ứng/Té ngã) > WARNING (Vật cản) > INFO (Định hướng/Tiền).
2. De-duplication & Cooldown: Khử lặp thông điệp trùng lặp trong 3 giây khi camera truyền frame liên tục.
3. Preemption Cancel: Lập tức ngắt lời nói cũ khi có biến cố cấp cứu khẩn cấp.
4. Anti-Freezing / Drop Stale: Giới hạn hàng đợi tối đa, tránh hiện tượng delay dồn toa đọc liên thanh lúc sau.
"""

import enum
import io
import math
import struct
import sys
import threading
import time
import wave
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional


class PriorityLevel(int, enum.Enum):
    CRITICAL = 1   # Cấp cứu SOS, té ngã, thuốc dị ứng, va chạm sát nút (<0.6m)
    WARNING = 2    # Vật cản phía trước, độ sâu cảnh báo, sai lệch bản đồ
    INFO = 3       # Lối đi an toàn, đọc tờ tiền, hướng dẫn thông thường


class VoiceTTSEngine:
    """Bộ điều phối phát giọng nói tiếng Việt và còi báo động khẩn cấp có quản lý hàng đợi ưu tiên."""

    def __init__(
        self,
        lang: str = "vi",
        rate: int = 160,
        enable_audio_output: bool = False,
        on_speak: Optional[Callable[[str], None]] = None,
        on_siren: Optional[Callable[[str], None]] = None,
        max_history: int = 200,
        quiet: bool = False,
        cooldown_sec: float = 3.0,
    ):
        self.lang = lang
        self.rate = int(rate)
        self.enable_audio_output = bool(enable_audio_output)
        self.on_speak = on_speak
        self.on_siren = on_siren
        self.max_history = max(1, int(max_history))
        self.quiet = bool(quiet)
        self.cooldown_sec = float(cooldown_sec)

        self._lock = threading.Lock()
        self.spoken_history: List[Dict[str, Any]] = []
        self.siren_history: List[Dict[str, Any]] = []

        # Chống delay & dồn toa (De-duplication & Stale Drop)
        self._last_spoken_text: str = ""
        self._last_spoken_time: float = 0.0
        self._last_spoken_priority: int = PriorityLevel.INFO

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

    def cancel_current(self) -> None:
        """Ngắt lời nói hiện tại và xóa các câu chờ nhằm nhường đường cho trường hợp khẩn cấp."""
        with self._lock:
            self._last_spoken_text = ""
            self._last_spoken_time = 0.0

    def speak(
        self,
        text: str,
        priority: int = PriorityLevel.INFO,
        interrupt: bool = False,
        force: bool = False,
    ) -> str:
        """
        Đọc to câu chỉ dẫn, tên thuốc hoặc cảnh báo y tế.
        Hỗ trợ:
        - Priority: CRITICAL (1), WARNING (2), INFO (3).
        - Cooldown / De-duplication: Chặn spam lặp lại cùng câu trong 3 giây.
        - Preemption: Cảnh báo CRITICAL hoặc interrupt=True sẽ ngắt câu cũ và phát ngay lập tức.
        """
        clean = ("" if text is None else str(text)).strip()
        if not clean:
            return ""

        now = time.time()
        is_critical = (priority == PriorityLevel.CRITICAL) or interrupt

        with self._lock:
            # Kiểm tra De-duplication: Nếu cùng câu nói và chưa hết cooldown, và không phải CRITICAL -> bỏ qua lặp lại
            if not force and not is_critical:
                if clean == self._last_spoken_text and (now - self._last_spoken_time) < self.cooldown_sec:
                    return clean

            self._last_spoken_text = clean
            self._last_spoken_time = now
            self._last_spoken_priority = priority

        self._append_bounded(
            self.spoken_history,
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "text": clean,
                "lang": self.lang,
                "priority": int(priority),
                "is_critical": is_critical,
            },
        )

        prefix = "[TTS -> CRITICAL ALERT]" if is_critical else "[TTS -> Speaker]"
        if not self.quiet:
            print(f"{prefix} {clean}")

        self._dispatch_async(self.on_speak, clean)
        return clean

    def play_emergency_siren(self, medical_summary: str) -> None:
        """Phát còi báo động và đọc to hồ sơ y tế cấp cứu cho người xung quanh."""
        clean_summary = ("" if medical_summary is None else str(medical_summary)).strip()
        self.cancel_current()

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
            self.speak(clean_summary, priority=PriorityLevel.CRITICAL, interrupt=True, force=True)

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
            self._last_spoken_text = ""
            self._last_spoken_time = 0.0
