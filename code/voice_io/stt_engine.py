"""
Nhận diện giọng nói tiếng Việt (Speech-to-Text) và bắt từ khóa khẩn cấp SOS.
Tích hợp: SYSTRAN/faster-whisper (MIT, int8 CPU + Silero VAD).
"""

import io
import os
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PHOWHISPER_DIR = REPO_ROOT / "models" / "phowhisper-small-ct2"
DEFAULT_FALLBACK_MODEL_SIZE = "small"
_DISABLED_PHOWHISPER_VALUES = {"disabled", "none", "off", "false", "0"}


def _is_valid_ct2_dir(path: Path) -> bool:
    return path.is_dir() and (path / "model.bin").is_file()


def _is_local_path_spec(spec: str) -> bool:
    s = str(spec).strip()
    if not s:
        return False
    if os.path.isabs(s) or "\\" in s or s.startswith((".", "/", "models/", "models\\")):
        return True
    return Path(s).exists() or (REPO_ROOT / s).exists()


def _resolve_model_target(spec: str) -> str:
    s = str(spec).strip()
    if Path(s).exists():
        return str(Path(s))
    repo_cand = REPO_ROOT / s
    if repo_cand.exists():
        return str(repo_cand)
    if _is_local_path_spec(s) and not os.path.isabs(s):
        return str(repo_cand)
    return s


class VoiceSTTEngine:
    """Adapter PhoWhisper (CTranslate2) / faster-whisper (int8 CPU) và bộ phân loại ý định tiếng Việt có khử nhập nhằng SOS."""

    SOS_KEYWORDS: List[str] = [
        "cứu tôi",
        "cứu với",
        "cứu mạng",
        "cấp cứu",
        "tôi bị ngã",
        "tôi bị té",
        "bị ngã rồi",
        "té ngã",
        "sos",
        "nguy hiểm",
        "khẩn cấp",
        "khó thở",
        "đau tim",
        "đau quá cứu",
    ]
    SAFE_KEYWORDS: List[str] = [
        "tôi ổn",
        "tôi ổn rồi",
        "tôi không sao",
        "không sao đâu",
        "không sao",
        "hủy sos",
        "hủy cảnh báo",
        "tắt sos",
        "tắt cảnh báo",
        "an toàn rồi",
        "tôi an toàn",
        "ổn rồi",
        "bình thường rồi",
        "không cần cấp cứu",
        "đừng gọi cấp cứu",
        "không phải sos",
        "báo nhầm",
        "nhầm thôi",
        "i am ok",
        "i am okay",
        "i m ok",
        "i m okay",
        "im ok",
        "im okay",
    ]

    _SAFE_UNACCENTED: List[str] = [
        "toi on",
        "toi on roi",
        "toi khong sao",
        "khong sao dau",
        "khong sao",
        "huy sos",
        "huy canh bao",
        "tat sos",
        "tat canh bao",
        "an toan roi",
        "toi an toan",
        "on roi",
        "binh thuong roi",
        "khong can cap cuu",
        "dung goi cap cuu",
        "khong phai sos",
        "bao nham",
        "nham thoi",
        "i am ok",
        "i am okay",
        "i m ok",
        "i m okay",
        "im ok",
        "im okay",
    ]
    _SAFE_REQUIRES_NO_NEGATION = {
        "tôi ổn",
        "tôi ổn rồi",
        "ổn rồi",
        "an toàn rồi",
        "tôi an toàn",
        "bình thường rồi",
        "toi on",
        "toi on roi",
        "on roi",
        "an toan roi",
        "toi an toan",
        "binh thuong roi",
    }
    _SAFE_NEGATION_PATTERNS = (
        re.compile(r"(?<!\w)(?:không|chưa|chẳng|hổng)\s+(?:hề\s+)?(?:ổn|an toàn|bình thường)(?!\w)"),
        re.compile(r"(?<!\w)(?:khong|chua|chang|hong)\s+(?:he\s+)?(?:on|an toan|binh thuong)(?!\w)"),
    )

    _SOS_UNACCENTED: List[str] = [
        "cuu toi",
        "cuu voi",
        "cuu mang",
        "cap cuu",
        "toi bi nga",
        "toi bi te",
        "bi nga roi",
        "te nga",
        "sos",
        "nguy hiem",
        "khan cap",
        "kho tho",
        "dau tim",
        "dau qua cuu",
    ]
    _SOS_NEGATION_PATTERNS = (
        re.compile(r"(?<!\w)(?:không|chưa|chẳng|đừng|khỏi)\s+(?:có\s+|phải\s+|cần\s+)?(?:nguy hiểm|khẩn cấp|cấp cứu|sos|bị ngã|bị té|cứu\s+tôi|cứu\s+với|cứu\s+mạng)(?!\w)"),
        re.compile(r"(?<!\w)(?:khong|chua|chang|dung|khoi)\s+(?:co\s+|phai\s+|can\s+)?(?:nguy hiem|khan cap|cap cuu|sos|bi nga|bi te|cuu\s+toi|cuu\s+voi|cuu\s+mang)(?!\w)"),
    )

    _POLITE_HELP_SOS_PHRASES: List[str] = [
        "giúp tôi với",
        "ai đó giúp tôi",
        "giup toi voi",
        "ai do giup toi",
    ]

    _TASK_REQUEST_GUARDS: Tuple[str, ...] = (
        "đọc giúp tôi",
        "xem giúp tôi",
        "kiểm tra giúp tôi",
        "chỉ giúp tôi",
        "dẫn giúp tôi",
        "tìm giúp tôi",
        "nhìn giúp tôi",
        "đếm giúp tôi",
        "quét giúp tôi",
        "doc giup toi",
        "xem giup toi",
        "kiem tra giup toi",
        "chi giup toi",
        "dan giup toi",
        "tim giup toi",
        "nhin giup toi",
        "dem giup toi",
        "quet giup toi",
    )

    _MEDICINE_ACCENTED: List[str] = [
        "hộp thuốc",
        "vỉ thuốc",
        "đơn thuốc",
        "uống thuốc",
        "quét thuốc",
        "đọc thuốc",
        "kiểm tra thuốc",
        "dị ứng thuốc",
        "hạn sử dụng",
        "hạn dùng",
        "liều dùng",
        "xem thuoc",
        "thuốc",
    ]
    _MEDICINE_UNACCENTED: List[str] = [
        "hop thuoc",
        "vi thuoc",
        "don thuoc",
        "uong thuoc",
        "quet thuoc",
        "doc thuoc",
        "kiem tra thuoc",
        "di ung thuoc",
        "han su dung",
        "han dung",
        "lieu dung",
    ]

    _CURRENCY_ACCENTED: List[str] = [
        "tờ tiền",
        "mệnh giá",
        "bao nhiêu tiền",
        "đọc tiền",
        "kiểm tra tiền",
        "xem tiền",
        "đếm tiền",
        "tiền giấy",
        "tiền polymer",
        "ngàn đồng",
        "nghìn đồng",
        "vnđ",
        "vnd",
        "cam tien",
        "tiền",
    ]
    _CURRENCY_UNACCENTED: List[str] = [
        "to tien",
        "menh gia",
        "bao nhieu tien",
        "doc tien",
        "kiem tra tien",
        "xem tien",
        "dem tien",
        "tien giay",
        "tien polymer",
        "ngan dong",
        "nghin dong",
        "vnd",
    ]

    _NAVIGATION_ACCENTED: List[str] = [
        "tìm đường",
        "chỉ đường",
        "dẫn đường",
        "đường đi",
        "đường ra",
        "lối đi",
        "phía trước",
        "vật cản",
        "rẽ trái",
        "rẽ phải",
        "đi thẳng",
        "quay lại",
        "ngã tư",
        "ngã ba",
        "cầu thang",
        "hành lang",
        "nhà vệ sinh",
        "vị trí",
        "ở đâu",
        "cách bao nhiêu",
        "tránh",
        "cửa",
        "phòng",
        "bếp",
    ]
    _NAVIGATION_UNACCENTED: List[str] = [
        "tim duong",
        "chi duong",
        "dan duong",
        "duong di",
        "duong ra",
        "loi di",
        "phia truoc",
        "vat can",
        "re trai",
        "re phai",
        "di thang",
        "quay lai",
        "nga tu",
        "nga ba",
        "cau thang",
        "hanh lang",
        "nha ve sinh",
        "vi tri",
        "o dau",
        "cach bao nhieu",
        "ra cua",
    ]

    _CONTAINER_MAGIC = (b"RIFF", b"OggS", b"fLaC", b"ID3")

    def __init__(
        self,
        model_size: Optional[str] = None,
        device: str = "cpu",
        compute_type: Optional[str] = None,
        local_files_only: Optional[bool] = None,
        vad_filter: bool = True,
        language: str = "vi",
        beam_size: int = 2,
        best_of: int = 1,
        temperature: float = 0.0,
        condition_on_previous_text: bool = False,
        sample_rate: int = 16000,
        lazy_load: bool = True,
        cpu_threads: int = 0,
        fallback_model_size: Optional[str] = DEFAULT_FALLBACK_MODEL_SIZE,
    ):
        if model_size is not None and str(model_size).strip():
            self.model_size = str(model_size).strip()
        else:
            env_pho = os.getenv("PHOWHISPER_MODEL_ID", "").strip()
            env_whisper = os.getenv("WHISPER_MODEL_SIZE", "").strip()
            if env_pho and env_pho.lower() not in _DISABLED_PHOWHISPER_VALUES:
                self.model_size = env_pho
            elif env_pho.lower() in _DISABLED_PHOWHISPER_VALUES:
                self.model_size = env_whisper or DEFAULT_FALLBACK_MODEL_SIZE
            else:
                self.model_size = str(DEFAULT_PHOWHISPER_DIR)

        if fallback_model_size is None:
            self.fallback_model_size: Optional[str] = None
        else:
            fb_clean = str(fallback_model_size).strip()
            self.fallback_model_size = fb_clean or None

        self.device = device
        self.compute_type = compute_type or os.getenv("WHISPER_COMPUTE_TYPE", "int8")
        self.local_files_only = local_files_only
        self.vad_filter = bool(vad_filter)
        self.language = language
        self.beam_size = max(1, int(beam_size))
        self.best_of = max(1, int(best_of))
        self.temperature = temperature
        self.condition_on_previous_text = bool(condition_on_previous_text)
        self.sample_rate = max(8000, int(sample_rate))
        self.lazy_load = bool(lazy_load)
        self.cpu_threads = max(0, int(cpu_threads))

        self.model: Any = None
        self._model_lock = threading.Lock()
        self.last_transcription_info: Optional[Dict[str, Any]] = None
        self.last_load_latency_ms: Optional[float] = None
        self.last_error: Optional[str] = None
        self.active_model: Optional[str] = None
        self.backend_used: Optional[str] = None
        self.used_fallback: bool = False
        self.fallback_reason: Optional[str] = None

        if not self.lazy_load:
            self.load_model()

    def _load_single_whisper_model(self, model_spec: str) -> Tuple[Any, str]:
        from faster_whisper import WhisperModel

        is_local = _is_local_path_spec(model_spec)
        target = _resolve_model_target(model_spec)
        if is_local and not _is_valid_ct2_dir(Path(target)):
            raise FileNotFoundError(
                f"Không tìm thấy thư mục mô hình CTranslate2 hoặc thiếu model.bin: {target}"
            )

        if self.local_files_only is not None:
            model = WhisperModel(
                target,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
                local_files_only=bool(self.local_files_only),
            )
        else:
            try:
                model = WhisperModel(
                    target,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads,
                    local_files_only=True,
                )
            except Exception:
                if is_local or os.getenv("HF_HUB_OFFLINE") == "1":
                    raise
                model = WhisperModel(
                    target,
                    device=self.device,
                    compute_type=self.compute_type,
                    cpu_threads=self.cpu_threads,
                    local_files_only=False,
                )
        return model, target

    @staticmethod
    def _is_phowhisper_target(loaded_target: str) -> bool:
        if "phowhisper" in loaded_target.lower():
            return True
        try:
            resolved_loaded = Path(loaded_target).resolve()
        except Exception:
            resolved_loaded = None
        try:
            if resolved_loaded is not None and resolved_loaded == DEFAULT_PHOWHISPER_DIR.resolve():
                return True
        except Exception:
            pass
        env_pho = os.getenv("PHOWHISPER_MODEL_ID", "").strip()
        if env_pho and env_pho.lower() not in _DISABLED_PHOWHISPER_VALUES:
            env_target = _resolve_model_target(env_pho)
            if loaded_target == env_target:
                return True
            try:
                if resolved_loaded is not None and resolved_loaded == Path(env_target).resolve():
                    return True
            except Exception:
                pass
        return False

    def load_model(self) -> Any:
        """Tải PhoWhisper CTranslate2 / faster_whisper.WhisperModel an toàn đa luồng (có fallback)."""
        if self.model is not None:
            return self.model

        with self._model_lock:
            if self.model is not None:
                return self.model

            t0 = time.perf_counter()
            try:
                model, loaded_target = self._load_single_whisper_model(self.model_size)
                self.active_model = loaded_target
                self.used_fallback = False
                self.fallback_reason = None
                self.last_error = None
                self.backend_used = (
                    "phowhisper-ct2"
                    if self._is_phowhisper_target(loaded_target)
                    else "faster-whisper"
                )
            except Exception as primary_exc:
                err_msg = f"{type(primary_exc).__name__}: {primary_exc}"
                self.last_error = err_msg
                if self.fallback_model_size and self.fallback_model_size != self.model_size:
                    try:
                        model, fb_target = self._load_single_whisper_model(self.fallback_model_size)
                        self.active_model = fb_target
                        self.used_fallback = True
                        self.fallback_reason = err_msg
                        self.backend_used = "faster-whisper-fallback"
                    except Exception as fb_exc:
                        raise fb_exc from primary_exc
                else:
                    raise

            self.last_load_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.model = model
            return self.model

    def ensure_model(self) -> Any:
        """Alias cho load_model()."""
        return self.load_model()

    def _resample_float32(self, audio: np.ndarray, src_rate: Optional[int]) -> np.ndarray:
        if audio.size == 0 or src_rate is None or int(src_rate) <= 0 or int(src_rate) == self.sample_rate:
            return audio
        src = int(src_rate)
        target = self.sample_rate
        new_len = max(1, int(round(audio.shape[0] * target / src)))
        if new_len == audio.shape[0]:
            return audio
        if audio.shape[0] == 1:
            return np.repeat(audio, new_len).astype(np.float32)
        src_idx = np.arange(audio.shape[0], dtype=np.float64)
        dst_idx = np.linspace(0.0, float(audio.shape[0] - 1), new_len, dtype=np.float64)
        return np.interp(dst_idx, src_idx, audio.astype(np.float64)).astype(np.float32)

    def _normalize_ndarray(self, arr: np.ndarray, sample_rate: Optional[int]) -> Optional[np.ndarray]:
        if arr.size == 0:
            return None

        squeezed = np.squeeze(arr)
        if squeezed.ndim == 0:
            mono = np.atleast_1d(squeezed)
        elif squeezed.ndim == 1:
            mono = squeezed
        elif squeezed.ndim == 2:
            if squeezed.shape[0] <= 8 and squeezed.shape[1] > 8:
                mono = squeezed.astype(np.float32).mean(axis=0)
            else:
                mono = squeezed.astype(np.float32).mean(axis=1)
        else:
            mono = squeezed.reshape(-1, squeezed.shape[-1]).astype(np.float32).mean(axis=-1)

        if np.issubdtype(arr.dtype, np.integer):
            if arr.dtype == np.int16:
                float_audio = mono.astype(np.float32) / 32768.0
            elif arr.dtype == np.int32:
                float_audio = mono.astype(np.float32) / 2147483648.0
            elif arr.dtype == np.uint8:
                float_audio = (mono.astype(np.float32) - 128.0) / 128.0
            else:
                info = np.iinfo(arr.dtype)
                scale = float(max(abs(info.min), abs(info.max))) or 1.0
                float_audio = mono.astype(np.float32) / scale
        else:
            float_audio = mono.astype(np.float32)

        float_audio = np.nan_to_num(float_audio, nan=0.0, posinf=1.0, neginf=-1.0)
        float_audio = np.clip(float_audio, -1.0, 1.0).astype(np.float32)
        float_audio = self._resample_float32(float_audio, sample_rate)
        return np.ascontiguousarray(float_audio, dtype=np.float32)

    def _prepare_bytes(self, raw_bytes: bytes, sample_rate: Optional[int]) -> Optional[Union[io.BytesIO, np.ndarray]]:
        if not raw_bytes:
            return None
        if raw_bytes.startswith(self._CONTAINER_MAGIC) or raw_bytes[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
            return io.BytesIO(raw_bytes)
        usable_len = len(raw_bytes) - (len(raw_bytes) % 2)
        if usable_len <= 0:
            return None
        pcm = np.frombuffer(raw_bytes[:usable_len], dtype="<i2").astype(np.float32) / 32768.0
        pcm = np.clip(pcm, -1.0, 1.0).astype(np.float32)
        pcm = self._resample_float32(pcm, sample_rate)
        return np.ascontiguousarray(pcm, dtype=np.float32)

    def _prepare_audio(
        self,
        audio_path_or_buffer: Any,
        sample_rate: Optional[int] = None,
    ) -> Optional[Union[str, io.BytesIO, np.ndarray]]:
        if audio_path_or_buffer is None:
            return None

        if isinstance(audio_path_or_buffer, (str, os.PathLike)):
            raw_path = os.fspath(audio_path_or_buffer)
            if not str(raw_path).strip():
                return None
            path = Path(raw_path)
            if not path.is_file():
                raise FileNotFoundError(f"Audio file not found: {path}")
            return str(path)

        if hasattr(audio_path_or_buffer, "read"):
            if hasattr(audio_path_or_buffer, "seekable") and audio_path_or_buffer.seekable():
                audio_path_or_buffer.seek(0)
            data = audio_path_or_buffer.read()
            if isinstance(data, str):
                data = data.encode("utf-8")
            return self._prepare_bytes(bytes(data), sample_rate)

        if isinstance(audio_path_or_buffer, (bytes, bytearray, memoryview)):
            return self._prepare_bytes(bytes(audio_path_or_buffer), sample_rate)

        if isinstance(audio_path_or_buffer, np.ndarray):
            return self._normalize_ndarray(audio_path_or_buffer, sample_rate)

        raise TypeError(f"Unsupported audio input type: {type(audio_path_or_buffer).__name__}")

    def transcribe_with_details(
        self,
        audio_path_or_buffer: Any,
        sample_rate: Optional[int] = None,
        language: Optional[str] = None,
        vad_filter: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Chuyển âm thanh thành văn bản kèm metadata (ngôn ngữ, thời lượng, độ trễ, số segment)."""
        t0 = time.perf_counter()
        self.last_error = None
        use_vad = self.vad_filter if vad_filter is None else bool(vad_filter)
        lang_arg = self.language if language is None else language

        prepared = self._prepare_audio(audio_path_or_buffer, sample_rate=sample_rate)
        if prepared is None:
            info_dict = {
                "language": lang_arg,
                "language_probability": 0.0,
                "duration_s": 0.0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "segments_count": 0,
                "vad_filtered": True,
                "active_model": self.active_model,
                "backend_used": self.backend_used,
                "used_fallback": self.used_fallback,
            }
            self.last_transcription_info = info_dict
            return {"text": "", **info_dict}

        model = self.load_model()
        segments_iter, info = model.transcribe(
            prepared,
            language=lang_arg,
            beam_size=self.beam_size,
            best_of=self.best_of,
            temperature=self.temperature,
            condition_on_previous_text=self.condition_on_previous_text,
            vad_filter=use_vad,
        )
        segment_texts = [seg.text.strip() for seg in segments_iter if seg.text and seg.text.strip()]
        transcript = " ".join(segment_texts).strip()

        info_dict = {
            "language": getattr(info, "language", lang_arg),
            "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
            "duration_s": float(getattr(info, "duration", 0.0) or 0.0),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "segments_count": len(segment_texts),
            "vad_filtered": bool(use_vad and len(segment_texts) == 0),
            "active_model": self.active_model,
            "backend_used": self.backend_used,
            "used_fallback": self.used_fallback,
        }
        self.last_transcription_info = info_dict
        return {"text": transcript, **info_dict}

    def transcribe_audio(
        self,
        audio_path_or_buffer: Any,
        sample_rate: Optional[int] = None,
        language: Optional[str] = None,
        vad_filter: Optional[bool] = None,
    ) -> str:
        """
        Chuyển âm thanh từ file `.wav`, WAV/PCM `bytes`, `BinaryIO`, hoặc `np.ndarray` thành văn bản.
        Ném `FileNotFoundError` nếu truyền đường dẫn file không tồn tại; trả `""` với buffer rỗng/im lặng.
        """
        details = self.transcribe_with_details(
            audio_path_or_buffer,
            sample_rate=sample_rate,
            language=language,
            vad_filter=vad_filter,
        )
        return details["text"]

    @staticmethod
    def _normalize_text(text: str) -> str:
        if not text:
            return ""
        nfc = unicodedata.normalize("NFC", str(text)).lower().strip()
        # Chuẩn hóa S.O.S. / s.o.s / s o s thành "sos" trước khi xóa dấu câu
        nfc = re.sub(r"(?<!\w)s\.?\s*o\.?\s*s\.?(?!\w)", " sos ", nfc)
        cleaned = re.sub(r"[^\w\s]", " ", nfc, flags=re.UNICODE)
        return re.sub(r"\s+", " ", cleaned).strip()

    @staticmethod
    def _strip_accents(text: str) -> str:
        if not text:
            return ""
        replaced = text.replace("đ", "d").replace("Đ", "D")
        nfd = unicodedata.normalize("NFD", replaced)
        stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
        return re.sub(r"\s+", " ", stripped).strip()

    @staticmethod
    def _match_phrase(haystack: str, phrases: List[str]) -> Optional[str]:
        for phrase in phrases:
            if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", haystack):
                return phrase
        return None

    def classify_intent(self, transcript: str) -> Dict[str, Any]:
        """
        Phân loại ý định giọng nói theo thứ tự ưu tiên an toàn:
        SOS_CANCEL -> SOS_TRIGGER -> MEDICINE_CHECK -> CURRENCY_CHECK -> NAVIGATION -> UNKNOWN.
        """
        raw_text = "" if transcript is None else str(transcript)
        norm = self._normalize_text(raw_text)
        if not norm:
            return {
                "intent": "UNKNOWN",
                "text": raw_text,
                "matched_keyword": None,
                "confidence": 0.0,
            }

        unaccented = self._strip_accents(norm)

        # 1. Kiểm tra SOS_CANCEL trước SOS_TRIGGER (kèm bộ lọc phủ định như "tôi không ổn")
        cancel_negated = any(pat.search(norm) or pat.search(unaccented) for pat in self._SAFE_NEGATION_PATTERNS)
        safe_match = self._match_phrase(norm, self.SAFE_KEYWORDS) or self._match_phrase(unaccented, self._SAFE_UNACCENTED)
        if safe_match and not (cancel_negated and safe_match in self._SAFE_REQUIRES_NO_NEGATION):
            return {
                "intent": "SOS_CANCEL",
                "text": raw_text,
                "matched_keyword": safe_match,
                "confidence": 0.96,
            }

        # 2. Kiểm tra SOS_TRIGGER (không chứa "giúp tôi" chung chung; bảo vệ bởi bộ lọc phủ định & ngữ cảnh nhờ vả)
        sos_negated = any(pat.search(norm) or pat.search(unaccented) for pat in self._SOS_NEGATION_PATTERNS)
        has_task_guard = any(
            re.search(rf"(?<!\w){re.escape(g)}(?!\w)", norm) or re.search(rf"(?<!\w){re.escape(g)}(?!\w)", unaccented)
            for g in self._TASK_REQUEST_GUARDS
        )
        has_domain_context = bool(
            self._match_phrase(norm, self._MEDICINE_ACCENTED)
            or self._match_phrase(unaccented, self._MEDICINE_UNACCENTED)
            or self._match_phrase(norm, self._CURRENCY_ACCENTED)
            or self._match_phrase(unaccented, self._CURRENCY_UNACCENTED)
            or self._match_phrase(norm, self._NAVIGATION_ACCENTED)
            or self._match_phrase(unaccented, self._NAVIGATION_UNACCENTED)
        )

        if not sos_negated:
            sos_match = self._match_phrase(norm, self.SOS_KEYWORDS) or self._match_phrase(unaccented, self._SOS_UNACCENTED)
            if sos_match:
                return {
                    "intent": "SOS_TRIGGER",
                    "text": raw_text,
                    "matched_keyword": sos_match,
                    "confidence": 0.98,
                }
            if not has_task_guard and not has_domain_context:
                polite_sos = self._match_phrase(norm, self._POLITE_HELP_SOS_PHRASES) or self._match_phrase(
                    unaccented, self._POLITE_HELP_SOS_PHRASES
                )
                if polite_sos:
                    return {
                        "intent": "SOS_TRIGGER",
                        "text": raw_text,
                        "matched_keyword": polite_sos,
                        "confidence": 0.9,
                    }

        # 3. MEDICINE_CHECK
        med_match = self._match_phrase(norm, self._MEDICINE_ACCENTED) or self._match_phrase(
            unaccented, self._MEDICINE_UNACCENTED
        )
        if med_match:
            return {
                "intent": "MEDICINE_CHECK",
                "text": raw_text,
                "matched_keyword": med_match,
                "confidence": 0.94,
            }

        # 4. CURRENCY_CHECK
        cur_match = self._match_phrase(norm, self._CURRENCY_ACCENTED) or self._match_phrase(
            unaccented, self._CURRENCY_UNACCENTED
        )
        if cur_match:
            return {
                "intent": "CURRENCY_CHECK",
                "text": raw_text,
                "matched_keyword": cur_match,
                "confidence": 0.94,
            }

        # 5. NAVIGATION
        nav_match = self._match_phrase(norm, self._NAVIGATION_ACCENTED) or self._match_phrase(
            unaccented, self._NAVIGATION_UNACCENTED
        )
        if nav_match:
            return {
                "intent": "NAVIGATION",
                "text": raw_text,
                "matched_keyword": nav_match,
                "confidence": 0.92,
            }

        # 6. UNKNOWN
        return {
            "intent": "UNKNOWN",
            "text": raw_text,
            "matched_keyword": None,
            "confidence": 0.0,
        }
