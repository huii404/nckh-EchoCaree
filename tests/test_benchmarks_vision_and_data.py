"""Benchmark & prototype suite for Vision, OCR, Cache, Font, and Dataset checks (BENCH-10 .. BENCH-14)."""

from __future__ import annotations

import difflib
import functools
import hashlib
import importlib
import re
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
SCRIPTS = ROOT / "train_data" / "scripts"
for _p in (CODE, SCRIPTS):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

validate_datasets = importlib.import_module("validate_datasets")
from context_brain.unified_vision_engine import UnifiedVisionEngine  # noqa: E402
from medicine_ocr import vaipe_dataset  # noqa: E402
from medicine_ocr.blister_detector import BlisterPackDetector  # noqa: E402
from medicine_ocr.medicine_checker import MedicineSafetyChecker  # noqa: E402
from vnd_currency.currency_recognizer import VNDCurrencyRecognizer  # noqa: E402

train_medicine_classifier = importlib.import_module("medicine_ocr.train_medicine_classifier")
train_currency = importlib.import_module("vnd_currency.train_currency")


# ---------------------------------------------------------------------------
# BENCH-10 Prototype: Precomputed VAIPE index + precompiled regex + length guard
# ---------------------------------------------------------------------------
_NON_WORD_RE = re.compile(r"[^\w\s]")


def _build_vaipe_index() -> Tuple[Tuple[str, Dict[str, Any], str, int], ...]:
    entries: List[Tuple[str, Dict[str, Any], str, int]] = []
    for slug, info in vaipe_dataset.VAIPE_PROFILE_MAPPING.items():
        candidates = [info["display_name"].lower(), info["active_ingredient"].lower()] + [
            b.lower() for b in info["brand_names"]
        ]
        for cand in candidates:
            cand_clean = _NON_WORD_RE.sub(" ", cand).strip()
            if not cand_clean or len(cand_clean) < 3:
                continue
            entries.append((slug, info, cand_clean, len(cand_clean)))
    return tuple(entries)


_VAIPE_INDEX = _build_vaipe_index()


def _find_vaipe_match_fast(text: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    if not text or not str(text).strip():
        return None
    cleaned = _NON_WORD_RE.sub(" ", str(text).lower()).strip()
    q_len = len(cleaned)
    if q_len < 3:
        return None
    sm = difflib.SequenceMatcher(None, "", cleaned)
    for slug, info, cand_clean, cand_len in _VAIPE_INDEX:
        if cand_clean in cleaned or cleaned in cand_clean:
            return slug, info
        # Upper bound: 2 * min(la, lb) / (la + lb) > 0.75  <=>  8 * min > 3 * (la + lb)
        if 8 * min(cand_len, q_len) > 3 * (cand_len + q_len):
            sm.set_seq1(cand_clean)
            if sm.real_quick_ratio() > 0.75 and sm.quick_ratio() > 0.75 and sm.ratio() > 0.75:
                return slug, info
    return None


# ---------------------------------------------------------------------------
# BENCH-11 Prototype: Early-exit obstacle & fast thumbnail pre-gated medicine scan
# ---------------------------------------------------------------------------
def _detect_medicine_gated(
    engine: UnifiedVisionEngine,
    frame_bgr: np.ndarray,
    is_forced: bool = False,
    has_screen_obstacle: bool = False,
    avoid_bboxes: Optional[List[List[int]]] = None,
    candidate_box_rois: Optional[List[List[int]]] = None,
) -> Optional[Dict[str, Any]]:
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    if has_screen_obstacle and not is_forced:
        return None

    if not is_forced and not candidate_box_rois:
        thumb = frame_bgr[::4, ::4]
        gray_t = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        std_val = float(np.std(gray_t))
        if std_val < 8.0:
            return None
        diff_x = np.abs(np.diff(gray_t.astype(np.int16), axis=1))
        has_strong_edges = int(np.count_nonzero(diff_x > 12)) >= 4
        has_color_foil = int(np.count_nonzero(np.ptp(thumb, axis=2) > 40)) >= 20
        if not has_strong_edges and not has_color_foil:
            return None

    return engine.detect_medicine(
        frame_bgr,
        is_forced=is_forced,
        has_screen_obstacle=has_screen_obstacle,
        avoid_bboxes=avoid_bboxes,
        candidate_box_rois=candidate_box_rois,
    )


# ---------------------------------------------------------------------------
# BENCH-12 Prototype: Fast strided hash + structured nested copy (no JSON roundtrip)
# ---------------------------------------------------------------------------
def _fast_frame_hash(bgr: np.ndarray) -> str:
    return hashlib.blake2b(bgr[::12, ::12].tobytes(), digest_size=16).hexdigest()


def _copy_nested_result(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _copy_nested_result(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_copy_nested_result(v) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# BENCH-13 Prototype: @lru_cache font loaders for medicine & currency renderers
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _load_font_medicine_cached(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/tahomabd.ttf", "C:/Windows/Fonts/segoeuib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


@functools.lru_cache(maxsize=32)
def _load_font_currency_cached(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/tahomabd.ttf", "C:/Windows/Fonts/segoeuib.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/segoeui.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# BENCH-14 Prototype: Single-pass OpenCV decode validator + stat-keyed path cache
# ---------------------------------------------------------------------------
def _check_image_readable_fast(
    path: Path,
    cache: Optional[Dict[Tuple[str, int, int], Optional[str]]] = None,
) -> Optional[str]:
    try:
        st = path.stat()
    except OSError:
        return f"File ảnh không tồn tại: {path}"
    if not stat.S_ISREG(st.st_mode):
        return f"File ảnh không tồn tại: {path}"
    if st.st_size <= 0:
        return f"File ảnh rỗng (0 bytes): {path}"

    cache_key = (str(path), st.st_size, st.st_mtime_ns)
    if cache is not None and cache_key in cache:
        return cache[cache_key]

    err: Optional[str] = None
    try:
        raw_bytes = np.fromfile(str(path), dtype=np.uint8)
        arr = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
        if arr is None or arr.size == 0:
            err = f"OpenCV không thể giải mã ảnh {path}"
        elif arr.shape[0] < 2 or arr.shape[1] < 2:
            err = f"Kích thước ảnh quá nhỏ ({arr.shape[1]}x{arr.shape[0]}): {path}"
    except Exception as exc:
        err = f"Lỗi OpenCV khi đọc ảnh {path}: {exc}"

    if cache is not None:
        cache[cache_key] = err
    return err


class TestBenchmarksVisionAndData(unittest.TestCase):
    def test_bench_10_vaipe_match_precomputed_index(self) -> None:
        queries = [
            "Kavasdin-5",
            "HAPACOL 500",
            "Paracetamol 500mg",
            "Amoxicillin",
            "Amlodipine besylate",
            "vitamin c stada",
            "Glucophage 500",
            "OSPEN 500",
            "KAVASDlN 5",
            "Paracetmol 500mg",
            "Amoxicilin 500",
            "Acid ascorbic",
            "aspirin unknown",
            "ibuprofen 400mg",
            "",
            "   ",
            "ab",
        ]

        for q in queries:
            orig = vaipe_dataset.find_vaipe_match(q)
            opt = _find_vaipe_match_fast(q)
            self.assertEqual(orig, opt, f"Mismatch for VAIPE query {q!r}")

        iters = 80
        t0 = time.perf_counter()
        for _ in range(iters):
            for q in queries:
                vaipe_dataset.find_vaipe_match(q)
        orig_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(iters):
            for q in queries:
                _find_vaipe_match_fast(q)
        opt_time = time.perf_counter() - t1

        speedup = orig_time / max(opt_time, 1e-9)
        print(
            f"[BENCH-10] vaipe_dataset.find_vaipe_match: "
            f"Original={orig_time * 1000:.2f}ms | Optimized={opt_time * 1000:.2f}ms | Speedup={speedup:.2f}x"
        )
        self.assertLess(opt_time, orig_time)
        self.assertGreater(speedup, 1.2)

    def test_bench_11_unified_vision_detect_medicine_gating(self) -> None:
        engine = UnifiedVisionEngine(load_models=False, blister_detector=BlisterPackDetector(min_pills=4))
        rng = np.random.default_rng(7)

        # Build 15 synthetic non-medicine frames (5 screen_obstacle, 5 blank, 5 plain gradient)
        non_med_cases: List[Tuple[np.ndarray, bool]] = []
        for _ in range(5):
            textured = rng.integers(30, 220, (480, 640, 3), dtype=np.uint8)
            non_med_cases.append((textured, True))
        for val in (0, 60, 128, 200, 250):
            non_med_cases.append((np.full((480, 640, 3), val, dtype=np.uint8), False))
        grad_x = np.linspace(80, 140, 640, dtype=np.uint8)[None, :, None]
        for offset in (0, 10, 20, 30, 40):
            plain = np.broadcast_to(grad_x + offset, (480, 640, 3)).copy()
            non_med_cases.append((plain, False))

        # Positive synthetic 2x5 pill-grid blister frame
        pos_frame = np.full((480, 640, 3), 60, dtype=np.uint8)
        for r in range(2):
            for c in range(5):
                cv2.circle(pos_frame, (200 + c * 45, 190 + r * 45), 14, (245, 245, 245), -1)

        # Functional parity checks
        for frame, has_obs in non_med_cases:
            orig_res = engine.detect_medicine(frame, is_forced=False, has_screen_obstacle=has_obs)
            opt_res = _detect_medicine_gated(engine, frame, is_forced=False, has_screen_obstacle=has_obs)
            self.assertIsNone(orig_res)
            self.assertIsNone(opt_res)

        orig_pos = engine.detect_medicine(pos_frame, is_forced=False, has_screen_obstacle=False)
        opt_pos = _detect_medicine_gated(engine, pos_frame, is_forced=False, has_screen_obstacle=False)
        self.assertIsNotNone(orig_pos)
        self.assertEqual(orig_pos["type"], "MEDICINE_BLISTER")
        self.assertEqual(orig_pos, opt_pos)

        repeats = 2
        t0 = time.perf_counter()
        for _ in range(repeats):
            for frame, has_obs in non_med_cases:
                engine.detect_medicine(frame, is_forced=False, has_screen_obstacle=has_obs)
        orig_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(repeats):
            for frame, has_obs in non_med_cases:
                _detect_medicine_gated(engine, frame, is_forced=False, has_screen_obstacle=has_obs)
        opt_time = time.perf_counter() - t1

        speedup = orig_time / max(opt_time, 1e-9)
        print(
            f"[BENCH-11] UnifiedVisionEngine.detect_medicine: "
            f"Original={orig_time * 1000:.2f}ms | Optimized={opt_time * 1000:.2f}ms | Speedup={speedup:.2f}x"
        )
        self.assertLess(opt_time, orig_time)
        self.assertGreater(speedup, 3.0)

    def test_bench_12_cache_hashing_and_copy_isolation(self) -> None:
        rng = np.random.default_rng(12)
        frame = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)

        cur_rec = VNDCurrencyRecognizer(enable_ocr=False)
        med_chk = MedicineSafetyChecker(
            profile_path=str(ROOT / "configs" / "medical_profile_sample.json"),
            external_api_enabled=False,
        )

        cur_payload: Dict[str, Any] = {
            "denomination_vnd": 50000,
            "confidence": 0.96,
            "ocr_digits": 50000,
            "agreement": True,
            "voice_prompt": "Tờ tiền 50.000 đồng.",
            "latency_ms": 1.2,
        }
        med_payload: Dict[str, Any] = {
            "status": "SAFE",
            "source": "paddle_ocr",
            "medicine_name": "Paracetamol 500mg",
            "prescribed": True,
            "voice_prompt": "Đã nhận diện Paracetamol 500mg.",
            "details": {
                "detected_name": "Paracetamol 500mg",
                "dosage": "500mg",
                "expiry_date": "12/2030",
                "raw_lines": ["Paracetamol 500mg", "HSD 12/2030"],
            },
        }

        cur_hash_orig = cur_rec._hash_frame(frame)
        med_hash_orig = med_chk._hash_frame(frame)
        self.assertIsNotNone(cur_hash_orig)
        self.assertIsNotNone(med_hash_orig)
        cur_rec._predict_cache[cur_hash_orig] = dict(cur_payload)
        med_chk._eval_cache[med_hash_orig] = _copy_nested_result(med_payload)

        fast_cur_cache: Dict[str, Dict[str, Any]] = {_fast_frame_hash(frame): dict(cur_payload)}
        fast_med_cache: Dict[str, Dict[str, Any]] = {_fast_frame_hash(frame): _copy_nested_result(med_payload)}

        def _opt_cur_hit(img: np.ndarray) -> Dict[str, Any]:
            t_start = time.perf_counter()
            key = _fast_frame_hash(img)
            res = _copy_nested_result(fast_cur_cache[key])
            res["latency_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
            return res

        def _opt_med_hit(img: np.ndarray) -> Dict[str, Any]:
            key = _fast_frame_hash(img)
            return _copy_nested_result(fast_med_cache[key])

        # Functional parity + nested mutation isolation
        orig_cur = cur_rec.predict(frame)
        opt_cur = _opt_cur_hit(frame)
        for field in ("denomination_vnd", "confidence", "ocr_digits", "agreement", "voice_prompt"):
            self.assertEqual(orig_cur[field], opt_cur[field])
        opt_cur["denomination_vnd"] = -1
        self.assertEqual(fast_cur_cache[_fast_frame_hash(frame)]["denomination_vnd"], 50000)

        orig_med = med_chk.evaluate_medicine(image=frame)
        opt_med = _opt_med_hit(frame)
        self.assertEqual(orig_med, opt_med)
        opt_med["status"] = "MUTATED"
        opt_med["details"]["detected_name"] = "MUTATED"
        opt_med["details"]["raw_lines"].append("MUTATED")
        cached_med = fast_med_cache[_fast_frame_hash(frame)]
        self.assertEqual(cached_med["status"], "SAFE")
        self.assertEqual(cached_med["details"]["detected_name"], "Paracetamol 500mg")
        self.assertEqual(cached_med["details"]["raw_lines"], ["Paracetamol 500mg", "HSD 12/2030"])

        iters = 120
        t0 = time.perf_counter()
        for _ in range(iters):
            cur_rec.predict(frame)
            med_chk.evaluate_medicine(image=frame)
        orig_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(iters):
            _opt_cur_hit(frame)
            _opt_med_hit(frame)
        opt_time = time.perf_counter() - t1

        speedup = orig_time / max(opt_time, 1e-9)
        print(
            f"[BENCH-12] Cache hash+copy (Currency+Medicine): "
            f"Original={orig_time * 1000:.2f}ms | Optimized={opt_time * 1000:.2f}ms | Speedup={speedup:.2f}x"
        )
        self.assertLess(opt_time, orig_time)
        self.assertGreater(speedup, 1.5)

    def test_bench_13_load_font_lru_cache(self) -> None:
        _load_font_medicine_cached.cache_clear()
        _load_font_currency_cached.cache_clear()

        def _render_text_array(font: ImageFont.ImageFont, label: str) -> np.ndarray:
            img = Image.new("RGB", (260, 64), (255, 255, 255))
            draw = ImageDraw.Draw(img)
            draw.text((8, 12), label, fill=(20, 20, 20), font=font)
            return np.asarray(img)

        # Verify font class, bbox, and rendered pixel parity
        for orig_fn, opt_fn, sample_text in (
            (train_medicine_classifier._load_font, _load_font_medicine_cached, "Hapacol 500"),
            (train_currency._load_font, _load_font_currency_cached, "500.000 VND"),
        ):
            for size, bold in ((12, False), (22, True)):
                f_orig = orig_fn(size, bold)
                f_opt = opt_fn(size, bold)
                self.assertIs(type(f_orig), type(f_opt))
                self.assertEqual(f_orig.getbbox(sample_text), f_opt.getbbox(sample_text))
                self.assertTrue(
                    np.array_equal(
                        _render_text_array(f_orig, sample_text),
                        _render_text_array(f_opt, sample_text),
                    )
                )

        _load_font_medicine_cached.cache_clear()
        _load_font_currency_cached.cache_clear()

        sizes = (9, 10, 11, 12, 13, 22, 28)
        cycles = 25

        t0 = time.perf_counter()
        for _ in range(cycles):
            for sz in sizes:
                for bold in (False, True):
                    train_medicine_classifier._load_font(sz, bold)
                    train_currency._load_font(sz, bold)
        orig_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        for _ in range(cycles):
            for sz in sizes:
                for bold in (False, True):
                    _load_font_medicine_cached(sz, bold)
                    _load_font_currency_cached(sz, bold)
        opt_time = time.perf_counter() - t1

        speedup = orig_time / max(opt_time, 1e-9)
        print(
            f"[BENCH-13] _load_font (medicine+currency): "
            f"Original={orig_time * 1000:.2f}ms | Optimized={opt_time * 1000:.2f}ms | Speedup={speedup:.2f}x"
        )
        self.assertLess(opt_time, orig_time)
        self.assertGreater(speedup, 2.0)

    def test_bench_14_validate_datasets_single_pass_image_check(self) -> None:
        rng = np.random.default_rng(14)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            valid_paths: List[Path] = []
            for idx in range(30):
                p = tmp / f"valid_{idx:02d}.png"
                img = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
                cv2.rectangle(img, (16, 16), (208, 208), (220, 180, 40), 3)
                self.assertTrue(cv2.imwrite(str(p), img))
                valid_paths.append(p)

            corrupt_path = tmp / "corrupt.png"
            corrupt_path.write_bytes(b"not-a-valid-png-payload-12345")

            zero_path = tmp / "empty.png"
            zero_path.write_bytes(b"")

            tiny_path = tmp / "tiny_1x1.png"
            self.assertTrue(cv2.imwrite(str(tiny_path), np.zeros((1, 1, 3), dtype=np.uint8)))

            missing_path = tmp / "missing.png"
            invalid_paths = [corrupt_path, zero_path, tiny_path, missing_path]
            all_paths = valid_paths + invalid_paths

            cache: Dict[Tuple[str, int, int], Optional[str]] = {}
            for p in valid_paths:
                self.assertIsNone(validate_datasets._check_image_readable(p))
                self.assertIsNone(_check_image_readable_fast(p, cache=cache))
            for p in invalid_paths:
                self.assertIsNotNone(validate_datasets._check_image_readable(p))
                self.assertIsNotNone(_check_image_readable_fast(p, cache=cache))

            # Clear cache so pass 1 measures real single-pass decode and pass 2 models splits.csv re-check
            cache.clear()
            passes = 2

            t0 = time.perf_counter()
            for _ in range(passes):
                for p in all_paths:
                    validate_datasets._check_image_readable(p)
            orig_time = time.perf_counter() - t0

            t1 = time.perf_counter()
            for _ in range(passes):
                for p in all_paths:
                    _check_image_readable_fast(p, cache=cache)
            opt_time = time.perf_counter() - t1

            speedup = orig_time / max(opt_time, 1e-9)
            print(
                f"[BENCH-14] validate_datasets._check_image_readable: "
                f"Original={orig_time * 1000:.2f}ms | Optimized={opt_time * 1000:.2f}ms | Speedup={speedup:.2f}x"
            )
            self.assertLess(opt_time, orig_time)
            self.assertGreater(speedup, 1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
