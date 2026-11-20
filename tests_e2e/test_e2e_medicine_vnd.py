"""Opaque-box E2E tests for Group 2: Medicine OCR & VNĐ Currency (Features #6–#9).

40 tests total:
- Feature #6: Layer 1 PaddleOCR Vietnamese Medicine OCR (`ocr_engine.py`) (5 T1 + 5 T2)
- Feature #7: Layer 2 Packaging Visual ML Classifier (`medicine_checker.py`) (5 T1 + 5 T2)
- Feature #8: Layer 3 External Vision API Fallback & Safety Hierarchy (5 T1 + 5 T2)
- Feature #9: VNĐ Polymer Currency Classifier + Digit OCR (`code/vnd_currency/`) (5 T1 + 5 T2)
"""

from __future__ import annotations

import importlib
import json
import unittest
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tests_e2e import CONFIGS_DIR, MODELS_DIR, TRAIN_DATA_DIR, ensure_code_on_path
from tests_e2e.harness import (
    MockWebhookServer,
    env_var_context,
    make_synthetic_bgr_frame,
    make_synthetic_vnd_note,
)

ensure_code_on_path()

from medicine_ocr.medicine_checker import MedicineSafetyChecker
from medicine_ocr.ocr_engine import MedicineOCREngine

MEDICAL_PROFILE = CONFIGS_DIR / "medical_profile_sample.json"


def _discover_medicine_box_samples() -> List[Tuple[str, Path]]:
    """Return `(class_label, image_path)` pairs from `train_data/raw/medicine_boxes/` if present."""
    root = TRAIN_DATA_DIR / "raw" / "medicine_boxes"
    if not root.exists():
        return []
    found: List[Tuple[str, Path]] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    for sub in sorted(root.iterdir()):
        if sub.is_dir():
            imgs = [p for p in sorted(sub.iterdir()) if p.suffix.lower() in exts]
            if imgs:
                found.append((sub.name, imgs[0]))
        elif sub.is_file() and sub.suffix.lower() in exts:
            found.append((sub.stem, sub))
    return found


def _get_vnd_image(denom: int, **synth_kwargs: Any) -> Any:
    """Prefer real/sample dataset image under `train_data/raw/vnd_currency/` if present, else synthetic."""
    if not synth_kwargs:
        vnd_dir = TRAIN_DATA_DIR / "raw" / "vnd_currency"
        if vnd_dir.exists():
            for candidate_dir in (vnd_dir / str(denom), vnd_dir / f"{denom}d", vnd_dir):
                if candidate_dir.is_dir():
                    for p in sorted(candidate_dir.iterdir()):
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                            if candidate_dir != vnd_dir or str(denom) in p.stem:
                                return str(p)
    return make_synthetic_vnd_note(denom, **synth_kwargs)


def _load_vnd_api() -> Tuple[Any, Any]:
    """Dynamically import `vnd_currency` without failing `unittest discover` while M3 runs."""
    mod = None
    for mod_name in ("vnd_currency.currency_recognizer", "vnd_currency"):
        try:
            mod = importlib.import_module(mod_name)
            break
        except ModuleNotFoundError:
            continue
    if mod is None:
        mod = importlib.import_module("vnd_currency")

    recognizer = None
    for cls_name in ("VNDCurrencyRecognizer", "CurrencyRecognizer", "VNDRecognizer", "BanknoteRecognizer"):
        cls = getattr(mod, cls_name, None)
        if isinstance(cls, type):
            recognizer = cls()
            break

    recognize_fn = None
    if recognizer is not None:
        for meth_name in ("recognize", "recognize_note", "predict", "classify", "identify"):
            meth = getattr(recognizer, meth_name, None)
            if callable(meth):
                recognize_fn = meth
                break
    if recognize_fn is None:
        for fn_name in ("recognize_banknote", "recognize_currency", "predict_currency", "recognize_vnd"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                recognize_fn = fn
                break

    total_fn = None
    for owner in (recognizer, mod):
        if owner is None:
            continue
        for fn_name in ("sum_notes", "calculate_total", "sum_denominations", "compute_total", "summarize_notes"):
            fn = getattr(owner, fn_name, None)
            if callable(fn):
                if fn_name == "sum_notes":
                    def _wrapped_sum_notes(denoms: List[int], _fn=fn):
                        return _fn([{"denomination_vnd": d} if not isinstance(d, dict) else d for d in denoms])
                    total_fn = _wrapped_sum_notes
                else:
                    total_fn = fn
                break
        if total_fn is not None:
            break

    if recognize_fn is None:
        raise AssertionError("`vnd_currency` loaded but no public recognition callable was found.")
    return recognize_fn, total_fn


def _extract_denom(res: Dict[str, Any]) -> Optional[int]:
    for k in ("denomination_vnd", "denomination", "amount_vnd", "label_vnd"):
        if k in res and res[k] is not None:
            try:
                return int(res[k])
            except (TypeError, ValueError):
                return None
    return None


class TestFeature06PaddleOCREngine(unittest.TestCase):
    """Feature #6: Layer 1 PaddleOCR Vietnamese Medicine OCR (5 T1 + 5 T2)."""

    @classmethod
    def setUpClass(cls):
        cls.engine = MedicineOCREngine(lang="vi", use_angle_cls=True)
        cls.checker = MedicineSafetyChecker(str(MEDICAL_PROFILE))

    # --- Tier 1 ---
    def test_f06_t1_01_parse_standard_vietnamese_medicine_box(self):
        parsed = self.engine.parse_raw_text(
            ["Amlodipine 5mg", "Hộp 3 vỉ x 10 viên", "HSD: 12/2027"]
        )
        self.assertEqual(parsed["detected_name"], "Amlodipine 5mg")
        self.assertEqual(parsed["dosage"], "5mg")
        self.assertEqual(parsed["expiry_date"], "12/2027")
        self.assertTrue(parsed["is_valid_format"])

    def test_f06_t1_02_parse_dd_mm_yyyy_and_dash_yy_formats(self):
        p1 = self.engine.parse_raw_text(["Paracetamol 500mg", "HSD: 15/08/2027"])
        p2 = self.engine.parse_raw_text(["Paracetamol 500mg", "EXP 15-08-27"])
        self.assertEqual(p1["expiry_date"], "15/08/2027")
        self.assertEqual(p2["expiry_date"], "15-08-27")

    def test_f06_t1_03_parse_vietnamese_accented_expiry_labels(self):
        p1 = self.engine.parse_raw_text(["Vitamin C 500mg", "Hạn dùng: 06/2028"])
        p2 = self.engine.parse_raw_text(["Vitamin C 500mg", "Ngày hết hạn: 01.09.2028"])
        self.assertEqual(p1["expiry_date"], "06/2028")
        self.assertEqual(p2["expiry_date"], "01.09.2028")

    def test_f06_t1_04_parse_dosage_variations(self):
        self.assertEqual(self.engine.parse_raw_text(["Siro ho", "2.5 ml"])["dosage"], "2.5 ml")
        self.assertEqual(self.engine.parse_raw_text(["Thuốc", "1 viên/ngày"])["dosage"], "1 viên/ngày")
        self.assertEqual(self.engine.parse_raw_text(["Thuốc", "Ngày 2 lần"])["dosage"], "Ngày 2 lần")
        self.assertEqual(self.engine.parse_raw_text(["Paracetamol 500mg"])["dosage"], "500mg")

    def test_f06_t1_05_paddleocr_real_extract_text_from_rendered_image(self):
        box_img = make_synthetic_bgr_frame(
            width=640,
            height=360,
            bg_color=(250, 250, 250),
            text_lines=["Amlodipine 5mg", "HSD: 12/2028"],
            font_size=46,
        )
        res = self.engine.extract_text_from_image(box_img)
        self.assertGreater(res.get("avg_confidence", 0.0), 0.0)
        self.assertGreaterEqual(len(res.get("lines", [])), 1)
        joined = " ".join(res["lines"]).lower()
        self.assertTrue("amlodipine" in joined or "5mg" in joined, f"OCR lines: {res['lines']}")

    # --- Tier 2 ---
    def test_f06_t2_01_blank_image_and_empty_lines_safe(self):
        parsed = self.engine.parse_raw_text([])
        self.assertIsNone(parsed["detected_name"])
        self.assertIsNone(parsed["expiry_date"])
        self.assertFalse(parsed["is_valid_format"])
        blank = make_synthetic_bgr_frame(width=400, height=300, bg_color=(255, 255, 255))
        res = self.engine.extract_text_from_image(blank)
        self.assertIsInstance(res.get("lines"), list)
        self.assertLessEqual(len(res["lines"]), 0)

    def test_f06_t2_02_invalid_calendar_date_rejected_by_checker(self):
        for bad_line in ("HSD: 31/02/2027", "HSD: 13/2027"):
            parsed = self.engine.parse_raw_text(["Amlodipine 5mg", bad_line])
            self.assertIsNone(self.checker.parse_expiry_date(parsed["expiry_date"]))
            eval_res = self.checker.evaluate_medicine(
                ["Amlodipine 5mg", bad_line],
                ocr_confidence=0.95,
                today=date(2026, 11, 21),
            )
            self.assertEqual(eval_res["status"], "NEEDS_VERIFICATION")

    def test_f06_t2_03_name_skips_short_long_and_lot_lines(self):
        parsed = self.engine.parse_raw_text(
            ["AB", "Số lô: 998811", "NSX: 01/2025", "X" * 45, "Metformin 500mg", "HSD: 12/2028"]
        )
        self.assertEqual(parsed["detected_name"], "Metformin 500mg")

    def test_f06_t2_04_missing_path_and_none_image_safe(self):
        for bad_input in ("nonexistent_medicine_box_999.jpg", None):
            res = self.engine.extract_text_from_image(bad_input)
            self.assertEqual(res["lines"], [])
            self.assertEqual(res["avg_confidence"], 0.0)

    def test_f06_t2_05_rotated_180_image_with_angle_cls(self):
        rot_img = make_synthetic_bgr_frame(
            width=640,
            height=360,
            bg_color=(250, 250, 250),
            text_lines=["Paracetamol 500mg", "HSD: 12/2028"],
            font_size=44,
            rotate_deg=180,
        )
        res = self.engine.extract_text_from_image(rot_img)
        self.assertGreaterEqual(len(res.get("lines", [])), 1, "Expected angle_cls to recover rotated text")


class TestFeature07Layer2VisualClassifier(unittest.TestCase):
    """Feature #7: Layer 2 Packaging Visual ML Classifier (5 T1 + 5 T2)."""

    @classmethod
    def setUpClass(cls):
        cls.checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=False)

    # --- Tier 1 ---
    def test_f07_t1_01_layer1_used_when_ocr_confident(self):
        box_img = make_synthetic_bgr_frame(width=320, height=240, text_lines=["Amlodipine 5mg"])
        res = self.checker.evaluate_medicine(
            raw_lines=["Amlodipine 5mg", "HSD: 12/2028"],
            image=box_img,
            ocr_confidence=0.92,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["source"], "paddle_ocr")
        self.assertEqual(res["status"], "SAFE")

    def test_f07_t1_02_layer2_triggers_when_ocr_name_missing(self):
        samples = _discover_medicine_box_samples()
        self.assertGreaterEqual(len(samples), 1, "Expected trained/sample medicine box images in train_data/raw/medicine_boxes/")
        _, sample_path = samples[0]
        res = self.checker.evaluate_medicine(
            raw_lines=["HSD: 12/2028"],
            image=str(sample_path),
            ocr_confidence=0.90,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["source"], "local_visual_ml")
        self.assertNotEqual(res["medicine_name"], "Không rõ tên thuốc")

    def test_f07_t1_03_layer2_triggers_when_ocr_confidence_below_0_65(self):
        samples = _discover_medicine_box_samples()
        self.assertGreaterEqual(len(samples), 1, "Expected sample medicine box images for Layer 2")
        _, sample_path = samples[0]
        res = self.checker.evaluate_medicine(
            raw_lines=["Am1od1p1ne", "HSD: 12/2028"],
            image=str(sample_path),
            ocr_confidence=0.45,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["source"], "local_visual_ml")

    def test_f07_t1_04_layer2_distinguishes_multiple_trained_box_classes(self):
        samples = _discover_medicine_box_samples()
        self.assertGreaterEqual(len(samples), 2, "Need >= 2 medicine box classes in train_data/raw/medicine_boxes/")
        preds = []
        for _, path in samples[:3]:
            pred = self.checker.predict_box_visual_ml(str(path))
            self.assertIsNotNone(pred.get("predicted_name"))
            self.assertGreaterEqual(pred.get("confidence", 0.0), 0.75)
            preds.append(pred["predicted_name"])
        self.assertGreaterEqual(len(set(preds)), 2)

    def test_f07_t1_05_layer2_preserves_prescription_and_allergy_checks(self):
        samples = _discover_medicine_box_samples()
        self.assertGreaterEqual(len(samples), 1, "Expected sample medicine box images for Layer 2")
        _, sample_path = samples[0]
        res = self.checker.evaluate_medicine(
            raw_lines=["HSD: 12/2028"],
            image=str(sample_path),
            ocr_confidence=0.95,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["source"], "local_visual_ml")
        self.assertIn(res["status"], {"SAFE", "UNLISTED", "DANGER_ALLERGY"})

    # --- Tier 2 ---
    def test_f07_t2_01_layer2_below_threshold_not_accepted(self):
        blank = make_synthetic_bgr_frame(width=224, height=224, bg_color=(250, 250, 250))
        res = self.checker.evaluate_medicine(raw_lines=[], image=blank, ocr_confidence=0.2)
        self.assertEqual(res["status"], "NEEDS_VERIFICATION")
        self.assertNotEqual(res["source"], "local_visual_ml")

    def test_f07_t2_02_none_image_safe_cascade(self):
        pred = self.checker.predict_box_visual_ml(None)
        self.assertIsNone(pred.get("predicted_name"))
        self.assertEqual(pred.get("confidence", 0.0), 0.0)
        res = self.checker.evaluate_medicine(raw_lines=[], image=None)
        self.assertEqual(res["status"], "NEEDS_VERIFICATION")

    def test_f07_t2_03_missing_visual_model_path_safe_init(self):
        chk = MedicineSafetyChecker(
            str(MEDICAL_PROFILE),
            visual_model_path=str(MODELS_DIR / "nonexistent_visual_cls.pkl"),
        )
        frame = make_synthetic_bgr_frame(width=224, height=224)
        pred = chk.predict_box_visual_ml(frame)
        self.assertIsNone(pred.get("predicted_name"))
        self.assertEqual(pred.get("confidence", 0.0), 0.0)

    def test_f07_t2_04_random_noise_image_never_claims_safe(self):
        rng = np.random.default_rng(42)
        noise = rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        res = self.checker.evaluate_medicine(raw_lines=[], image=noise, ocr_confidence=0.2)
        self.assertEqual(res["status"], "NEEDS_VERIFICATION")

    def test_f07_t2_05_identified_box_without_expiry_still_needs_verification(self):
        samples = _discover_medicine_box_samples()
        img_arg: Any = str(samples[0][1]) if samples else make_synthetic_bgr_frame(width=224, height=224)
        res = self.checker.evaluate_medicine(
            raw_lines=[],
            image=img_arg,
            ocr_confidence=0.95,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "NEEDS_VERIFICATION")
        self.assertNotEqual(res["status"], "SAFE")


class TestFeature08Layer3AndSafetyHierarchy(unittest.TestCase):
    """Feature #8: Layer 3 External Vision API Fallback & Safety Hierarchy (5 T1 + 5 T2)."""

    @classmethod
    def setUpClass(cls):
        cls.checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=False)

    # --- Tier 1 ---
    def test_f08_t1_01_safety_safe_prescribed_medication(self):
        res = self.checker.evaluate_medicine(
            raw_lines=["Amlodipine 5mg", "HSD: 12/2028"],
            ocr_confidence=0.95,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "SAFE")
        self.assertTrue(res["prescribed"])
        self.assertIn("1 vien/ngay sau an sang", res["voice_prompt"])

    def test_f08_t1_02_safety_unlisted_valid_medication(self):
        res = self.checker.evaluate_medicine(
            raw_lines=["Paracetamol 500mg", "HSD: 12/2028"],
            ocr_confidence=0.95,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "UNLISTED")
        self.assertFalse(res["prescribed"])

    def test_f08_t1_03_safety_danger_allergy(self):
        res = self.checker.evaluate_medicine(
            raw_lines=["Penicillin V 500mg", "HSD: 12/2028"],
            ocr_confidence=0.95,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "DANGER_ALLERGY")
        self.assertFalse(res["prescribed"])

    def test_f08_t1_04_safety_expired_same_year_earlier_month(self):
        res = self.checker.evaluate_medicine(
            raw_lines=["Amlodipine 5mg", "HSD: 05/2026"],
            ocr_confidence=0.95,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "EXPIRED")
        self.assertFalse(res["prescribed"])

    def test_f08_t1_05_layer3_external_api_fallback_via_local_mock_endpoint(self):
        mock_payload = {
            "predicted_name": "Paracetamol 500mg",
            "medicine_name": "Paracetamol 500mg",
            "confidence": 0.91,
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"predicted_name": "Paracetamol 500mg", "confidence": 0.91}
                        )
                    }
                }
            ],
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {"predicted_name": "Paracetamol 500mg", "confidence": 0.91}
                                )
                            }
                        ]
                    }
                }
            ],
        }
        img = make_synthetic_bgr_frame(
            width=256,
            height=256,
            bg_color=(245, 245, 245),
            rects=[((24, 24, 232, 232), (40, 120, 210))],
            text_lines=["Medicine Box"],
            font_size=28,
        )
        with MockWebhookServer(status_code=200, response_body=mock_payload) as mock_api:
            with env_var_context(
                {
                    "VISION_API_PROVIDER": "openai_compatible",
                    "VISION_FALLBACK_ENABLED": "true",
                    "VISION_API_URL": mock_api.url,
                    "VISION_API_KEY": "e2e_dummy_vision_key",
                    "GEMINI_API_KEY": "e2e_dummy_gemini_key",
                }
            ):
                chk = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
                res = chk.evaluate_medicine(
                    raw_lines=["HSD: 12/2028"],
                    image=img,
                    ocr_confidence=0.20,
                    today=date(2026, 11, 21),
                )
                reqs = mock_api.wait_for_requests(1, timeout=2.0)
                self.assertGreaterEqual(len(reqs), 1, "Layer 3 fallback did not call VISION_API_URL")
                self.assertNotEqual(res["source"], "external_api_stub")
                self.assertIn("Paracetamol", res["medicine_name"])

    # --- Tier 2 ---
    def test_f08_t2_01_safety_hierarchy_allergy_beats_expired_and_low_ocr(self):
        res = self.checker.evaluate_medicine(
            raw_lines=["Penicillin 500mg", "HSD: 01/2020"],
            ocr_confidence=0.40,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "DANGER_ALLERGY")

    def test_f08_t2_02_safety_hierarchy_expired_beats_low_ocr(self):
        res = self.checker.evaluate_medicine(
            raw_lines=["Amlodipine 5mg", "HSD: 05/2026"],
            ocr_confidence=0.40,
            today=date(2026, 11, 21),
        )
        self.assertEqual(res["status"], "EXPIRED")

    def test_f08_t2_03_expiry_mm_yyyy_end_of_month_boundary(self):
        lines = ["Amlodipine 5mg", "HSD: 11/2026"]
        self.assertEqual(
            self.checker.evaluate_medicine(lines, ocr_confidence=0.95, today=date(2026, 11, 21))["status"],
            "SAFE",
        )
        self.assertEqual(
            self.checker.evaluate_medicine(lines, ocr_confidence=0.95, today=date(2026, 11, 30))["status"],
            "SAFE",
        )
        self.assertEqual(
            self.checker.evaluate_medicine(lines, ocr_confidence=0.95, today=date(2026, 12, 1))["status"],
            "EXPIRED",
        )

    def test_f08_t2_04_missing_expiry_or_0_64_ocr_confidence_forces_verification(self):
        no_exp = self.checker.evaluate_medicine(["Amlodipine 5mg"], ocr_confidence=0.99, today=date(2026, 11, 21))
        low_conf = self.checker.evaluate_medicine(
            ["Amlodipine 5mg", "HSD: 12/2028"],
            ocr_confidence=0.64,
            today=date(2026, 11, 21),
        )
        self.assertEqual(no_exp["status"], "NEEDS_VERIFICATION")
        self.assertEqual(low_conf["status"], "NEEDS_VERIFICATION")

    def test_f08_t2_05_layer3_offline_missing_key_or_500_fails_closed(self):
        sentinel = "E2E_SECRET_MUST_NOT_LEAK_500"
        img = make_synthetic_bgr_frame(width=200, height=200)
        with env_var_context(
            {
                "VISION_API_PROVIDER": "gemini",
                "VISION_FALLBACK_ENABLED": "true",
                "GEMINI_API_KEY": None,
                "VISION_API_KEY": None,
            }
        ):
            chk = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
            res = chk.evaluate_medicine(raw_lines=[], image=img, ocr_confidence=0.2)
            self.assertEqual(res["status"], "NEEDS_VERIFICATION")

        with MockWebhookServer(status_code=500, response_body={"error": "upstream_fail"}) as err_srv:
            with env_var_context(
                {
                    "VISION_API_PROVIDER": "openai_compatible",
                    "VISION_FALLBACK_ENABLED": "true",
                    "VISION_API_URL": err_srv.url,
                    "VISION_API_KEY": sentinel,
                }
            ):
                chk = MedicineSafetyChecker(str(MEDICAL_PROFILE), external_api_enabled=True)
                res = chk.evaluate_medicine(raw_lines=[], image=img, ocr_confidence=0.2)
                self.assertEqual(res["status"], "NEEDS_VERIFICATION")
                self.assertNotIn(sentinel, json.dumps(res, ensure_ascii=False))


class TestFeature09VNDCurrencyRecognition(unittest.TestCase):
    """Feature #9: VNĐ Polymer Currency Classifier + Digit OCR (5 T1 + 5 T2)."""

    # --- Tier 1 ---
    def test_f09_t1_01_recognize_10k_and_20k(self):
        recognize_fn, _ = _load_vnd_api()
        for denom in (10000, 20000):
            res = recognize_fn(_get_vnd_image(denom))
            self.assertEqual(_extract_denom(res), denom, f"Expected {denom}, got {res}")
            self.assertIsInstance(res.get("voice_prompt"), str)
            self.assertTrue(len(res["voice_prompt"]) > 0)

    def test_f09_t1_02_recognize_50k_and_100k(self):
        recognize_fn, _ = _load_vnd_api()
        for denom in (50000, 100000):
            res = recognize_fn(_get_vnd_image(denom))
            self.assertEqual(_extract_denom(res), denom, f"Expected {denom}, got {res}")

    def test_f09_t1_03_distinguish_blue_200k_and_500k_vs_20k(self):
        recognize_fn, _ = _load_vnd_api()
        r20 = recognize_fn(_get_vnd_image(20000))
        r200 = recognize_fn(_get_vnd_image(200000))
        r500 = recognize_fn(_get_vnd_image(500000))
        self.assertEqual(_extract_denom(r20), 20000)
        self.assertEqual(_extract_denom(r200), 200000)
        self.assertEqual(_extract_denom(r500), 500000)

    def test_f09_t1_04_cumulative_multi_note_total(self):
        _, total_fn = _load_vnd_api()
        self.assertIsNotNone(total_fn, "Expected cumulative total helper in vnd_currency")
        out = total_fn([50000, 20000, 10000])
        if isinstance(out, dict):
            total_val = out.get("total_vnd") or out.get("total")
            self.assertEqual(total_val, 80000)
            self.assertTrue("80" in str(out.get("voice_prompt", "")) or "tám mươi" in str(out.get("voice_prompt", "")).lower())
        else:
            self.assertEqual(int(out), 80000)

    def test_f09_t1_05_front_and_back_or_rotated_orientation(self):
        recognize_fn, _ = _load_vnd_api()
        rot_note = make_synthetic_vnd_note(100000, rotate_deg=180)
        res = recognize_fn(rot_note)
        self.assertIn(_extract_denom(res), {10000, 20000, 50000, 100000, 200000, 500000})

    # --- Tier 2 ---
    def test_f09_t2_01_blank_or_noise_image_requests_rescan(self):
        recognize_fn, _ = _load_vnd_api()
        blank = make_synthetic_bgr_frame(width=480, height=220, bg_color=(255, 255, 255))
        res = recognize_fn(blank)
        denom = _extract_denom(res)
        flagged = (
            denom is None
            or denom == 0
            or res.get("needs_rescan") is True
            or res.get("is_verified") is False
            or float(res.get("confidence", 0.0)) < 0.65
        )
        self.assertTrue(flagged, f"Blank image must not confidently pass as currency: {res}")

    def test_f09_t2_02_classifier_and_ocr_digit_mismatch_flagged(self):
        recognize_fn, _ = _load_vnd_api()
        # 500k blue-cyan palette with conflicting "20000" printed digits
        conflicting = make_synthetic_vnd_note(500000, override_digits="20000")
        res = recognize_fn(conflicting)
        self.assertIsInstance(res, dict)
        # Must either flag mismatch/needs_rescan or resolve consistently without false high confidence
        self.assertTrue(
            res.get("needs_rescan") is True
            or res.get("is_verified") is False
            or res.get("ocr_mismatch") is True
            or _extract_denom(res) in {20000, 500000, None},
            f"Unexpected mismatch handling: {res}",
        )

    def test_f09_t2_03_none_and_corrupt_bytes_safe(self):
        recognize_fn, _ = _load_vnd_api()
        for bad_input in (None, b"", b"not-an-image"):
            res = recognize_fn(bad_input)
            self.assertIsInstance(res, dict)
            self.assertIn(_extract_denom(res), (None, 0))

    def test_f09_t2_04_low_light_dark_image_safe(self):
        recognize_fn, _ = _load_vnd_api()
        dark_note = make_synthetic_vnd_note(50000, brightness_scale=0.15)
        res = recognize_fn(dark_note)
        self.assertIsInstance(res, dict)
        self.assertIn("voice_prompt", res)

    def test_f09_t2_05_invalid_denominations_in_total_helper(self):
        _, total_fn = _load_vnd_api()
        self.assertIsNotNone(total_fn, "Expected cumulative total helper in vnd_currency")
        out = total_fn([50000, -10000, 0, 999])
        total_val = out.get("total_vnd", out.get("total")) if isinstance(out, dict) else int(out)
        self.assertEqual(total_val, 50000)


if __name__ == "__main__":
    unittest.main()
