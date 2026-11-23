r"""
Unit & Integration Tests cho Milestone 3 (code/medicine_ocr/ & code/vnd_currency/).
Chạy bằng:
    g:\Code\nckh-EchoCaree\.venv\Scripts\python.exe -m unittest discover -s code -p "test_*.py" -v
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont

CODE_DIR = Path(__file__).resolve().parent
BASE_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from medicine_ocr.medicine_checker import MedicineSafetyChecker
from medicine_ocr.ocr_engine import MedicineOCREngine, normalize_vi_ascii, prepare_image_bgr
from medicine_ocr.train_medicine_classifier import (
    compute_classification_metrics,
    evaluate_medicine_benchmark,
)
from vnd_currency.currency_recognizer import VNDCurrencyRecognizer
from vnd_currency.train_currency import evaluate_vnd_currency_benchmark

SAMPLE_PROFILE = str(BASE_DIR / "configs" / "medical_profile_sample.json")
MEDICINE_MODEL_PATH = BASE_DIR / "models" / "medicine_box_classifier.pth"
MEDICINE_SPLITS_CSV = BASE_DIR / "train_data" / "raw" / "medicine_boxes" / "splits.csv"
VND_MODEL_PATH = BASE_DIR / "models" / "vnd_currency_mobilenet.pth"
VND_SPLITS_CSV = BASE_DIR / "train_data" / "raw" / "vnd_currency" / "splits.csv"


def _make_text_image(lines: list[str], size: tuple[int, int] = (480, 200), bg: tuple[int, int, int] = (245, 248, 255)) -> Image.Image:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    font_path = "C:/Windows/Fonts/arialbd.ttf"
    font = ImageFont.truetype(font_path, 26) if Path(font_path).exists() else ImageFont.load_default()
    y = 24
    for line in lines:
        draw.text((24, y), line, fill=(15, 20, 35), font=font)
        y += 46
    return img


def _load_one_test_image_per_class(csv_path: Path, key_col: str) -> dict[str, Path]:
    samples: dict[str, Path] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"].strip() == "test":
                label = row[key_col].strip()
                if label not in samples:
                    p = Path(row["filepath"])
                    samples[label] = p if p.is_absolute() else (BASE_DIR / p)
    return samples


class TestMedicineOCRAndSafetyCascade(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.shared_ocr_engine = MedicineOCREngine(lang="vi", use_angle_cls=True, lazy_load=True)
        cls.med_test_samples = _load_one_test_image_per_class(MEDICINE_SPLITS_CSV, "display_name")

    def test_lazy_init_keeps_ocr_unloaded(self):
        engine = MedicineOCREngine(lang="vi", use_angle_cls=True, lazy_load=True)
        self.assertIsNone(engine.ocr)
        checker = MedicineSafetyChecker(SAMPLE_PROFILE, external_api_enabled=False)
        self.assertIsNone(checker.ocr_engine.ocr)

    def test_normalize_vi_ascii_and_stacked_diacritics_parsing(self):
        self.assertEqual(normalize_vi_ascii("Hạn sử dụng: 12/2027 — Đã dùng"), "han su dung: 12/2027 — da dung")

        parsed_dropped = self.shared_ocr_engine.parse_raw_text(
            ["Amlodipine 5mg", "Hn s dng: 12/2027", "1 vin/ngy"]
        )
        self.assertEqual(parsed_dropped["detected_name"], "Amlodipine 5mg")
        self.assertEqual(parsed_dropped["expiry_date"], "12/2027")
        self.assertEqual(parsed_dropped["dosage"], "1 vin/ngy")
        self.assertTrue(parsed_dropped["is_valid_format"])

        parsed_next_line = self.shared_ocr_engine.parse_raw_text(
            ["Paracetamol 500mg", "Hạn sử dụng", "08/2028"]
        )
        self.assertEqual(parsed_next_line["detected_name"], "Paracetamol 500mg")
        self.assertEqual(parsed_next_line["expiry_date"], "08/2028")

    def test_prepare_image_bgr_input_variants_and_invalid(self):
        pil_img = _make_text_image(["Amlodipine 5mg"])
        rgb = np.asarray(pil_img, dtype=np.uint8)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
        float_img = bgr.astype(np.float32) / 255.0

        self.assertEqual(prepare_image_bgr(pil_img).ndim, 3)
        self.assertEqual(prepare_image_bgr(gray).shape[2], 3)
        self.assertEqual(prepare_image_bgr(bgra).shape[2], 3)
        self.assertEqual(prepare_image_bgr(float_img).dtype, np.uint8)
        self.assertIsNone(prepare_image_bgr(None))
        self.assertIsNone(prepare_image_bgr(b""))
        self.assertIsNone(prepare_image_bgr(np.zeros((1, 1, 3), dtype=np.uint8)))
        self.assertIsNone(prepare_image_bgr(Path("non_existent_image_xyz.png")))

    def test_layer1_real_paddleocr_across_input_types_and_end_to_end_safe(self):
        label_img = _make_text_image(["Amlodipine 5mg", "HSD: 12/2027", "1 vien/ngay"])
        buf = io.BytesIO()
        label_img.save(buf, format="JPEG")
        jpg_bytes = buf.getvalue()

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "amlodipine_label.png"
            label_img.save(img_path, format="PNG")

            res_path = self.shared_ocr_engine.extract_text_from_image(img_path)
            res_bytes = self.shared_ocr_engine.extract_text_from_image(jpg_bytes)
            res_pil = self.shared_ocr_engine.extract_text_from_image(label_img)
            res_arr = self.shared_ocr_engine.extract_text_from_image(
                cv2.cvtColor(np.asarray(label_img), cv2.COLOR_RGB2BGR)
            )

        for res in (res_path, res_bytes, res_pil, res_arr):
            self.assertGreater(len(res["lines"]), 0)
            self.assertGreater(res["avg_confidence"], 0.70)
            parsed = self.shared_ocr_engine.parse_raw_text(res["lines"])
            self.assertIn("amlodipine", normalize_vi_ascii(parsed["detected_name"] or ""))
            self.assertEqual(parsed["expiry_date"], "12/2027")

        # Blank image returns empty safely
        blank_res = self.shared_ocr_engine.extract_text_from_image(np.full((120, 120, 3), 255, dtype=np.uint8))
        self.assertEqual(blank_res["lines"], [])
        self.assertEqual(blank_res["avg_confidence"], 0.0)

        # End-to-end evaluate_medicine with image only (raw_lines=None)
        checker = MedicineSafetyChecker(SAMPLE_PROFILE, external_api_enabled=False)
        checker.ocr_engine = self.shared_ocr_engine
        eval_res = checker.evaluate_medicine(raw_lines=None, image=label_img, today=date(2026, 11, 21))
        self.assertEqual(eval_res["status"], "SAFE")
        self.assertEqual(eval_res["source"], "paddle_ocr")
        self.assertTrue(eval_res["prescribed"])
        self.assertEqual(
            set(eval_res.keys()),
            {"status", "source", "medicine_name", "prescribed", "voice_prompt", "details"},
        )

    def test_layer2_visual_ml_real_model_and_rejection(self):
        self.assertTrue(MEDICINE_MODEL_PATH.exists())
        checker = MedicineSafetyChecker(SAMPLE_PROFILE, visual_model_path=str(MEDICINE_MODEL_PATH), external_api_enabled=False)

        for expected_name in ("Amlodipine 5mg", "Penicillin V", "Paracetamol 500mg"):
            pred = checker.predict_box_visual_ml(self.med_test_samples[expected_name])
            self.assertEqual(pred["predicted_name"], expected_name)
            self.assertGreaterEqual(pred["confidence"], 0.75)

        self.assertEqual(checker.predict_box_visual_ml(None), {"predicted_name": None, "confidence": 0.0})
        self.assertEqual(
            checker.predict_box_visual_ml(np.full((128, 128, 3), 240, dtype=np.uint8)),
            {"predicted_name": None, "confidence": 0.0},
        )

        # Layer 2 cascade triggers allergy priority on Penicillin V box image
        allergy_res = checker.evaluate_medicine(
            raw_lines=[],
            image=self.med_test_samples["Penicillin V"],
            ocr_confidence=0.2,
            today=date(2026, 11, 21),
        )
        self.assertEqual(allergy_res["status"], "DANGER_ALLERGY")
        self.assertEqual(allergy_res["source"], "local_visual_ml")

        # Layer 2 rescues name when expiry line is present with high OCR confidence
        safe_res = checker.evaluate_medicine(
            raw_lines=["HSD: 12/2027"],
            image=self.med_test_samples["Amlodipine 5mg"],
            ocr_confidence=0.85,
            today=date(2026, 11, 21),
        )
        self.assertEqual(safe_res["status"], "SAFE")
        self.assertEqual(safe_res["source"], "local_visual_ml")
        self.assertTrue(safe_res["prescribed"])

    def test_layer3_external_vision_api_security_and_fallback(self):
        box_img = _make_text_image(["Blurry Box"], size=(220, 120))

        # 1. Disabled by default -> no HTTP call
        with patch("medicine_ocr.medicine_checker.requests.post") as mock_post:
            checker_disabled = MedicineSafetyChecker(SAMPLE_PROFILE, external_api_enabled=False)
            res = checker_disabled.fallback_external_vision_api(box_img)
            self.assertEqual(res["source"], "disabled")
            mock_post.assert_not_called()

        # 2. Placeholder key rejected -> no HTTP call
        with patch.dict(
            os.environ,
            {
                "VISION_FALLBACK_ENABLED": "true",
                "VISION_API_PROVIDER": "gemini",
                "GEMINI_API_KEY": "your_gemini_api_key_here",
            },
            clear=False,
        ), patch("medicine_ocr.medicine_checker.requests.post") as mock_post:
            checker_placeholder = MedicineSafetyChecker(SAMPLE_PROFILE)
            res = checker_placeholder.fallback_external_vision_api(box_img)
            self.assertEqual(res["source"], "unconfigured")
            mock_post.assert_not_called()

        # 3. Valid Gemini config + mocked HTTP 200 -> header x-goog-api-key (NOT URL query string)
        mock_resp = MagicMock()
        mock_resp.raise_for_status.return_value = None
        mock_resp.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    {
                                        "medicine_name": "Paracetamol 500mg",
                                        "dosage": "500mg",
                                        "expiry_date": "12/2028",
                                        "confidence": 0.93,
                                    }
                                )
                            }
                        ]
                    }
                }
            ]
        }
        with patch.dict(
            os.environ,
            {
                "VISION_FALLBACK_ENABLED": "true",
                "VISION_API_PROVIDER": "gemini",
                "GEMINI_API_KEY": "AIza-fake-test-secret-key",
                "VISION_API_URL": "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent",
            },
            clear=False,
        ), patch("medicine_ocr.medicine_checker.requests.post", return_value=mock_resp) as mock_post:
            checker_gemini = MedicineSafetyChecker(SAMPLE_PROFILE)
            with patch.object(checker_gemini, "predict_box_visual_ml", return_value={"predicted_name": None, "confidence": 0.0}):
                eval_res = checker_gemini.evaluate_medicine(
                    raw_lines=[],
                    image=box_img,
                    ocr_confidence=0.2,
                    today=date(2026, 11, 21),
                )
            self.assertEqual(eval_res["status"], "UNLISTED")
            self.assertEqual(eval_res["source"], "external_api:gemini")
            self.assertEqual(eval_res["medicine_name"], "Paracetamol 500mg")
            called_url = mock_post.call_args.args[0]
            called_headers = mock_post.call_args.kwargs["headers"]
            self.assertNotIn("AIza-fake-test-secret-key", called_url)
            self.assertEqual(called_headers.get("x-goog-api-key"), "AIza-fake-test-secret-key")

        # 4. OpenAI-compatible mocked success
        mock_oai = MagicMock()
        mock_oai.raise_for_status.return_value = None
        mock_oai.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": '{"medicine_name": "Amlodipine 5mg", "expiry_date": "12/2028", "confidence": 0.91}'
                    }
                }
            ]
        }
        with patch.dict(
            os.environ,
            {
                "VISION_FALLBACK_ENABLED": "true",
                "VISION_API_PROVIDER": "openai_compatible",
                "VISION_API_KEY": "sk-fake-openai-key",
                "VISION_API_URL": "https://api.example.com/v1/chat/completions",
            },
            clear=False,
        ), patch("medicine_ocr.medicine_checker.requests.post", return_value=mock_oai) as mock_post:
            checker_oai = MedicineSafetyChecker(SAMPLE_PROFILE)
            api_res = checker_oai.fallback_external_vision_api(box_img)
            self.assertEqual(api_res["source"], "external_api:openai_compatible")
            self.assertEqual(api_res["predicted_name"], "Amlodipine 5mg")
            self.assertEqual(mock_post.call_args.kwargs["headers"].get("Authorization"), "Bearer sk-fake-openai-key")

        # 5. Timeout / HTTP error fails safely without leaking secret and returns NEEDS_VERIFICATION
        with patch.dict(
            os.environ,
            {
                "VISION_FALLBACK_ENABLED": "true",
                "VISION_API_PROVIDER": "gemini",
                "GEMINI_API_KEY": "AIza-secret-should-not-leak",
            },
            clear=False,
        ), patch(
            "medicine_ocr.medicine_checker.requests.post",
            side_effect=requests.Timeout("Timeout with AIza-secret-should-not-leak"),
        ):
            checker_err = MedicineSafetyChecker(SAMPLE_PROFILE)
            with patch.object(checker_err, "predict_box_visual_ml", return_value={"predicted_name": None, "confidence": 0.0}):
                err_res = checker_err.evaluate_medicine(
                    raw_lines=[],
                    image=box_img,
                    ocr_confidence=0.2,
                    today=date(2026, 11, 21),
                )
            self.assertEqual(err_res["status"], "NEEDS_VERIFICATION")
            self.assertEqual(err_res["source"], "external_api_error")
            self.assertNotIn("AIza-secret-should-not-leak", json.dumps(err_res))


class TestVNDCurrencyRecognizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.vnd_test_samples = _load_one_test_image_per_class(VND_SPLITS_CSV, "denomination_vnd")

    def test_predict_all_six_denominations_and_sum_notes(self):
        self.assertTrue(VND_MODEL_PATH.exists())
        recognizer = VNDCurrencyRecognizer(model_path=str(VND_MODEL_PATH), enable_ocr=False)

        expected_denoms = [10000, 20000, 50000, 100000, 200000, 500000]
        predicted_results = []
        for denom in expected_denoms:
            img_path = self.vnd_test_samples[str(denom)]
            res = recognizer.predict(img_path)
            self.assertEqual(res["denomination_vnd"], denom)
            self.assertGreaterEqual(res["confidence"], 0.65)
            self.assertIn("đồng", res["voice_prompt"])
            predicted_results.append(res)

        # sum_notes with mixed pre-computed dicts, a raw image, and a blank rejected image
        blank = np.full((120, 240, 3), 255, dtype=np.uint8)
        summary = recognizer.sum_notes([predicted_results[0], self.vnd_test_samples["100000"], blank])
        self.assertEqual(summary["total_vnd"], 110000)
        self.assertEqual(summary["denominations"], [10000, 100000])
        self.assertEqual(summary["recognized_count"], 2)
        self.assertEqual(summary["rejected_count"], 1)
        self.assertIn("110.000 đồng", summary["voice_prompt"])

    def test_real_ocr_crosscheck_conflict_and_low_confidence_rejection(self):
        # 1. Real PaddleOCR digit verification on a 100.000 note sample
        real_rec = VNDCurrencyRecognizer(model_path=str(VND_MODEL_PATH), enable_ocr=True)
        res_real = real_rec.predict(self.vnd_test_samples["100000"])
        self.assertEqual(res_real["denomination_vnd"], 100000)
        self.assertEqual(res_real["ocr_digits"], 100000)
        self.assertTrue(res_real["agreement"])

        # 2. CNN vs OCR conflict rejection (100000 visual vs 500000 OCR >= 0.80)
        mock_conflict_ocr = MagicMock()
        mock_conflict_ocr.extract_text_from_image.return_value = {
            "lines": ["500.000"],
            "avg_confidence": 0.96,
            "scores": [0.96],
        }
        conflict_rec = VNDCurrencyRecognizer(
            model_path=str(VND_MODEL_PATH),
            ocr_engine=mock_conflict_ocr,
            enable_ocr=True,
        )
        res_conflict = conflict_rec.predict(self.vnd_test_samples["100000"])
        self.assertIsNone(res_conflict["denomination_vnd"])
        self.assertEqual(res_conflict["ocr_digits"], 500000)
        self.assertFalse(res_conflict["agreement"])

        # 3. Low-confidence rejection + blank / None rejection
        strict_rec = VNDCurrencyRecognizer(
            model_path=str(VND_MODEL_PATH),
            confidence_threshold=0.999999,
            enable_ocr=False,
        )
        res_low = strict_rec.predict(self.vnd_test_samples["20000"])
        self.assertIsNone(res_low["denomination_vnd"])
        self.assertFalse(res_low["agreement"])

        res_none = strict_rec.predict(None)
        self.assertIsNone(res_none["denomination_vnd"])
        self.assertEqual(res_none["confidence"], 0.0)


class TestEvaluationBenchmarks(unittest.TestCase):
    def test_compute_classification_metrics_and_held_out_benchmarks(self):
        m = compute_classification_metrics(
            y_true=["A", "A", "B", "B"],
            y_pred=["A", "B", "B", "B"],
            labels=["A", "B"],
            latencies_ms=[5.0, 6.0, 4.0, 5.0],
        )
        self.assertEqual(m["accuracy"], 0.75)
        self.assertGreater(m["macro_precision"], 0.0)
        self.assertGreater(m["macro_recall"], 0.0)
        self.assertGreater(m["macro_f1"], 0.0)
        self.assertEqual(m["avg_latency_ms"], 5.0)

        med_metrics = evaluate_medicine_benchmark()
        self.assertGreaterEqual(med_metrics["accuracy"], 0.85)
        self.assertGreaterEqual(med_metrics["macro_f1"], 0.85)
        self.assertGreater(med_metrics["macro_precision"], 0.85)
        self.assertGreater(med_metrics["macro_recall"], 0.85)
        self.assertGreater(med_metrics["avg_latency_ms"], 0.0)
        self.assertGreaterEqual(med_metrics["total_samples"], 60)

        vnd_metrics = evaluate_vnd_currency_benchmark()
        self.assertGreaterEqual(vnd_metrics["accuracy"], 0.85)
        self.assertGreaterEqual(vnd_metrics["macro_f1"], 0.85)
        self.assertGreater(vnd_metrics["macro_precision"], 0.85)
        self.assertGreater(vnd_metrics["macro_recall"], 0.85)
        self.assertGreater(vnd_metrics["avg_latency_ms"], 0.0)
        self.assertGreaterEqual(vnd_metrics["total_samples"], 60)


if __name__ == "__main__":
    unittest.main()
