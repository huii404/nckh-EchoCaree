"""R3 bug reproduction and verification tests for Vision, Medicine OCR, and Dataset scripts.

Each test exercises production functions/methods offline inside isolated
temporary directories/mocks and checks expected regression behavior.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import random
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path
from typing import Tuple
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
SCRIPTS_DIR = ROOT / "train_data" / "scripts"
for _path in (str(CODE_DIR), str(SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import download_vaipe_dataset  # noqa: E402
import import_and_prepare_datasets  # noqa: E402
import validate_datasets  # noqa: E402
from context_brain.unified_vision_engine import UnifiedVisionEngine  # noqa: E402
from medicine_ocr.blister_detector import BlisterPackDetector, _iou  # noqa: E402
from medicine_ocr.train_medicine_classifier import (  # noqa: E402
    NORM_MEAN,
    NORM_STD,
    _create_metallic_foil_canvas,
    build_medicine_model,
    evaluate_medicine_benchmark,
)


def _draw_pill_grid(
    frame: np.ndarray,
    origin_x: int,
    origin_y: int,
    rows: int,
    cols: int,
    radius: int = 9,
    dx: int = 26,
    dy: int = 26,
) -> Tuple[int, int, int, int]:
    """Draw a uniform grid of bright circular pills on a dark BGR background."""
    for r in range(rows):
        for c in range(cols):
            cx = origin_x + c * dx
            cy = origin_y + r * dy
            cv2.circle(frame, (cx, cy), radius, (245, 245, 245), -1)
    return (
        max(0, origin_x - radius - 6),
        max(0, origin_y - radius - 6),
        min(frame.shape[1], origin_x + (cols - 1) * dx + radius + 6),
        min(frame.shape[0], origin_y + (rows - 1) * dy + radius + 6),
    )


def _write_png(path: Path, size: Tuple[int, int] = (32, 32), color: Tuple[int, int, int] = (120, 160, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


class _StubCurrencyRecognizer:
    """Minimal offline stub implementing predict_fast_visual for UnifiedVisionEngine."""

    def predict_fast_visual(self, crop: np.ndarray):
        return (50000, 0.92, 0.70)


class _StubYoloBox:
    def __init__(self, cls_id: int, conf: float, xyxy: Tuple[int, int, int, int]):
        self.cls = [torch.tensor(cls_id)]
        self.conf = [torch.tensor(conf)]
        self.xyxy = [torch.tensor(list(xyxy), dtype=torch.float32)]


class _StubYoloResult:
    def __init__(self, boxes, names):
        self.boxes = boxes
        self.names = names


class _StubYoloCurrency:
    def predict(self, source, conf=0.22, imgsz=384, verbose=False, device="cpu"):
        return [_StubYoloResult([_StubYoloBox(0, 0.91, (40, 40, 220, 130))], {0: "50000"})]


class TestBugsVisionAndOCR(unittest.TestCase):
    """Reproduces all 8 confirmed bugs in Vision, Medicine OCR, and Dataset scripts."""

    # ------------------------------------------------------------------
    # Bug 1: blister_detector.py:127-145 vs coordinator.py:351-353
    # ------------------------------------------------------------------
    def test_blister_detector_ignores_face_and_hand_boxes(self):
        detector = BlisterPackDetector(min_pills=4)

        # (a) face_boxes are accepted by signature (and passed by coordinator.py:351-353)
        #     but never used to suppress false positives overlapping faces.
        face_frame = np.full((320, 480, 3), 20, dtype=np.uint8)
        _draw_pill_grid(face_frame, origin_x=80, origin_y=90, rows=2, cols=5, radius=9, dx=26, dy=26)

        baseline_boxes = detector.find_blister_candidates(face_frame)
        self.assertGreater(len(baseline_boxes), 0, "Expected synthetic pill grid to produce a candidate")
        cand_box = baseline_boxes[0]

        with_face_boxes = detector.find_blister_candidates(face_frame, face_boxes=[cand_box])
        self.assertEqual(with_face_boxes, [], "Face-overlapping blister candidates must be suppressed.")

        # (b) hand_boxes are never prioritized when >3 candidates exist.
        hand_frame = np.full((480, 640, 3), 20, dtype=np.uint8)
        # 3 large 10-pill grids outside hand_boxes
        _draw_pill_grid(hand_frame, origin_x=30, origin_y=35, rows=2, cols=5, radius=12, dx=32, dy=32)
        _draw_pill_grid(hand_frame, origin_x=350, origin_y=35, rows=2, cols=5, radius=12, dx=32, dy=32)
        _draw_pill_grid(hand_frame, origin_x=30, origin_y=260, rows=2, cols=5, radius=12, dx=32, dy=32)
        # 1 smaller 6-pill grid inside hand_boxes (aspect > 1.05, fewer pills than 10-pill grids)
        hand_region = _draw_pill_grid(
            hand_frame, origin_x=430, origin_y=300, rows=2, cols=3, radius=12, dx=32, dy=32
        )

        # Confirm the hand-region grid itself is valid when isolated
        isolated_hand_only = np.full((480, 640, 3), 20, dtype=np.uint8)
        _draw_pill_grid(
            isolated_hand_only, origin_x=430, origin_y=300, rows=2, cols=3, radius=12, dx=32, dy=32
        )
        self.assertEqual(len(detector.find_blister_candidates(isolated_hand_only)), 1)

        res_with_hands = detector.find_blister_candidates(hand_frame, hand_boxes=[hand_region])
        self.assertEqual(len(res_with_hands), 3)
        max_hand_iou = max(_iou(box, hand_region) for box in res_with_hands)
        self.assertGreater(max_hand_iou, 0.05, "A hand-held blister should rank ahead of background candidates.")

    # ------------------------------------------------------------------
    # Bug 2: unified_vision_engine.py:381-392, 398-470
    # ------------------------------------------------------------------
    def test_unified_vision_cnn_currency_fallback_missing_distance_and_direction(self):
        # High-contrast synthetic frame (std >= 25.0 required at line 420)
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        frame[:, ::2] = 220
        frame[::2, :] = 40

        yolo_engine = UnifiedVisionEngine(
            load_models=False,
            yolo_currency=_StubYoloCurrency(),
            currency_recognizer=_StubCurrencyRecognizer(),
        )
        yolo_res = yolo_engine.detect_currency(frame, is_forced=True)
        self.assertIsNotNone(yolo_res)
        self.assertIn("distance_m", yolo_res)
        self.assertIn("direction", yolo_res)

        cnn_engine = UnifiedVisionEngine(
            load_models=False,
            currency_recognizer=_StubCurrencyRecognizer(),
        )
        cnn_res = cnn_engine.detect_currency(frame, is_forced=True)
        self.assertIsNotNone(cnn_res)
        self.assertEqual(cnn_res["denomination"], 50000)
        self.assertIn("distance_m", cnn_res)
        self.assertIn("direction", cnn_res)

    # ------------------------------------------------------------------
    # Bug 3: unified_vision_engine.py:732-734
    # ------------------------------------------------------------------
    def test_unified_vision_search_target_corrupts_inner_substrings(self):
        engine = UnifiedVisionEngine(load_models=False)
        blank = np.zeros((120, 160, 3), dtype=np.uint8)
        obstacles = [
            {
                "label": "thỏi son",
                "label_vi": "thỏi son",
                "bbox": [20, 20, 100, 100],
                "confidence": 0.90,
                "distance_m": 1.0,
                "direction": "ngay phía trước",
            }
        ]

        res = engine.search_target_object(
            blank,
            "tìm thỏi son",
            precomputed_obstacles=obstacles,
        )
        self.assertEqual(
            engine._last_search_query,
            "thỏi son",
            "Only command prefixes should be removed from the search query.",
        )
        self.assertEqual(res.get("status"), "FOUND")
        self.assertEqual(res["found_item"]["label_vi"], "thỏi son")

    # ------------------------------------------------------------------
    # Bug 4: train_medicine_classifier.py:241-263
    # ------------------------------------------------------------------
    def test_train_medicine_foil_canvas_uses_unseeded_global_numpy_rng(self):
        img1 = _create_metallic_foil_canvas(120, 80, random.Random(42))
        img2 = _create_metallic_foil_canvas(120, 80, random.Random(42))
        arr1 = np.asarray(img1)
        arr2 = np.asarray(img2)
        self.assertTrue(np.array_equal(arr1, arr2), "Seeded foil generation should be reproducible.")

    # ------------------------------------------------------------------
    # Bug 5: train_medicine_classifier.py:1002-1003, 1104-1109
    # ------------------------------------------------------------------
    def test_evaluate_medicine_benchmark_silently_skips_unknown_display_name(self):
        class_names = ["Amlodipine 5mg", "Paracetamol 500mg"]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            model = build_medicine_model(arch="mobile_lite_dw", num_classes=len(class_names))
            ckpt_path = tmp_dir / "tiny_med.pth"
            torch.save(
                {
                    "arch": "mobile_lite_dw",
                    "class_names": class_names,
                    "input_size": [32, 32],
                    "norm_mean": NORM_MEAN,
                    "norm_std": NORM_STD,
                    "state_dict": model.state_dict(),
                },
                str(ckpt_path),
            )

            sample_img = tmp_dir / "sample.png"
            _write_png(sample_img, size=(32, 32))

            splits_csv = tmp_dir / "splits.csv"
            with splits_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["filepath", "class_slug", "display_name", "split"])
                writer.writeheader()
                writer.writerow(
                    {
                        "filepath": "sample.png",
                        "class_slug": "",
                        "display_name": "Unknown Med",
                        "split": "test",
                    }
                )

            with self.assertRaisesRegex(ValueError, "Unknown ground-truth class"):
                evaluate_medicine_benchmark(model_path=ckpt_path, splits_csv=splits_csv, split="test")

    # ------------------------------------------------------------------
    # Bug 6: download_vaipe_dataset.py:89-90, 174
    # ------------------------------------------------------------------
    def test_download_vaipe_force_false_skips_validator_on_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            meta_dir = tmp_dir / "metadata"
            meta_dir.mkdir(parents=True, exist_ok=True)
            corrupt_map = meta_dir / "mapping_standard.json"
            corrupt_map.write_bytes(b"{corrupt")
            (meta_dir / "class_names.txt").write_text("Amlodipine\n", encoding="utf-8")
            (meta_dir / "pill_pres_map.json").write_text("{}", encoding="utf-8")

            with patch.object(
                urllib.request,
                "urlopen",
                side_effect=AssertionError("urlopen should not be called in offline test"),
            ):
                dl_ok = download_vaipe_dataset.download_file(
                    "https://example.invalid/mapping_standard.json",
                    corrupt_map,
                    force=False,
                    validator=download_vaipe_dataset._is_valid_mapping_json,
                )
                self.assertFalse(
                    dl_ok,
                )
                self.assertFalse(download_vaipe_dataset._is_valid_mapping_json(corrupt_map))

                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    stats = download_vaipe_dataset.sync_vaipe_metadata(force=False, output_dir=tmp_dir)
                self.assertNotIn("mapping_standard.json", stats["downloaded_or_cached"])
                self.assertFalse(
                    stats["ok"],
                )

    # ------------------------------------------------------------------
    # Bug 7: import_and_prepare_datasets.py:43, 143, 154-155, 165
    # ------------------------------------------------------------------
    def test_import_datasets_premature_clear_missing_subdirs_and_penicillin_mismapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            fake_download = tmp_root / "downloads_missing"
            fake_currency = tmp_root / "raw" / "vnd_currency"
            fake_medicine = tmp_root / "raw" / "medicine_boxes"
            fake_vaipe = tmp_root / "raw" / "vaipe"

            with (
                patch.object(import_and_prepare_datasets, "DOWNLOAD_DIR", fake_download),
                patch.object(import_and_prepare_datasets, "CURRENCY_DIR", fake_currency),
                patch.object(import_and_prepare_datasets, "MEDICINE_DIR", fake_medicine),
                patch.object(import_and_prepare_datasets, "VAIPE_DIR", fake_vaipe),
            ):
                # (a) Premature clear_directory wipes existing currency & medicine dirs even when DOWNLOAD_DIR is missing
                fake_currency.mkdir(parents=True, exist_ok=True)
                cur_sentinel = fake_currency / "existing_data.txt"
                cur_sentinel.write_text("precious", encoding="utf-8")

                fake_medicine.mkdir(parents=True, exist_ok=True)
                med_sentinel = fake_medicine / "existing_med.txt"
                med_sentinel.write_text("precious", encoding="utf-8")

                with contextlib.redirect_stdout(io.StringIO()):
                    import_and_prepare_datasets.process_vnd_currency()
                self.assertTrue(cur_sentinel.exists(), "Missing source must preserve existing currency data.")

                with contextlib.redirect_stdout(io.StringIO()):
                    import_and_prepare_datasets.process_medicine()
                self.assertTrue(med_sentinel.exists(), "Missing source must preserve existing medicine data.")

                # (b) Unconditional shutil.copytree crashes when vaipe_minimal lacks pills/ or prescriptions/
                src_vaipe = fake_download / "vaipe_minimal"
                src_vaipe.mkdir(parents=True, exist_ok=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(import_and_prepare_datasets.process_medicine(), 0)

                # (c) penicillin_v mis-mapping maps Alpha-Chymotrypsine & Cefadroxil into penicillin_v
                pills_img_dir = src_vaipe / "pills" / "images"
                pills_lbl_dir = src_vaipe / "pills" / "labels"
                pres_dir = src_vaipe / "prescriptions"
                pills_img_dir.mkdir(parents=True, exist_ok=True)
                pills_lbl_dir.mkdir(parents=True, exist_ok=True)
                pres_dir.mkdir(parents=True, exist_ok=True)

                sample_pill = pills_img_dir / "pill_01.png"
                _write_png(sample_pill, size=(80, 80), color=(200, 180, 160))
                (pills_lbl_dir / "pill_01.json").write_text(
                    json.dumps(
                        {
                            "path": "pill_01.png",
                            "boxes": [
                                {"label": "Alpha-Chymotrypsine", "x": 5, "y": 5, "w": 30, "h": 30},
                                {"label": "Cefadroxil", "x": 40, "y": 40, "w": 30, "h": 30},
                            ],
                        }
                    ),
                    encoding="utf-8",
                )

                with contextlib.redirect_stdout(io.StringIO()):
                    import_and_prepare_datasets.process_medicine()
                pen_images = list((fake_medicine / "penicillin_v").glob("*.png"))
                self.assertEqual(
                    len(pen_images),
                    0,
                    "Non-penicillin labels must not be placed in the penicillin class.",
                )

    # ------------------------------------------------------------------
    # Bug 8: validate_datasets.py:224-250
    # ------------------------------------------------------------------
    def test_validate_datasets_missing_split_image_emits_secondary_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp)
            _write_png(ds_dir / "amlodipine_5mg" / "a1.png", size=(16, 16))
            _write_png(ds_dir / "paracetamol_500mg" / "p1.png", size=(16, 16))

            splits_csv = ds_dir / "splits.csv"
            with splits_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["filepath", "class_slug", "display_name", "split"])
                writer.writeheader()
                writer.writerow(
                    {
                        "filepath": "amlodipine_5mg/a1.png",
                        "class_slug": "amlodipine_5mg",
                        "display_name": "Amlodipine 5mg",
                        "split": "train",
                    }
                )
                writer.writerow(
                    {
                        "filepath": "paracetamol_500mg/p1.png",
                        "class_slug": "paracetamol_500mg",
                        "display_name": "Paracetamol 500mg",
                        "split": "val",
                    }
                )
                writer.writerow(
                    {
                        "filepath": "amlodipine_5mg/missing.png",
                        "class_slug": "paracetamol_500mg",
                        "display_name": "Paracetamol 500mg",
                        "split": "test",
                    }
                )

            report = validate_datasets.validate_medicine_dataset(ds_dir)
            self.assertFalse(report["valid"])
            errors_joined = "\n".join(report["errors"])
            self.assertIn("không tồn tại trên đĩa", errors_joined)
            self.assertNotIn("class_slug 'paracetamol_500mg' không khớp thư mục 'amlodipine_5mg'", errors_joined)
            self.assertEqual(report["split_counts"]["test"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
