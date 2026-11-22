"""
Isolated unit & integration tests for M3 (R4 Training Pipelines):
- train_data/scripts/validate_datasets.py (F8)
- train_data/scripts/download_vaipe_dataset.py (F8)
- code/medicine_ocr/train_medicine_classifier.py (F9)
- code/vnd_currency/train_currency.py (F10)
- code/lifestyle_tracker/train_lifestyle_pyod.py (F11)

All datasets and output models use tempfile.TemporaryDirectory() so repo artifacts
under models/* and train_data/* are never modified.
"""

from __future__ import annotations

import csv
import io
import json
import pickle
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

CODE_DIR = Path(__file__).resolve().parent
BASE_DIR = CODE_DIR.parent
SCRIPTS_DIR = BASE_DIR / "train_data" / "scripts"
for _p in (str(CODE_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import download_vaipe_dataset  # noqa: E402
from lifestyle_tracker.activity_monitor import LifestyleMonitor  # noqa: E402
from lifestyle_tracker.train_lifestyle_pyod import (  # noqa: E402
    CSV_COLUMNS,
    load_baseline_config,
    main as lifestyle_main,
)
from medicine_ocr.medicine_checker import MedicineSafetyChecker  # noqa: E402
from medicine_ocr.train_medicine_classifier import (  # noqa: E402
    main as medicine_main,
    train_medicine_classifier,
)
from vnd_currency.currency_recognizer import VNDCurrencyRecognizer  # noqa: E402
from vnd_currency.train_currency import (  # noqa: E402
    main as currency_main,
    train_currency_model,
)

SAMPLE_PROFILE = str(BASE_DIR / "configs" / "medical_profile_sample.json")
VALIDATE_SCRIPT = SCRIPTS_DIR / "validate_datasets.py"
DOWNLOAD_VAIPE_SCRIPT = SCRIPTS_DIR / "download_vaipe_dataset.py"


def _write_solid_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (32, 32), fmt: str = "PNG") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    img.save(path, format=fmt)


def _image_bytes(color: tuple[int, int, int], size: tuple[int, int] = (32, 32), fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format=fmt)
    return buf.getvalue()


def _make_lifestyle_csv(path: Path, num_rows: int = 14, anomaly_indices: set[int] | None = None) -> None:
    anomaly_indices = anomaly_indices or set()
    start = date(2026, 10, 1)
    rows = []
    for i in range(num_rows):
        d = (start + timedelta(days=i)).isoformat()
        if i in anomaly_indices:
            rows.append(
                {
                    "date": d,
                    "distance_km": 0.2,
                    "steps": 300,
                    "wakeup_time": "08:50",
                    "sleep_time": "23:10",
                    "max_inactive_min": 310,
                    "med_adherence_rate": 0.25,
                    "is_anomaly": 1,
                }
            )
        else:
            rows.append(
                {
                    "date": d,
                    "distance_km": round(1.8 + (i % 4) * 0.15, 2),
                    "steps": 2800 + (i % 4) * 200,
                    "wakeup_time": f"06:{20 + (i % 15):02d}",
                    "sleep_time": "22:05",
                    "max_inactive_min": 80 + (i % 5) * 10,
                    "med_adherence_rate": 1.0,
                    "is_anomaly": 0,
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=CSV_COLUMNS).to_csv(path, index=False)


class _FakeHTTPResponse:
    def __init__(self, payload: bytes, status: int = 200):
        self._payload = payload
        self.status = status

    def read(self) -> bytes:
        return self._payload

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestValidateDatasetsCLI(unittest.TestCase):
    def _build_valid_tree(self, root: Path, samples_per_class: int = 4) -> None:
        for slug, color in (("custom_med_a", (200, 50, 50)), ("custom_med_b", (50, 180, 70))):
            for idx in range(samples_per_class):
                _write_solid_image(root / "raw" / "medicine_boxes" / slug / f"img_{idx}.png", color)

        for denom, color in (("10000", (210, 180, 110)), ("50000", (220, 150, 175))):
            for idx in range(samples_per_class):
                _write_solid_image(root / "raw" / "vnd_currency" / denom / f"note_{idx}.png", color)

        _make_lifestyle_csv(
            root / "processed" / "lifestyle_features" / "lifestyle_14d.csv",
            num_rows=14,
            anomaly_indices={3, 10},
        )
        # Accelerometer log should be ignored by lifestyle scanner
        (root / "raw" / "lifestyle_logs").mkdir(parents=True, exist_ok=True)
        (root / "raw" / "lifestyle_logs" / "accel_sample.csv").write_text(
            "timestamp,ax,ay,az\n1,0.0,9.8,0.0\n",
            encoding="utf-8",
        )

        vaipe_meta = root / "raw" / "vaipe" / "metadata"
        vaipe_meta.mkdir(parents=True, exist_ok=True)
        (vaipe_meta / "mapping_standard.json").write_text(
            json.dumps({"0": ["Paracetamol 500mg"], "1": ["Amlodipine 5mg"]}),
            encoding="utf-8",
        )
        (vaipe_meta / "class_names.txt").write_text("0\tParacetamol\n1\tAmlodipine\n", encoding="utf-8")
        _write_solid_image(root / "raw" / "vaipe" / "sample_images" / "sample_1.jpg", (120, 140, 160), fmt="JPEG")

    def test_valid_temp_workspace_and_json_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train_data"
            self._build_valid_tree(root, samples_per_class=4)

            proc = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "all", "--data-dir", str(root), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr + proc.stdout)
            report = json.loads(proc.stdout)
            self.assertTrue(report["valid"])
            self.assertEqual(report["summary"]["total_errors"], 0)
            self.assertEqual(report["datasets"]["medicine"]["split_mode"], "auto_split_ready")
            self.assertEqual(report["datasets"]["currency"]["num_classes"], 2)
            self.assertEqual(report["datasets"]["lifestyle"]["num_files"], 1)
            self.assertEqual(report["datasets"]["vaipe"]["num_mapping_classes"], 2)

    def test_strict_mode_passes_when_thresholds_met_and_fails_on_low_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root_ok = Path(tmp) / "ok"
            self._build_valid_tree(root_ok, samples_per_class=15)
            proc_ok = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "all", "--data-dir", str(root_ok), "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ok.returncode, 0, msg=proc_ok.stderr + proc_ok.stdout)

            root_low = Path(tmp) / "low"
            self._build_valid_tree(root_low, samples_per_class=4)
            proc_low = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "medicine", "--data-dir", str(root_low), "--strict"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_low.returncode, 1)

    def test_invalid_datasets_fail_with_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "bad"
            self._build_valid_tree(root, samples_per_class=4)

            # 1. Corrupt 0-byte image
            bad_img = root / "raw" / "medicine_boxes" / "custom_med_a" / "corrupt.png"
            bad_img.write_bytes(b"")
            p_med = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "medicine", "--medicine-dir", str(root / "raw" / "medicine_boxes")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_med.returncode, 1)
            self.assertIn("corrupt.png", p_med.stdout + p_med.stderr)

            # 2. Non-numeric currency folder
            bad_cur_dir = root / "raw" / "vnd_currency" / "abc"
            _write_solid_image(bad_cur_dir / "x.png", (100, 100, 100))
            p_cur = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "currency", "--currency-dir", str(root / "raw" / "vnd_currency")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_cur.returncode, 1)

            # 3. Bad HH:MM in lifestyle CSV
            bad_csv = Path(tmp) / "bad_time.csv"
            _make_lifestyle_csv(bad_csv, num_rows=10, anomaly_indices={2, 6})
            df = pd.read_csv(bad_csv)
            df.loc[0, "wakeup_time"] = "25:99"
            df.to_csv(bad_csv, index=False)
            p_life = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "lifestyle", "--lifestyle-csv", str(bad_csv)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_life.returncode, 1)
            self.assertIn("wakeup_time", p_life.stdout + p_life.stderr)

            # 4. Broken VAIPE JSON
            (root / "raw" / "vaipe" / "metadata" / "mapping_standard.json").write_text("{broken", encoding="utf-8")
            p_vaipe = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "vaipe", "--vaipe-dir", str(root / "raw" / "vaipe")],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_vaipe.returncode, 1)

    def test_metadata_only_vaipe_nested_splits_and_reordered_lifestyle_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "train_data"
            self._build_valid_tree(root, samples_per_class=4)

            # 1. Remove sample_images/ -> metadata-only VAIPE passes default, fails --strict / --require-vaipe-full
            import shutil

            vaipe_dir = root / "raw" / "vaipe"
            shutil.rmtree(vaipe_dir / "sample_images")
            p_meta = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "vaipe", "--vaipe-dir", str(vaipe_dir), "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_meta.returncode, 0, msg=p_meta.stdout + p_meta.stderr)
            rep_meta = json.loads(p_meta.stdout)
            self.assertTrue(rep_meta["valid"])
            self.assertGreaterEqual(rep_meta["summary"]["total_warnings"], 1)

            p_req_full = subprocess.run(
                [
                    sys.executable,
                    str(VALIDATE_SCRIPT),
                    "--dataset",
                    "vaipe",
                    "--vaipe-dir",
                    str(vaipe_dir),
                    "--require-vaipe-full",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_req_full.returncode, 1)

            # Empty existing sample_images/ must still error in default mode
            (vaipe_dir / "sample_images").mkdir(parents=True, exist_ok=True)
            p_empty_sample = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "vaipe", "--vaipe-dir", str(vaipe_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_empty_sample.returncode, 1)

            # 2. Nested subfolders under class dir + splits.csv validate cleanly
            med_nested = Path(tmp) / "med_nested"
            for slug, color in (("med_a", (200, 50, 50)), ("med_b", (50, 200, 50))):
                for i in range(4):
                    _write_solid_image(med_nested / slug / "batch1" / f"img_{i}.png", color)
            self.assertEqual(
                medicine_main(
                    [
                        "--dataset-dir",
                        str(med_nested),
                        "--output-model",
                        str(Path(tmp) / "med_nested.pth"),
                        "--epochs",
                        "1",
                        "--batch-size",
                        "2",
                    ]
                ),
                0,
            )
            p_med_nested = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "medicine", "--medicine-dir", str(med_nested)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_med_nested.returncode, 0, msg=p_med_nested.stdout + p_med_nested.stderr)

            cur_nested = Path(tmp) / "cur_nested"
            for denom, color in (("10000", (210, 180, 110)), ("50000", (220, 150, 175))):
                for i in range(4):
                    _write_solid_image(cur_nested / denom / "batch1" / f"note_{i}.png", color)
            self.assertEqual(
                currency_main(
                    [
                        "--dataset-dir",
                        str(cur_nested),
                        "--output-model",
                        str(Path(tmp) / "cur_nested.pth"),
                        "--arch",
                        "mobile_lite_dw",
                        "--epochs",
                        "1",
                        "--batch-size",
                        "2",
                    ]
                ),
                0,
            )
            p_cur_nested = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "currency", "--currency-dir", str(cur_nested)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_cur_nested.returncode, 0, msg=p_cur_nested.stdout + p_cur_nested.stderr)

            # 3. Reordered lifestyle CSV columns (all 8 required columns present)
            reordered_csv = Path(tmp) / "reordered.csv"
            _make_lifestyle_csv(reordered_csv, num_rows=14, anomaly_indices={2, 9})
            df_re = pd.read_csv(reordered_csv)[list(reversed(CSV_COLUMNS))]
            df_re.to_csv(reordered_csv, index=False)
            p_re = subprocess.run(
                [sys.executable, str(VALIDATE_SCRIPT), "--dataset", "lifestyle", "--lifestyle-csv", str(reordered_csv)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(p_re.returncode, 0, msg=p_re.stdout + p_re.stderr)


class TestDownloadVaipeScript(unittest.TestCase):
    def test_cli_help_exits_zero(self):
        proc = subprocess.run(
            [sys.executable, str(DOWNLOAD_VAIPE_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--metadata-only", proc.stdout)
        self.assertIn("--output-dir", proc.stdout)

    def test_mocked_urlopen_metadata_and_full_image_sync_no_nameerror(self):
        jpg_payload = _image_bytes((150, 120, 90), fmt="JPEG")
        png_payload = _image_bytes((80, 140, 200), fmt="PNG")
        mapping_bytes = json.dumps({"0": ["Paracetamol 500mg"], "1": ["Amlodipine 5mg"]}).encode("utf-8")
        names_bytes = b"0\tParacetamol 500mg\n1\tAmlodipine 5mg\n"
        pres_map_bytes = json.dumps({"VAIPE_P_TEST_NEW_0": ["0"]}).encode("utf-8")

        def fake_urlopen(req, timeout=30):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if "mapping_standard.json" in url:
                return _FakeHTTPResponse(mapping_bytes)
            if "class.txt" in url:
                return _FakeHTTPResponse(names_bytes)
            if "pill_pres_map.json" in url:
                return _FakeHTTPResponse(pres_map_bytes)
            if url.endswith(".png"):
                return _FakeHTTPResponse(png_payload)
            return _FakeHTTPResponse(jpg_payload)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "vaipe_out"
            with patch.object(download_vaipe_dataset.urllib.request, "urlopen", side_effect=fake_urlopen):
                rc_meta = download_vaipe_dataset.main(["--metadata-only", "--output-dir", str(out_dir)])
                self.assertEqual(rc_meta, 0)
                self.assertTrue((out_dir / "metadata" / "mapping_standard.json").exists())
                self.assertTrue((out_dir / "metadata" / "class_names.txt").exists())
                self.assertFalse((out_dir / "sample_images").exists())

                rc_full = download_vaipe_dataset.main(["--output-dir", str(out_dir), "--strict"])
                self.assertEqual(rc_full, 0)
                self.assertTrue((out_dir / "sample_images" / "vaipe_sample_1.jpg").exists())
                self.assertTrue((out_dir / "testset" / "prescription" / "VAIPE_P_TEST_NEW_0.png").exists())
                self.assertTrue((out_dir / "testset" / "prescription" / "VAIPE_P_TEST_NEW_1.png").exists())

            # --force when network fails must preserve existing cached metadata
            with patch.object(
                download_vaipe_dataset.urllib.request,
                "urlopen",
                side_effect=urllib.error.URLError("offline"),
            ):
                rc_offline = download_vaipe_dataset.main(["--force", "--metadata-only", "--output-dir", str(out_dir)])
                self.assertEqual(rc_offline, 0)
                self.assertTrue((out_dir / "metadata" / "mapping_standard.json").exists())

    def test_three_arg_monkeypatch_compat_and_force_corrupt_preserves_cache(self):
        jpg_payload = _image_bytes((150, 120, 90), fmt="JPEG")
        png_payload = _image_bytes((80, 140, 200), fmt="PNG")
        mapping_bytes = json.dumps({"0": ["Paracetamol 500mg"]}).encode("utf-8")
        names_bytes = b"0\tParacetamol 500mg\n"
        pres_map_bytes = json.dumps({"VAIPE_P_TEST_NEW_0": ["0"]}).encode("utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "vaipe_compat"

            # 1a. 3-arg monkeypatch via patch.object(side_effect=...) with force=True must not raise TypeError
            def legacy_download_file(url, dest, timeout=30):
                dest = Path(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(png_payload if str(dest).endswith(".png") else jpg_payload)
                return True

            with patch.object(download_vaipe_dataset, "download_file", side_effect=legacy_download_file):
                saved = download_vaipe_dataset.sync_vaipe_sample_images(force=True, output_dir=out_dir)
                self.assertEqual(len(saved), 5)

            # 1b. Direct 3-arg function replacement (like dv.download_file = lambda url, dest, timeout=30: ...)
            with patch.object(download_vaipe_dataset, "download_file", legacy_download_file):
                saved_direct = download_vaipe_dataset.sync_vaipe_sample_images(force=True, output_dir=out_dir)
                self.assertEqual(len(saved_direct), 5)

            # 2. Seed valid metadata cache, then simulate HTTP 200 returning corrupt HTML under --force
            meta_dir = out_dir / "metadata"
            meta_dir.mkdir(parents=True, exist_ok=True)
            (meta_dir / "mapping_standard.json").write_bytes(mapping_bytes)
            (meta_dir / "class_names.txt").write_bytes(names_bytes)
            (meta_dir / "pill_pres_map.json").write_bytes(pres_map_bytes)
            cached_sample = out_dir / "sample_images" / "vaipe_sample_1.jpg"
            cached_sample_bytes = cached_sample.read_bytes()

            with patch.object(
                download_vaipe_dataset.urllib.request,
                "urlopen",
                return_value=_FakeHTTPResponse(b"<html>502 Bad Gateway</html>", status=200),
            ):
                rc_corrupt = download_vaipe_dataset.main(["--force", "--strict", "--output-dir", str(out_dir)])
                self.assertEqual(rc_corrupt, 1)

            self.assertEqual((meta_dir / "mapping_standard.json").read_bytes(), mapping_bytes)
            self.assertEqual(cached_sample.read_bytes(), cached_sample_bytes)
            self.assertEqual(list(out_dir.rglob("*.tmp")), [])


class TestMedicineTrainingPipeline(unittest.TestCase):
    def test_custom_7_classes_auto_split_and_checker_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "med_ds"
            model_path = Path(tmp) / "models" / "med_7cls.pth"
            slugs = [
                ("med_alpha_10mg", (220, 40, 40), ".png"),
                ("med_beta_20mg", (40, 200, 40), ".jpg"),
                ("med_gamma_50mg", (40, 40, 220), ".bmp"),
                ("med_delta_100mg", (220, 200, 40), ".png"),
                ("med_epsilon_5mg", (200, 40, 200), ".jpg"),
                ("med_zeta_250mg", (40, 200, 200), ".png"),
                ("med_eta_500mg", (180, 120, 80), ".png"),
            ]
            expected_files = set()
            for slug, color, ext in slugs:
                for i in range(7):
                    p = ds_dir / slug / f"sample_{i}{ext}"
                    fmt = "JPEG" if ext == ".jpg" else ("BMP" if ext == ".bmp" else "PNG")
                    _write_solid_image(p, color, size=(36, 36), fmt=fmt)
                    expected_files.add(p.resolve())

            # --validate-only must succeed without writing splits.csv or model
            rc_val = medicine_main(["--dataset-dir", str(ds_dir), "--validate-only"])
            self.assertEqual(rc_val, 0)
            self.assertFalse((ds_dir / "splits.csv").exists())
            self.assertFalse(model_path.exists())

            # Train without --regenerate-synthetic (must preserve real images & auto-generate splits.csv)
            rc_train = medicine_main(
                [
                    "--dataset-dir",
                    str(ds_dir),
                    "--output-model",
                    str(model_path),
                    "--epochs",
                    "2",
                    "--batch-size",
                    "4",
                    "--lr",
                    "0.002",
                    "--seed",
                    "7",
                ]
            )
            self.assertEqual(rc_train, 0)
            self.assertTrue((ds_dir / "splits.csv").exists())
            self.assertTrue(model_path.exists())

            # Confirm no synthetic images were added/overwritten
            actual_files = {p.resolve() for p in ds_dir.rglob("*") if p.is_file() and p.name != "splits.csv"}
            self.assertEqual(actual_files, expected_files)

            with (ds_dir / "splits.csv").open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 49)
            self.assertGreater(sum(1 for r in rows if r["split"] == "train"), 0)
            self.assertGreater(sum(1 for r in rows if r["split"] == "val"), 0)
            self.assertGreater(sum(1 for r in rows if r["split"] == "test"), 0)

            # Loadable via MedicineSafetyChecker
            checker = MedicineSafetyChecker(
                SAMPLE_PROFILE,
                visual_model_path=str(model_path),
                external_api_enabled=False,
            )
            probe = Image.new("RGB", (64, 64), (220, 40, 40))
            pred = checker.predict_box_visual_ml(probe)
            self.assertIsNotNone(pred)
            self.assertEqual(len(checker._visual_classes), 7)
            self.assertIn(pred["predicted_name"], checker._visual_classes)

    def test_batch_size_one_guard_and_invalid_dataset_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Small N=3 per class with batch_size=2 exercises odd train batch (size 1) on MobileLiteDW BatchNorm2d
            ds_small = Path(tmp) / "small_med"
            model_small = Path(tmp) / "small.pth"
            for slug, color in (("drug_one", (250, 30, 30)), ("drug_two", (30, 30, 250))):
                for i in range(3):
                    _write_solid_image(ds_small / slug / f"img_{i}.png", color)

            res = train_medicine_classifier(
                dataset_dir=ds_small,
                model_path=model_small,
                arch="mobile_lite_dw",
                epochs=1,
                batch_size=2,
            )
            self.assertTrue(Path(res["model_path"]).exists())

            # Empty/missing dir without --regenerate-synthetic fails cleanly
            rc_missing = medicine_main(["--dataset-dir", str(Path(tmp) / "missing_dir"), "--validate-only"])
            self.assertEqual(rc_missing, 1)

            # Corrupt image fails validation & training
            (ds_small / "drug_one" / "broken.jpg").write_bytes(b"not-an-image")
            self.assertEqual(medicine_main(["--dataset-dir", str(ds_small), "--validate-only"]), 1)
            with self.assertRaises(ValueError):
                train_medicine_classifier(dataset_dir=ds_small, model_path=model_small, epochs=1)

            # Empty class subdirectory alongside valid classes must fail validation & training
            ds_with_empty = Path(tmp) / "med_with_empty"
            for slug, color in (("drug_a", (210, 40, 40)), ("drug_b", (40, 210, 40))):
                for i in range(4):
                    _write_solid_image(ds_with_empty / slug / f"img_{i}.png", color)
            (ds_with_empty / "empty_cls").mkdir(parents=True, exist_ok=True)
            empty_model = Path(tmp) / "should_not_exist_med.pth"
            self.assertEqual(medicine_main(["--dataset-dir", str(ds_with_empty), "--validate-only"]), 1)
            self.assertEqual(
                medicine_main(["--dataset-dir", str(ds_with_empty), "--output-model", str(empty_model), "--epochs", "1"]),
                1,
            )
            self.assertFalse(empty_model.exists())


class TestVNDCurrencyTrainingPipeline(unittest.TestCase):
    def test_custom_denominations_auto_split_and_recognizer_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "vnd_ds"
            model_path = Path(tmp) / "models" / "vnd_custom.pth"
            denoms = [
                ("5000", (170, 140, 120)),
                ("10000", (214, 186, 115)),
                ("50000", (224, 154, 176)),
                ("200000", (236, 164, 132)),
            ]
            for denom, color in denoms:
                for i in range(7):
                    _write_solid_image(ds_dir / denom / f"note_{i}.png", color, size=(64, 32))

            self.assertEqual(currency_main(["--dataset-dir", str(ds_dir), "--validate-only"]), 0)
            self.assertFalse(model_path.exists())

            rc_train = currency_main(
                [
                    "--dataset-dir",
                    str(ds_dir),
                    "--model-path",
                    str(model_path),
                    "--arch",
                    "mobile_lite_dw",
                    "--epochs",
                    "2",
                    "--batch-size",
                    "4",
                ]
            )
            self.assertEqual(rc_train, 0)
            self.assertTrue((ds_dir / "splits.csv").exists())
            self.assertTrue(model_path.exists())

            rec = VNDCurrencyRecognizer(
                model_path=str(model_path),
                enable_ocr=False,
                confidence_threshold=0.0,
            )
            probe = Image.new("RGB", (224, 112), (214, 186, 115))
            pred = rec.predict(probe)
            self.assertIn(pred["denomination_vnd"], {5000, 10000, 50000, 200000})
            self.assertEqual(rec._class_names, ["5000", "10000", "50000", "200000"])

    def test_regenerate_synthetic_smoke_and_invalid_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_synth = Path(tmp) / "vnd_synth"
            model_synth = Path(tmp) / "vnd_synth.pth"
            rc = currency_main(
                [
                    "--dataset-dir",
                    str(ds_synth),
                    "--output-model",
                    str(model_synth),
                    "--regenerate-synthetic",
                    "--samples-per-class",
                    "7",
                    "--epochs",
                    "1",
                    "--batch-size",
                    "4",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(model_synth.exists())

            # Single-class folder must fail
            ds_one = Path(tmp) / "one_cls"
            _write_solid_image(ds_one / "10000" / "a.png", (200, 180, 120))
            self.assertEqual(currency_main(["--dataset-dir", str(ds_one), "--validate-only"]), 1)
            with self.assertRaises(ValueError):
                train_currency_model(dataset_dir=ds_one, model_path=Path(tmp) / "x.pth", epochs=1)

            # Non-numeric / non-positive denomination folders must fail validation & training (no crashing .pth)
            for bad_name in ("10k_note", "not_a_denom", "0"):
                ds_bad = Path(tmp) / f"vnd_bad_{bad_name}"
                bad_pth = Path(tmp) / f"bad_{bad_name}.pth"
                for i in range(4):
                    _write_solid_image(ds_bad / "10000" / f"a_{i}.png", (214, 186, 115), size=(64, 32))
                    _write_solid_image(ds_bad / bad_name / f"b_{i}.png", (142, 193, 230), size=(64, 32))
                self.assertEqual(currency_main(["--dataset-dir", str(ds_bad), "--validate-only"]), 1)
                self.assertEqual(
                    currency_main(["--dataset-dir", str(ds_bad), "--output-model", str(bad_pth), "--epochs", "1"]),
                    1,
                )
                self.assertFalse(bad_pth.exists())
                with self.assertRaises(ValueError):
                    train_currency_model(dataset_dir=ds_bad, model_path=bad_pth, epochs=1)

            # Empty denomination subfolder alongside 2 valid folders must fail validation & training
            ds_empty_sub = Path(tmp) / "vnd_empty_sub"
            empty_pth = Path(tmp) / "vnd_empty_sub.pth"
            for denom, color in (("10000", (214, 186, 115)), ("50000", (224, 154, 176))):
                for i in range(4):
                    _write_solid_image(ds_empty_sub / denom / f"n_{i}.png", color, size=(64, 32))
            (ds_empty_sub / "20000").mkdir(parents=True, exist_ok=True)
            self.assertEqual(currency_main(["--dataset-dir", str(ds_empty_sub), "--validate-only"]), 1)
            self.assertEqual(
                currency_main(["--dataset-dir", str(ds_empty_sub), "--output-model", str(empty_pth), "--epochs", "1"]),
                1,
            )
            self.assertFalse(empty_pth.exists())


class TestLifestylePyODTrainingPipeline(unittest.TestCase):
    def test_multi_anomaly_csv_no_heldout_preserves_csv_and_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "real_30d.csv"
            pkl_path = Path(tmp) / "lifestyle.pkl"
            _make_lifestyle_csv(csv_path, num_rows=20, anomaly_indices={4, 12, 17})
            original_bytes = csv_path.read_bytes()

            rc = lifestyle_main(["--csv-path", str(csv_path), "--output-model", str(pkl_path)])
            self.assertEqual(rc, 0)
            self.assertEqual(csv_path.read_bytes(), original_bytes)
            self.assertTrue(pkl_path.exists())

            with pkl_path.open("rb") as f:
                bundle = pickle.load(f)
            self.assertEqual(bundle["metrics"]["evaluation_mode"], "cv_only")
            self.assertEqual(bundle["metrics"]["heldout_rows"], 0)

            mon = LifestyleMonitor(load_baseline_config(), model_path=str(pkl_path))
            self.assertIsNotNone(mon.pyod_model)

    def test_zero_and_single_anomaly_csv_safe_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, anom_set in (("zero_anom", set()), ("one_anom", {5})):
                csv_path = Path(tmp) / f"{name}.csv"
                pkl_path = Path(tmp) / f"{name}.pkl"
                _make_lifestyle_csv(csv_path, num_rows=14, anomaly_indices=anom_set)
                original_bytes = csv_path.read_bytes()

                rc = lifestyle_main(["--csv-path", str(csv_path), "--model-path", str(pkl_path)])
                self.assertEqual(rc, 0)
                self.assertEqual(csv_path.read_bytes(), original_bytes)

                with pkl_path.open("rb") as f:
                    bundle = pickle.load(f)
                self.assertEqual(bundle["metrics"]["evaluation_mode"], "unsupervised_no_heldout")
                self.assertIn("cv_skipped_reason", bundle["metrics"])

                mon = LifestyleMonitor(load_baseline_config(), model_path=str(pkl_path))
                r_norm = mon.evaluate_daily_activity(
                    distance_km=2.0,
                    minutes_since_last_activity=80,
                    is_daytime=True,
                    actual_wakeup_time="06:30",
                    medication_adherence_rate=1.0,
                )
                self.assertEqual(r_norm["pyod_status"], "normal")
                r_anom = mon.evaluate_daily_activity(
                    distance_km=0.1,
                    minutes_since_last_activity=360,
                    is_daytime=True,
                    actual_wakeup_time="10:30",
                    medication_adherence_rate=0.0,
                )
                self.assertEqual(r_anom["pyod_status"], "anomaly")

    def test_zero_anomaly_20_row_routine_detects_extreme_outlier(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "zero_routine_20d.csv"
            pkl_path = Path(tmp) / "zero_routine_20d.pkl"
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                writer.writeheader()
                for i in range(20):
                    writer.writerow(
                        {
                            "date": f"2026-10-{i + 1:02d}",
                            "distance_km": f"{1.85 + (i % 5) * 0.11:.2f}",
                            "steps": 2850 + (i % 5) * 170,
                            "wakeup_time": f"06:{20 + (i % 4) * 5:02d}",
                            "sleep_time": "22:00",
                            "max_inactive_min": 65 + (i % 5) * 15,
                            "med_adherence_rate": 1.0 if i % 3 else 0.9,
                            "is_anomaly": 0,
                        }
                    )

            rc = lifestyle_main(["--csv-path", str(csv_path), "--output-model", str(pkl_path)])
            self.assertEqual(rc, 0)
            mon = LifestyleMonitor({"typical_wakeup_time": "06:30"}, model_path=str(pkl_path))

            r_outlier = mon.evaluate_daily_activity(
                distance_km=0.0,
                minutes_since_last_activity=1440,
                actual_wakeup_time="12:00",
                medication_adherence_rate=0.0,
            )
            self.assertEqual(r_outlier["pyod_status"], "anomaly")

            r_normal = mon.evaluate_daily_activity(
                distance_km=2.0,
                minutes_since_last_activity=80,
                actual_wakeup_time="06:30",
                medication_adherence_rate=1.0,
            )
            self.assertEqual(r_normal["pyod_status"], "normal")

    def test_heldout_csv_and_validate_only_and_invalid_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            train_csv = Path(tmp) / "train.csv"
            heldout_csv = Path(tmp) / "heldout.csv"
            pkl_path = Path(tmp) / "heldout_model.pkl"
            _make_lifestyle_csv(train_csv, num_rows=16, anomaly_indices={3, 11})
            _make_lifestyle_csv(heldout_csv, num_rows=10, anomaly_indices={2, 7})

            rc_val = lifestyle_main(["--csv-path", str(train_csv), "--heldout-csv", str(heldout_csv), "--validate-only"])
            self.assertEqual(rc_val, 0)
            self.assertFalse(pkl_path.exists())

            rc_train = lifestyle_main(
                ["--csv-path", str(train_csv), "--heldout-csv", str(heldout_csv), "--output-model", str(pkl_path)]
            )
            self.assertEqual(rc_train, 0)
            with pkl_path.open("rb") as f:
                bundle = pickle.load(f)
            self.assertEqual(bundle["metrics"]["evaluation_mode"], "heldout")
            self.assertEqual(bundle["metrics"]["heldout_rows"], 10)

            # Invalid CSV cases in --validate-only
            bad_time_csv = Path(tmp) / "bad_time.csv"
            _make_lifestyle_csv(bad_time_csv, num_rows=10, anomaly_indices={1, 5})
            df_bad = pd.read_csv(bad_time_csv)
            df_bad.loc[2, "wakeup_time"] = "25:99"
            df_bad.to_csv(bad_time_csv, index=False)
            self.assertEqual(lifestyle_main(["--csv-path", str(bad_time_csv), "--validate-only"]), 1)

            bad_nan_csv = Path(tmp) / "bad_nan.csv"
            _make_lifestyle_csv(bad_nan_csv, num_rows=10, anomaly_indices={1, 5})
            df_nan = pd.read_csv(bad_nan_csv)
            df_nan.loc[1, "distance_km"] = np.nan
            df_nan.to_csv(bad_nan_csv, index=False)
            self.assertEqual(lifestyle_main(["--csv-path", str(bad_nan_csv), "--validate-only"]), 1)

            bad_anom_csv = Path(tmp) / "bad_anom.csv"
            _make_lifestyle_csv(bad_anom_csv, num_rows=10, anomaly_indices={1, 5})
            df_anom = pd.read_csv(bad_anom_csv)
            df_anom.loc[0, "is_anomaly"] = 2
            df_anom.to_csv(bad_anom_csv, index=False)
            self.assertEqual(lifestyle_main(["--csv-path", str(bad_anom_csv), "--validate-only"]), 1)

            short_csv = Path(tmp) / "short.csv"
            _make_lifestyle_csv(short_csv, num_rows=5, anomaly_indices={1})
            self.assertEqual(lifestyle_main(["--csv-path", str(short_csv), "--validate-only"]), 1)

            # Missing custom CSV without --regenerate-synthetic fails cleanly
            missing_csv = Path(tmp) / "does_not_exist.csv"
            self.assertEqual(lifestyle_main(["--csv-path", str(missing_csv), "--output-model", str(pkl_path)]), 1)

            # --regenerate-synthetic creates CSV and trains
            synth_csv = Path(tmp) / "synth.csv"
            synth_pkl = Path(tmp) / "synth.pkl"
            rc_synth = lifestyle_main(
                ["--csv-path", str(synth_csv), "--output-model", str(synth_pkl), "--regenerate-synthetic"]
            )
            self.assertEqual(rc_synth, 0)
            self.assertTrue(synth_csv.exists())
            self.assertEqual(len(pd.read_csv(synth_csv)), 30)
            self.assertTrue(synth_pkl.exists())


if __name__ == "__main__":
    unittest.main()
