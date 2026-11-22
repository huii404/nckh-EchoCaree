"""Opaque-box E2E tests for R4 Training & Dataset Validation Readiness.

44 tests total (all executed in isolated TemporaryDirectory without mutating repo models/ or train_data/):
- F8  Standalone Dataset Validation & VAIPE Script Fix: 5 T1 + 5 T2 (10 tests)
- F9  Medicine Classifier Training Readiness (custom folders + CLI): 5 T1 + 5 T2 (10 tests)
- F10 VND Currency Training Readiness (numeric denom folders + CLI): 5 T1 + 5 T2 (10 tests)
- F11 Lifestyle PyOD Training Readiness (CLI, CSV immutability, 0/1-anomaly safe): 5 T1 + 5 T2 (10 tests)
- Tier 3 Cross-Feature Training Combinations: 2 tests
- Tier 4 Tuan Anh Real-Dataset Drop-In Journeys: 2 tests
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from tests_e2e import CONFIGS_DIR, MODELS_DIR, REPO_ROOT, TRAIN_DATA_DIR, VENV_PYTHON, ensure_code_on_path
from tests_e2e.harness import make_synthetic_bgr_frame, make_synthetic_vnd_note

ensure_code_on_path()

from lifestyle_tracker.activity_monitor import LifestyleMonitor
from medicine_ocr.medicine_checker import MedicineSafetyChecker
from vnd_currency.currency_recognizer import VNDCurrencyRecognizer

MEDICAL_PROFILE = CONFIGS_DIR / "medical_profile_sample.json"
VALIDATE_SCRIPT = "train_data/scripts/validate_datasets.py"
VAIPE_SCRIPT = "train_data/scripts/download_vaipe_dataset.py"
TRAIN_MED_SCRIPT = "code/medicine_ocr/train_medicine_classifier.py"
TRAIN_CUR_SCRIPT = "code/vnd_currency/train_currency.py"
TRAIN_PYOD_SCRIPT = "code/lifestyle_tracker/train_lifestyle_pyod.py"

CSV_HEADER = [
    "date",
    "distance_km",
    "steps",
    "wakeup_time",
    "sleep_time",
    "max_inactive_min",
    "med_adherence_rate",
    "is_anomaly",
]


def _py_exe() -> str:
    return str(VENV_PYTHON if VENV_PYTHON.exists() else Path(os.sys.executable))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot_repo_assets() -> Dict[str, str]:
    hashes: Dict[str, str] = {}
    for root in (MODELS_DIR, TRAIN_DATA_DIR):
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                hashes[str(p.relative_to(REPO_ROOT))] = _sha256_file(p)
    return hashes


def _run_script(rel_script: str, args: List[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    script_path = REPO_ROOT / rel_script
    if not script_path.exists():
        raise FileNotFoundError(f"Required script missing: {rel_script}")
    env = dict(os.environ)
    env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(REPO_ROOT / "code")})
    return subprocess.run(
        [_py_exe(), str(script_path), *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _detect_validate_dir_flag() -> Optional[str]:
    script_path = REPO_ROOT / VALIDATE_SCRIPT
    if not script_path.exists():
        return "--train-data-dir"
    proc = _run_script(VALIDATE_SCRIPT, ["--help"], timeout=30)
    help_text = proc.stdout + "\n" + proc.stderr
    for flag in ("--train-data-dir", "--data-dir", "--dataset-dir", "--root-dir"):
        if flag in help_text:
            return flag
    return None


def _run_validate_on_dir(target_dir: Path) -> subprocess.CompletedProcess[str]:
    flag = _detect_validate_dir_flag()
    args = [flag, str(target_dir)] if flag else [str(target_dir)]
    return _run_script(VALIDATE_SCRIPT, args, timeout=60)


def _write_png_samples(folder: Path, count: int, bgr_color: Tuple[int, int, int], label_text: str) -> List[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for idx in range(count):
        img = make_synthetic_bgr_frame(
            width=160,
            height=160,
            bg_color=bgr_color,
            text_lines=[label_text, f"#{idx}"],
            font_size=22,
        )
        p = folder / f"sample_{idx:03d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def _write_vnd_png_samples(folder: Path, denom: int, count: int) -> List[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    for idx in range(count):
        img = make_synthetic_vnd_note(denom, width=240, height=120, brightness_scale=0.9 + (idx % 3) * 0.05)
        p = folder / f"note_{denom}_{idx:03d}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def _write_lifestyle_csv(
    csv_path: Path,
    num_rows: int = 30,
    anomaly_indices: Optional[List[int]] = None,
) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    anoms = set(anomaly_indices or [])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        for i in range(num_rows):
            is_anom = 1 if i in anoms else 0
            day_str = f"2026-10-{i + 1:02d}" if i < 31 else f"2026-11-{i - 30:02d}"
            if is_anom:
                writer.writerow([day_str, 0.15, 220, "09:45", "01:30", 360, 0.25, 1])
            else:
                writer.writerow([day_str, round(1.5 + (i % 5) * 0.1, 2), 2300 + i * 25, "06:30", "22:00", 35, 1.0, 0])
    return csv_path


def _build_valid_isolated_train_tree(root: Path, med_classes: Optional[List[str]] = None, denoms: Optional[List[int]] = None) -> Path:
    meds = med_classes or ["custom_thuoc_a", "custom_thuoc_b"]
    cur_denoms = denoms or [10000, 50000]
    for idx, cls_name in enumerate(meds):
        _write_png_samples(root / "raw" / "medicine_boxes" / cls_name, 10, (220 - idx * 40, 200, 180 + idx * 20), cls_name)
    for d in cur_denoms:
        _write_vnd_png_samples(root / "raw" / "vnd_currency" / str(d), d, 10)
    _write_lifestyle_csv(root / "processed" / "lifestyle_features" / "lifestyle_30d.csv", num_rows=30, anomaly_indices=[5, 12, 24])
    meta_dir = root / "raw" / "vaipe" / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "mapping_standard.json").write_text(json.dumps({"0": ["Paracetamol 500mg"]}, ensure_ascii=False), encoding="utf-8")
    (meta_dir / "class_names.txt").write_text("Paracetamol 500mg\n", encoding="utf-8")
    _write_png_samples(root / "raw" / "vaipe" / "sample_images", 1, (200, 220, 240), "VAIPE")
    return root


class _RepoImmutabilityMixin(unittest.TestCase):
    _before_hashes: Dict[str, str]

    @classmethod
    def setUpClass(cls):
        cls._before_hashes = _snapshot_repo_assets()

    @classmethod
    def tearDownClass(cls):
        after = _snapshot_repo_assets()
        if after != cls._before_hashes:
            raise AssertionError(
                f"R4 E2E tests mutated repo models/ or train_data/! "
                f"Added/changed: {set(after.items()) ^ set(cls._before_hashes.items())}"
            )


# =============================================================================
# F8: Standalone Dataset Validation & VAIPE Script Fix (5 T1 + 5 T2)
# =============================================================================
class TestR4F08DatasetValidationAndVaipe(_RepoImmutabilityMixin):
    """F8: train_data/scripts/validate_datasets.py & download_vaipe_dataset.py."""

    # --- Tier 1 ---
    def test_f08_t1_01_download_vaipe_help_and_no_nameerror_in_sync(self):
        proc = _run_script(VAIPE_SCRIPT, ["--help"], timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        # Execute sync_vaipe_sample_images with redirected temp paths & mocked download_file (offline)
        with tempfile.TemporaryDirectory() as tmp:
            code = (
                "import sys; from pathlib import Path; import cv2; "
                f"sys.path.insert(0, r'{REPO_ROOT / 'train_data' / 'scripts'}'); "
                f"sys.path.insert(0, r'{REPO_ROOT}'); "
                "import download_vaipe_dataset as dv; "
                "from tests_e2e.harness import make_synthetic_bgr_frame; "
                f"tmp = Path(r'{tmp}'); "
                "dv.VAIPE_DIR = tmp; dv.SAMPLE_DIR = tmp / 'sample_images'; dv.TESTSET_DIR = tmp / 'testset'; "
                "dv.download_file = lambda url, dest, timeout=30, force=False: (dest.parent.mkdir(parents=True, exist_ok=True), cv2.imwrite(str(dest), make_synthetic_bgr_frame(width=64, height=64, text_lines=['VAIPE'])), True)[-1]; "
                "saved = dv.sync_vaipe_sample_images(force=True); "
                "assert len(saved) >= 1, saved; print('VAIPE_SYNC_OK')"
            )
            res = subprocess.run([_py_exe(), "-c", code], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=30)
            self.assertEqual(res.returncode, 0, f"download_vaipe_dataset NameError or failure:\n{res.stderr}")
            self.assertIn("VAIPE_SYNC_OK", res.stdout)

    def test_f08_t1_02_validate_datasets_script_exists_and_repo_default_passes(self):
        self.assertTrue((REPO_ROOT / VALIDATE_SCRIPT).exists(), f"Missing {VALIDATE_SCRIPT}")
        proc = _run_script(VALIDATE_SCRIPT, [], timeout=60)
        self.assertEqual(proc.returncode, 0, f"validate_datasets.py failed on repo train_data:\n{proc.stdout}\n{proc.stderr}")

    def test_f08_t1_03_validate_datasets_isolated_valid_tree_passes(self):
        self.assertTrue((REPO_ROOT / VALIDATE_SCRIPT).exists(), f"Missing {VALIDATE_SCRIPT}")
        with tempfile.TemporaryDirectory() as tmp:
            tree = _build_valid_isolated_train_tree(Path(tmp) / "train_data")
            proc = _run_validate_on_dir(tree)
            self.assertEqual(proc.returncode, 0, f"Valid isolated tree failed validation:\n{proc.stdout}\n{proc.stderr}")

    def test_f08_t1_04_validate_datasets_reports_all_subsystems_summary(self):
        self.assertTrue((REPO_ROOT / VALIDATE_SCRIPT).exists(), f"Missing {VALIDATE_SCRIPT}")
        proc = _run_script(VALIDATE_SCRIPT, [], timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        combined = (proc.stdout + "\n" + proc.stderr).lower()
        for tok in ("medicine", "vnd", "lifestyle"):
            self.assertIn(tok, combined, f"Expected {tok!r} in validate_datasets output: {combined}")

    def test_f08_t1_05_validate_datasets_accepts_custom_arbitrary_class_folders(self):
        self.assertTrue((REPO_ROOT / VALIDATE_SCRIPT).exists(), f"Missing {VALIDATE_SCRIPT}")
        with tempfile.TemporaryDirectory() as tmp:
            tree = _build_valid_isolated_train_tree(
                Path(tmp) / "train_data",
                med_classes=["thuoc_tim_mach_custom", "thuoc_ho_bo_phe"],
                denoms=[20000, 100000],
            )
            proc = _run_validate_on_dir(tree)
            self.assertEqual(proc.returncode, 0, f"Custom folders failed validation:\n{proc.stdout}\n{proc.stderr}")

    # --- Tier 2 ---
    def test_f08_t2_01_validate_rejects_corrupt_image_bytes(self):
        self.assertTrue((REPO_ROOT / VALIDATE_SCRIPT).exists(), f"Missing {VALIDATE_SCRIPT}")
        with tempfile.TemporaryDirectory() as tmp:
            tree = _build_valid_isolated_train_tree(Path(tmp) / "train_data")
            (tree / "raw" / "medicine_boxes" / "custom_thuoc_a" / "corrupt.png").write_bytes(b"NOT_A_PNG")
            proc = _run_validate_on_dir(tree)
            self.assertNotEqual(proc.returncode, 0, "Expected non-zero exit code for corrupt PNG")

    def test_f08_t2_02_validate_rejects_empty_class_directory(self):
        self.assertTrue((REPO_ROOT / VALIDATE_SCRIPT).exists(), f"Missing {VALIDATE_SCRIPT}")
        with tempfile.TemporaryDirectory() as tmp:
            tree = _build_valid_isolated_train_tree(Path(tmp) / "train_data")
            (tree / "raw" / "medicine_boxes" / "empty_class_dir").mkdir(parents=True, exist_ok=True)
            proc = _run_validate_on_dir(tree)
            self.assertNotEqual(proc.returncode, 0, "Expected non-zero exit code for empty class dir")

    def test_f08_t2_03_validate_rejects_malformed_lifestyle_csv(self):
        self.assertTrue((REPO_ROOT / VALIDATE_SCRIPT).exists(), f"Missing {VALIDATE_SCRIPT}")
        with tempfile.TemporaryDirectory() as tmp:
            tree = _build_valid_isolated_train_tree(Path(tmp) / "train_data")
            csv_p = tree / "processed" / "lifestyle_features" / "lifestyle_30d.csv"
            csv_p.write_text("date,steps\n2026-10-01,1000\n", encoding="utf-8")
            proc = _run_validate_on_dir(tree)
            self.assertNotEqual(proc.returncode, 0, "Expected non-zero exit code for malformed lifestyle CSV")

    def test_f08_t2_04_validate_rejects_nonexistent_data_dir(self):
        self.assertTrue((REPO_ROOT / VALIDATE_SCRIPT).exists(), f"Missing {VALIDATE_SCRIPT}")
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_validate_on_dir(Path(tmp) / "missing_dir_999")
            self.assertNotEqual(proc.returncode, 0)

    def test_f08_t2_05_validate_rejects_corrupt_vaipe_json(self):
        self.assertTrue((REPO_ROOT / VALIDATE_SCRIPT).exists(), f"Missing {VALIDATE_SCRIPT}")
        with tempfile.TemporaryDirectory() as tmp:
            tree = _build_valid_isolated_train_tree(Path(tmp) / "train_data")
            (tree / "raw" / "vaipe" / "metadata" / "mapping_standard.json").write_text("{bad json", encoding="utf-8")
            proc = _run_validate_on_dir(tree)
            self.assertNotEqual(proc.returncode, 0)


# =============================================================================
# F9: Medicine Classifier Training Readiness (5 T1 + 5 T2)
# =============================================================================
class TestR4F09MedicineClassifierTraining(_RepoImmutabilityMixin):
    """F9: Dynamic folder discovery, auto 70/15/15 split, CLI args, MedicineSafetyChecker load."""

    # --- Tier 1 ---
    def test_f09_t1_01_help_exposes_required_cli_flags(self):
        proc = _run_script(TRAIN_MED_SCRIPT, ["--help"], timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        help_txt = proc.stdout + "\n" + proc.stderr
        for flag in ("--dataset-dir", "--model-path", "--validate-only", "--regenerate-synthetic"):
            self.assertIn(flag, help_txt, f"Missing CLI flag {flag} in {TRAIN_MED_SCRIPT}")

    def test_f09_t1_02_custom_arbitrary_classes_auto_split_and_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "med_ds"
            model_out = Path(tmp) / "med_custom.pth"
            _write_png_samples(ds_dir / "custom_thuoc_a", 14, (210, 60, 60), "THUOC A")
            _write_png_samples(ds_dir / "custom_thuoc_b", 14, (60, 180, 75), "THUOC B")

            proc = _run_script(
                TRAIN_MED_SCRIPT,
                ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "2", "--seed", "42"],
            )
            self.assertEqual(proc.returncode, 0, f"Training custom medicine classes failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(model_out.exists())
            splits_csv = ds_dir / "splits.csv"
            self.assertTrue(splits_csv.exists(), "Expected auto-generated splits.csv")
            with splits_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 28)
            splits_seen = {r["split"] for r in rows}
            self.assertEqual(splits_seen, {"train", "val", "test"})

    def test_f09_t1_03_trained_custom_checkpoint_loadable_by_medicine_checker(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "med_ds"
            model_out = Path(tmp) / "med_custom.pth"
            _write_png_samples(ds_dir / "custom_thuoc_a", 14, (220, 40, 40), "THUOC A")
            _write_png_samples(ds_dir / "custom_thuoc_b", 14, (40, 190, 60), "THUOC B")
            proc = _run_script(
                TRAIN_MED_SCRIPT,
                ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "2", "--seed", "42"],
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), visual_model_path=str(model_out), external_api_enabled=False)
            sample = next((ds_dir / "custom_thuoc_a").glob("*.png"))
            pred = checker.predict_box_visual_ml(str(sample))
            self.assertIn(pred.get("predicted_name"), {"custom_thuoc_a", "custom_thuoc_b", "Custom Thuoc A", "Custom Thuoc B"})
            self.assertGreaterEqual(float(pred.get("confidence", -1)), 0.0)
            self.assertLessEqual(float(pred.get("confidence", 2)), 1.0)

    def test_f09_t1_04_validate_only_checks_without_writing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "med_ds"
            model_out = Path(tmp) / "should_not_exist.pth"
            _write_png_samples(ds_dir / "cls_x", 10, (180, 120, 90), "CLS X")
            _write_png_samples(ds_dir / "cls_y", 10, (90, 120, 180), "CLS Y")
            proc = _run_script(
                TRAIN_MED_SCRIPT,
                ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--validate-only"],
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(model_out.exists())

    def test_f09_t1_05_regenerate_synthetic_creates_dataset_splits_and_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "synth_med"
            model_out = Path(tmp) / "synth_med.pth"
            proc = _run_script(
                TRAIN_MED_SCRIPT,
                [
                    "--dataset-dir",
                    str(ds_dir),
                    "--model-path",
                    str(model_out),
                    "--regenerate-synthetic",
                    "--epochs",
                    "1",
                    "--samples-per-class",
                    "70",
                ],
                timeout=240,
            )
            self.assertEqual(proc.returncode, 0, f"--regenerate-synthetic failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(model_out.exists())
            self.assertTrue((ds_dir / "splits.csv").exists())

    # --- Tier 2 ---
    def test_f09_t2_01_rejects_single_class_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "med_1cls"
            model_out = Path(tmp) / "bad.pth"
            _write_png_samples(ds_dir / "only_one_class", 12, (200, 100, 100), "ONE")
            proc = _run_script(TRAIN_MED_SCRIPT, ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "1"])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(model_out.exists())

    def test_f09_t2_02_rejects_empty_dataset_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "empty_med"
            ds_dir.mkdir()
            model_out = Path(tmp) / "bad.pth"
            proc = _run_script(TRAIN_MED_SCRIPT, ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "1"])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(model_out.exists())

    def test_f09_t2_03_rejects_corrupt_image_inside_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "corrupt_med"
            model_out = Path(tmp) / "bad.pth"
            _write_png_samples(ds_dir / "cls_a", 10, (200, 100, 100), "A")
            _write_png_samples(ds_dir / "cls_b", 10, (100, 200, 100), "B")
            (ds_dir / "cls_a" / "broken.png").write_bytes(b"corrupt_bytes")
            proc = _run_script(TRAIN_MED_SCRIPT, ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "1"])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(model_out.exists())

    def test_f09_t2_04_insufficient_samples_per_class_handled_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "tiny_med"
            model_out = Path(tmp) / "tiny.pth"
            _write_png_samples(ds_dir / "cls_a", 2, (200, 100, 100), "A")
            _write_png_samples(ds_dir / "cls_b", 2, (100, 200, 100), "B")
            proc = _run_script(TRAIN_MED_SCRIPT, ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "1"])
            self.assertNotIn("ZeroDivisionError", proc.stderr)

    def test_f09_t2_05_missing_dataset_dir_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = _run_script(
                TRAIN_MED_SCRIPT,
                ["--dataset-dir", str(Path(tmp) / "missing_999"), "--model-path", str(Path(tmp) / "x.pth")],
            )
            self.assertNotEqual(proc.returncode, 0)


# =============================================================================
# F10: VND Currency Training Readiness (5 T1 + 5 T2)
# =============================================================================
class TestR4F10VNDCurrencyTraining(_RepoImmutabilityMixin):
    """F10: Numeric <denom>/ folder discovery, auto 70/15/15 split, CLI args, VNDCurrencyRecognizer load."""

    # --- Tier 1 ---
    def test_f10_t1_01_help_exposes_required_cli_flags(self):
        proc = _run_script(TRAIN_CUR_SCRIPT, ["--help"], timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        help_txt = proc.stdout + "\n" + proc.stderr
        for flag in ("--dataset-dir", "--model-path", "--validate-only", "--regenerate-synthetic"):
            self.assertIn(flag, help_txt, f"Missing CLI flag {flag} in {TRAIN_CUR_SCRIPT}")

    def test_f10_t1_02_custom_numeric_denom_folders_auto_split_and_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "vnd_ds"
            model_out = Path(tmp) / "vnd_custom.pth"
            for denom in (5000, 10000, 50000):
                _write_vnd_png_samples(ds_dir / str(denom), denom, 14)

            proc = _run_script(
                TRAIN_CUR_SCRIPT,
                ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "2", "--seed", "42"],
            )
            self.assertEqual(proc.returncode, 0, f"Training custom VND folders failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(model_out.exists())
            splits_csv = ds_dir / "splits.csv"
            self.assertTrue(splits_csv.exists())
            with splits_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 42)
            self.assertEqual({r["split"] for r in rows}, {"train", "val", "test"})

    def test_f10_t1_03_trained_checkpoint_loadable_by_vnd_recognizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "vnd_ds"
            model_out = Path(tmp) / "vnd_custom.pth"
            for denom in (10000, 50000):
                _write_vnd_png_samples(ds_dir / str(denom), denom, 14)
            proc = _run_script(
                TRAIN_CUR_SCRIPT,
                ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "2", "--seed", "42"],
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            rec = VNDCurrencyRecognizer(model_path=str(model_out), enable_ocr=False)
            res = rec.predict(make_synthetic_vnd_note(10000))
            self.assertIn(res.get("denomination_vnd"), {10000, 50000, None})
            self.assertGreaterEqual(float(res.get("confidence", -1)), 0.0)

    def test_f10_t1_04_validate_only_checks_without_writing_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "vnd_ds"
            model_out = Path(tmp) / "no_write.pth"
            _write_vnd_png_samples(ds_dir / "10000", 10000, 10)
            _write_vnd_png_samples(ds_dir / "20000", 20000, 10)
            proc = _run_script(
                TRAIN_CUR_SCRIPT,
                ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--validate-only"],
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(model_out.exists())

    def test_f10_t1_05_regenerate_synthetic_creates_6_denoms_and_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "synth_vnd"
            model_out = Path(tmp) / "synth_vnd.pth"
            proc = _run_script(
                TRAIN_CUR_SCRIPT,
                [
                    "--dataset-dir",
                    str(ds_dir),
                    "--model-path",
                    str(model_out),
                    "--regenerate-synthetic",
                    "--epochs",
                    "1",
                    "--samples-per-class",
                    "70",
                ],
                timeout=240,
            )
            self.assertEqual(proc.returncode, 0, f"--regenerate-synthetic failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(model_out.exists())
            self.assertTrue((ds_dir / "splits.csv").exists())

    # --- Tier 2 ---
    def test_f10_t2_01_rejects_single_denom_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "vnd_1"
            model_out = Path(tmp) / "bad.pth"
            _write_vnd_png_samples(ds_dir / "10000", 10000, 12)
            proc = _run_script(TRAIN_CUR_SCRIPT, ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "1"])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(model_out.exists())

    def test_f10_t2_02_rejects_non_numeric_denom_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "vnd_bad_name"
            model_out = Path(tmp) / "bad.pth"
            _write_vnd_png_samples(ds_dir / "10000", 10000, 10)
            _write_png_samples(ds_dir / "not_a_denom", 10, (180, 180, 180), "BAD")
            proc = _run_script(TRAIN_CUR_SCRIPT, ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "1"])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(model_out.exists())

    def test_f10_t2_03_rejects_corrupt_image_in_denom_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "vnd_corrupt"
            model_out = Path(tmp) / "bad.pth"
            _write_vnd_png_samples(ds_dir / "10000", 10000, 10)
            _write_vnd_png_samples(ds_dir / "50000", 50000, 10)
            (ds_dir / "10000" / "corrupt.png").write_bytes(b"bad_png_data")
            proc = _run_script(TRAIN_CUR_SCRIPT, ["--dataset-dir", str(ds_dir), "--model-path", str(model_out), "--epochs", "1"])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(model_out.exists())

    def test_f10_t2_04_rejects_empty_dataset_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "empty_vnd"
            ds_dir.mkdir()
            proc = _run_script(TRAIN_CUR_SCRIPT, ["--dataset-dir", str(ds_dir), "--model-path", str(Path(tmp) / "bad.pth")])
            self.assertNotEqual(proc.returncode, 0)

    def test_f10_t2_05_insufficient_samples_handled_without_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "tiny_vnd"
            _write_vnd_png_samples(ds_dir / "10000", 10000, 2)
            _write_vnd_png_samples(ds_dir / "50000", 50000, 2)
            proc = _run_script(TRAIN_CUR_SCRIPT, ["--dataset-dir", str(ds_dir), "--model-path", str(Path(tmp) / "tiny.pth"), "--epochs", "1"])
            self.assertNotIn("ZeroDivisionError", proc.stderr)


# =============================================================================
# F11: Lifestyle PyOD Training Readiness (5 T1 + 5 T2)
# =============================================================================
class TestR4F11LifestylePyODTraining(_RepoImmutabilityMixin):
    """F11: train_lifestyle_pyod.py CLI, CSV immutability, 0/1-anomaly safe fallback."""

    # --- Tier 1 ---
    def test_f11_t1_01_help_exposes_required_cli_flags(self):
        proc = _run_script(TRAIN_PYOD_SCRIPT, ["--help"], timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        help_txt = proc.stdout + "\n" + proc.stderr
        for flag in ("--csv-path", "--model-path", "--validate-only", "--regenerate-synthetic"):
            self.assertIn(flag, help_txt, f"Missing CLI flag {flag} in {TRAIN_PYOD_SCRIPT}")

    def test_f11_t1_02_custom_csv_trains_and_preserves_input_csv_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = _write_lifestyle_csv(Path(tmp) / "patient_30d.csv", num_rows=30, anomaly_indices=[4, 14, 25])
            model_out = Path(tmp) / "pyod_custom.pkl"
            before_sha = _sha256_file(csv_p)

            proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(model_out), "--seed", "42"])
            self.assertEqual(proc.returncode, 0, f"PyOD training failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(model_out.exists())
            self.assertEqual(_sha256_file(csv_p), before_sha, "Input CSV was mutated during training!")

    def test_f11_t1_03_trained_pkl_loadable_by_lifestyle_monitor(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = _write_lifestyle_csv(Path(tmp) / "patient_30d.csv", num_rows=30, anomaly_indices=[3, 15, 26])
            model_out = Path(tmp) / "pyod_custom.pkl"
            proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(model_out), "--seed", "42"])
            self.assertEqual(proc.returncode, 0, proc.stderr)

            cfg = json.loads(MEDICAL_PROFILE.read_text(encoding="utf-8")).get("lifestyle_baseline", {})
            mon = LifestyleMonitor(cfg, model_path=str(model_out), auto_load=True)
            self.assertIsNotNone(mon.pyod_model)
            eval_res = mon.evaluate_daily_activity(
                distance_km=1.6,
                minutes_since_last_activity=30,
                actual_wakeup_time="06:30",
                medication_adherence_rate=1.0,
            )
            self.assertIn(eval_res.get("pyod_status"), {"normal", "anomaly"})

    def test_f11_t1_04_validate_only_checks_csv_without_writing_pkl(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = _write_lifestyle_csv(Path(tmp) / "patient_30d.csv", num_rows=20, anomaly_indices=[2, 10])
            model_out = Path(tmp) / "no_write.pkl"
            before_sha = _sha256_file(csv_p)
            proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(model_out), "--validate-only"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse(model_out.exists())
            self.assertEqual(_sha256_file(csv_p), before_sha)

    def test_f11_t1_05_regenerate_synthetic_creates_csv_and_pkl(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "regen.csv"
            model_out = Path(tmp) / "regen.pkl"
            proc = _run_script(
                TRAIN_PYOD_SCRIPT,
                ["--csv-path", str(csv_p), "--model-path", str(model_out), "--regenerate-synthetic"],
            )
            self.assertEqual(proc.returncode, 0, f"--regenerate-synthetic failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(csv_p.exists())
            self.assertTrue(model_out.exists())

    # --- Tier 2 ---
    def test_f11_t2_01_zero_anomaly_csv_safe_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = _write_lifestyle_csv(Path(tmp) / "zero_anom.csv", num_rows=20, anomaly_indices=[])
            model_out = Path(tmp) / "zero_anom.pkl"
            before_sha = _sha256_file(csv_p)
            proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(model_out)])
            self.assertEqual(proc.returncode, 0, f"0-anomaly CSV failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(model_out.exists())
            self.assertEqual(_sha256_file(csv_p), before_sha)

    def test_f11_t2_02_single_anomaly_csv_safe_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = _write_lifestyle_csv(Path(tmp) / "one_anom.csv", num_rows=20, anomaly_indices=[5])
            model_out = Path(tmp) / "one_anom.pkl"
            before_sha = _sha256_file(csv_p)
            proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(model_out)])
            self.assertEqual(proc.returncode, 0, f"1-anomaly CSV failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertTrue(model_out.exists())
            self.assertEqual(_sha256_file(csv_p), before_sha)

    def test_f11_t2_03_rejects_missing_columns_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = Path(tmp) / "bad_cols.csv"
            csv_p.write_text("date,distance_km,steps\n2026-10-01,1.2,2000\n", encoding="utf-8")
            model_out = Path(tmp) / "bad.pkl"
            proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(model_out)])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(model_out.exists())

    def test_f11_t2_04_rejects_bad_time_format_and_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = _write_lifestyle_csv(Path(tmp) / "bad_time.csv", num_rows=15, anomaly_indices=[2, 6])
            lines = csv_p.read_text(encoding="utf-8").splitlines()
            lines[3] = "2026-10-03,1.5,2400,25:99,22:00,30,1.0,0"
            csv_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            model_out = Path(tmp) / "bad.pkl"
            proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(model_out)])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(model_out.exists())

    def test_f11_t2_05_rejects_too_few_rows_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_p = _write_lifestyle_csv(Path(tmp) / "short.csv", num_rows=4, anomaly_indices=[1])
            model_out = Path(tmp) / "short.pkl"
            proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(model_out)])
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(model_out.exists())


# =============================================================================
# Tier 3 & Tier 4: Training Pipeline Combinations & Drop-In Journeys
# =============================================================================
class TestR4Tier3TrainingCombinations(_RepoImmutabilityMixin):
    """Tier 3: 2 Cross-feature isolated validation + multi-trainer combinations."""

    def test_r4_t3_01_validate_then_train_all_three_and_infer_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = _build_valid_isolated_train_tree(root / "train_data")
            self.assertEqual(_run_validate_on_dir(tree).returncode, 0)

            med_pth = root / "med.pth"
            cur_pth = root / "cur.pth"
            life_pkl = root / "life.pkl"

            self.assertEqual(
                _run_script(TRAIN_MED_SCRIPT, ["--dataset-dir", str(tree / "raw" / "medicine_boxes"), "--model-path", str(med_pth), "--epochs", "1"]).returncode,
                0,
            )
            self.assertEqual(
                _run_script(TRAIN_CUR_SCRIPT, ["--dataset-dir", str(tree / "raw" / "vnd_currency"), "--model-path", str(cur_pth), "--epochs", "1"]).returncode,
                0,
            )
            self.assertEqual(
                _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(tree / "processed" / "lifestyle_features" / "lifestyle_30d.csv"), "--model-path", str(life_pkl)]).returncode,
                0,
            )

            checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), visual_model_path=str(med_pth), external_api_enabled=False)
            self.assertIn(checker.predict_box_visual_ml(make_synthetic_bgr_frame())["predicted_name"], {"custom_thuoc_a", "custom_thuoc_b", "Custom Thuoc A", "Custom Thuoc B"})
            rec = VNDCurrencyRecognizer(model_path=str(cur_pth), enable_ocr=False)
            self.assertIn(rec.predict(make_synthetic_vnd_note(10000))["denomination_vnd"], {10000, 50000, None})
            cfg = json.loads(MEDICAL_PROFILE.read_text(encoding="utf-8")).get("lifestyle_baseline", {})
            mon = LifestyleMonitor(cfg, model_path=str(life_pkl), auto_load=True)
            self.assertIsNotNone(mon.pyod_model)

    def test_r4_t3_02_regenerate_synthetic_all_three_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(
                _run_script(
                    TRAIN_MED_SCRIPT,
                    ["--dataset-dir", str(root / "m"), "--model-path", str(root / "m.pth"), "--regenerate-synthetic", "--epochs", "1", "--samples-per-class", "70"],
                    timeout=240,
                ).returncode,
                0,
            )
            self.assertEqual(
                _run_script(
                    TRAIN_CUR_SCRIPT,
                    ["--dataset-dir", str(root / "c"), "--model-path", str(root / "c.pth"), "--regenerate-synthetic", "--epochs", "1", "--samples-per-class", "70"],
                    timeout=240,
                ).returncode,
                0,
            )
            self.assertEqual(
                _run_script(
                    TRAIN_PYOD_SCRIPT,
                    ["--csv-path", str(root / "l.csv"), "--model-path", str(root / "l.pkl"), "--regenerate-synthetic"],
                ).returncode,
                0,
            )


class TestR4Tier4DatasetDropInJourneys(_RepoImmutabilityMixin):
    """Tier 4: 2 Realistic Tuan Anh dataset drop-in journeys with zero code edits."""

    def test_r4_t4_01_tuan_anh_dataset_drop_in_zero_code_edits_journey(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tree = _build_valid_isolated_train_tree(
                root / "tuan_anh_train_data",
                med_classes=["thuoc_ho_bo_phe", "thuoc_bo_mat"],
                denoms=[50000, 100000],
            )
            val_proc = _run_validate_on_dir(tree)
            self.assertEqual(val_proc.returncode, 0, val_proc.stderr)

            med_pth = root / "med_tuan_anh.pth"
            cur_pth = root / "cur_tuan_anh.pth"
            life_pkl = root / "life_tuan_anh.pkl"
            csv_p = tree / "processed" / "lifestyle_features" / "lifestyle_30d.csv"
            csv_sha_before = _sha256_file(csv_p)

            self.assertEqual(
                _run_script(TRAIN_MED_SCRIPT, ["--dataset-dir", str(tree / "raw" / "medicine_boxes"), "--model-path", str(med_pth), "--epochs", "2"]).returncode,
                0,
            )
            self.assertEqual(
                _run_script(TRAIN_CUR_SCRIPT, ["--dataset-dir", str(tree / "raw" / "vnd_currency"), "--model-path", str(cur_pth), "--epochs", "2"]).returncode,
                0,
            )
            self.assertEqual(
                _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(life_pkl)]).returncode,
                0,
            )
            self.assertEqual(_sha256_file(csv_p), csv_sha_before)

            checker = MedicineSafetyChecker(str(MEDICAL_PROFILE), visual_model_path=str(med_pth), external_api_enabled=False)
            sample_med = next((tree / "raw" / "medicine_boxes" / "thuoc_ho_bo_phe").glob("*.png"))
            med_pred = checker.predict_box_visual_ml(str(sample_med))
            self.assertIn(med_pred.get("predicted_name"), {"thuoc_ho_bo_phe", "thuoc_bo_mat", "Thuoc Ho Bo Phe", "Thuoc Bo Mat"})

            rec = VNDCurrencyRecognizer(model_path=str(cur_pth), enable_ocr=False)
            cur_pred = rec.predict(make_synthetic_vnd_note(50000))
            self.assertIn(cur_pred.get("denomination_vnd"), {50000, 100000, None})

            cfg = json.loads(MEDICAL_PROFILE.read_text(encoding="utf-8")).get("lifestyle_baseline", {})
            mon = LifestyleMonitor(cfg, model_path=str(life_pkl), auto_load=True)
            life_eval = mon.evaluate_daily_activity(distance_km=0.1, minutes_since_last_activity=360, actual_wakeup_time="10:00", medication_adherence_rate=0.2)
            self.assertTrue(life_eval["has_anomaly"])

    def test_r4_t4_02_zero_anomaly_patient_full_pipeline_journey(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            csv_p = _write_lifestyle_csv(root / "healthy_senior_30d.csv", num_rows=30, anomaly_indices=[])
            life_pkl = root / "healthy_pyod.pkl"
            before_sha = _sha256_file(csv_p)

            val_proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--validate-only"])
            self.assertEqual(val_proc.returncode, 0, val_proc.stderr)
            train_proc = _run_script(TRAIN_PYOD_SCRIPT, ["--csv-path", str(csv_p), "--model-path", str(life_pkl)])
            self.assertEqual(train_proc.returncode, 0, train_proc.stderr)
            self.assertEqual(_sha256_file(csv_p), before_sha)

            cfg = json.loads(MEDICAL_PROFILE.read_text(encoding="utf-8")).get("lifestyle_baseline", {})
            mon = LifestyleMonitor(cfg, model_path=str(life_pkl), auto_load=True)
            res = mon.evaluate_daily_activity(distance_km=1.6, minutes_since_last_activity=20, actual_wakeup_time="06:30", medication_adherence_rate=1.0)
            self.assertIn(res.get("pyod_status"), {"normal", "anomaly"})
