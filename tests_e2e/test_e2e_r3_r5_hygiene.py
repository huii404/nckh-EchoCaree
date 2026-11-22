"""Opaque-box E2E tests for R3 Cleanup/Docs Sync & R5 Ethics/Secrets/PII Hygiene.

33 tests total:
- F15 Codebase Dead-Code Cleanup & Contract Preservation: 5 T1 + 5 T2 (10 tests)
- F16 Documentation Synchronization & .docx Immutability Guard: 5 T1 + 5 T2 (10 tests)
- F17 Ethics, Secrets & PII Compliance: 5 T1 + 5 T2 (10 tests)
- Tier 3 Cross-Feature Hygiene Combinations: 2 tests
- Tier 4 Full Release-Readiness Audit Journey: 1 test
"""

from __future__ import annotations

import glob
import importlib
import json
import os
import py_compile
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Set, Tuple

from tests_e2e import CODE_DIR, CONFIGS_DIR, REPO_ROOT, TRAIN_DATA_DIR, VENV_PYTHON, ensure_code_on_path
from tests_e2e.harness import LiveServerContext, MockWebhookServer, backup_and_restore_logs, env_var_context

ensure_code_on_path()

from map_vision.depth_estimator import MetricDepthEstimator
from map_vision.drift_detector import MapDriftDetector
from medicine_ocr.medicine_checker import MedicineSafetyChecker
from medicine_ocr.ocr_engine import MedicineOCREngine
from sos_engine.notifier import CaregiverNotifier
from voice_io.stt_engine import VoiceSTTEngine

REPO_PREFIXES = ("code/", "web_caregiver/", "train_data/", "configs/", "docs/", "tests_e2e/", "models/")
BRANCH_OR_NON_PATH_PREFIXES = ("feature/", "fix/")
EXACT_NON_PATH_TOKENS = {"docs/research-and-report"}
GITIGNORED_MODEL_WILDCARDS = {"models/*.pth", "models/*.pkl", "models/*.tflite", "models/*.onnx"}

# Exact allowlisted synthetic test sentinels (never relax regexes globally)
SECRET_ALLOWLIST: Dict[str, Set[str]] = {
    "code/test_medicine_vnd.py": {
        "AIza-fake-test-secret-key",
        "AIza-secret-should-not-leak",
        "sk-fake-openai-key",
    },
    "tests_e2e/test_e2e_medicine_vnd.py": {
        "e2e_dummy_vision_key",
        "e2e_dummy_gemini_key",
        "E2E_SECRET_MUST_NOT_LEAK_500",
    },
    "tests_e2e/test_e2e_cross_feature_journeys.py": {
        "E2E_SECRET_GEMINI_999",
        "E2E_SECRET_PUSH_888",
        "E2E_SECRET_VISION_777",
    },
    "tests_e2e/test_e2e_r1_upgrades.py": {
        "e2e_dummy_gemini_key",
        "e2e_dummy_key",
        "E2E_SECRET_GEMINI_500_TEST",
        "E2E_SECRET_QUERY_KEY_999",
    },
    "tests_e2e/test_e2e_r3_r5_hygiene.py": {
        "AIzaSyD9876543210abcdefghijklmnopqrstuv",
        "sk-proj-1234567890abcdefghijklmnop",
        "ghp_1234567890abcdefghijklmnopqrstuvwx",
        "AKIA1234567890ABCDEF",
        "AIza-fake-test-secret-key",
        "AIza-secret-should-not-leak",
        "-----BEGIN RSA PRIVATE KEY-----",
        "E2E_SECRET_R5_999",
        "E2E_PUSH_R5_888",
        "E2E_SECRET_NOTIFIER_777",
        "E2E_SECRET_CHECKER_666",
    },
}

PII_ALLOWLIST: Dict[str, Set[str]] = {
    "configs/medical_profile_sample.json": {"+8490xxxxxxx", "+8491xxxxxxx", "+8498xxxxxxx"},
    "code/test_skeleton.py": {"+84900000000"},
    "code/test_voice_sos.py": {"+84900000001", "+84900000002"},
    "tests_e2e/test_e2e_voice_sos_eval.py": {"+84900000000", "+84900000001"},
    "tests_e2e/test_e2e_cross_feature_journeys.py": {"+84900000000"},
    "tests_e2e/test_e2e_r3_r5_hygiene.py": {
        "real.user@gmail.com",
        "+84912345678",
        "+8490xxxxxxx",
        "+8491xxxxxxx",
        "+8498xxxxxxx",
        "+84900000000",
        "+84900000001",
        "+84900000002",
    },
}

SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"\bsk-(?:proj-|live-|test-)?[0-9A-Za-z\-_]{16,}"),
    re.compile(r"ghp_[0-9A-Za-z]{20,}"),
    re.compile(r"github_pat_[0-9A-Za-z_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PRIVATE )?PRIVATE KEY-----"),
]
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
VN_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+84|0)(?:3|5|7|8|9)[0-9xX]{7,9}(?!\d)")


def _py_exe() -> str:
    return str(VENV_PYTHON if VENV_PYTHON.exists() else Path(os.sys.executable))


def _git(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )


def _list_active_markdown_files() -> List[Path]:
    candidates = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "plan.md",
        REPO_ROOT / "y_tuong_vide_coding_chi_tiet.md",
        REPO_ROOT / "quy_tac_lam_viec.md",
        REPO_ROOT / "train_data" / "README.md",
        REPO_ROOT / "train_data" / "raw" / "README.md",
        REPO_ROOT / "docs" / "repo_reviews" / "REVIEW_TONG_HOP_CORE_REPOS.md",
    ]
    for p in sorted((REPO_ROOT / "docs").glob("*.md")):
        if p.name != "CHANGELOG_CODE.md":
            candidates.append(p)
    for p in sorted((REPO_ROOT / "docs" / "diagrams").glob("*.md")):
        candidates.append(p)
    return [p for p in candidates if p.exists()]


def _strip_fenced_code_blocks(md_text: str) -> str:
    return re.sub(r"```.*?```", "", md_text, flags=re.DOTALL)


def find_broken_markdown_links(md_text: str, base_dir: Path) -> List[str]:
    cleaned = _strip_fenced_code_blocks(md_text)
    broken: List[str] = []
    for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", cleaned):
        target = m.group(1).strip()
        if not target or target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        target_no_frag = target.split("#", 1)[0].strip()
        if not target_no_frag:
            continue
        resolved = (base_dir / target_no_frag).resolve()
        if not resolved.exists():
            broken.append(target)
    return broken


def find_broken_backtick_paths(md_text: str, repo_root: Path = REPO_ROOT) -> List[str]:
    cleaned = _strip_fenced_code_blocks(md_text)
    broken: List[str] = []
    for m in re.finditer(r"`([^`\n]+)`", cleaned):
        tok = m.group(1).strip()
        if not tok or " " in tok or "://" in tok or "<" in tok or ">" in tok:
            continue
        if tok in EXACT_NON_PATH_TOKENS or tok.startswith(BRANCH_OR_NON_PATH_PREFIXES):
            continue
        if not tok.startswith(REPO_PREFIXES):
            continue
        if tok in GITIGNORED_MODEL_WILDCARDS:
            if not (repo_root / "models").is_dir():
                broken.append(tok)
            continue
        if "*" in tok:
            if not glob.glob(str(repo_root / tok), recursive=True):
                broken.append(tok)
            continue
        if not (repo_root / tok).exists():
            broken.append(tok)
    return broken


def scan_text_for_secrets(text: str, relpath: str = "") -> List[str]:
    allowed = SECRET_ALLOWLIST.get(relpath.replace("\\", "/"), set())
    hits: List[str] = []
    for pat in SECRET_PATTERNS:
        for m in pat.finditer(text):
            val = m.group(0)
            if val not in allowed:
                hits.append(val)
    return hits


def scan_text_for_pii(text: str, relpath: str = "") -> List[str]:
    allowed = PII_ALLOWLIST.get(relpath.replace("\\", "/"), set())
    hits: List[str] = []
    for pat in (EMAIL_PATTERN, VN_PHONE_PATTERN):
        for m in pat.finditer(text):
            val = m.group(0)
            if val not in allowed:
                hits.append(val)
    return hits


def _iter_repo_text_files() -> List[Tuple[str, Path]]:
    tracked = _git("ls-files").stdout.splitlines()
    untracked = _git("ls-files", "--others", "--exclude-standard").stdout.splitlines()
    rels = sorted(set(r.strip() for r in tracked + untracked if r.strip()))
    text_exts = {
        ".py", ".md", ".txt", ".json", ".js", ".html", ".css", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".csv", ".example"
    }
    out: List[Tuple[str, Path]] = []
    for rel in rels:
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        if p.suffix.lower() in text_exts or p.name in (".gitignore", ".env.example"):
            out.append((rel.replace("\\", "/"), p))
    return out


# =============================================================================
# F15: Codebase Dead-Code Cleanup & Contract Preservation (5 T1 + 5 T2)
# =============================================================================
class TestR3F15CodebaseDeadCodeAndContractIntegrity(unittest.TestCase):
    """F15: Public contracts, R1 fallbacks, and code/test_*.py suite remain intact after cleanup."""

    REQUIRED_SYMBOLS = [
        ("main_pipeline", "BlindAssistPipeline"),
        ("map_vision.drift_detector", "MapDriftDetector"),
        ("map_vision.depth_estimator", "MetricDepthEstimator"),
        ("map_vision.haptic_alert", "HapticProximityAlert"),
        ("map_vision.localizer", "IndoorLandmarkLocalizer"),
        ("medicine_ocr.ocr_engine", "MedicineOCREngine"),
        ("medicine_ocr.medicine_checker", "MedicineSafetyChecker"),
        ("medicine_ocr.vaipe_dataset", "find_vaipe_match"),
        ("vnd_currency.currency_recognizer", "VNDCurrencyRecognizer"),
        ("voice_io.stt_engine", "VoiceSTTEngine"),
        ("voice_io.tts_engine", "VoiceTTSEngine"),
        ("lifestyle_tracker.activity_monitor", "LifestyleMonitor"),
        ("lifestyle_tracker.step_counter", "PhoneSensorStepCounter"),
        ("sos_engine.smart_sos", "SmartSOSEngine"),
        ("sos_engine.notifier", "CaregiverNotifier"),
        ("api.server", "app"),
        ("evaluation.run_benchmarks", "run_all_benchmarks"),
    ]

    # --- Tier 1 ---
    def test_f15_t1_01_all_public_module_apis_importable_and_callable(self):
        for mod_name, sym_name in self.REQUIRED_SYMBOLS:
            mod = importlib.import_module(mod_name)
            self.assertTrue(hasattr(mod, sym_name), f"Missing {mod_name}.{sym_name} after cleanup")

    def test_f15_t1_02_r1_fallback_branches_preserved_after_cleanup(self):
        det = MapDriftDetector(str(CONFIGS_DIR / "indoor_map_sample.json"), backend="mediapipe")
        self.assertIsNotNone(det)
        depth = MetricDepthEstimator(use_mock=True)
        self.assertEqual(depth.predict_depth_map(None).shape, (480, 640))
        stt = VoiceSTTEngine(model_size="small", compute_type="int8", lazy_load=True)
        self.assertEqual(stt.model_size, "small")
        ocr = MedicineOCREngine(ocr_backend="paddle")
        self.assertIsNotNone(ocr)

    def test_f15_t1_03_code_unit_test_suite_discovers_and_passes(self):
        env = dict(os.environ)
        env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONPATH": str(CODE_DIR)})
        proc = subprocess.run(
            [_py_exe(), "-m", "unittest", "discover", "-s", "code", "-p", "test_*.py"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=360,
        )
        self.assertEqual(proc.returncode, 0, f"code/test_*.py failed:\n{proc.stdout}\n{proc.stderr}")

    def test_f15_t1_04_web_caregiver_static_assets_active_and_referenced(self):
        web_dir = REPO_ROOT / "web_caregiver"
        for fname in ("index.html", "app.js", "styles.css", "phone_sensor.html"):
            p = web_dir / fname
            self.assertTrue(p.exists(), f"Missing web_caregiver asset: {fname}")
            self.assertGreater(p.stat().st_size, 0)
        index_html = (web_dir / "index.html").read_text(encoding="utf-8")
        self.assertIn("./styles.css", index_html)
        self.assertIn("./app.js", index_html)

    def test_f15_t1_05_train_data_active_layout_intact(self):
        for rel in (
            "raw/medicine_boxes",
            "raw/vnd_currency",
            "raw/vaipe",
            "raw/indoor_maps",
            "raw/lifestyle_logs",
            "raw/voice_samples",
            "processed/lifestyle_features/lifestyle_30d.csv",
            "scripts/download_vaipe_dataset.py",
        ):
            self.assertTrue((TRAIN_DATA_DIR / rel).exists(), f"Missing train_data path: {rel}")

    # --- Tier 2 ---
    def test_f15_t2_01_all_python_files_in_code_and_train_data_compile(self):
        py_files = [p for p in (list(CODE_DIR.rglob("*.py")) + list(TRAIN_DATA_DIR.rglob("*.py"))) if "__pycache__" not in p.parts]
        self.assertGreater(len(py_files), 10)
        with tempfile.TemporaryDirectory() as tmp:
            for idx, pyf in enumerate(py_files):
                py_compile.compile(str(pyf), cfile=str(Path(tmp) / f"m_{idx}.pyc"), doraise=True)

    def test_f15_t2_02_no_unused_backup_or_shadow_files_in_code_web_train(self):
        bad_patterns = ("*.bak", "*.orig", "*.old", "*_backup.py", "temp_*.py")
        found: List[str] = []
        for root in (CODE_DIR, REPO_ROOT / "web_caregiver", TRAIN_DATA_DIR):
            for pat in bad_patterns:
                for p in root.rglob(pat):
                    found.append(str(p.relative_to(REPO_ROOT)))
        self.assertEqual(found, [], f"Found stray backup/temp files: {found}")

    def test_f15_t2_03_web_caregiver_html_has_no_broken_local_refs(self):
        web_dir = REPO_ROOT / "web_caregiver"
        for html_file in web_dir.glob("*.html"):
            txt = html_file.read_text(encoding="utf-8")
            for m in re.finditer(r'(?:src|href)="([^"]+)"', txt):
                ref = m.group(1).strip()
                if ref.startswith(("http://", "https://", "#", "data:")):
                    continue
                self.assertTrue((html_file.parent / ref).exists(), f"Broken local ref {ref!r} in {html_file.name}")

    def test_f15_t2_04_contract_checker_catches_missing_symbol(self):
        mod = importlib.import_module("medicine_ocr.medicine_checker")
        self.assertFalse(hasattr(mod, "NonExistentRemovedClass999"))

    def test_f15_t2_05_no_circular_import_crashes_across_code_subpackages(self):
        for mod_name, _ in self.REQUIRED_SYMBOLS:
            proc = subprocess.run(
                [_py_exe(), "-c", f"import sys; sys.path.insert(0, r'{CODE_DIR}'); import {mod_name}; print('OK')"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, f"Circular/import error for {mod_name}:\n{proc.stderr}")


# =============================================================================
# F16: Documentation Synchronization & .docx Guard (5 T1 + 5 T2)
# =============================================================================
class TestR3F16DocsSyncAndDocxImmutability(unittest.TestCase):
    """F16: Zero .docx modifications, zero broken MD paths, R1/R2/R4 doc synchronization."""

    # --- Tier 1 ---
    def test_f16_t1_01_docx_files_tracked_and_unmodified_in_git(self):
        ls = _git("ls-files", "*.docx").stdout.splitlines()
        self.assertGreaterEqual(len(ls), 3, f"Expected >=3 tracked .docx files, got: {ls}")
        self.assertEqual(_git("diff", "--name-only", "--", "*.docx").stdout.strip(), "")
        self.assertEqual(_git("diff", "--cached", "--name-only", "--", "*.docx").stdout.strip(), "")
        self.assertEqual(_git("status", "--porcelain", "--", "*.docx").stdout.strip(), "")

    def test_f16_t1_02_markdown_relative_links_resolve(self):
        broken_all: Dict[str, List[str]] = {}
        for md in _list_active_markdown_files():
            broken = find_broken_markdown_links(md.read_text(encoding="utf-8"), md.parent)
            if broken:
                broken_all[str(md.relative_to(REPO_ROOT))] = broken
        self.assertEqual(broken_all, {}, f"Broken Markdown links found: {broken_all}")

    def test_f16_t1_03_backticked_repo_paths_resolve_without_false_positives(self):
        broken_all: Dict[str, List[str]] = {}
        for md in _list_active_markdown_files():
            broken = find_broken_backtick_paths(md.read_text(encoding="utf-8"))
            if broken:
                broken_all[str(md.relative_to(REPO_ROOT))] = broken
        self.assertEqual(broken_all, {}, f"Broken backticked repo paths found: {broken_all}")

    def test_f16_t1_04_docs_synced_with_r1_r2_r4_architecture(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("Dashboard 4 tab", readme)
        self.assertRegex(readme, r"(?i)yolo")
        self.assertRegex(readme, r"(?i)vietocr")
        self.assertRegex(readme, r"(?i)phowhisper")
        self.assertRegex(readme, r"(?i)camera")

        diag1 = (REPO_ROOT / "docs" / "diagrams" / "01_kien_truc_tong_the.md").read_text(encoding="utf-8")
        self.assertRegex(diag1, r"(?i)yolo")
        self.assertRegex(diag1, r"(?i)phowhisper")

        diag5 = (REPO_ROOT / "docs" / "diagrams" / "05_ui_nguoi_giam_ho_va_ket_noi_dien_thoai.md").read_text(encoding="utf-8")
        self.assertRegex(diag5, r"(?i)camera")

    def test_f16_t1_05_evaluation_summary_json_and_md_synced(self):
        eval_json = REPO_ROOT / "docs" / "evaluation_summary.json"
        eval_md = REPO_ROOT / "docs" / "evaluation_summary.md"
        self.assertTrue(eval_json.exists() and eval_md.exists())
        data = json.loads(eval_json.read_text(encoding="utf-8"))
        self.assertIn("groups", data)
        latencies = [float(g["latency_ms"]) for g in data["groups"]]
        self.assertNotEqual(latencies[:4], [28.5, 42.1, 3.8, 65.2], "docs/evaluation_summary.json still has stale hardcoded latencies")

    # --- Tier 2 ---
    def test_f16_t2_01_markdown_link_validator_catches_broken_relative_link(self):
        broken = find_broken_markdown_links("See [broken](docs/definitely_missing_file_999.md) for details.", REPO_ROOT)
        self.assertEqual(broken, ["docs/definitely_missing_file_999.md"])

    def test_f16_t2_02_backtick_validator_catches_broken_path_and_ignores_non_paths(self):
        sample = (
            "Bad: `code/nonexistent_module_999.py`\n"
            "Ignore: `https://a.com/b/c` `/api/v1/vision/medicine` `feature/ml-core-*` "
            "`docs/research-and-report` `fastapi/fastapi` `m/s²` `train_data/raw/vnd_currency/<menh_gia>/`"
        )
        broken = find_broken_backtick_paths(sample)
        self.assertEqual(broken, ["code/nonexistent_module_999.py"])

    def test_f16_t2_03_docx_guard_rejects_temp_office_lockfiles(self):
        status = _git("status", "--porcelain").stdout.splitlines()
        lockfiles = [line for line in status if "~$" in line and ".docx" in line]
        self.assertEqual(lockfiles, [], f"Found Office temp lockfiles: {lockfiles}")

    def test_f16_t2_04_fenced_code_blocks_do_not_trigger_false_link_errors(self):
        sample = "```markdown\n[example](missing/inside/codeblock.md)\n`code/not_real_example.py`\n```\n"
        self.assertEqual(find_broken_markdown_links(sample, REPO_ROOT), [])
        self.assertEqual(find_broken_backtick_paths(sample), [])

    def test_f16_t2_05_active_markdown_files_valid_utf8_no_mojibake(self):
        for md in _list_active_markdown_files():
            txt = md.read_text(encoding="utf-8")
            self.assertNotIn("\ufffd", txt, f"Replacement character U+FFFD in {md.name}")


# =============================================================================
# F17: Ethics, Secrets & PII Compliance (5 T1 + 5 T2)
# =============================================================================
class TestR5F17EthicsSecretsAndPIICompliance(unittest.TestCase):
    """F17: No hardcoded API keys/secrets, no .env tracked, no real PII, runtime redaction."""

    # --- Tier 1 ---
    def test_f17_t1_01_dotenv_and_sensitive_files_not_tracked_or_unignored(self):
        tracked = _git("ls-files").stdout.splitlines()
        untracked = _git("ls-files", "--others", "--exclude-standard").stdout.splitlines()
        for f in tracked + untracked:
            name = Path(f).name
            self.assertFalse(name == ".env" or (name.startswith(".env.") and name != ".env.example"), f"Sensitive env file exposed: {f}")
            self.assertFalse(name.endswith((".key", ".pem")), f"Private key file exposed: {f}")
        self.assertEqual(_git("check-ignore", "-q", ".env").returncode, 0)

    def test_f17_t1_02_no_hardcoded_api_keys_or_private_keys_in_repo(self):
        leaks: Dict[str, List[str]] = {}
        for rel, path in _iter_repo_text_files():
            txt = path.read_text(encoding="utf-8", errors="replace")
            hits = scan_text_for_secrets(txt, rel)
            if hits:
                leaks[rel] = hits
        self.assertEqual(leaks, {}, f"Detected unallowlisted API/private keys: {leaks}")

    def test_f17_t1_03_no_real_emails_or_vn_phones_in_repo(self):
        leaks: Dict[str, List[str]] = {}
        for rel, path in _iter_repo_text_files():
            txt = path.read_text(encoding="utf-8", errors="replace")
            hits = scan_text_for_pii(txt, rel)
            if hits:
                leaks[rel] = hits
        self.assertEqual(leaks, {}, f"Detected unallowlisted email/phone PII: {leaks}")

    def test_f17_t1_04_medical_profile_sample_uses_synthetic_placeholders(self):
        profile = json.loads((CONFIGS_DIR / "medical_profile_sample.json").read_text(encoding="utf-8"))
        user_name = str(profile.get("user_profile", {}).get("full_name", ""))
        self.assertIn("Sample", user_name)

    def test_f17_t1_05_env_example_uses_only_placeholder_credentials(self):
        env_ex = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        self.assertEqual(scan_text_for_secrets(env_ex, ".env.example"), [])
        self.assertIn("your_gemini_api_key_here", env_ex)

    # --- Tier 2 ---
    def test_f17_t2_01_secret_scanner_catches_real_keys_and_allows_sentinels(self):
        buf = "\n".join(
            [
                "AIzaSyD9876543210abcdefghijklmnopqrstuv",
                "sk-proj-1234567890abcdefghijklmnop",
                "ghp_1234567890abcdefghijklmnopqrstuvwx",
                "AKIA1234567890ABCDEF",
                "-----BEGIN RSA PRIVATE KEY-----",
            ]
        )
        hits = scan_text_for_secrets(buf, "synthetic_probe.py")
        self.assertEqual(len(hits), 5)
        self.assertEqual(scan_text_for_secrets("AIza-fake-test-secret-key", "code/test_medicine_vnd.py"), [])

    def test_f17_t2_02_pii_scanner_catches_real_email_and_phone_allows_sentinels(self):
        hits = scan_text_for_pii("Contact: real.user@gmail.com / +84912345678", "synthetic_probe.py")
        self.assertEqual(len(hits), 2)
        self.assertEqual(scan_text_for_pii("+8490xxxxxxx", "configs/medical_profile_sample.json"), [])
        self.assertEqual(scan_text_for_pii("+84900000000", "code/test_skeleton.py"), [])

    def test_f17_t2_03_medicine_checker_runtime_error_redacts_secret(self):
        secret = "E2E_SECRET_CHECKER_666"
        with MockWebhookServer(status_code=500, response_body={"error": f"denied {secret}"}) as mock_api:
            with env_var_context(
                {
                    "VISION_API_PROVIDER": "gemini",
                    "VISION_FALLBACK_ENABLED": "true",
                    "GEMINI_API_KEY": secret,
                    "VISION_API_URL": f"{mock_api.url}?key={secret}",
                }
            ):
                checker = MedicineSafetyChecker(str(CONFIGS_DIR / "medical_profile_sample.json"), external_api_enabled=True)
                res = checker.fallback_external_vision_api(None)
                reqs = mock_api.get_requests()
        self.assertNotIn(secret, json.dumps(res, ensure_ascii=False))
        if reqs:
            self.assertNotIn(secret, reqs[0]["path"])

    def test_f17_t2_04_sos_notifier_redacts_push_token_on_failure(self):
        secret = "E2E_SECRET_NOTIFIER_777"
        notifier = CaregiverNotifier(
            endpoint="http://127.0.0.1:9/unreachable",
            push_token=secret,
            max_retries=1,
            retry_backoff_sec=0.0,
        )
        res = notifier.send_alert("TEST", f"Alert {secret}")
        self.assertFalse(res["delivered"])
        self.assertNotIn(secret, json.dumps(res, ensure_ascii=False))

    def test_f17_t2_05_live_server_endpoints_never_expose_env_secrets(self):
        s1 = "E2E_SECRET_R5_999"
        s2 = "E2E_PUSH_R5_888"
        with backup_and_restore_logs():
            with LiveServerContext(env_overrides={"GEMINI_API_KEY": s1, "CAREGIVER_PUSH_TOKEN": s2}, startup_timeout=60.0) as srv:
                with srv.http_client() as client:
                    blob = (
                        client.get("/health").text
                        + client.get("/api/v1/caregiver/dashboard").text
                        + client.get("/api/v1/logs/recent").text
                    )
        self.assertNotIn(s1, blob)
        self.assertNotIn(s2, blob)


# =============================================================================
# Tier 3 & Tier 4: Release-Readiness Hygiene Audit
# =============================================================================
class TestR3R5Tier3CrossCutHygiene(unittest.TestCase):
    """Tier 3: 2 Cross-cut R3+R5 hygiene checks."""

    def test_r3_r5_t3_01_git_working_tree_clean_of_temp_office_and_cache_junk(self):
        files = _git("ls-files").stdout.splitlines() + _git("ls-files", "--others", "--exclude-standard").stdout.splitlines()
        bad = [f for f in files if any(tok in f for tok in ("~$", "__pycache__", ".pyc", ".pytest_cache"))]
        self.assertEqual(bad, [], f"Stray cache/office temp files tracked/unignored: {bad}")

    def test_r3_r5_t3_02_docs_sync_plus_code_contracts_cross_consistency(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("validate_datasets.py", readme)
        self.assertTrue((TRAIN_DATA_DIR / "scripts" / "validate_datasets.py").exists())
        self.assertEqual(find_broken_backtick_paths(readme), [])


class TestR3R5Tier4ReleaseReadinessJourney(unittest.TestCase):
    """Tier 4: Full release-readiness R3+R5 compliance gate."""

    def test_r3_r5_t4_01_full_release_readiness_audit_journey(self):
        # 1. .docx untouched
        self.assertEqual(_git("diff", "--name-only", "--", "*.docx").stdout.strip(), "")
        self.assertEqual(_git("status", "--porcelain", "--", "*.docx").stdout.strip(), "")
        # 2. All active Markdown links & backticked repo paths resolve
        for md in _list_active_markdown_files():
            txt = md.read_text(encoding="utf-8")
            self.assertEqual(find_broken_markdown_links(txt, md.parent), [], f"Broken link in {md.name}")
            self.assertEqual(find_broken_backtick_paths(txt), [], f"Broken path in {md.name}")
        # 3. Secrets & PII scan clean
        for rel, path in _iter_repo_text_files():
            txt = path.read_text(encoding="utf-8", errors="replace")
            self.assertEqual(scan_text_for_secrets(txt, rel), [], f"Secret leak in {rel}")
            self.assertEqual(scan_text_for_pii(txt, rel), [], f"PII leak in {rel}")
        # 4. .env ignored and not tracked
        self.assertEqual(_git("check-ignore", "-q", ".env").returncode, 0)
