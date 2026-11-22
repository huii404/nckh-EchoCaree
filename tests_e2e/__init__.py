"""Opaque-box E2E test suite package for nckh-EchoCaree (Tiers 1–4)."""

import sys
from pathlib import Path

TESTS_E2E_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_E2E_DIR.parent
CODE_DIR = REPO_ROOT / "code"
CONFIGS_DIR = REPO_ROOT / "configs"
MODELS_DIR = REPO_ROOT / "models"
TRAIN_DATA_DIR = REPO_ROOT / "train_data"
LOGS_DIR = TRAIN_DATA_DIR / "raw" / "lifestyle_logs"
VENV_PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"


def ensure_code_on_path() -> Path:
    """Insert repository `code/` directory onto `sys.path` once."""
    code_str = str(CODE_DIR)
    if code_str not in sys.path:
        sys.path.insert(0, code_str)
    return CODE_DIR
