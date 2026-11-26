"""
Opaque-box 4-Tier E2E Acceptance Suite for EchoCare (`nckh-EchoCaree`).

Verifies all project requirements and safety invariants offline, deterministically,
with zero hardware/network/GPU dependencies and zero writes to
`train_data/raw/lifestyle_logs/` or `ra_soat_project.txt`:

- Tier 1 (`TestTier1FeatureAndIntegrity`):
  `ra_soat_project.txt` baseline lock (6022 B, SHA-256, 23 rows / 25 core files),
  full Python AST + bytecode compilation (`code/`, `tests/`, `train_data/scripts/`),
  and isolated FastAPI `TestClient` smoke (`/health`, `/`, `/phone`) with zero disk leak.
- Tier 2 (`TestTier2BoundaryAndCornerCases`):
  Offline subprocess import & execution safety of existing `tests/*.py` with
  non-loopback socket/HTTP/URL blocking (`sitecustomize.py`), `web_caregiver/`
  HTML tag balance & ID wiring (including 29/29 `phone_client.html` bijection and
  `#hudMetaTag` absence), token-state JS delimiter/regex balance (+ `node --check`),
  and sensor/2-phase fall boundaries.
- Tier 3 (`TestTier3CrossFeatureFlowsAndContracts`):
  Cross-feature `/ws/sensors` -> `SmartSOS` -> `AlertRouter` -> ack/escalate/cancel
  flow (plus `IsolatedServerSession` SOS state-preservation check), medicine safety
  & mocked VND currency cache flow, GPS location & medical nearby lookup flow,
  unconditional `ra_soat_project.txt` + audit-doc presence check, dynamic M1-M3
  contract runner, and strict `ECHOCARE_STRICT_E2E=1` M4 completeness gate.
- Tier 4 (`TestTier4RealWorldBlindUserSession`):
  Full simulated blind-user daily & emergency session combining `FastAPI TestClient`,
  `BlindAssistPipeline`, and `UnifiedVisionEngine(load_models=False)`.
"""

from __future__ import annotations

import ast
import atexit
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack, nullcontext
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = REPO_ROOT / "code"
TESTS_DIR = REPO_ROOT / "tests"
SCRIPTS_DIR = REPO_ROOT / "train_data" / "scripts"
WEB_DIR = REPO_ROOT / "web_caregiver"
LIFESTYLE_LOGS_DIR = REPO_ROOT / "train_data" / "raw" / "lifestyle_logs"
RA_SOAT_PATH = REPO_ROOT / "ra_soat_project.txt"

RA_SOAT_EXPECTED_SIZE = 6022
RA_SOAT_EXPECTED_SHA256 = "7AB8E1A7A0F42B56FCA911E4B9FE9CDAD0CD6E3BD1580D08FF11EC663AE8E092"

EXPECTED_M1_M3_FILES: Tuple[str, ...] = (
    "test_bugs_api_geo_cpp.py",
    "bench_api_geo_cpp.py",
    "test_bugs_sos_voice_currency.py",
    "test_bugs_lifestyle_eval.py",
    "bench_voice_currency_lifestyle.py",
    "test_bugs_vision_map_ocr_ui.py",
    "bench_vision_depth_ocr.py",
)

SENSITIVE_API_ENV_VARS: Tuple[str, ...] = (
    "VISION_FALLBACK_ENABLED",
    "VISION_API_PROVIDER",
    "VISION_API_URL",
    "VISION_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_MODEL",
    "CAREGIVER_WEBHOOK_URL",
    "CAREGIVER_PUSH_TOKEN",
    "SOS_VERIFY_TIMEOUT_SEC",
)

_UNITTEST_FOOTER_RE = re.compile(
    r"(?im)^[ \t]*Ran\s+\d+\s+tests?\s+in\s+[\d.]+s[ \t]*\r?$"
)
_BENCH_METRIC_RE = re.compile(
    r"(?<![a-z0-9_.])\d+(?:\.\d+)?\s*(?:ms|s|us|µs|ns|kb|mb|gb|bytes|fps|ops/s|x|%)(?![a-z0-9_])"
)
_GET_ELEMENT_BY_ID_RE = re.compile(r"""document\.getElementById\(\s*(['"])([^'"]+)\1\s*\)""")

_IMPORT_TEMP_DIR: Optional[tempfile.TemporaryDirectory] = None


def _cleanup_import_tempdir() -> None:
    global _IMPORT_TEMP_DIR
    if _IMPORT_TEMP_DIR is not None:
        try:
            _IMPORT_TEMP_DIR.cleanup()
        except OSError:
            pass
        _IMPORT_TEMP_DIR = None


atexit.register(_cleanup_import_tempdir)


def snapshot_lifestyle_logs(logs_dir: Path = LIFESTYLE_LOGS_DIR) -> Dict[str, Tuple[int, int, str]]:
    """Capture `(size, st_mtime_ns, sha256)` for every file under `lifestyle_logs`."""
    snap: Dict[str, Tuple[int, int, str]] = {}
    if not logs_dir.exists():
        return snap
    for path in sorted(logs_dir.rglob("*")):
        if path.is_file():
            st = path.stat()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            rel = path.relative_to(logs_dir).as_posix()
            snap[rel] = (st.st_size, st.st_mtime_ns, digest)
    return snap


def get_ra_soat_core_files(repo_root: Path = REPO_ROOT) -> List[Path]:
    """Verify `ra_soat_project.txt` baseline lock and return the 25 core file paths."""
    ra_path = repo_root / "ra_soat_project.txt"
    if not ra_path.is_file():
        raise AssertionError(f"Missing baseline file: {ra_path}")

    raw_bytes = ra_path.read_bytes()
    if len(raw_bytes) != RA_SOAT_EXPECTED_SIZE:
        raise AssertionError(
            f"ra_soat_project.txt size changed: expected {RA_SOAT_EXPECTED_SIZE}, got {len(raw_bytes)}"
        )

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest().upper()
    if sha256_hex != RA_SOAT_EXPECTED_SHA256:
        raise AssertionError(
            f"ra_soat_project.txt SHA-256 mismatch: expected {RA_SOAT_EXPECTED_SHA256}, got {sha256_hex}"
        )

    lines = raw_bytes.decode("utf-8").splitlines()
    rows: List[Tuple[int, str]] = []
    for line in lines:
        m = re.match(r"^\s*(\d+)\s*\|\s*([^|]+?)\s*\|", line)
        if m:
            rows.append((int(m.group(1)), m.group(2).strip()))

    if len(rows) != 23:
        raise AssertionError(f"Expected 23 rows in ra_soat_project.txt table, got {len(rows)}")
    expected_indices = list(range(1, 24))
    actual_indices = [idx for idx, _ in rows]
    if actual_indices != expected_indices:
        raise AssertionError(f"Row indices mismatch: {actual_indices} != {expected_indices}")

    core_files: List[Path] = []
    for _, cell in rows:
        parts = [p.strip() for p in cell.split("&") if p.strip()]
        if not parts:
            raise AssertionError(f"Empty file cell in ra_soat_project.txt: {cell!r}")
        first_dir = Path(parts[0]).parent
        for idx, part in enumerate(parts):
            rel_path = Path(part) if (idx == 0 or "/" in part or "\\" in part) else (first_dir / part)
            core_files.append(rel_path)

    if len(core_files) != 25:
        raise AssertionError(f"Expected 25 core file paths across 23 rows, got {len(core_files)}: {core_files}")

    for rel in core_files:
        full_path = repo_root / rel
        if not full_path.is_file():
            raise AssertionError(f"Core file listed in ra_soat_project.txt missing on disk: {rel.as_posix()}")

    return core_files


def _import_server_isolated():
    """Import `api.server` once with temp-dir DB/log redirection, offline env, and no heavy ML weights."""
    global _IMPORT_TEMP_DIR

    if str(CODE_DIR) not in sys.path:
        sys.path.insert(0, str(CODE_DIR))

    if "api.server" in sys.modules:
        return sys.modules["api.server"]

    if _IMPORT_TEMP_DIR is None:
        _IMPORT_TEMP_DIR = tempfile.TemporaryDirectory(prefix="echocaree_e2e_import_")
    tmp_root = Path(_IMPORT_TEMP_DIR.name)

    keys_to_restore = set(SENSITIVE_API_ENV_VARS) | {
        "VISION_FALLBACK_ENABLED",
        "HF_HUB_OFFLINE",
        "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK",
    }
    saved_env: Dict[str, Optional[str]] = {k: os.environ.get(k) for k in keys_to_restore}

    for k in SENSITIVE_API_ENV_VARS:
        os.environ.pop(k, None)
    os.environ["VISION_FALLBACK_ENABLED"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

    try:
        import api.auth_db as auth_db_mod
        import api.event_logger as event_logger_mod
        import api.geo_search as geo_search_mod
        import context_brain.unified_vision_engine as uve_mod
        import lifestyle_tracker.activity_monitor as activity_monitor_mod
        import map_vision.drift_detector as drift_detector_mod

        orig_logger_init = event_logger_mod.DemoEventLogger.__init__
        orig_auth_init = auth_db_mod.AuthDatabase.__init__

        def _redirected_logger_init(self_obj, log_dir=None, *args, **kwargs):
            return orig_logger_init(self_obj, log_dir=tmp_root / "lifestyle_logs", *args, **kwargs)

        def _redirected_auth_init(self_obj, db_path=None, default_profile_path=None, *args, **kwargs):
            return orig_auth_init(
                self_obj,
                db_path=tmp_root / "echocaree.db",
                default_profile_path=default_profile_path,
                *args,
                **kwargs,
            )

        with ExitStack() as stack:
            try:
                import dotenv  # type: ignore
            except ImportError:
                dotenv = None
            if dotenv is not None and hasattr(dotenv, "load_dotenv"):
                stack.enter_context(patch.object(dotenv, "load_dotenv", return_value=False))

            stack.enter_context(patch.object(event_logger_mod.DemoEventLogger, "__init__", _redirected_logger_init))
            stack.enter_context(patch.object(auth_db_mod.AuthDatabase, "__init__", _redirected_auth_init))
            stack.enter_context(
                patch.object(geo_search_mod, "DEFAULT_MEDICAL_DB_PATH", tmp_root / "vietnam_medical_places.sqlite")
            )
            stack.enter_context(patch.object(drift_detector_mod.MapDriftDetector, "_init_detector", return_value=None))
            stack.enter_context(patch.object(uve_mod.UnifiedVisionEngine, "_init_yolo_model", return_value=None))
            stack.enter_context(patch.object(uve_mod.UnifiedVisionEngine, "_init_currency_model", return_value=None))
            stack.enter_context(patch.object(uve_mod.UnifiedVisionEngine, "_init_medicine_model", return_value=None))
            stack.enter_context(patch.object(activity_monitor_mod.LifestyleMonitor, "load_pyod_model", return_value=False))

            import api.server as srv  # noqa: WPS433

            return srv
    finally:
        for k, prev in saved_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


class IsolatedServerSession:
    """Context manager providing a fresh temp-dir `api.server` + `TestClient` with full state restoration."""

    def __init__(self) -> None:
        self._temp_dir_obj: Optional[tempfile.TemporaryDirectory] = None
        self.temp_dir: Optional[Path] = None
        self.srv: Any = None
        self.client: Optional[TestClient] = None
        self._client_cm: Optional[TestClient] = None
        self._saved: Dict[str, Any] = {}
        self._prev_sos_state: Optional[Dict[str, Any]] = None
        self._prev_brain_state: Any = None

    def __enter__(self) -> "IsolatedServerSession":
        srv = _import_server_isolated()
        self.srv = srv
        from api.auth_db import AuthDatabase
        from api.event_logger import DemoEventLogger
        from api.geo_search import FastSpatialMedicalSearch
        self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="echocaree_e2e_sess_")
        self.temp_dir = Path(self._temp_dir_obj.name)

        self._saved = {
            "event_logger": srv.event_logger,
            "auth_db": srv.auth_db,
            "geo_engine": srv.geo_engine,
            "caregiver_state": copy.deepcopy(srv.caregiver_state),
            "step_counter_dict": copy.deepcopy(srv.pipeline.step_counter.__dict__),
            "depth_use_mock": srv.pipeline.depth_estimator.use_mock,
            "tts_quiet": srv.pipeline.tts.quiet,
            "notifier_quiet": srv.pipeline.sos_engine.notifier.quiet,
            "on_startup": list(srv.app.router.on_startup),
            "med_cache": dict(srv._VISION_MED_CACHE),
            "cur_cache": dict(srv._VISION_CUR_CACHE),
            "tts_cache": dict(srv._TTS_CACHE),
            "alert_last_seen": copy.deepcopy(srv.alert_router._last_seen),
            "phone_ai_mode": srv._phone_ai_mode,
            "active_search_target": srv._active_search_target,
            "search_session_id": srv._search_session_id,
            "latest_phone_frame": srv._latest_phone_frame,
            "last_phone_ai_time": srv._last_phone_ai_time,
            "camera_log_cooldown": dict(srv._CAMERA_LOG_COOLDOWN),
            "reminded_med_slots": set(srv._REMINDED_MED_SLOTS),
        }

        sos = getattr(srv.pipeline, "sos_engine", None)
        brain = getattr(srv.pipeline, "brain", None)
        sos_lock = getattr(sos, "_lock", nullcontext()) if sos is not None else nullcontext()
        with sos_lock:
            if sos is not None:
                self._prev_sos_state = {
                    "pending_sos": copy.deepcopy(getattr(sos, "pending_sos", None)),
                    "_started_monotonic": getattr(sos, "_started_monotonic", None),
                    "verification_timeout_sec": getattr(sos, "verification_timeout_sec", None),
                    "profile_data": copy.deepcopy(getattr(sos, "profile_data", {})),
                }
                sos.cancel_sos()
            else:
                self._prev_sos_state = None
            self._prev_brain_state = getattr(brain, "current_state", None) if brain is not None else None
            if brain is not None and hasattr(brain, "set_emergency_mode"):
                brain.set_emergency_mode(False)

        srv.event_logger = DemoEventLogger(log_dir=self.temp_dir / "lifestyle_logs")
        srv.auth_db = AuthDatabase(
            db_path=self.temp_dir / "echocaree.db",
            default_profile_path=REPO_ROOT / "configs" / "medical_profile_sample.json",
        )
        srv.geo_engine = FastSpatialMedicalSearch(db_file=self.temp_dir / "vietnam_medical_places.sqlite")
        srv.caregiver_state = srv.default_caregiver_state()
        srv.pipeline.step_counter.reset()
        srv.pipeline.depth_estimator.use_mock = True
        srv.pipeline.tts.quiet = True
        srv.pipeline.sos_engine.notifier.quiet = True
        srv._VISION_MED_CACHE.clear()
        srv._VISION_CUR_CACHE.clear()
        srv._TTS_CACHE.clear()
        srv.alert_router._last_seen.clear()
        srv._phone_ai_mode = "auto"
        srv._active_search_target = None
        srv._search_session_id = 0
        srv._latest_phone_frame = None
        srv._last_phone_ai_time = 0.0
        srv._CAMERA_LOG_COOLDOWN.clear()
        srv._REMINDED_MED_SLOTS.clear()
        srv.app.router.on_startup = []

        self._client_cm = TestClient(srv.app)
        self.client = self._client_cm.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        srv = self.srv
        try:
            if self._client_cm is not None:
                self._client_cm.__exit__(exc_type, exc_val, exc_tb)
        finally:
            if srv is not None and self._saved:
                srv.event_logger = self._saved["event_logger"]
                srv.auth_db = self._saved["auth_db"]
                srv.geo_engine = self._saved["geo_engine"]
                srv.caregiver_state = copy.deepcopy(self._saved["caregiver_state"])
                srv.pipeline.step_counter.__dict__.clear()
                srv.pipeline.step_counter.__dict__.update(copy.deepcopy(self._saved["step_counter_dict"]))
                srv.pipeline.depth_estimator.use_mock = self._saved["depth_use_mock"]
                srv.pipeline.tts.quiet = self._saved["tts_quiet"]
                srv.pipeline.sos_engine.notifier.quiet = self._saved["notifier_quiet"]
                srv.app.router.on_startup = list(self._saved["on_startup"])
                srv._VISION_MED_CACHE.clear()
                srv._VISION_MED_CACHE.update(self._saved["med_cache"])
                srv._VISION_CUR_CACHE.clear()
                srv._VISION_CUR_CACHE.update(self._saved["cur_cache"])
                srv._TTS_CACHE.clear()
                srv._TTS_CACHE.update(self._saved["tts_cache"])
                srv.alert_router._last_seen.clear()
                srv.alert_router._last_seen.update(copy.deepcopy(self._saved["alert_last_seen"]))
                srv._phone_ai_mode = self._saved["phone_ai_mode"]
                srv._active_search_target = self._saved["active_search_target"]
                srv._search_session_id = self._saved["search_session_id"]
                srv._latest_phone_frame = self._saved["latest_phone_frame"]
                srv._last_phone_ai_time = self._saved["last_phone_ai_time"]
                srv._CAMERA_LOG_COOLDOWN.clear()
                srv._CAMERA_LOG_COOLDOWN.update(self._saved["camera_log_cooldown"])
                srv._REMINDED_MED_SLOTS.clear()
                srv._REMINDED_MED_SLOTS.update(self._saved["reminded_med_slots"])

                sos = getattr(srv.pipeline, "sos_engine", None)
                brain = getattr(srv.pipeline, "brain", None)
                sos_lock = getattr(sos, "_lock", nullcontext()) if sos is not None else nullcontext()
                with sos_lock:
                    if sos is not None and self._prev_sos_state is not None:
                        sos.pending_sos = copy.deepcopy(self._prev_sos_state["pending_sos"])
                        sos._started_monotonic = self._prev_sos_state["_started_monotonic"]
                        if self._prev_sos_state["verification_timeout_sec"] is not None:
                            sos.verification_timeout_sec = self._prev_sos_state["verification_timeout_sec"]
                        sos.profile_data = copy.deepcopy(self._prev_sos_state["profile_data"])
                    if brain is not None and self._prev_brain_state is not None:
                        brain.current_state = self._prev_brain_state

            if self._temp_dir_obj is not None:
                try:
                    self._temp_dir_obj.cleanup()
                except OSError:
                    pass
                self._temp_dir_obj = None


def _write_network_blocker_sitecustomize(dir_path: Path) -> Path:
    """Write a strict offline `sitecustomize.py` blocking non-loopback network calls."""
    code = '''
import http.client
import ipaddress
import os
import socket
import urllib.error
import urllib.parse
import urllib.request

os.environ.setdefault("VISION_FALLBACK_ENABLED", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")


def _is_loopback_host(host):
    if host is None:
        return False
    h = str(host).strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if "%" in h:
        h = h.split("%", 1)[0]
    h_low = h.lower()
    if not h_low or h_low in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(h_low).is_loopback
    except ValueError:
        return False


def _extract_host(address):
    if isinstance(address, (tuple, list)) and len(address) >= 1:
        return address[0]
    return None


_orig_socket_connect = socket.socket.connect
_orig_socket_connect_ex = socket.socket.connect_ex
_orig_create_connection = socket.create_connection
_orig_http_connect = http.client.HTTPConnection.connect
_orig_urlopen = urllib.request.urlopen


def _guarded_socket_connect(self, address):
    host = _extract_host(address)
    if host is not None and not _is_loopback_host(host):
        raise OSError(f"External socket.connect blocked: {host}")
    return _orig_socket_connect(self, address)


def _guarded_socket_connect_ex(self, address):
    host = _extract_host(address)
    if host is not None and not _is_loopback_host(host):
        raise OSError(f"External socket.connect_ex blocked: {host}")
    return _orig_socket_connect_ex(self, address)


def _guarded_create_connection(address, *args, **kwargs):
    host = _extract_host(address)
    if host is not None and not _is_loopback_host(host):
        raise OSError(f"External create_connection blocked: {host}")
    return _orig_create_connection(address, *args, **kwargs)


def _guarded_http_connect(self):
    if not _is_loopback_host(getattr(self, "host", None)):
        raise OSError(f"External HTTPConnection.connect blocked: {getattr(self, 'host', None)}")
    return _orig_http_connect(self)


def _guarded_urlopen(url, *args, **kwargs):
    target = url.full_url if hasattr(url, "full_url") else str(url)
    parsed = urllib.parse.urlsplit(target)
    if parsed.scheme.lower() in ("http", "https", "ws", "wss", "ftp") and not _is_loopback_host(parsed.hostname):
        raise urllib.error.URLError(f"External urlopen blocked: {target}")
    return _orig_urlopen(url, *args, **kwargs)


socket.socket.connect = _guarded_socket_connect
socket.socket.connect_ex = _guarded_socket_connect_ex
socket.create_connection = _guarded_create_connection
http.client.HTTPConnection.connect = _guarded_http_connect
urllib.request.urlopen = _guarded_urlopen
'''
    target = dir_path / "sitecustomize.py"
    target.write_text(code.lstrip(), encoding="utf-8")
    return target


def _run_offline_test_subprocess(
    module_or_path: Path,
    site_dir: Path,
    timeout_sec: int = 120,
    is_unittest_module: bool = True,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    for k in SENSITIVE_API_ENV_VARS:
        env.pop(k, None)
    env["VISION_FALLBACK_ENABLED"] = "false"
    env["HF_HUB_OFFLINE"] = "1"
    env["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
    env["PYTHONNOUSERSITE"] = "0"

    pythonpath_parts = [str(site_dir), str(CODE_DIR), str(SCRIPTS_DIR), str(REPO_ROOT)]
    existing_pp = env.get("PYTHONPATH")
    if existing_pp:
        pythonpath_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

    if is_unittest_module:
        cmd = [sys.executable, "-B", "-m", "unittest", f"tests.{module_or_path.stem}", "-v"]
    else:
        cmd = [sys.executable, "-B", str(module_or_path)]

    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
    )


class _StrictHTMLAuditParser(HTMLParser):
    """Strict HTML tag-balance, duplicate-ID, and asset extraction parser."""

    VOID_TAGS: Set[str] = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.tag_stack: List[Tuple[str, int]] = []
        self.errors: List[str] = []
        self.ids: List[str] = []
        self.duplicate_ids: List[str] = []
        self._seen_ids: Set[str] = set()
        self.script_srcs: List[str] = []
        self.link_hrefs: List[str] = []
        self.inline_scripts: List[str] = []
        self._in_script = False
        self._current_script_has_src = False
        self._current_script_chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = dict(attrs)
        line_no = self.getpos()[0]

        elem_id = attr_map.get("id")
        if elem_id is not None:
            if elem_id in self._seen_ids:
                self.duplicate_ids.append(elem_id)
            self._seen_ids.add(elem_id)
            self.ids.append(elem_id)

        if t == "script":
            src = attr_map.get("src")
            self._in_script = True
            self._current_script_chunks = []
            if src:
                self._current_script_has_src = True
                self.script_srcs.append(src)
            else:
                self._current_script_has_src = False
        elif t == "link":
            href = attr_map.get("href")
            if href:
                self.link_hrefs.append(href)

        if t not in self.VOID_TAGS:
            self.tag_stack.append((t, line_no))

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = dict(attrs)
        elem_id = attr_map.get("id")
        if elem_id is not None:
            if elem_id in self._seen_ids:
                self.duplicate_ids.append(elem_id)
            self._seen_ids.add(elem_id)
            self.ids.append(elem_id)
        if t == "link":
            href = attr_map.get("href")
            if href:
                self.link_hrefs.append(href)

    def handle_data(self, data: str) -> None:
        if self._in_script and not self._current_script_has_src:
            self._current_script_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        line_no = self.getpos()[0]
        if t == "script":
            if self._in_script and not self._current_script_has_src:
                self.inline_scripts.append("".join(self._current_script_chunks))
            self._in_script = False
            self._current_script_has_src = False
            self._current_script_chunks = []

        if t in self.VOID_TAGS:
            return
        if not self.tag_stack:
            self.errors.append(f"Unexpected closing </{t}> at line {line_no}")
            return
        top_tag, top_line = self.tag_stack.pop()
        if top_tag != t:
            self.errors.append(
                f"Mismatched closing </{t}> at line {line_no} (expected </{top_tag}> opened at line {top_line})"
            )

    def finalize(self) -> None:
        if self.tag_stack:
            unclosed = ", ".join(f"<{t}>@L{ln}" for t, ln in self.tag_stack)
            self.errors.append(f"Unclosed HTML tags: {unclosed}")


_REGEX_PRECEDING_KEYWORDS: Set[str] = {
    "return",
    "throw",
    "case",
    "typeof",
    "void",
    "delete",
    "in",
    "instanceof",
    "await",
    "yield",
    "new",
    "else",
    "do",
    "export",
    "default",
}


def validate_js_balanced_delimiters(source: str, label: str = "<js>") -> None:
    """Token-aware JS scanner checking strings, templates, regex literals, comments, and `()[]{}` balance."""
    n = len(source)
    i = 0
    line = 1
    stack: List[Tuple[str, int]] = []
    template_brace_depths: List[int] = []
    prev_kind = "op"  # "expr_end" vs "op"

    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}

    def _scan_template_segment(start_idx: int) -> Tuple[int, str]:
        idx = start_idx
        nonlocal line
        while idx < n:
            ch = source[idx]
            if ch == "\\":
                if idx + 1 < n and source[idx + 1] == "\n":
                    line += 1
                idx += 2
                continue
            if ch == "`":
                return idx + 1, "end"
            if ch == "$" and idx + 1 < n and source[idx + 1] == "{":
                return idx + 2, "interp"
            if ch == "\n":
                line += 1
            idx += 1
        raise ValueError(f"{label}: Unterminated template literal ending near line {line}")

    while i < n:
        ch = source[i]

        if ch in (" ", "\t", "\r", "\f", "\v"):
            i += 1
            continue
        if ch == "\n":
            line += 1
            i += 1
            continue

        # Comments preserve `prev_kind`
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_line = line
            i += 2
            closed = False
            while i < n:
                if source[i] == "\n":
                    line += 1
                if source[i] == "*" and i + 1 < n and source[i + 1] == "/":
                    i += 2
                    closed = True
                    break
                i += 1
            if not closed:
                raise ValueError(f"{label}: Unterminated block comment opened at line {start_line}")
            continue

        # String literals
        if ch in ('"', "'"):
            quote = ch
            start_line = line
            i += 1
            closed = False
            while i < n:
                c = source[i]
                if c == "\\":
                    if i + 1 < n and source[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if c == "\n":
                    raise ValueError(f"{label}: Unescaped newline in string literal at line {start_line}")
                if c == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise ValueError(f"{label}: Unterminated string literal opened at line {start_line}")
            prev_kind = "expr_end"
            continue

        # Template literals
        if ch == "`":
            i, kind = _scan_template_segment(i + 1)
            if kind == "interp":
                stack.append(("{", line))
                template_brace_depths.append(len(stack))
                prev_kind = "op"
            else:
                prev_kind = "expr_end"
            continue

        # Regex literal vs division `/`
        if ch == "/":
            if prev_kind != "expr_end":
                start_line = line
                i += 1
                in_char_class = False
                closed = False
                while i < n:
                    c = source[i]
                    if c == "\\":
                        if i + 1 >= n or source[i + 1] == "\n":
                            raise ValueError(f"{label}: Unterminated regex escape at line {start_line}")
                        i += 2
                        continue
                    if c == "\n":
                        raise ValueError(f"{label}: Unterminated regex literal opened at line {start_line}")
                    if c == "[" and not in_char_class:
                        in_char_class = True
                    elif c == "]" and in_char_class:
                        in_char_class = False
                    elif c == "/" and not in_char_class:
                        i += 1
                        closed = True
                        break
                    i += 1
                if not closed:
                    raise ValueError(f"{label}: Unterminated regex literal opened at line {start_line}")
                while i < n and source[i].isalpha():
                    i += 1
                prev_kind = "expr_end"
                continue
            i += 1
            if i < n and source[i] == "=":
                i += 1
            prev_kind = "op"
            continue

        # Postfix / Prefix `++` and `--`
        if ch in ("+", "-") and i + 1 < n and source[i + 1] == ch:
            i += 2
            prev_kind = "expr_end" if prev_kind == "expr_end" else "op"
            continue

        # Identifiers & keywords
        if ch.isalpha() or ch in ("_", "$"):
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] in ("_", "$")):
                j += 1
            ident = source[i:j]
            i = j
            prev_kind = "op" if ident in _REGEX_PRECEDING_KEYWORDS else "expr_end"
            continue

        # Numbers
        if ch.isdigit():
            j = i + 1
            while j < n and (source[j].isalnum() or source[j] in (".", "_")):
                j += 1
            i = j
            prev_kind = "expr_end"
            continue

        # Opening delimiters
        if ch in pairs:
            stack.append((ch, line))
            i += 1
            prev_kind = "op"
            continue

        # Closing delimiters (plus template `${...}` continuation)
        if ch in closing:
            if not stack:
                raise ValueError(f"{label}: Unexpected closing '{ch}' at line {line}")
            top_ch, top_line = stack.pop()
            if top_ch != closing[ch]:
                raise ValueError(
                    f"{label}: Mismatched closing '{ch}' at line {line} "
                    f"(expected '{pairs[top_ch]}' for '{top_ch}' opened at line {top_line})"
                )
            if ch == "}" and template_brace_depths and len(stack) + 1 == template_brace_depths[-1]:
                template_brace_depths.pop()
                i, kind = _scan_template_segment(i + 1)
                if kind == "interp":
                    stack.append(("{", line))
                    template_brace_depths.append(len(stack))
                    prev_kind = "op"
                else:
                    prev_kind = "expr_end"
                continue
            i += 1
            prev_kind = "expr_end" if ch in (")", "]") else "op"
            continue

        # Other operators/punctuation
        i += 1
        prev_kind = "op"

    if stack:
        unclosed = ", ".join(f"'{ch}'@L{ln}" for ch, ln in stack)
        raise ValueError(f"{label}: Unclosed JS delimiters: {unclosed}")


def _make_textured_jpeg_bytes(width: int = 160, height: int = 120) -> bytes:
    """Generate deterministic non-uniform BGR JPEG bytes passing `np.std(frame) >= 1.0`."""
    ys, xs = np.mgrid[0:height, 0:width]
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[..., 0] = ((xs * 3 + ys * 2) % 256).astype(np.uint8)
    frame[..., 1] = ((xs * 5 + 40) % 256).astype(np.uint8)
    frame[..., 2] = ((ys * 7 + 80) % 256).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    if not ok:
        raise RuntimeError("Failed to encode synthetic JPEG")
    return buf.tobytes()


class TestTier1FeatureAndIntegrity(unittest.TestCase):
    """Tier 1: Baseline integrity, Python compilation, and isolated FastAPI smoke."""

    def test_t1_01_ra_soat_baseline_lock_and_25_core_files(self) -> None:
        core_files = get_ra_soat_core_files(REPO_ROOT)
        self.assertEqual(len(core_files), 25)
        for rel in core_files:
            self.assertTrue((REPO_ROOT / rel).is_file(), f"Missing core file: {rel}")

    def test_t1_02_all_python_files_parse_and_compile_cleanly(self) -> None:
        excluded = {".venv", "runs", "build", "dist", "__pycache__", ".git"}
        py_files: List[Path] = []
        for root_dir in (CODE_DIR, TESTS_DIR, SCRIPTS_DIR):
            if not root_dir.exists():
                continue
            for p in sorted(root_dir.rglob("*.py")):
                if not any(part in excluded for part in p.relative_to(REPO_ROOT).parts):
                    py_files.append(p)
        for p in sorted(REPO_ROOT.glob("*.py")):
            py_files.append(p)

        self.assertGreaterEqual(len(py_files), 50)
        for p in py_files:
            rel = p.relative_to(REPO_ROOT).as_posix()
            with self.subTest(file=rel):
                src = p.read_text(encoding="utf-8")
                tree = ast.parse(src, filename=str(p))
                compile(tree, filename=str(p), mode="exec")

    def test_t1_03_fastapi_smoke_isolated_zero_disk_leak(self) -> None:
        before_logs = snapshot_lifestyle_logs()
        with IsolatedServerSession() as sess:
            assert sess.client is not None
            r_health = sess.client.get("/health")
            self.assertEqual(r_health.status_code, 200)
            h_json = r_health.json()
            self.assertEqual(h_json.get("status"), "ok")
            self.assertEqual(h_json.get("mode"), "demo_prototype")

            r_root = sess.client.get("/")
            self.assertEqual(r_root.status_code, 200)
            self.assertIn("phone_feed.js", r_root.text)
            self.assertIn("app.js", r_root.text)
            self.assertNotIn("hudMetaTag", r_root.text)

            r_phone = sess.client.get("/phone")
            self.assertEqual(r_phone.status_code, 200)
            self.assertIn("btnTestStep", r_phone.text)
            self.assertIn("/ws/phone_stream", r_phone.text)
            self.assertNotIn("hudMetaTag", r_phone.text)

        after_logs = snapshot_lifestyle_logs()
        self.assertEqual(before_logs, after_logs, "Disk leak detected in train_data/raw/lifestyle_logs/")


class TestTier2BoundaryAndCornerCases(unittest.TestCase):
    """Tier 2: Offline test execution safety, Web Caregiver HTML/JS contracts, sensor boundaries."""

    def test_t2_01_existing_tests_offline_import_and_execution_safety(self) -> None:
        before_logs = snapshot_lifestyle_logs()
        existing_tests = sorted(
            p for p in TESTS_DIR.glob("*.py") if p.name not in {"__init__.py", "test_e2e_acceptance.py"}
        )
        self.assertGreater(len(existing_tests), 0, "Expected at least tests/test_code_quality.py")

        with tempfile.TemporaryDirectory(prefix="echocaree_offline_guard_") as tmp_dir:
            site_dir = Path(tmp_dir)
            _write_network_blocker_sitecustomize(site_dir)

            # Prove the subprocess network blocker actually blocks socket.socket().connect (requests/urllib3)
            probe_code = (
                "import requests\n"
                "try:\n"
                "    requests.get('http://93.184.216.34/', timeout=1)\n"
                "    raise SystemExit(99)\n"
                "except Exception as exc:\n"
                "    print('BLOCKED:', type(exc).__name__, exc)\n"
            )
            probe_file = site_dir / "_probe.py"
            probe_file.write_text(probe_code, encoding="utf-8")
            probe_cmd = [
                sys.executable,
                "-B",
                str(probe_file),
            ]
            probe_env = os.environ.copy()
            probe_env["PYTHONPATH"] = str(site_dir)
            probe = subprocess.run(
                probe_cmd,
                cwd=str(REPO_ROOT),
                env=probe_env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(probe.returncode, 0, f"Network blocker probe failed: {probe.stdout}\n{probe.stderr}")
            self.assertIn("BLOCKED:", probe.stdout)

            for test_file in existing_tests:
                with self.subTest(test_file=test_file.name):
                    res = _run_offline_test_subprocess(test_file, site_dir=site_dir, timeout_sec=120)
                    self.assertEqual(
                        res.returncode,
                        0,
                        f"{test_file.name} failed in offline guarded subprocess (rc={res.returncode}):\n"
                        f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
                    )

        after_logs = snapshot_lifestyle_logs()
        self.assertEqual(before_logs, after_logs, "Existing tests mutated train_data/raw/lifestyle_logs/")

    def test_t2_02_web_caregiver_html_tag_balance_unique_ids_and_wiring(self) -> None:
        index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        phone_html = (WEB_DIR / "phone_client.html").read_text(encoding="utf-8")
        app_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
        phone_feed_js = (WEB_DIR / "phone_feed.js").read_text(encoding="utf-8")

        # Parse index.html
        idx_parser = _StrictHTMLAuditParser()
        idx_parser.feed(index_html)
        idx_parser.close()
        idx_parser.finalize()
        self.assertEqual(idx_parser.errors, [], f"index.html HTML errors: {idx_parser.errors}")
        self.assertEqual(idx_parser.duplicate_ids, [], f"index.html duplicate IDs: {idx_parser.duplicate_ids}")

        # Parse phone_client.html
        phone_parser = _StrictHTMLAuditParser()
        phone_parser.feed(phone_html)
        phone_parser.close()
        phone_parser.finalize()
        self.assertEqual(phone_parser.errors, [], f"phone_client.html HTML errors: {phone_parser.errors}")
        self.assertEqual(
            phone_parser.duplicate_ids, [], f"phone_client.html duplicate IDs: {phone_parser.duplicate_ids}"
        )

        # Strip `?v=...` query params and check styles.css + script load order
        clean_hrefs = [Path(h.split("?", 1)[0]).name for h in idx_parser.link_hrefs]
        self.assertIn("styles.css", clean_hrefs, f"styles.css not linked in index.html: {idx_parser.link_hrefs}")

        clean_scripts = [Path(s.split("?", 1)[0]).name for s in idx_parser.script_srcs]
        self.assertIn("phone_feed.js", clean_scripts, f"phone_feed.js missing in index.html: {idx_parser.script_srcs}")
        self.assertIn("app.js", clean_scripts, f"app.js missing in index.html: {idx_parser.script_srcs}")
        self.assertLess(
            clean_scripts.index("phone_feed.js"),
            clean_scripts.index("app.js"),
            f"phone_feed.js must load before app.js: {idx_parser.script_srcs}",
        )

        # Cross-check DOM IDs in app.js & phone_feed.js against index.html
        index_id_set = set(idx_parser.ids)
        app_refs = {m.group(2) for m in _GET_ELEMENT_BY_ID_RE.finditer(app_js)}
        feed_refs = {m.group(2) for m in _GET_ELEMENT_BY_ID_RE.finditer(phone_feed_js)}
        self.assertGreater(len(app_refs), 0)
        self.assertGreater(len(feed_refs), 0)
        self.assertEqual(sorted(app_refs - index_id_set), [], "Missing app.js IDs in index.html")
        self.assertEqual(sorted(feed_refs - index_id_set), [], "Missing phone_feed.js IDs in index.html")

        # Cross-check ALL document.getElementById(...) IDs in phone_client.html inline script against phone_client.html
        phone_id_set = set(phone_parser.ids)
        phone_inline_js = "\n".join(phone_parser.inline_scripts)
        phone_refs = {m.group(2) for m in _GET_ELEMENT_BY_ID_RE.finditer(phone_inline_js)}
        self.assertEqual(len(phone_id_set), 29, f"Expected 29 unique IDs in phone_client.html, got {len(phone_id_set)}")
        self.assertEqual(len(phone_refs), 29, f"Expected 29 unique getElementById refs, got {len(phone_refs)}")
        self.assertEqual(
            sorted(phone_refs - phone_id_set),
            [],
            "Missing phone_client.html inline script IDs in phone_client.html DOM",
        )

        # Verify #hudMetaTag absent across all web_caregiver/*
        for asset in sorted(WEB_DIR.rglob("*")):
            if asset.is_file():
                content = asset.read_text(encoding="utf-8", errors="replace")
                self.assertNotIn(
                    "hudMetaTag",
                    content,
                    f"Removed #hudMetaTag still referenced in {asset.relative_to(REPO_ROOT)}",
                )

    def test_t2_03_web_caregiver_js_syntax_and_delimiter_balance(self) -> None:
        # Edge-case unit assertions for token-state JS scanner
        for valid_js in (
            "const a = 4; const b = a++ / 2;",
            "let x = 10; x-- / 2;",
            "obj.prop++ / 2;",
            "arr[0]++ / 2;",
            "a++ /* inline comment */ / 2;",
            "const r = /[a/b]/g;",
            r"function f() { return /abc\/def['\"]/gi; }",
            "const t = `hello ${a++ / 2} ${`nested`}`;",
        ):
            validate_js_balanced_delimiters(valid_js, label="valid_probe")

        for broken_js in (
            "const r = /abc;",
            "const b = ++ /2;",
            "function f() { return (1 + 2; }",
            "const s = 'unterminated;",
        ):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for broken JS: {broken_js}"):
                validate_js_balanced_delimiters(broken_js, label="broken_probe")

        phone_html = (WEB_DIR / "phone_client.html").read_text(encoding="utf-8")
        phone_parser = _StrictHTMLAuditParser()
        phone_parser.feed(phone_html)
        phone_parser.close()
        phone_parser.finalize()
        self.assertEqual(len(phone_parser.inline_scripts), 1)

        targets: List[Tuple[str, str, Optional[Path]]] = [
            ("web_caregiver/app.js", (WEB_DIR / "app.js").read_text(encoding="utf-8"), WEB_DIR / "app.js"),
            ("web_caregiver/phone_feed.js", (WEB_DIR / "phone_feed.js").read_text(encoding="utf-8"), WEB_DIR / "phone_feed.js"),
            ("web_caregiver/phone_client.html#inline", phone_parser.inline_scripts[0], None),
        ]

        node_bin = shutil.which("node")
        for label, js_code, file_path in targets:
            with self.subTest(asset=label):
                validate_js_balanced_delimiters(js_code, label=label)
                if node_bin:
                    if file_path is not None:
                        proc = subprocess.run(
                            [node_bin, "--check", str(file_path)],
                            capture_output=True,
                            text=True,
                            timeout=20,
                        )
                    else:
                        proc = subprocess.run(
                            [node_bin, "--check", "-"],
                            input=js_code,
                            capture_output=True,
                            text=True,
                            timeout=20,
                        )
                    self.assertEqual(
                        proc.returncode,
                        0,
                        f"node --check failed for {label}:\n{proc.stderr}",
                    )

    def test_t2_04_sensor_payload_and_step_counter_boundaries(self) -> None:
        if str(CODE_DIR) not in sys.path:
            sys.path.insert(0, str(CODE_DIR))
        from lifestyle_tracker.step_counter import PhoneSensorStepCounter, validate_sensor_payload

        # Invalid payload boundaries
        invalid_payloads: List[Any] = [
            "not-a-dict",
            {"ay": 0.0, "az": 9.8},
            {"ax": True, "ay": 0.0, "az": 9.8},
            {"ax": float("nan"), "ay": 0.0, "az": 9.8},
            {"ax": float("inf"), "ay": 0.0, "az": 9.8},
            {"ax": 0.0, "ay": 0.0, "az": 9.8, "unit": "km/h"},
            {"ax": 0.0, "ay": 0.0, "az": 9.8, "timestamp": -0.1},
            {"ax": 0.0, "ay": 0.0, "az": 9.8, "lat": 16.0},
            {"ax": 0.0, "ay": 0.0, "az": 9.8, "lat": 95.0, "lng": 108.0},
            {"ax": 0.0, "ay": 0.0, "az": 9.8, "lat": 16.0, "lng": -185.0},
        ]
        for bad in invalid_payloads:
            clean, err = validate_sensor_payload(bad)
            self.assertIsNone(clean, f"Expected rejection for {bad!r}")
            self.assertIsNotNone(err)

        # Valid boundaries
        clean_g, err_g = validate_sensor_payload({"ax": 0.0, "ay": 0.0, "az": 1.0, "unit": "g", "lat": 16.07, "lng": 108.21})
        self.assertIsNone(err_g)
        assert clean_g is not None
        self.assertEqual(clean_g["unit"], "g")
        self.assertEqual(clean_g["gps"], {"lat": 16.07, "lng": 108.21})

        clean_ms2, err_ms2 = validate_sensor_payload({"ax": 0.1, "ay": 0.2, "az": 9.8, "unit": "m/s²", "timestamp": 0.0})
        self.assertIsNone(err_ms2)
        assert clean_ms2 is not None
        self.assertEqual(clean_ms2["unit"], "m/s2")

        # 2-phase fall boundary checks
        counter = PhoneSensorStepCounter()
        s0 = counter.process_sample(27.0, 0.0, 0.0, timestamp_sec=10.0)
        self.assertFalse(s0["fall_suspected"])
        self.assertEqual(s0["activity_state"], "IMPACT_CANDIDATE")

        # Too early (0.30s < 0.60s) and only 1 stillness sample
        s1 = counter.process_sample(0.0, 0.0, 9.8, timestamp_sec=10.3)
        self.assertFalse(s1["fall_suspected"])

        # Second stillness sample at 0.65s (>= 0.60s and >= 2 stillness samples) -> triggers fall
        s2 = counter.process_sample(0.0, 0.0, 9.8, timestamp_sec=10.65)
        self.assertTrue(s2["fall_suspected"])
        self.assertEqual(s2["activity_state"], "FALL_SUSPECTED")

        # Active movement after impact cancels impact candidate
        counter.reset()
        counter.process_sample(28.0, 0.0, 0.0, timestamp_sec=20.0)
        counter.process_sample(0.0, 0.0, 12.5, timestamp_sec=20.40)  # >= 11.8 & > 0.35s
        s_still_after_active = counter.process_sample(0.0, 0.0, 9.8, timestamp_sec=20.80)
        self.assertFalse(s_still_after_active["fall_suspected"])


class TestTier3CrossFeatureFlowsAndContracts(unittest.TestCase):
    """Tier 3: Cross-feature REST/WS flows and suite contracts."""

    def test_t3_01_sensor_ws_fall_to_sos_ack_escalate_and_cancel_flow(self) -> None:
        before_logs = snapshot_lifestyle_logs()

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "ok"

        with IsolatedServerSession() as sess:
            import sos_engine.notifier as notifier_mod

            srv = sess.srv
            client = sess.client
            assert client is not None

            with patch.object(notifier_mod.requests, "post", return_value=mock_resp) as mock_post:
                with client.websocket_connect("/ws/sensors") as ws:
                    # Invalid JSON guard
                    ws.send_text("{bad-json")
                    inv = ws.receive_json()
                    self.assertEqual(inv["event"], "INVALID_PAYLOAD")

                    # Phase 1 impact
                    ws.send_json({"ax": 27.5, "ay": 0.0, "az": 0.0, "timestamp": 100.0, "lat": 16.0718, "lng": 108.2144})
                    ev1 = ws.receive_json()
                    self.assertEqual(ev1["event"], "STEP_UPDATE")

                    # Phase 2 stillness sample 1 (elapsed 0.35s)
                    ws.send_json({"ax": 0.0, "ay": 0.0, "az": 9.8, "timestamp": 100.35})
                    ev2 = ws.receive_json()
                    self.assertEqual(ev2["event"], "STEP_UPDATE")

                    # Phase 2 stillness sample 2 (elapsed 0.70s >= 0.60s) -> SOS_VERIFY
                    ws.send_json({"ax": 0.0, "ay": 0.0, "az": 9.8, "timestamp": 100.70})
                    ev3 = ws.receive_json()
                    self.assertEqual(ev3["event"], "SOS_VERIFY")
                    self.assertEqual(ev3["data"]["status"], "VERIFYING")

                dash = client.get("/api/v1/caregiver/dashboard").json()
                fall_alerts = [a for a in dash["alerts"] if a.get("alert_type") == "FALL_SUSPECTED"]
                self.assertGreaterEqual(len(fall_alerts), 1)
                event_id = fall_alerts[-1]["event_id"]

                # Acknowledge alert
                ack_res = client.post(f"/api/v1/alerts/{event_id}/ack", json={"actor": "Caregiver-E2E"}).json()
                self.assertEqual(ack_res["status"], "acknowledged")
                self.assertTrue(ack_res["alert"]["acknowledged"])

                # Early escalate without force stays VERIFYING
                early_esc = client.post("/api/v1/sos/escalate", json={"force": False}).json()
                self.assertEqual(early_esc["status"], "VERIFYING")
                self.assertEqual(mock_post.call_count, 0)

                # Forced escalate delivers SOS payload
                forced_esc = client.post("/api/v1/sos/escalate", json={"force": True}).json()
                self.assertEqual(forced_esc["status"], "ESCALATED")
                self.assertGreaterEqual(mock_post.call_count, 1)

                # Trigger and cancel flow
                trig = client.post(
                    "/api/v1/sos/trigger",
                    json={"reason": "Manual E2E check", "lat": 16.0718, "lng": 108.2144},
                ).json()
                self.assertEqual(trig["status"], "VERIFYING")

                cancel = client.post("/api/v1/sos/cancel").json()
                self.assertEqual(cancel["status"], "CANCELLED")
                self.assertIsNone(srv.pipeline.sos_engine.get_state())

        # Challenger Probe 2: verify IsolatedServerSession preserves active VERIFYING SOS across entry/exit
        srv = _import_server_isolated()
        with srv.pipeline.sos_engine._lock:
            srv.pipeline.sos_engine.cancel_sos()
            pre_state = srv.pipeline.sos_engine.start_verification("Pre-existing SOS probe", gps={"lat": 16.0, "lng": 108.0})
            self.assertEqual(pre_state["status"], "VERIFYING")
            self.assertGreater(pre_state["remaining_sec"], 0)
        try:
            with IsolatedServerSession() as inner_sess:
                assert inner_sess.client is not None
                # Inside isolated session, pre-existing SOS is cleared
                self.assertIsNone(srv.pipeline.sos_engine.get_state())
            restored = srv.pipeline.sos_engine.get_state()
            self.assertIsNotNone(restored, "Pre-existing pending_sos was lost on IsolatedServerSession exit")
            assert restored is not None
            self.assertEqual(restored["status"], "VERIFYING")
            self.assertGreater(restored["remaining_sec"], 0)
            self.assertFalse(restored["is_expired"])
        finally:
            srv.pipeline.sos_engine.cancel_sos()

        after_logs = snapshot_lifestyle_logs()
        self.assertEqual(before_logs, after_logs)

    def test_t3_02_medicine_safety_and_mocked_vnd_currency_flow(self) -> None:
        before_logs = snapshot_lifestyle_logs()
        jpg_bytes = _make_textured_jpeg_bytes()

        with IsolatedServerSession() as sess:
            srv = sess.srv
            client = sess.client
            assert client is not None

            # Allergy danger scan
            r_allergy = client.post(
                "/api/v1/medicine/scan",
                json={"ocr_lines": ["Penicillin V 500mg", "HSD: 12/2028"], "ocr_confidence": 0.96},
            )
            self.assertEqual(r_allergy.status_code, 200)
            d_allergy = r_allergy.json()
            self.assertEqual(d_allergy["status"], "DANGER_ALLERGY")
            self.assertTrue(any(a.get("alert_type") == "MEDICINE_SAFETY" for a in srv.caregiver_state["alerts"]))

            # Safe prescribed medicine scan
            r_safe = client.post(
                "/api/v1/medicine/scan",
                json={"ocr_lines": ["Amlodipine 5mg", "HSD: 12/2028"], "ocr_confidence": 0.96},
            )
            self.assertEqual(r_safe.status_code, 200)
            self.assertEqual(r_safe.json()["status"], "SAFE")

            # Mocked VND currency vision endpoint + LRU cache check
            fake_cur = {
                "denomination_vnd": 500000,
                "confidence": 0.94,
                "ocr_digits": "500000",
                "agreement": True,
                "voice_prompt": "Tờ 500 nghìn đồng.",
            }
            with patch.object(srv.pipeline.currency_recognizer, "predict", return_value=fake_cur) as mock_cur:
                r_c1 = client.post(
                    "/api/v1/vision/currency",
                    files={"file": ("note.jpg", jpg_bytes, "image/jpeg")},
                )
                self.assertEqual(r_c1.status_code, 200)
                self.assertEqual(r_c1.json()["denomination_vnd"], 500000)

                r_c2 = client.post(
                    "/api/v1/vision/currency",
                    files={"file": ("note.jpg", jpg_bytes, "image/jpeg")},
                )
                self.assertEqual(r_c2.status_code, 200)
                self.assertEqual(r_c2.json()["denomination_vnd"], 500000)
                self.assertEqual(mock_cur.call_count, 1)

        after_logs = snapshot_lifestyle_logs()
        self.assertEqual(before_logs, after_logs)

    def test_t3_03_gps_location_and_medical_nearby_mocked_flow(self) -> None:
        before_logs = snapshot_lifestyle_logs()
        import api.geo_search as geo_search_mod

        with IsolatedServerSession() as sess:
            srv = sess.srv
            client = sess.client
            assert client is not None

            fake_overpass = [
                {
                    "name": "Bệnh viện E2E Mock",
                    "type": "hospital",
                    "type_vi": "Bệnh viện",
                    "lat": 12.239,
                    "lng": 109.197,
                    "address": "Nha Trang",
                    "phone": "115",
                    "is_emergency": True,
                    "distance_m": 120,
                    "distance_km": 0.12,
                    "maps_url": "https://www.google.com/maps/dir/?api=1&destination=12.239,109.197",
                }
            ]

            with (
                patch.object(geo_search_mod, "fetch_live_osm_facilities", return_value=fake_overpass),
                patch.object(srv, "_reverse_geocode_address", return_value="Mock Address"),
                patch.object(srv, "_fetch_overpass_medical", return_value=fake_overpass),
            ):
                r_loc = client.post(
                    "/api/v1/location",
                    json={"lat": 16.0718, "lng": 108.2144, "accuracy_m": 8.5, "source": "phone_gps"},
                )
                self.assertEqual(r_loc.status_code, 200)
                self.assertFalse(srv.caregiver_state["is_demo_data"])

                # Seeded Da Nang coordinates hit temp SQLite L2 -> L1 RAM grid
                r_nearby = client.get("/api/v1/medical/nearby?radius_km=5")
                self.assertEqual(r_nearby.status_code, 200)
                d_nearby = r_nearby.json()
                self.assertEqual(d_nearby["status"], "ok")
                self.assertGreater(len(d_nearby["facilities"]), 0)
                dists = [f["distance_m"] for f in d_nearby["facilities"]]
                self.assertEqual(dists, sorted(dists))

                # Unseeded coordinate (Nha Trang) triggers mocked Overpass fallback cleanly without live network
                r_remote = client.get("/api/v1/medical/nearby?lat=12.2388&lng=109.1967&radius_km=3")
                self.assertEqual(r_remote.status_code, 200)
                d_remote = r_remote.json()
                self.assertEqual(d_remote["status"], "ok")
                self.assertEqual(d_remote["facilities"][0]["name"], "Bệnh viện E2E Mock")

        after_logs = snapshot_lifestyle_logs()
        self.assertEqual(before_logs, after_logs)

    def test_t3_04_ra_soat_immutability_and_audit_docs_present(self) -> None:
        """Unconditional check of `ra_soat_project.txt` lock and audit docs (never skips)."""
        core_files = get_ra_soat_core_files(REPO_ROOT)
        self.assertEqual(len(core_files), 25)
        bao_cao = TESTS_DIR / "bao_cao_ra_soat.md"
        checklist = TESTS_DIR / "checklist_ra_soat.md"
        self.assertTrue(bao_cao.is_file() and bao_cao.stat().st_size > 0, "Missing or empty tests/bao_cao_ra_soat.md")
        self.assertTrue(checklist.is_file() and checklist.stat().st_size > 0, "Missing or empty tests/checklist_ra_soat.md")

    def test_t3_05_dynamic_m1_m3_suite_contracts(self) -> None:
        before_logs = snapshot_lifestyle_logs()
        bug_files = sorted(TESTS_DIR.glob("test_bugs_*.py"))
        bench_files = sorted(TESTS_DIR.glob("test_benchmarks_*.py"))
        strict_mode = os.environ.get("ECHOCARE_STRICT_E2E") == "1"

        if strict_mode and (not bug_files or not bench_files):
            self.fail(
                "ECHOCARE_STRICT_E2E=1 requires both tests/test_bugs_*.py and tests/test_benchmarks_*.py on disk "
                f"(found bug_files={[p.name for p in bug_files]}, bench_files={[p.name for p in bench_files]})"
            )
        if not bug_files and not bench_files:
            self.skipTest("Parallel-track mode: no tests/test_bugs_*.py or tests/bench_*.py present yet")

        with tempfile.TemporaryDirectory(prefix="echocaree_m1m3_") as tmp_dir:
            site_dir = Path(tmp_dir)
            _write_network_blocker_sitecustomize(site_dir)

            for path in bug_files:
                with self.subTest(bug_suite=path.name):
                    res = _run_offline_test_subprocess(path, site_dir=site_dir, timeout_sec=120)
                    out = f"{res.stdout}\n{res.stderr}"
                    self.assertEqual(res.returncode, 0, f"{path.name} failed (rc={res.returncode}):\n{out}")

            for path in bench_files:
                with self.subTest(bench_suite=path.name):
                    res = _run_offline_test_subprocess(path, site_dir=site_dir, timeout_sec=120)
                    out = f"{res.stdout}\n{res.stderr}"
                    self.assertEqual(res.returncode, 0, f"{path.name} failed (rc={res.returncode}):\n{out}")
                    self.assertIn("Ran ", out, f"{path.name} did not report a test count:\n{out}")

        after_logs = snapshot_lifestyle_logs()
        self.assertEqual(before_logs, after_logs)

    def test_t3_06_strict_m4_final_gate(self) -> None:
        if os.environ.get("ECHOCARE_STRICT_E2E") != "1":
            self.skipTest("Set ECHOCARE_STRICT_E2E=1 to enforce final M4 completeness gate")

        expected_deliverables = tuple(p.name for p in sorted(TESTS_DIR.glob("test_bugs_*.py")) + sorted(TESTS_DIR.glob("test_benchmarks_*.py")))
        missing_deliverables = [name for name in expected_deliverables if not (TESTS_DIR / name).is_file()]
        self.assertEqual(
            missing_deliverables,
            [],
            f"Missing expected M1-M3 deliverable(s) in tests/: {missing_deliverables}",
        )

        core_files = get_ra_soat_core_files(REPO_ROOT)
        bao_cao_text = (TESTS_DIR / "bao_cao_ra_soat.md").read_text(encoding="utf-8")
        missing_refs = [rel.as_posix() for rel in core_files if rel.as_posix() not in bao_cao_text]
        self.assertEqual(
            missing_refs,
            [],
            f"tests/bao_cao_ra_soat.md missing core file references: {missing_refs}",
        )

        checklist_lines = (TESTS_DIR / "checklist_ra_soat.md").read_text(encoding="utf-8").splitlines()
        unchecked = [ln for ln in checklist_lines if re.match(r"^\s*-\s*\[\s\]", ln)]
        self.assertEqual(
            unchecked,
            [],
            f"tests/checklist_ra_soat.md still has unchecked items: {unchecked}",
        )


class TestTier4RealWorldBlindUserSession(unittest.TestCase):
    """Tier 4: End-to-end simulated blind-user daily assistance & emergency escalation session."""

    def test_t4_01_simulated_blind_user_daily_and_emergency_session(self) -> None:
        before_logs = snapshot_lifestyle_logs()
        import api.geo_search as geo_search_mod
        from context_brain.unified_vision_engine import UnifiedVisionEngine

        jpg_bytes = _make_textured_jpeg_bytes(width=160, height=120)
        synthetic_frame = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(synthetic_frame)

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.text = "ok"

        with IsolatedServerSession() as sess:
            import sos_engine.notifier as notifier_mod

            srv = sess.srv
            client = sess.client
            assert client is not None

            with (
                patch.object(notifier_mod.requests, "post", return_value=mock_resp) as mock_post,
                patch.object(geo_search_mod, "fetch_live_osm_facilities", return_value=[]),
                patch.object(srv, "_reverse_geocode_address", return_value="Đà Nẵng"),
                patch.object(srv, "_fetch_overpass_medical", return_value=[]),
            ):
                # Step 1: GPS update -> nearby medical facility lookup (marks is_demo_data=False)
                r_loc = client.post(
                    "/api/v1/location",
                    json={"lat": 16.0718, "lng": 108.2144, "accuracy_m": 6.0, "source": "phone_gps"},
                )
                self.assertEqual(r_loc.status_code, 200)
                self.assertFalse(srv.caregiver_state["is_demo_data"])

                r_med_geo = client.get("/api/v1/medical/nearby?radius_km=5")
                self.assertEqual(r_med_geo.status_code, 200)
                self.assertEqual(r_med_geo.json()["status"], "ok")
                self.assertGreater(len(r_med_geo.json()["facilities"]), 0)

                # Step 2: Vietnamese Voice STT intent classification (offline)
                nav_intent = srv.pipeline.stt.classify_intent("Tìm đường ra cửa")
                self.assertEqual(nav_intent["intent"], "NAVIGATION")
                med_intent = srv.pipeline.stt.classify_intent("Kiểm tra giúp tôi hộp thuốc này")
                self.assertEqual(med_intent["intent"], "MEDICINE_CHECK")
                sos_intent = srv.pipeline.stt.classify_intent("Cứu tôi với")
                self.assertEqual(sos_intent["intent"], "SOS_TRIGGER")
                safe_intent = srv.pipeline.stt.classify_intent("Tôi ổn rồi")
                self.assertEqual(safe_intent["intent"], "SOS_CANCEL")

                # Step 3: UnifiedVisionEngine(load_models=False) + /api/v1/vision/obstacles depth/haptic
                uve = UnifiedVisionEngine(use_gpu=False, load_models=False)
                auto_res = uve.process_frame_auto(synthetic_frame)
                self.assertEqual(auto_res["mode"], "auto")
                self.assertEqual(auto_res["boxes"], [])
                self.assertFalse(auto_res["danger_proximity"])

                not_found_res = uve.search_target_object(synthetic_frame, "tìm ghế")
                self.assertEqual(not_found_res["status"], "NOT_FOUND")
                self.assertEqual(not_found_res["earcon"], "RADAR_PING")

                found_res = uve.search_target_object(
                    synthetic_frame,
                    "tìm ghế",
                    precomputed_obstacles=[
                        {
                            "label": "chair",
                            "label_vi": "Ghế",
                            "bbox": [60, 20, 110, 100],
                            "confidence": 0.91,
                            "distance_m": 0.7,
                        }
                    ],
                )
                self.assertEqual(found_res["status"], "FOUND")
                self.assertTrue(found_res["arrived"])
                self.assertEqual(found_res["earcon"], "CHIME_ARRIVED")

                # Close obstacle (0.4m depth + wide bbox -> rounds to 0.5m -> CRITICAL)
                close_dmap = np.full((120, 160), 0.4, dtype=np.float32)
                with (
                    patch.object(
                        srv.pipeline.drift_detector,
                        "detect_objects",
                        return_value=[{"label": "chair", "bbox": [10, 10, 150, 110], "confidence": 0.92, "direction": "Giữa"}],
                    ),
                    patch.object(srv.pipeline.depth_estimator, "predict_depth_map", return_value=close_dmap),
                ):
                    r_obs_crit = client.post(
                        "/api/v1/vision/obstacles",
                        files={"file": ("obs.jpg", jpg_bytes, "image/jpeg")},
                    )
                    self.assertEqual(r_obs_crit.status_code, 200)
                    d_crit = r_obs_crit.json()
                    self.assertEqual(d_crit["haptic_alert"]["level"], "CRITICAL")
                    self.assertTrue(d_crit["haptic_alert"]["should_alert"])

                # Mid-range obstacle (0.7m depth + medium bbox -> rounds to 1.0m -> WARNING)
                warn_dmap = np.full((120, 160), 0.7, dtype=np.float32)
                with (
                    patch.object(
                        srv.pipeline.drift_detector,
                        "detect_objects",
                        return_value=[{"label": "chair", "bbox": [30, 30, 120, 110], "confidence": 0.88, "direction": "Trái"}],
                    ),
                    patch.object(srv.pipeline.depth_estimator, "predict_depth_map", return_value=warn_dmap),
                ):
                    r_obs_warn = client.post(
                        "/api/v1/vision/obstacles",
                        files={"file": ("obs2.jpg", jpg_bytes, "image/jpeg")},
                    )
                    self.assertEqual(r_obs_warn.status_code, 200)
                    self.assertEqual(r_obs_warn.json()["haptic_alert"]["level"], "WARNING")

                # Step 4: Medicine allergy check (is_demo_data is False, so CRITICAL calls requests.post)
                r_allergy = client.post(
                    "/api/v1/medicine/scan",
                    json={"ocr_lines": ["Penicillin V 500mg", "HSD: 12/2028"], "ocr_confidence": 0.95},
                )
                self.assertEqual(r_allergy.status_code, 200)
                self.assertEqual(r_allergy.json()["status"], "DANGER_ALLERGY")
                self.assertGreaterEqual(mock_post.call_count, 1)

                r_safe_med = client.post(
                    "/api/v1/medicine/scan",
                    json={"ocr_lines": ["Amlodipine 5mg", "HSD: 12/2028"], "ocr_confidence": 0.95},
                )
                self.assertEqual(r_safe_med.status_code, 200)
                self.assertEqual(r_safe_med.json()["status"], "SAFE")

                # Step 5: 2-phase fall telemetry -> SOS_VERIFY -> cancel -> re-trigger & escalate
                with client.websocket_connect("/ws/sensors") as ws:
                    ws.send_json({"ax": 28.0, "ay": 0.0, "az": 0.0, "timestamp": 200.0})
                    self.assertEqual(ws.receive_json()["event"], "STEP_UPDATE")
                    ws.send_json({"ax": 0.0, "ay": 0.0, "az": 9.81, "timestamp": 200.35})
                    self.assertEqual(ws.receive_json()["event"], "STEP_UPDATE")
                    ws.send_json({"ax": 0.0, "ay": 0.0, "az": 9.81, "timestamp": 200.70})
                    sos_ev = ws.receive_json()
                    self.assertEqual(sos_ev["event"], "SOS_VERIFY")
                    self.assertEqual(sos_ev["data"]["status"], "VERIFYING")

                dash = client.get("/api/v1/caregiver/dashboard").json()
                self.assertIsNotNone(dash["sos_state"])
                self.assertEqual(dash["sos_state"]["status"], "VERIFYING")

                cancel_res = client.post("/api/v1/sos/cancel").json()
                self.assertEqual(cancel_res["status"], "CANCELLED")
                self.assertNotEqual(srv.pipeline.brain.current_state, "EMERGENCY")

                pre_esc_posts = mock_post.call_count
                with client.websocket_connect("/ws/sensors") as ws:
                    ws.send_json({"ax": 29.0, "ay": 0.0, "az": 0.0, "timestamp": 210.0})
                    self.assertEqual(ws.receive_json()["event"], "STEP_UPDATE")
                    ws.send_json({"ax": 0.0, "ay": 0.0, "az": 9.81, "timestamp": 210.35})
                    self.assertEqual(ws.receive_json()["event"], "STEP_UPDATE")
                    ws.send_json({"ax": 0.0, "ay": 0.0, "az": 9.81, "timestamp": 210.70})
                    self.assertEqual(ws.receive_json()["event"], "SOS_VERIFY")

                esc_res = client.post("/api/v1/sos/escalate", json={"force": True}).json()
                self.assertEqual(esc_res["status"], "ESCALATED")
                self.assertIn("Nguyen Van A", esc_res["local_alarm_text"])
                self.assertGreater(mock_post.call_count, pre_esc_posts)

        after_logs = snapshot_lifestyle_logs()
        self.assertEqual(before_logs, after_logs, "Tier 4 session leaked writes to train_data/raw/lifestyle_logs/")


if __name__ == "__main__":
    unittest.main(verbosity=2)
