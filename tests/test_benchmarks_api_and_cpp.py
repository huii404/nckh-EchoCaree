"""Comparative R2 optimization benchmarks for API, C++ bridge, Geo, AuthDB, EventLogger, AlertRouter, and Notifier (BENCH-01..BENCH-09)."""

from __future__ import annotations

import asyncio
import copy
import ctypes
import importlib.util
import io
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import tracemalloc
import types
import unittest
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import requests
from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from api.alert_router import AlertRouter
from api.auth_db import AuthDatabase
from api.cpp_core import TrafficController, is_cpp_available
from api.event_logger import DemoEventLogger
from api.medical_geo import _fetch_nominatim_medical, _format_osm_address, _haversine_m
from lifestyle_tracker.step_counter import PhoneSensorStepCounter
from sos_engine.notifier import CaregiverNotifier


# ---------------------------------------------------------------------------
# Optimized Prototypes (isolated in tests/, production code untouched)
# ---------------------------------------------------------------------------


class ReusableBufferTrafficController(TrafficController):
    """BENCH-01 prototype: preallocated ctypes buffer + ctypes.string_at (zero per-call 4MB alloc / list slice)."""

    def __init__(self, cam_capacity: int = 2, interactive_capacity: int = 16, max_bytes: int = 4 * 1024 * 1024):
        super().__init__(cam_capacity=cam_capacity, interactive_capacity=interactive_capacity)
        self._buf_cap = max_bytes
        self._buf = (ctypes.c_uint8 * max_bytes)()
        self._lane = ctypes.c_int()
        self._frame_id = ctypes.c_int64()
        self._out_len = ctypes.c_int()
        self.c_alloc_bytes = max_bytes if (self._handle and self._lib) else 0

    def pop(self, max_bytes: int = 4 * 1024 * 1024) -> Optional[Tuple[int, int, bytes]]:
        if self._handle and self._lib:
            if max_bytes > self._buf_cap:
                self._buf = (ctypes.c_uint8 * max_bytes)()
                self._buf_cap = max_bytes
                self.c_alloc_bytes += max_bytes
            ok = self._lib.tc_pop(
                self._handle,
                ctypes.byref(self._lane),
                ctypes.byref(self._frame_id),
                self._buf,
                max_bytes,
                ctypes.byref(self._out_len),
            )
            if ok != 1:
                return None
            n = min(self._out_len.value, max_bytes)
            return self._lane.value, self._frame_id.value, ctypes.string_at(self._buf, n)
        if not self._py_fallback:
            return None
        return self._py_fallback.pop(0)


class DeltaThrottledDashboardBroadcaster:
    """BENCH-02 prototype: only build & broadcast full snapshot on state delta or heartbeat expiry."""

    def __init__(self, snapshot_builder, state_key_fn, clients, heartbeat_sec: float = 2.0):
        self._build_snapshot = snapshot_builder
        self._state_key_fn = state_key_fn
        self._clients = clients
        self._heartbeat_sec = heartbeat_sec
        self._last_key: Optional[Tuple[Any, ...]] = None
        self._last_sent_t: Optional[float] = None

    async def maybe_broadcast(self, now_t: float) -> bool:
        if not self._clients:
            return False
        cur_key = self._state_key_fn()
        heartbeat_due = self._last_sent_t is None or (now_t - self._last_sent_t) >= self._heartbeat_sec
        if cur_key == self._last_key and not heartbeat_due:
            return False
        snapshot = self._build_snapshot()
        dead = []
        for ws in list(self._clients):
            try:
                await ws.send_json({"event": "DASHBOARD_UPDATE", "data": snapshot})
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)
        self._last_key = cur_key
        self._last_sent_t = now_t
        return True


class EventDrivenPhoneAiWorker:
    """BENCH-03 prototype: asyncio.Event-driven phone AI worker with zero idle polling."""

    def __init__(self, infer_fn, phone_sockets, dashboard_sockets, cooldown_sec: float = 0.20):
        self._infer_fn = infer_fn
        self._phone_sockets = phone_sockets
        self._dashboard_sockets = dashboard_sockets
        self._cooldown_sec = cooldown_sec
        self._frame_event = asyncio.Event()
        self._latest_frame: Optional[bytes] = None
        self._last_ai_time: float = 0.0
        self.idle_wakeups = 0
        self.frames_processed = 0

    def push_frame(self, frame_bytes: bytes) -> None:
        self._latest_frame = frame_bytes
        self._frame_event.set()

    async def run(self) -> None:
        while True:
            await self._frame_event.wait()
            self._frame_event.clear()
            if self._latest_frame is None or len(self._phone_sockets) == 0:
                self.idle_wakeups += 1
                continue
            now = time.perf_counter()
            elapsed = now - self._last_ai_time
            if self._last_ai_time > 0.0 and elapsed < self._cooldown_sec:
                await asyncio.sleep(self._cooldown_sec - elapsed)
            frame_bytes = self._latest_frame
            self._latest_frame = None
            self._last_ai_time = time.perf_counter()

            ai_res = await asyncio.to_thread(self._infer_fn, frame_bytes)
            if not ai_res or len(self._phone_sockets) == 0:
                continue
            self.frames_processed += 1
            payload = json.dumps({"type": "AI_DETECTION", "data": ai_res}, ensure_ascii=False)
            for db in list(self._dashboard_sockets):
                await db.send_text(payload)


class LRUTTSCache:
    """BENCH-04 prototype: OrderedDict LRU TTS cache matching 121-entry capacity."""

    def __init__(self, max_size: int = 121):
        self._max_size = max_size
        self._cache: "OrderedDict[str, bytes]" = OrderedDict()

    def get(self, clean_text: str) -> Optional[bytes]:
        val = self._cache.get(clean_text)
        if val is None:
            return None
        self._cache.move_to_end(clean_text)
        return val

    def set(self, clean_text: str, audio_bytes: bytes) -> None:
        self._cache[clean_text] = audio_bytes
        self._cache.move_to_end(clean_text)
        while len(self._cache) > self._max_size:
            self._cache.popitem(last=False)


def create_lazy_lifespan_app(pipeline_factory, vision_factory) -> FastAPI:
    """BENCH-05 prototype: FastAPI app factory deferring heavy model & warmup init to lifespan."""
    state: Dict[str, Any] = {"pipeline": None, "unified_ai": None, "initialized": False}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        pl = pipeline_factory()
        uv = vision_factory(pl)
        warmup_arr = np.full((120, 160, 3), 240, dtype=np.uint8)
        pl.medicine_checker.evaluate_medicine(image=warmup_arr)
        pl.currency_recognizer.predict(warmup_arr)
        state["pipeline"] = pl
        state["unified_ai"] = uv
        state["initialized"] = True
        try:
            yield
        finally:
            state["initialized"] = False

    opt_app = FastAPI(title="nckh-EchoCaree Lazy Lifespan", lifespan=lifespan)

    @opt_app.get("/health")
    def health() -> Dict[str, Any]:
        pl = state["pipeline"]
        return {
            "status": "ok",
            "mode": "demo_prototype",
            "is_demo_data": True,
            "hardware": getattr(pl, "hardware", {}) if pl is not None else {},
            "initialized": state["initialized"],
        }

    return opt_app


class ParallelCachedMedicalGeo:
    """BENCH-06 prototype: ThreadPoolExecutor parallel Nominatim queries + spatial grid TTL cache."""

    _KEYWORDS = (("bệnh viện", "hospital"), ("phòng khám", "clinic"), ("nhà thuốc", "pharmacy"))
    _TYPE_VI = {
        "hospital": "Bệnh viện",
        "clinic": "Phòng khám",
        "pharmacy": "Nhà thuốc",
        "doctors": "Phòng khám",
    }

    def __init__(self, urlopen_fn, ttl_sec: float = 60.0):
        self._urlopen = urlopen_fn
        self._ttl_sec = ttl_sec
        self._cache: Dict[Tuple[float, float, int], Tuple[float, List[Dict[str, Any]]]] = {}

    def _query_one(self, kw: str, amenity: str, viewbox: str) -> Tuple[str, List[Dict[str, Any]]]:
        import urllib.parse
        import urllib.request

        q = urllib.parse.quote(kw)
        url = (
            f"https://nominatim.openstreetmap.org/search?format=jsonv2&addressdetails=1"
            f"&q={q}&viewbox={viewbox}&bounded=1&limit=10&accept-language=vi"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "nckh-EchoCaree/1.0"})
        with self._urlopen(req, timeout=5.0) as resp:
            return amenity, json.loads(resp.read().decode("utf-8"))

    def fetch(self, lat: float, lng: float, radius_m: int) -> List[Dict[str, Any]]:
        import urllib.parse

        cache_key = (round(lat, 3), round(lng, 3), int(radius_m))
        now = time.monotonic()
        cached = self._cache.get(cache_key)
        if cached and (now - cached[0]) < self._ttl_sec:
            recalculated: List[Dict[str, Any]] = []
            for base in cached[1]:
                dist_m = _haversine_m(lat, lng, base["lat"], base["lng"])
                if dist_m > radius_m:
                    continue
                item = dict(base)
                item["distance_m"] = round(dist_m)
                item["distance_km"] = round(dist_m / 1000.0, 2)
                recalculated.append(item)
            recalculated.sort(key=lambda x: x["distance_m"])
            return recalculated[:15]

        dlat = radius_m / 111320.0
        dlng = radius_m / (111320.0 * max(0.2, abs(__import__("math").cos(__import__("math").radians(lat)))))
        viewbox = f"{lng - dlng},{lat + dlat},{lng + dlng},{lat - dlat}"

        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(self._query_one, kw, amenity, viewbox) for kw, amenity in self._KEYWORDS]
            batches = [f.result() for f in futures]

        seen_names = set()
        items: List[Dict[str, Any]] = []
        for amenity, rows in batches:
            for r in rows:
                elat = float(r.get("lat"))
                elng = float(r.get("lon"))
                dist_m = _haversine_m(lat, lng, elat, elng)
                if dist_m > radius_m:
                    continue
                name = str(r.get("name") or "").strip() or str(r.get("display_name") or "").split(",")[0].strip()
                if not name or name.lower() in seen_names:
                    continue
                seen_names.add(name.lower())
                addr = _format_osm_address(r.get("address") or {}) or str(r.get("display_name") or "")
                q_dest = urllib.parse.quote(f"{name}, {addr}" if addr else f"{elat},{elng}")
                items.append({
                    "name": name,
                    "type": amenity,
                    "type_vi": self._TYPE_VI.get(amenity, "Cơ sở y tế"),
                    "lat": elat,
                    "lng": elng,
                    "distance_m": round(dist_m),
                    "distance_km": round(dist_m / 1000.0, 2),
                    "address": addr,
                    "phone": "",
                    "maps_url": f"https://www.google.com/maps/dir/?api=1&destination={elat},{elng}&destination_place_id=&travelmode=driving&query={q_dest}",
                })
        items.sort(key=lambda x: x["distance_m"])
        self._cache[cache_key] = (now, [dict(it) for it in items])
        return items[:15]


class PersistentWalAuthDatabase(AuthDatabase):
    """BENCH-07 prototype: single persistent locked SQLite connection with WAL + synchronous=NORMAL."""

    def __init__(self, db_path: Path, default_profile_path: Optional[Path] = None):
        self._conn: Optional[sqlite3.Connection] = None
        super().__init__(db_path=db_path, default_profile_path=default_profile_path)

    def _get_or_open(self) -> sqlite3.Connection:
        if self._conn is None:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            conn.execute("PRAGMA foreign_keys = ON;")
            self._conn = conn
        return self._conn

    @contextmanager
    def _db(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = self._get_or_open()
            with conn:
                yield conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


def tail_recent_logs(log_file: Path, limit: int = 50, chunk_size: int = 8192) -> Tuple[List[Dict[str, Any]], int]:
    """BENCH-08 prototype: bounded reverse-seek binary tail reader returning (parsed_records, bytes_read)."""
    if not log_file.exists():
        return [], 0
    n_limit = max(1, limit)
    bytes_read = 0
    with log_file.open("rb") as fh:
        fh.seek(0, os.SEEK_END)
        file_size = fh.tell()
        if file_size == 0:
            return [], 0
        pos = file_size
        chunks: Deque[bytes] = deque()
        newline_count = 0
        # Need n_limit + 1 newlines (accounting for potential trailing '\n') to capture full n_limit lines
        target_newlines = n_limit + 1
        while pos > 0 and newline_count < target_newlines:
            read_size = min(chunk_size, pos)
            pos -= read_size
            fh.seek(pos)
            block = fh.read(read_size)
            bytes_read += len(block)
            chunks.appendleft(block)
            newline_count += block.count(b"\n")

    tail_bytes = b"".join(chunks)
    lines = tail_bytes.decode("utf-8").splitlines()
    recent = lines[-n_limit:]
    parsed: List[Dict[str, Any]] = []
    for line in recent:
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return parsed, bytes_read


class PooledCaregiverNotifier(CaregiverNotifier):
    """BENCH-09 prototype: persistent requests.Session + bounded deque(maxlen=50) + single record copy."""

    def __init__(self, *args, max_history: int = 50, **kwargs):
        super().__init__(*args, **kwargs)
        self._session = requests.Session()
        self.sent_alerts: Deque[Dict[str, Any]] = deque(maxlen=max_history)  # type: ignore[assignment]

    def close(self) -> None:
        self._session.close()

    def send_alert(
        self,
        alert_type: str,
        message: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        extra_copy = dict(extra) if extra is not None else {}
        ts_iso = datetime.now(timezone.utc).isoformat()
        wire_payload: Dict[str, Any] = {
            "timestamp": ts_iso,
            "alert_type": alert_type,
            "message": message,
            "extra": extra_copy,
        }
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self._push_token:
            headers["Authorization"] = f"Bearer {self._push_token}"

        delivered = False
        status_code: Optional[int] = None
        error: Optional[str] = None
        attempts = 0

        if not self.endpoint.lower().startswith(("http://", "https://")):
            error = "Endpoint webhook không hợp lệ hoặc chưa được cấu hình."
        else:
            total_attempts = self.max_retries + 1
            for attempt in range(1, total_attempts + 1):
                attempts = attempt
                try:
                    resp = self._session.post(
                        self.endpoint,
                        json=wire_payload,
                        headers=headers,
                        timeout=self.timeout_sec,
                    )
                    status_code = int(resp.status_code)
                    if 200 <= status_code < 300:
                        delivered = True
                        error = None
                        break
                    error = f"HTTP {status_code}"
                    if status_code == 429 or status_code >= 500:
                        if attempt < total_attempts and self.retry_backoff_sec > 0:
                            time.sleep(self.retry_backoff_sec * attempt)
                        continue
                    break
                except (requests.Timeout, requests.ConnectionError, requests.RequestException) as exc:
                    status_code = None
                    error = self._sanitize_error(f"{type(exc).__name__}: {exc}")
                    if attempt < total_attempts and self.retry_backoff_sec > 0:
                        time.sleep(self.retry_backoff_sec * attempt)
                except Exception as exc:
                    status_code = None
                    error = self._sanitize_error(f"{type(exc).__name__}: {exc}")
                    break

        record: Dict[str, Any] = {
            "timestamp": ts_iso,
            "alert_type": alert_type,
            "message": message,
            "extra": extra_copy,
            "endpoint": self.endpoint,
            "delivered": delivered,
            "status_code": status_code,
            "error": error,
            "attempts": attempts,
        }
        record = self._sanitize_record(record)
        with self._lock:
            self.sent_alerts.append(record)
        return record


class BoundedAlertRouter(AlertRouter):
    """Extra prototype: prunes expired dedupe keys and bounds _last_seen capacity."""

    def __init__(self, dedupe_window_sec: float = 5.0, max_keys: int = 128):
        super().__init__(dedupe_window_sec=dedupe_window_sec)
        self._max_keys = max(1, int(max_keys))

    def route_alert(self, *args, **kwargs) -> Dict[str, Any]:
        window = self.dedupe_window_sec if kwargs.get("dedupe_window_sec") is None else max(0.0, float(kwargs["dedupe_window_sec"]))
        now_mono = time.monotonic()
        if window > 0.0 and len(self._last_seen) >= self._max_keys:
            expired = [k for k, (t0, _) in self._last_seen.items() if (now_mono - t0) >= window]
            for k in expired:
                del self._last_seen[k]
        result = super().route_alert(*args, **kwargs)
        while len(self._last_seen) > self._max_keys:
            oldest_key = next(iter(self._last_seen))
            del self._last_seen[oldest_key]
        return result


# ---------------------------------------------------------------------------
# Benchmark Test Suite
# ---------------------------------------------------------------------------


class TestBenchmarksApiAndCpp(unittest.TestCase):
    """Comparative benchmarks for BENCH-01..BENCH-09 + bounded AlertRouter."""

    _tmp_dir: tempfile.TemporaryDirectory
    _srv: Any
    _orig_import_ms: float
    _orig_init_calls: int
    _fake_pipeline_factory: Any
    _fake_vision_factory: Any

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory(prefix="echocaree_bench_srv_")
        tmp_root = Path(cls._tmp_dir.name)
        log_dir = tmp_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        db_path = tmp_root / "echocaree.db"

        init_counter = {"pipeline": 0, "vision": 0, "warmup_med": 0, "warmup_cur": 0}

        def make_fake_pipeline(*_args, **_kwargs):
            init_counter["pipeline"] += 1
            time.sleep(0.015)  # deterministic simulated heavy init cost
            pl = MagicMock()
            pl.step_counter = PhoneSensorStepCounter()
            pl.config = {
                "lifestyle_baseline": {"typical_wakeup_time": "06:30"},
                "user_profile": {"full_name": "Bà Lan", "age": 70, "blood_type": "O+"},
                "emergency_contacts_priority": [{"name": "Con gái", "phone": "0900000001"}],
            }
            pl.hardware = {"device": "cpu", "threads": 4}
            pl.sos_engine.get_state.return_value = {"status": "IDLE"}
            pl.handle_fall_or_sos.return_value = {"status": "VERIFYING", "countdown_sec": 10}
            pl.localizer.map_valid = True
            pl.localizer.map_errors = []
            pl.localizer.room_bounds = {"width": 10.0, "height": 10.0}
            pl.localizer.landmarks = {}

            def _eval_med(*_a, **_kw):
                init_counter["warmup_med"] += 1
                return {"status": "OK", "medicine_name": "Demo"}

            def _pred_cur(*_a, **_kw):
                init_counter["warmup_cur"] += 1
                return {"denomination": 0, "confidence": 0.0}

            pl.medicine_checker.evaluate_medicine.side_effect = _eval_med
            pl.currency_recognizer.predict.side_effect = _pred_cur
            return pl

        def make_fake_vision(*_args, **_kwargs):
            init_counter["vision"] += 1
            time.sleep(0.015)  # deterministic simulated YOLO init cost
            uv = MagicMock()
            uv.process_frame_auto.return_value = {"boxes": [], "danger_proximity": False}
            return uv

        cls._fake_pipeline_factory = staticmethod(make_fake_pipeline)
        cls._fake_vision_factory = staticmethod(make_fake_vision)

        fake_mp_mod = types.ModuleType("main_pipeline")
        fake_mp_mod.BlindAssistPipeline = make_fake_pipeline  # type: ignore[attr-defined]

        fake_uve_mod = types.ModuleType("context_brain.unified_vision_engine")
        fake_uve_mod.UnifiedVisionEngine = make_fake_vision  # type: ignore[attr-defined]

        class _IsolatedLogger(DemoEventLogger):
            def __init__(self, log_dir: Path = log_dir):
                super().__init__(log_dir=tmp_root / "logs")

        class _IsolatedAuthDB(AuthDatabase):
            def __init__(self, db_path: Path = db_path, default_profile_path: Optional[Path] = None):
                super().__init__(db_path=tmp_root / "echocaree.db", default_profile_path=default_profile_path)

        class _FakeGeoSearch:
            def search_nearby(self, *_a, **_kw):
                return {"facilities": []}

        server_path = CODE / "api" / "server.py"
        spec = importlib.util.spec_from_file_location("bench_api_server_isolated", str(server_path))
        assert spec is not None and spec.loader is not None
        srv_mod = importlib.util.module_from_spec(spec)

        with (
            patch.dict(
                sys.modules,
                {
                    "main_pipeline": fake_mp_mod,
                    "context_brain.unified_vision_engine": fake_uve_mod,
                },
            ),
            patch("api.event_logger.DemoEventLogger", _IsolatedLogger),
            patch("api.auth_db.AuthDatabase", _IsolatedAuthDB),
            patch("api.geo_search.FastSpatialMedicalSearch", _FakeGeoSearch),
        ):
            t0 = time.perf_counter()
            spec.loader.exec_module(srv_mod)
            cls._orig_import_ms = (time.perf_counter() - t0) * 1000.0

        cls._srv = srv_mod
        cls._orig_init_calls = (
            init_counter["pipeline"]
            + init_counter["vision"]
            + init_counter["warmup_med"]
            + init_counter["warmup_cur"]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._srv = None
        cls._tmp_dir.cleanup()

    def test_bench_01_traffic_controller_pop_buffer(self) -> None:
        """[BENCH-01] TrafficController.pop() 4MB alloc + slice vs preallocated buffer + string_at."""
        payload = b"x" * 30_000
        n_items = 100
        n_empty = 50
        max_bytes = 4 * 1024 * 1024

        # Functional parity check across all 3 lanes + empty queue + stats
        orig_tc = TrafficController(cam_capacity=2, interactive_capacity=8)
        opt_tc = ReusableBufferTrafficController(cam_capacity=2, interactive_capacity=8, max_bytes=max_bytes)

        for tc in (orig_tc, opt_tc):
            tc.push(TrafficController.LANE_CAMERA_BG, 10, b"cam10")
            tc.push(TrafficController.LANE_CAMERA_BG, 11, b"cam11")
            tc.push(TrafficController.LANE_CAMERA_BG, 12, b"cam12")  # drops cam10 (ring cap=2)
            tc.push(TrafficController.LANE_INTERACTIVE, 20, b"inter20")
            tc.push(TrafficController.LANE_SOS, 30, b"sos30")

        self.assertEqual(orig_tc.stats(), opt_tc.stats())
        orig_seq = [orig_tc.pop() for _ in range(5)]
        opt_seq = [opt_tc.pop() for _ in range(5)]
        self.assertEqual(orig_seq, opt_seq)
        self.assertIsNone(orig_seq[-1])

        # Benchmark original pop
        tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        for i in range(n_items):
            orig_tc.push(TrafficController.LANE_CAMERA_BG, i, payload)
            res = orig_tc.pop(max_bytes=max_bytes)
            assert res is not None
        for _ in range(n_empty):
            self.assertIsNone(orig_tc.pop(max_bytes=max_bytes))
        orig_ms = (time.perf_counter() - t0) * 1000.0
        _, orig_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Benchmark optimized pop
        tracemalloc.start()
        tracemalloc.reset_peak()
        t0 = time.perf_counter()
        for i in range(n_items):
            opt_tc.push(TrafficController.LANE_CAMERA_BG, i, payload)
            res = opt_tc.pop(max_bytes=max_bytes)
            assert res is not None
        for _ in range(n_empty):
            self.assertIsNone(opt_tc.pop(max_bytes=max_bytes))
        opt_ms = (time.perf_counter() - t0) * 1000.0
        _, opt_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        orig_c_mb = ((n_items + n_empty) * max_bytes) / (1024 * 1024) if is_cpp_available() else 0.0
        opt_c_mb = opt_tc.c_alloc_bytes / (1024 * 1024)
        orig_peak_kb = orig_peak_bytes / 1024.0
        opt_peak_kb = opt_peak_bytes / 1024.0
        speedup = orig_ms / max(opt_ms, 1e-6)

        print(
            f"[BENCH-01] TrafficController.pop(): "
            f"Original={orig_ms:.2f}ms ({orig_peak_kb:.1f}KB py, {orig_c_mb:.0f}MB C-alloc) | "
            f"Optimized={opt_ms:.2f}ms ({opt_peak_kb:.1f}KB py, {opt_c_mb:.0f}MB C-alloc) | "
            f"Delta/Speedup={speedup:.1f}x faster"
        )

        self.assertLess(opt_peak_kb, orig_peak_kb * 0.25)
        if is_cpp_available():
            self.assertLess(opt_c_mb, orig_c_mb * 0.05)
        self.assertLess(opt_ms, orig_ms)

    def test_bench_02_ws_dashboard_broadcast_throttling(self) -> None:
        """[BENCH-02] 10Hz unconditional WS full-snapshot broadcast vs delta+heartbeat throttled."""
        srv = self._srv

        class _FakeWs:
            def __init__(self) -> None:
                self.messages: List[Dict[str, Any]] = []
                self.bytes_sent = 0

            async def send_json(self, data: Dict[str, Any]) -> None:
                raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
                self.bytes_sent += len(raw)
                self.messages.append(data)

        # Build 100x 10Hz samples (10 seconds): 5 distinct walking step peaks separated by stationary ticks
        step_ticks = {10, 25, 40, 55, 70}
        samples: List[Dict[str, float]] = []
        for i in range(100):
            ts = 1000.0 + i * 0.1
            if i in step_ticks:
                samples.append({"ax": 0.0, "ay": 0.0, "az": 15.5, "timestamp": ts})
            else:
                samples.append({"ax": 0.0, "ay": 0.0, "az": 9.3, "timestamp": ts})

        def _reset_server_sensor_state() -> None:
            srv.pipeline.step_counter.reset()
            srv.caregiver_state["alerts"] = []
            srv.caregiver_state["medicine_logs"] = []
            srv.caregiver_state["latest_location"] = None
            srv.caregiver_ws_clients.clear()

        async def _run_original() -> Tuple[int, int, int, float, int, str]:
            _reset_server_sensor_state()
            clients = [_FakeWs(), _FakeWs()]
            for c in clients:
                srv.caregiver_ws_clients.add(c)
            builds = 0
            real_builder = srv.build_dashboard_snapshot

            def _counting_builder():
                nonlocal builds
                builds += 1
                return real_builder()

            with patch.object(srv, "build_dashboard_snapshot", side_effect=_counting_builder):
                t0 = time.perf_counter()
                for s in samples:
                    resp = srv.process_sensor_message(s)
                    if resp.get("event") in ("SOS_VERIFY", "STEP_UPDATE"):
                        await srv.broadcast_dashboard_update()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

            msgs_sent = sum(len(c.messages) for c in clients)
            bytes_sent = sum(c.bytes_sent for c in clients)
            final_snap = clients[0].messages[-1]["data"]
            return msgs_sent, builds, bytes_sent, elapsed_ms, final_snap["step_counter"]["total_steps"], final_snap["sos_state"]["status"]

        async def _run_optimized() -> Tuple[int, int, int, float, int, str]:
            _reset_server_sensor_state()
            clients = [_FakeWs(), _FakeWs()]
            client_set = set(clients)
            builds = 0
            real_builder = srv.build_dashboard_snapshot

            def _counting_builder():
                nonlocal builds
                builds += 1
                return real_builder()

            def _state_key() -> Tuple[Any, ...]:
                loc = srv.caregiver_state.get("latest_location")
                loc_key = (loc.get("lat"), loc.get("lng")) if isinstance(loc, dict) else None
                return (
                    srv.pipeline.step_counter.total_steps,
                    srv.pipeline.sos_engine.get_state().get("status"),
                    len(srv.caregiver_state.get("alerts", [])),
                    len(srv.caregiver_state.get("medicine_logs", [])),
                    loc_key,
                )

            broadcaster = DeltaThrottledDashboardBroadcaster(
                snapshot_builder=_counting_builder,
                state_key_fn=_state_key,
                clients=client_set,
                heartbeat_sec=2.0,
            )

            t0 = time.perf_counter()
            for s in samples:
                resp = srv.process_sensor_message(s)
                if resp.get("event") in ("SOS_VERIFY", "STEP_UPDATE"):
                    await broadcaster.maybe_broadcast(s["timestamp"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            msgs_sent = sum(len(c.messages) for c in clients)
            bytes_sent = sum(c.bytes_sent for c in clients)
            final_snap = clients[0].messages[-1]["data"]
            return msgs_sent, builds, bytes_sent, elapsed_ms, final_snap["step_counter"]["total_steps"], final_snap["sos_state"]["status"]

        orig_msgs, orig_builds, orig_bytes, orig_ms, orig_steps, orig_sos = asyncio.run(_run_original())
        opt_msgs, opt_builds, opt_bytes, opt_ms, opt_steps, opt_sos = asyncio.run(_run_optimized())

        # Equivalence assertions
        self.assertEqual(orig_steps, 5)
        self.assertEqual(opt_steps, orig_steps)
        self.assertEqual(opt_sos, orig_sos)

        reduction_pct = (1.0 - (opt_msgs / max(orig_msgs, 1))) * 100.0
        print(
            f"[BENCH-02] 10Hz WS Dashboard Broadcast: "
            f"Original={orig_msgs} msgs/{orig_bytes}B ({orig_ms:.2f}ms) | "
            f"Optimized={opt_msgs} msgs/{opt_bytes}B ({opt_ms:.2f}ms) | "
            f"Delta/Speedup=-{reduction_pct:.1f}% WS traffic"
        )

        self.assertEqual(orig_msgs, 200)
        self.assertLessEqual(opt_msgs, 24)
        self.assertLess(opt_bytes, orig_bytes * 0.15)
        self.assertLess(opt_builds, orig_builds * 0.15)
        self.assertLess(opt_ms, orig_ms)

    def test_bench_03_phone_ai_worker_event_driven(self) -> None:
        """[BENCH-03] _phone_ai_worker_loop 30ms busy-poll vs asyncio.Event signaling."""
        srv = self._srv
        ok, enc = cv2.imencode(".jpg", np.zeros((32, 32, 3), dtype=np.uint8))
        self.assertTrue(ok)
        jpg_bytes = enc.tobytes()

        expected_det = {
            "boxes": [{"type": "OBJECT", "label_vi": "Cái ly", "confidence": 0.9}],
            "danger_proximity": False,
        }

        class _FakeTextWs:
            def __init__(self) -> None:
                self.texts: List[str] = []
                self.timestamps: List[float] = []

            async def send_text(self, txt: str) -> None:
                self.texts.append(txt)
                self.timestamps.append(time.perf_counter())

        async def _run_original() -> Tuple[int, float, List[Dict[str, Any]]]:
            srv.phone_stream_sockets.clear()
            srv.dashboard_feed_sockets.clear()
            srv._latest_phone_frame = None
            srv._last_phone_ai_time = 0.0
            srv._active_search_target = None
            srv._phone_ai_mode = "auto"

            phone_ws = _FakeTextWs()
            dash_ws = _FakeTextWs()
            srv.phone_stream_sockets.add(phone_ws)
            srv.dashboard_feed_sockets.add(dash_ws)

            idle_wakeups = 0
            real_sleep = asyncio.sleep

            async def _counting_sleep(sec: float):
                nonlocal idle_wakeups
                if srv._latest_phone_frame is None and len(dash_ws.texts) == 0:
                    idle_wakeups += 1
                await real_sleep(sec)

            with (
                patch.object(srv.unified_ai, "process_frame_auto", side_effect=lambda *_a, **_kw: dict(expected_det)),
                patch.object(srv.asyncio, "sleep", _counting_sleep),
            ):
                task = asyncio.create_task(srv._phone_ai_worker_loop())
                try:
                    await real_sleep(0.25)  # idle window -> 30ms busy-poll wakes >= 6 times
                    push_times: List[float] = []
                    for frame_idx in range(2):
                        push_times.append(time.perf_counter())
                        srv._latest_phone_frame = jpg_bytes
                        # Wait until detection arrives
                        deadline = time.perf_counter() + 0.5
                        prev_n = len(dash_ws.texts)
                        while len(dash_ws.texts) == prev_n and time.perf_counter() < deadline:
                            await real_sleep(0.002)
                        if frame_idx == 0:
                            await real_sleep(0.21)  # clear 0.20s cooldown before 2nd frame
                finally:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                    srv.phone_stream_sockets.clear()
                    srv.dashboard_feed_sockets.clear()
                    srv._latest_phone_frame = None

            latencies_ms = [
                (emit_t - push_t) * 1000.0 for push_t, emit_t in zip(push_times, dash_ws.timestamps)
            ]
            avg_lat_ms = sum(latencies_ms) / max(len(latencies_ms), 1)
            parsed = [json.loads(t) for t in dash_ws.texts]
            return idle_wakeups, avg_lat_ms, parsed

        async def _run_optimized() -> Tuple[int, float, List[Dict[str, Any]]]:
            phone_sockets = {_FakeTextWs()}
            dash_ws = _FakeTextWs()
            dash_sockets = {dash_ws}

            def _infer(b: bytes) -> Optional[Dict[str, Any]]:
                arr = np.frombuffer(b, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    return None
                return dict(expected_det)

            worker = EventDrivenPhoneAiWorker(
                infer_fn=_infer,
                phone_sockets=phone_sockets,
                dashboard_sockets=dash_sockets,
                cooldown_sec=0.20,
            )
            task = asyncio.create_task(worker.run())
            try:
                await asyncio.sleep(0.25)  # idle window -> 0 wakeups
                push_times: List[float] = []
                for frame_idx in range(2):
                    push_times.append(time.perf_counter())
                    worker.push_frame(jpg_bytes)
                    deadline = time.perf_counter() + 0.5
                    prev_n = len(dash_ws.texts)
                    while len(dash_ws.texts) == prev_n and time.perf_counter() < deadline:
                        await asyncio.sleep(0.001)
                    if frame_idx == 0:
                        await asyncio.sleep(0.21)
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

            latencies_ms = [
                (emit_t - push_t) * 1000.0 for push_t, emit_t in zip(push_times, dash_ws.timestamps)
            ]
            avg_lat_ms = sum(latencies_ms) / max(len(latencies_ms), 1)
            parsed = [json.loads(t) for t in dash_ws.texts]
            return worker.idle_wakeups, avg_lat_ms, parsed

        orig_wakeups, orig_lat_ms, orig_msgs = asyncio.run(_run_original())
        opt_wakeups, opt_lat_ms, opt_msgs = asyncio.run(_run_optimized())

        # Equivalence assertions
        self.assertEqual(len(orig_msgs), 2)
        self.assertEqual(len(opt_msgs), 2)
        self.assertEqual(orig_msgs, opt_msgs)
        self.assertEqual(opt_msgs[0]["type"], "AI_DETECTION")

        print(
            f"[BENCH-03] Phone AI Worker Loop: "
            f"Original={orig_wakeups} idle wakeups / {orig_lat_ms:.2f}ms dispatch | "
            f"Optimized={opt_wakeups} idle wakeups / {opt_lat_ms:.2f}ms dispatch | "
            f"Delta/Speedup=-{orig_wakeups} idle wakeups"
        )

        self.assertGreaterEqual(orig_wakeups, 6)
        self.assertEqual(opt_wakeups, 0)
        self.assertLess(opt_lat_ms, orig_lat_ms)

    def test_bench_04_tts_cache_fifo_vs_lru(self) -> None:
        """[BENCH-04] _TTS_CACHE FIFO eviction vs OrderedDict LRU eviction."""
        srv = self._srv
        hot_phrases = [f"Cảnh báo vật cản số {i}" for i in range(10)]
        cold_phrases = [f"Thông báo chi tiết thuốc số {i}" for i in range(250)]
        # Interleave: 250 cold + 250 hot = 500 total requests; hot phrases appear regularly across cold evictions
        workload: List[str] = []
        for idx in range(250):
            workload.append(hot_phrases[idx % len(hot_phrases)])
            workload.append(cold_phrases[idx])

        misses = {"orig": 0, "opt": 0}

        class _FakeCommunicate:
            def __init__(self, text: str, _voice: str, rate: str = "+8%"):
                self.text = text

            async def stream(self):
                misses["orig"] += 1
                yield {"type": "audio", "data": b"mp3:" + self.text.encode("utf-8")}

        fake_edge_tts = types.ModuleType("edge_tts")
        fake_edge_tts.Communicate = _FakeCommunicate  # type: ignore[attr-defined]

        async def _run_original() -> List[bytes]:
            srv._TTS_CACHE.clear()
            out: List[bytes] = []
            with patch.dict(sys.modules, {"edge_tts": fake_edge_tts}):
                for phrase in workload:
                    resp = await srv.synthesize_vietnamese_tts(text=phrase)
                    out.append(bytes(resp.body))
            return out

        def _run_optimized() -> List[bytes]:
            lru = LRUTTSCache(max_size=121)
            out: List[bytes] = []
            for phrase in workload:
                clean = " ".join(phrase.strip().split())
                hit = lru.get(clean)
                if hit is not None:
                    out.append(hit)
                else:
                    misses["opt"] += 1
                    audio = b"mp3:" + clean.encode("utf-8")
                    lru.set(clean, audio)
                    out.append(audio)
            return out

        orig_outputs = asyncio.run(_run_original())
        opt_outputs = _run_optimized()

        # Equivalence assertions
        self.assertEqual(len(orig_outputs), 500)
        self.assertEqual(orig_outputs, opt_outputs)

        orig_hit_rate = (len(workload) - misses["orig"]) / len(workload) * 100.0
        opt_hit_rate = (len(workload) - misses["opt"]) / len(workload) * 100.0

        print(
            f"[BENCH-04] TTS Cache FIFO vs LRU: "
            f"Original={misses['orig']} misses ({orig_hit_rate:.1f}% hit) | "
            f"Optimized={misses['opt']} misses ({opt_hit_rate:.1f}% hit) | "
            f"Delta/Speedup=-{misses['orig'] - misses['opt']} misses (+{opt_hit_rate - orig_hit_rate:.1f}% hit rate)"
        )

        self.assertLess(misses["opt"], misses["orig"])
        self.assertGreater(opt_hit_rate, orig_hit_rate)

    def test_bench_05_server_startup_eager_vs_lifespan(self) -> None:
        """[BENCH-05] server.py eager module-import init/warmup vs lazy lifespan factory."""
        srv = self._srv
        self.assertNotIn("api.server", sys.modules)

        orig_client = TestClient(srv.app)
        orig_health = orig_client.get("/health")
        self.assertEqual(orig_health.status_code, 200)
        orig_json = orig_health.json()

        factory_inits = {"count": 0}

        def _counting_pipeline():
            factory_inits["count"] += 1
            return self._fake_pipeline_factory()

        def _counting_vision(pl):
            factory_inits["count"] += 1
            return self._fake_vision_factory(pl)

        t0 = time.perf_counter()
        opt_app = create_lazy_lifespan_app(_counting_pipeline, _counting_vision)
        opt_import_ms = (time.perf_counter() - t0) * 1000.0
        opt_import_init_calls = factory_inits["count"]

        with TestClient(opt_app) as opt_client:
            opt_health = opt_client.get("/health")
            self.assertEqual(opt_health.status_code, 200)
            opt_json = opt_health.json()
            self.assertTrue(opt_json["initialized"])

        # Equivalence assertions
        self.assertEqual(orig_json["status"], "ok")
        self.assertEqual(opt_json["status"], orig_json["status"])
        self.assertEqual(opt_json["mode"], orig_json["mode"])
        self.assertEqual(factory_inits["count"], 2)  # initialized lazily inside lifespan

        speedup = self._orig_import_ms / max(opt_import_ms, 1e-6)
        print(
            f"[BENCH-05] Server Startup Eager vs Lifespan: "
            f"Original={self._orig_import_ms:.2f}ms ({self._orig_init_calls} import-time init calls) | "
            f"Optimized={opt_import_ms:.2f}ms ({opt_import_init_calls} import-time init calls) | "
            f"Delta/Speedup={speedup:.1f}x faster import / 0 eager inits"
        )

        self.assertEqual(opt_import_init_calls, 0)
        self.assertGreaterEqual(self._orig_init_calls, 4)
        self.assertLess(opt_import_ms, self._orig_import_ms)

    def test_bench_06_medical_geo_sequential_vs_parallel_ttl(self) -> None:
        """[BENCH-06] medical_geo._fetch_nominatim_medical sequential vs parallel ThreadPool + Haversine/TTL cache."""
        import api.medical_geo as medical_geo_mod
        import urllib.parse

        synthetic_db = {
            "bệnh viện": [
                {
                    "name": "Bệnh viện Đa khoa Đà Nẵng",
                    "lat": "16.0725",
                    "lon": "108.2155",
                    "address": {"road": "Hải Phòng", "city_district": "Hải Châu", "city": "Đà Nẵng"},
                }
            ],
            "phòng khám": [
                {
                    "name": "Phòng khám Hải Châu",
                    "lat": "16.0705",
                    "lon": "108.2130",
                    "address": {"road": "Lê Duẩn", "city_district": "Hải Châu", "city": "Đà Nẵng"},
                }
            ],
            "nhà thuốc": [
                {
                    "name": "Nhà thuốc Long Châu",
                    "lat": "16.0738",
                    "lon": "108.2168",
                    "address": {"road": "Quang Trung", "city_district": "Hải Châu", "city": "Đà Nẵng"},
                }
            ],
        }

        call_lock = threading.Lock()
        http_calls = {"count": 0}

        class _FakeHttpResp:
            def __init__(self, payload_bytes: bytes) -> None:
                self._payload = payload_bytes

            def read(self) -> bytes:
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        def _mock_urlopen(req, timeout=5.0):
            time.sleep(0.025)  # deterministic 25ms simulated Nominatim RTT
            with call_lock:
                http_calls["count"] += 1
            parsed = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
            kw = parsed.get("q", [""])[0]
            rows = synthetic_db.get(kw, [])
            return _FakeHttpResp(json.dumps(rows, ensure_ascii=False).encode("utf-8"))

        queries = [
            (16.0718, 108.2144, 3000),
            (16.0719, 108.2143, 3000),
            (16.0718, 108.2144, 3000),
        ]

        # Original sequential uncached
        http_calls["count"] = 0
        orig_results: List[List[Dict[str, Any]]] = []
        with patch.object(medical_geo_mod.urllib.request, "urlopen", side_effect=_mock_urlopen):
            t0 = time.perf_counter()
            for lat, lng, rad in queries:
                orig_results.append(_fetch_nominatim_medical(lat, lng, rad))
            orig_ms = (time.perf_counter() - t0) * 1000.0
        orig_http_calls = http_calls["count"]

        # Optimized parallel + spatial grid TTL cache
        http_calls["count"] = 0
        opt_geo = ParallelCachedMedicalGeo(urlopen_fn=_mock_urlopen, ttl_sec=60.0)
        opt_results: List[List[Dict[str, Any]]] = []
        t0 = time.perf_counter()
        for lat, lng, rad in queries:
            opt_results.append(opt_geo.fetch(lat, lng, rad))
        opt_ms = (time.perf_counter() - t0) * 1000.0
        opt_http_calls = http_calls["count"]

        # Equivalence assertions
        for orig_list, opt_list in zip(orig_results, opt_results):
            self.assertEqual(orig_list, opt_list)
            self.assertEqual(len(opt_list), 3)

        speedup = orig_ms / max(opt_ms, 1e-6)
        print(
            f"[BENCH-06] Medical Geo Sequential vs Parallel+TTL: "
            f"Original={orig_ms:.2f}ms ({orig_http_calls} HTTP calls) | "
            f"Optimized={opt_ms:.2f}ms ({opt_http_calls} HTTP calls) | "
            f"Delta/Speedup={speedup:.1f}x faster"
        )

        self.assertEqual(orig_http_calls, 9)
        self.assertEqual(opt_http_calls, 3)
        self.assertLess(opt_ms, orig_ms * 0.35)

    def test_bench_07_auth_db_per_query_vs_persistent_wal(self) -> None:
        """[BENCH-07] AuthDatabase._db() per-query sqlite3.connect vs persistent locked WAL connection."""
        import api.auth_db as auth_db_mod

        with tempfile.TemporaryDirectory(prefix="echocaree_auth_bench_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            orig_db = AuthDatabase(tmp_path / "orig.db")
            opt_db = PersistentWalAuthDatabase(tmp_path / "opt.db")
            try:
                def _seed(db: AuthDatabase) -> Tuple[int, str]:
                    user = db.register_user(
                        username="caregiver_demo",
                        password="Password123!",
                        full_name="Nguyễn Văn A",
                        phone="0901234567",
                    )
                    uid = int(user["id"])
                    token = db.create_session(uid)
                    db.update_medical_profile(
                        uid,
                        full_name="Bà Lan",
                        age=72,
                        blood_type="A+",
                        chronic_conditions=["Cao huyết áp"],
                        allergies=["Penicillin"],
                        current_medications=[{"name": "Amlodipine", "dosage": "5mg", "schedule": ["08:00"]}],
                    )
                    db.add_contact(uid, name="Con trai", phone="0902222333", priority=2)
                    return uid, token

                orig_uid, orig_tok = _seed(orig_db)
                opt_uid, opt_tok = _seed(opt_db)

                connect_calls = {"count": 0}
                real_connect = sqlite3.connect

                def _counting_connect(*args, **kwargs):
                    connect_calls["count"] += 1
                    return real_connect(*args, **kwargs)

                def _run_workload(db: AuthDatabase, uid: int, tok: str) -> Tuple[Any, Any, Any, float]:
                    last_u = last_p = last_c = None
                    t0 = time.perf_counter()
                    for _ in range(50):
                        last_u = db.get_user_by_session(tok)
                        last_p = db.get_medical_profile(uid)
                        last_c = db.list_contacts(uid)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return last_u, last_p, last_c, elapsed_ms

                with patch.object(auth_db_mod.sqlite3, "connect", side_effect=_counting_connect):
                    orig_u, orig_p, orig_c, orig_ms = _run_workload(orig_db, orig_uid, orig_tok)
                    orig_connects = connect_calls["count"]

                    # Reset opt connection to verify exactly 1 connect during workload
                    opt_db.close()
                    connect_calls["count"] = 0
                    opt_u, opt_p, opt_c, opt_ms = _run_workload(opt_db, opt_uid, opt_tok)
                    opt_connects = connect_calls["count"]

                # Verify PRAGMA foreign_keys still enabled on persistent connection
                with opt_db._db() as conn:
                    fk_on = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
                    journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                self.assertEqual(fk_on, 1)
                self.assertEqual(str(journal_mode).lower(), "wal")

                # Equivalence assertions
                self.assertEqual(opt_u["username"], orig_u["username"])  # type: ignore[index]
                self.assertEqual(opt_p["full_name"], orig_p["full_name"])
                self.assertEqual(opt_p["current_medications"], orig_p["current_medications"])
                self.assertEqual(len(opt_c), len(orig_c))
                self.assertEqual([c["phone"] for c in opt_c], [c["phone"] for c in orig_c])

                speedup = orig_ms / max(opt_ms, 1e-6)
                print(
                    f"[BENCH-07] AuthDB Per-Query Connect vs Persistent+WAL: "
                    f"Original={orig_ms:.2f}ms ({orig_connects} connects) | "
                    f"Optimized={opt_ms:.2f}ms ({opt_connects} connect) | "
                    f"Delta/Speedup={speedup:.1f}x faster"
                )

                self.assertGreaterEqual(orig_connects, 150)
                self.assertEqual(opt_connects, 1)
                self.assertLess(opt_ms, orig_ms)
            finally:
                opt_db.close()

    def test_bench_08_event_logger_full_vs_tail_read(self) -> None:
        """[BENCH-08] DemoEventLogger.read_recent_logs full read vs bounded reverse-seek tail read."""
        with tempfile.TemporaryDirectory(prefix="echocaree_log_bench_") as tmp_dir:
            logger_inst = DemoEventLogger(Path(tmp_dir))
            log_file = logger_inst._today_log_file()
            with log_file.open("w", encoding="utf-8") as fh:
                for i in range(15_000):
                    if i in (14_970, 14_990):
                        fh.write("{malformed_json_line\n")
                        continue
                    rec = {
                        "logged_at": "2026-11-26T20:00:00",
                        "channel": "/ws/sensors",
                        "payload": {"seq": i, "note": "Nhắc uống thuốc Paracetamol buổi sáng — bình thường"},
                        "response": {"event": "STEP_UPDATE", "steps": i},
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

            file_size = log_file.stat().st_size

            # Original full-file read_text().splitlines()
            tracemalloc.start()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            orig_logs = logger_inst.read_recent_logs(limit=50)
            orig_ms = (time.perf_counter() - t0) * 1000.0
            _, orig_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # Optimized bounded tail seek
            tracemalloc.start()
            tracemalloc.reset_peak()
            t0 = time.perf_counter()
            opt_logs, opt_bytes_read = tail_recent_logs(log_file, limit=50)
            opt_ms = (time.perf_counter() - t0) * 1000.0
            _, opt_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # Equivalence assertions (50 tail lines minus 2 malformed lines = 48 valid dicts, identical UTF-8)
            self.assertEqual(len(orig_logs), 48)
            self.assertEqual(opt_logs, orig_logs)

            orig_peak_kb = orig_peak_bytes / 1024.0
            opt_peak_kb = opt_peak_bytes / 1024.0
            speedup = orig_ms / max(opt_ms, 1e-6)

            print(
                f"[BENCH-08] EventLogger read_recent_logs Full vs Tail: "
                f"Original={orig_ms:.2f}ms ({orig_peak_kb:.1f}KB peak, {file_size}B read) | "
                f"Optimized={opt_ms:.2f}ms ({opt_peak_kb:.1f}KB peak, {opt_bytes_read}B read) | "
                f"Delta/Speedup={speedup:.1f}x faster"
            )

            self.assertLess(opt_bytes_read, file_size * 0.1)
            self.assertLess(opt_peak_kb, orig_peak_kb * 0.25)
            self.assertLess(opt_ms, orig_ms)

    def test_bench_09_caregiver_notifier_session_and_bounded(self) -> None:
        """[BENCH-09] CaregiverNotifier requests.post per call vs persistent Session + bounded deque."""
        extra_payload = {
            "gps": {"lat": 16.0718, "lng": 108.2144},
            "priority_contacts": [{"name": f"Người thân {i}", "phone": f"090000000{i}"} for i in range(5)],
        }
        secret_token = "tok_secret_123"
        n_calls = 60

        sessions_created = {"count": 0}
        real_session_cls = requests.Session

        class _InstrumentedSession(real_session_cls):
            def __init__(self) -> None:
                super().__init__()
                sessions_created["count"] += 1
                self._handshake_done = False

            def request(self, method, url, **kwargs):
                if not self._handshake_done:
                    # Deterministic simulated TCP/TLS handshake cost only on first request of a new Session
                    time.sleep(0.002)
                    self._handshake_done = True
                resp = requests.Response()
                resp.status_code = 200
                resp._content = b'{"ok":true}'
                return resp

        orig_notifier = CaregiverNotifier(
            endpoint="http://mock.local/alerts",
            push_token=secret_token,
            quiet=True,
            load_env=False,
        )

        # Original: requests.post creates & closes a new Session on every call
        sessions_created["count"] = 0
        orig_records: List[Dict[str, Any]] = []
        with patch("requests.sessions.Session", _InstrumentedSession):
            t0 = time.perf_counter()
            for i in range(n_calls):
                orig_records.append(
                    orig_notifier.send_alert("FALL_ALERT", f"Cảnh báo #{i}", extra=extra_payload)
                )
            orig_ms = (time.perf_counter() - t0) * 1000.0
        orig_sessions = sessions_created["count"]

        # Optimized: persistent Session created once + bounded deque(maxlen=50)
        sessions_created["count"] = 0
        opt_records: List[Dict[str, Any]] = []
        with patch("sos_engine.notifier.requests.Session", _InstrumentedSession):
            opt_notifier = PooledCaregiverNotifier(
                endpoint="http://mock.local/alerts",
                push_token=secret_token,
                quiet=True,
                load_env=False,
                max_history=50,
            )
            try:
                t0 = time.perf_counter()
                for i in range(n_calls):
                    opt_records.append(
                        opt_notifier.send_alert("FALL_ALERT", f"Cảnh báo #{i}", extra=extra_payload)
                    )
                opt_ms = (time.perf_counter() - t0) * 1000.0
            finally:
                opt_notifier.close()
        opt_sessions = sessions_created["count"]

        # Equivalence & token redaction parity assertions
        self.assertTrue(all(r["delivered"] and r["status_code"] == 200 for r in orig_records))
        self.assertTrue(all(r["delivered"] and r["status_code"] == 200 for r in opt_records))

        # Check token redaction on error path
        with patch.object(
            PooledCaregiverNotifier,
            "_sanitize_error",
            wraps=opt_notifier._sanitize_error,
        ):
            self.assertNotIn(secret_token, opt_notifier._sanitize_error(f"Authorization Bearer {secret_token}"))
            sanitized = opt_notifier._sanitize_record({"msg": f"err {secret_token}"})
            self.assertNotIn(secret_token, sanitized["msg"])

        speedup = orig_ms / max(opt_ms, 1e-6)
        print(
            f"[BENCH-09] CaregiverNotifier Session+Bounded: "
            f"Original={orig_ms:.2f}ms ({orig_sessions} sessions, {len(orig_notifier.sent_alerts)} stored) | "
            f"Optimized={opt_ms:.2f}ms ({opt_sessions} session, {len(opt_notifier.sent_alerts)} stored) | "
            f"Delta/Speedup={speedup:.1f}x faster"
        )

        self.assertEqual(orig_sessions, n_calls)
        self.assertEqual(opt_sessions, 1)
        self.assertEqual(len(orig_notifier.sent_alerts), n_calls)
        self.assertEqual(len(opt_notifier.sent_alerts), 50)
        self.assertLess(opt_ms, orig_ms)

    def test_bench_extra_alert_router_bounded_dedupe(self) -> None:
        """[BENCH-EXTRA] AlertRouter._last_seen unbounded dict vs expired-prune + bounded cache."""
        orig_router = AlertRouter(dedupe_window_sec=0.01)
        opt_router = BoundedAlertRouter(dedupe_window_sec=0.01, max_keys=128)
        orig_store: List[Dict[str, Any]] = []
        opt_store: List[Dict[str, Any]] = []

        # Dedupe parity check inside and outside window
        r1 = orig_router.route_alert(orig_store, "TEST_A", "msg", severity="WARNING")
        r2 = orig_router.route_alert(orig_store, "TEST_A", "msg", severity="WARNING")
        o1 = opt_router.route_alert(opt_store, "TEST_A", "msg", severity="WARNING")
        o2 = opt_router.route_alert(opt_store, "TEST_A", "msg", severity="WARNING")
        self.assertFalse(r1["deduped"])
        self.assertTrue(r2["deduped"])
        self.assertEqual(o1["deduped"], r1["deduped"])
        self.assertEqual(o2["deduped"], r2["deduped"])

        for i in range(400):
            orig_router.route_alert(orig_store, f"TYPE_{i}", "m")
            opt_router.route_alert(opt_store, f"TYPE_{i}", "m")
        time.sleep(0.015)
        for i in range(400, 500):
            orig_router.route_alert(orig_store, f"TYPE_{i}", "m")
            opt_router.route_alert(opt_store, f"TYPE_{i}", "m")

        orig_keys = len(orig_router._last_seen)
        opt_keys = len(opt_router._last_seen)
        print(
            f"[BENCH-EXTRA] AlertRouter._last_seen Bounded Dedupe: "
            f"Original={orig_keys} keys | Optimized={opt_keys} keys | "
            f"Delta/Speedup=-{orig_keys - opt_keys} stale keys"
        )
        self.assertGreaterEqual(orig_keys, 500)
        self.assertLessEqual(opt_keys, 128)


if __name__ == "__main__":
    unittest.main(verbosity=2)
