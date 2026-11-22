"""Shared opaque-box E2E test harness for nckh-EchoCaree.

Provides:
- `backup_and_restore_logs`: byte-exact snapshot/restore of `train_data/raw/lifestyle_logs/`.
- `LiveServerContext`: ephemeral-port `uvicorn api.server:app` subprocess manager.
- `MockWebhookServer`: local `ThreadingHTTPServer` for offline `.env` webhook/Vision API tests.
- `env_var_context`: scoped `os.environ` override/restore.
- Synthetic BGR/JPEG, Vietnamese text, VNĐ banknote, WAV audio, and accelerometer stream generators.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import wave
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from websockets.sync.client import connect as ws_sync_connect

from tests_e2e import (
    CODE_DIR,
    CONFIGS_DIR,
    LOGS_DIR,
    MODELS_DIR,
    REPO_ROOT,
    TRAIN_DATA_DIR,
    VENV_PYTHON,
    ensure_code_on_path,
)

ensure_code_on_path()


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


@contextmanager
def env_var_context(updates: Dict[str, Optional[str]]):
    """Temporarily set or unset environment variables and restore original state."""
    previous: Dict[str, Optional[str]] = {}
    for key, value in updates.items():
        previous[key] = os.environ.get(key)
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(value)
    try:
        yield
    finally:
        for key, old_val in previous.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


@contextmanager
def backup_and_restore_logs(log_dir: Path = LOGS_DIR):
    """Snapshot all regular files under `log_dir` and restore exact bytes on exit."""
    log_dir = Path(log_dir)
    existed_before = log_dir.exists()
    snapshot: Dict[Path, bytes] = {}
    if existed_before:
        for item in log_dir.rglob("*"):
            if item.is_file():
                snapshot[item.relative_to(log_dir)] = item.read_bytes()

    try:
        yield
    finally:
        if not existed_before:
            if log_dir.exists():
                for item in sorted(log_dir.rglob("*"), reverse=True):
                    if item.is_file():
                        item.unlink()
                    elif item.is_dir():
                        item.rmdir()
                if log_dir.exists():
                    log_dir.rmdir()
        else:
            log_dir.mkdir(parents=True, exist_ok=True)
            for item in sorted(log_dir.rglob("*"), reverse=True):
                if item.is_file():
                    rel = item.relative_to(log_dir)
                    if rel not in snapshot:
                        item.unlink()
            for rel, raw_bytes in snapshot.items():
                target = log_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw_bytes)


class LiveServerContext:
    """Manage a real `uvicorn api.server:app` subprocess on an ephemeral localhost port."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        env_overrides: Optional[Dict[str, str]] = None,
        startup_timeout: float = 60.0,
    ) -> None:
        self.host = host
        self.port = port or _find_free_port(host)
        self.env_overrides = dict(env_overrides or {})
        self.startup_timeout = startup_timeout
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        self._log_file: Optional[Any] = None
        self._log_path: Optional[Path] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def ws_url(self, path: str) -> str:
        normalized = path if path.startswith("/") else f"/{path}"
        return f"ws://{self.host}:{self.port}{normalized}"

    def __enter__(self) -> "LiveServerContext":
        py_exe = str(VENV_PYTHON if VENV_PYTHON.exists() else Path(os.sys.executable))
        self._temp_dir = tempfile.TemporaryDirectory(prefix="echocaree_e2e_srv_")
        self._log_path = Path(self._temp_dir.name) / "uvicorn.log"
        self._log_file = self._log_path.open("wb")

        env = dict(os.environ)
        env.update(
            {
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
                "PYTHONUNBUFFERED": "1",
                "API_HOST": self.host,
                "API_PORT": str(self.port),
            }
        )
        env.update(self.env_overrides)

        cmd = [
            py_exe,
            "-m",
            "uvicorn",
            "api.server:app",
            "--app-dir",
            str(CODE_DIR),
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
        )

        deadline = time.monotonic() + self.startup_timeout
        last_err: Optional[Exception] = None
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                tail = self._read_log_tail()
                raise RuntimeError(
                    f"uvicorn exited early with code {self._proc.returncode}.\nLog tail:\n{tail}"
                )
            try:
                resp = httpx.get(f"{self.base_url}/health", timeout=1.5)
                if resp.status_code == 200:
                    return self
            except Exception as exc:
                last_err = exc
            time.sleep(0.25)

        tail = self._read_log_tail()
        self.__exit__(None, None, None)
        raise RuntimeError(
            f"Timed out waiting {self.startup_timeout}s for {self.base_url}/health "
            f"(last error: {last_err}).\nLog tail:\n{tail}"
        )

    def _read_log_tail(self, max_chars: int = 4000) -> str:
        if self._log_file is not None:
            try:
                self._log_file.flush()
            except Exception:
                pass
        if self._log_path and self._log_path.exists():
            text = self._log_path.read_text(encoding="utf-8", errors="replace")
            return text[-max_chars:]
        return ""

    def http_client(self, timeout: float = 15.0) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, timeout=timeout)

    def reset_demo(self) -> Dict[str, Any]:
        with self.http_client() as client:
            resp = client.post("/api/v1/demo/reset")
            resp.raise_for_status()
            return resp.json()

    def ws_connect(self, path: str, open_timeout: float = 10.0, close_timeout: float = 5.0):
        return ws_sync_connect(
            self.ws_url(path),
            open_timeout=open_timeout,
            close_timeout=close_timeout,
        )

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
        self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            except Exception:
                pass
            self._temp_dir = None


class MockWebhookServer:
    """In-process ephemeral HTTP server capturing webhook / external API POST calls."""

    def __init__(
        self,
        status_code: int = 200,
        delay_sec: float = 0.0,
        response_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.status_code = status_code
        self.delay_sec = delay_sec
        self.response_body = response_body or {"ok": True}
        self._lock = threading.Lock()
        self.received: List[Dict[str, Any]] = []
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("MockWebhookServer has not been started.")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/webhook"

    def start(self) -> "MockWebhookServer":
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def _handle_request(self, method: str) -> None:
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length > 0 else b""
                raw_text = raw.decode("utf-8", errors="replace")
                try:
                    parsed_json = json.loads(raw_text) if raw_text else None
                except json.JSONDecodeError:
                    parsed_json = None

                with parent._lock:
                    parent.received.append(
                        {
                            "method": method,
                            "path": self.path,
                            "headers": {k.lower(): v for k, v in self.headers.items()},
                            "raw_body": raw_text,
                            "json_body": parsed_json,
                        }
                    )

                if parent.delay_sec > 0:
                    time.sleep(parent.delay_sec)

                body_bytes = json.dumps(parent.response_body, ensure_ascii=False).encode("utf-8")
                self.send_response(parent.status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body_bytes)))
                self.end_headers()
                self.wfile.write(body_bytes)

            def do_POST(self) -> None:  # noqa: N802
                self._handle_request("POST")

            def do_GET(self) -> None:  # noqa: N802
                self._handle_request("GET")

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def clear(self) -> None:
        with self._lock:
            self.received.clear()

    def get_requests(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.received)

    def wait_for_requests(self, count: int, timeout: float = 3.0) -> List[Dict[str, Any]]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            reqs = self.get_requests()
            if len(reqs) >= count:
                return reqs
            time.sleep(0.05)
        return self.get_requests()

    def __enter__(self) -> "MockWebhookServer":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def _load_pil_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def make_synthetic_bgr_frame(
    width: int = 640,
    height: int = 480,
    bg_color: Tuple[int, int, int] = (245, 245, 245),
    rects: Optional[List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int]]]] = None,
    text_lines: Optional[List[str]] = None,
    font_size: int = 34,
    text_color: Tuple[int, int, int] = (15, 15, 15),
    rotate_deg: int = 0,
) -> np.ndarray:
    """Generate a BGR numpy image with optional colored boxes and crisp UTF-8 text."""
    frame = np.full((height, width, 3), bg_color, dtype=np.uint8)
    for rect_coords, bgr_color in rects or []:
        x1, y1, x2, y2 = rect_coords
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), bgr_color, thickness=-1)

    if text_lines:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        draw = ImageDraw.Draw(pil_img)
        font = _load_pil_font(font_size)
        rgb_text_color = (text_color[2], text_color[1], text_color[0])
        y_cursor = 36
        for line in text_lines:
            draw.text((36, y_cursor), str(line), fill=rgb_text_color, font=font)
            y_cursor += int(font_size * 1.45)
        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    if rotate_deg == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif rotate_deg == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif rotate_deg == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def make_synthetic_jpeg_bytes(
    frame_bgr: Optional[np.ndarray] = None,
    width: int = 640,
    height: int = 480,
    quality: int = 90,
    **kwargs: Any,
) -> bytes:
    """Encode a BGR frame (or newly generated synthetic frame) as JPEG bytes."""
    if frame_bgr is None:
        frame_bgr = make_synthetic_bgr_frame(width=width, height=height, **kwargs)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode synthetic JPEG bytes.")
    return buf.tobytes()


def make_composite_person_frame(
    zone: str = "center",
    width: int = 960,
    height: int = 480,
) -> np.ndarray:
    """Create a synthetic indoor canvas containing a real photograph in left/center/right third."""
    import matplotlib

    sample_path = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "sample_data" / "grace_hopper.jpg"
    if not sample_path.exists():
        raise FileNotFoundError(f"Sample image missing at {sample_path}")
    person_bgr = cv2.imread(str(sample_path))
    if person_bgr is None:
        raise RuntimeError(f"Could not read {sample_path}")
    patch = cv2.resize(person_bgr, (200, 240))

    canvas = np.full((height, width, 3), (240, 240, 240), dtype=np.uint8)
    zone_norm = zone.strip().lower()
    if zone_norm == "left":
        x_start = 30
    elif zone_norm == "right":
        x_start = max(0, width - 230)
    else:
        x_start = max(0, (width - 200) // 2)
    y_start = max(0, (height - 240) // 2)
    canvas[y_start : y_start + 240, x_start : x_start + 200] = patch
    return canvas


VND_PALETTE_BGR: Dict[int, Tuple[int, int, int]] = {
    10000: (140, 195, 225),   # golden brown / warm tan
    20000: (220, 165, 110),   # light blue
    50000: (170, 145, 225),   # pink-purple
    100000: (145, 200, 145),  # green
    200000: (110, 140, 220),  # brick orange-red
    500000: (215, 175, 130),  # cyan-blue
}


def make_synthetic_vnd_note(
    denomination: int,
    width: int = 480,
    height: int = 220,
    brightness_scale: float = 1.0,
    override_digits: Optional[str] = None,
    rotate_deg: int = 0,
) -> np.ndarray:
    """Render a synthetic VNĐ banknote image with denomination color and clear digits."""
    base_bgr = VND_PALETTE_BGR.get(int(denomination), (200, 200, 200))
    scaled_bg = tuple(max(0, min(255, int(c * brightness_scale))) for c in base_bgr)
    digits = override_digits if override_digits is not None else str(denomination)
    text_shade = max(10, min(255, int(20 * max(brightness_scale, 0.2))))
    frame = make_synthetic_bgr_frame(
        width=width,
        height=height,
        bg_color=scaled_bg,  # type: ignore[arg-type]
        rects=[((18, 18, width - 18, height - 18), scaled_bg)],  # type: ignore[list-item]
        text_lines=[f"NGAN HANG NHA NUOC", f"{digits} VND"],
        font_size=40,
        text_color=(text_shade, text_shade, text_shade),
        rotate_deg=rotate_deg,
    )
    return frame


def make_synthetic_wav_file(
    path: Path | str,
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
    amplitude: float = 0.0,
) -> Path:
    """Write a 16-bit mono PCM WAV file (silent when `amplitude == 0.0`)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(duration_sec * sample_rate))
    amp_int = max(0, min(32767, int(amplitude * 32767)))

    with wave.open(str(target), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if amp_int == 0:
            wf.writeframes(b"\x00\x00" * n_frames)
        else:
            samples = bytearray()
            for i in range(n_frames):
                val = int(amp_int * math.sin(2.0 * math.pi * freq_hz * (i / sample_rate)))
                samples.extend(struct.pack("<h", val))
            wf.writeframes(bytes(samples))
    return target


_SENSOR_TS_LOCK = threading.Lock()
_SENSOR_TS_CURSOR = 1000.0


def next_sensor_ts_base(step_block: float = 100.0) -> float:
    """Return a monotonically increasing timestamp base for `/ws/sensors` test streams."""
    global _SENSOR_TS_CURSOR
    with _SENSOR_TS_LOCK:
        val = _SENSOR_TS_CURSOR
        _SENSOR_TS_CURSOR += step_block
        return val


def make_walking_stream(
    num_steps: int = 5,
    unit: str = "m/s2",
    start_ts: float = 0.0,
    gps: Optional[Tuple[float, float]] = (21.0285, 105.8542),
) -> List[Dict[str, Any]]:
    """Generate a synthetic accelerometer stream guaranteed to trigger `num_steps` EMA steps."""
    divisor = 9.80665 if unit.lower() == "g" else 1.0
    samples: List[Dict[str, Any]] = []
    ts = float(start_ts)

    def _emit(ax_ms2: float, ay_ms2: float, az_ms2: float, t_val: float) -> None:
        item: Dict[str, Any] = {
            "ax": round(ax_ms2 / divisor, 4),
            "ay": round(ay_ms2 / divisor, 4),
            "az": round(az_ms2 / divisor, 4),
            "unit": unit,
            "timestamp": round(t_val, 3),
        }
        if gps is not None:
            item["lat"] = gps[0]
            item["lng"] = gps[1]
        samples.append(item)

    # Seed baseline below reset threshold
    _emit(0.1, 9.5, 0.1, ts)
    ts += 0.1

    for _ in range(num_steps):
        # Two consecutive high samples cross EMA 11.2 cleanly
        _emit(1.2, 13.0, 0.5, ts)
        ts += 0.1
        _emit(1.0, 12.6, 0.4, ts)
        ts += 0.1
        # Four resting samples bring EMA cleanly below 10.3 and satisfy >= 0.30s debounce
        for _ in range(4):
            _emit(0.1, 9.5, 0.1, ts)
            ts += 0.1
    return samples


def make_fall_stream(
    start_ts: float = 0.0,
    impact_ms2: float = 28.5,
    stillness_sec: float = 0.8,
    gps: Optional[Tuple[float, float]] = (21.0291, 105.8550),
) -> List[Dict[str, Any]]:
    """Generate a 2-phase fall stream: impact >= 25 m/s2 followed by stillness >= 0.6s."""
    ts = float(start_ts)
    samples: List[Dict[str, Any]] = []

    def _add(ax: float, ay: float, az: float, t_val: float) -> None:
        item: Dict[str, Any] = {
            "ax": ax,
            "ay": ay,
            "az": az,
            "unit": "m/s2",
            "timestamp": round(t_val, 3),
        }
        if gps is not None:
            item["lat"] = gps[0]
            item["lng"] = gps[1]
        samples.append(item)

    _add(3.0, impact_ms2, 2.0, ts)
    n_still = max(3, int(round(stillness_sec / 0.2)) + 1)
    for _ in range(n_still):
        ts += 0.2
        _add(0.05, 9.80, 0.05, ts)
    return samples


class EdgeCDPBrowser:
    """Zero-dependency headless Microsoft Edge driver over Chrome DevTools Protocol (CDP).

    Provides fake `navigator.mediaDevices.getUserMedia` (`canvas.captureStream`),
    `DOM.setFileInputFiles`, JS evaluation, dialog handling, and console/exception/5xx telemetry
    with guaranteed Windows process-tree and temp-directory cleanup.
    """

    _FAKE_GUM_INIT_JS = r"""
(() => {
  if (window.__echocareeFakeGumInstalled) return;
  window.__echocareeFakeGumInstalled = true;
  if (!window.__echocareeFakeCamDataUrl) {
    window.__echocareeFakeCamDataUrl = null;
  }
  const createFakeStream = () => {
    const canvas = document.createElement('canvas');
    canvas.width = 640;
    canvas.height = 480;
    const ctx = canvas.getContext('2d');
    let cachedUrl = null;
    let cachedImg = null;
    let imgReady = false;
    const drawFrame = () => {
      const url = window.__echocareeFakeCamDataUrl;
      if (url && url !== cachedUrl) {
        cachedUrl = url;
        imgReady = false;
        const img = new Image();
        img.onload = () => { cachedImg = img; imgReady = true; };
        img.src = url;
      }
      if (imgReady && cachedImg) {
        ctx.drawImage(cachedImg, 0, 0, canvas.width, canvas.height);
      } else {
        ctx.fillStyle = '#e8eef5';
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        ctx.fillStyle = '#1b4965';
        ctx.fillRect(180, 90, 280, 300);
        ctx.fillStyle = '#ffffff';
        ctx.font = 'bold 28px sans-serif';
        ctx.fillText('EchoCaree FakeCam', 190, 240);
      }
    };
    drawFrame();
    const timer = setInterval(drawFrame, 80);
    const stream = canvas.captureStream(15);
    const origStop = stream.getTracks.bind(stream);
    stream.getTracks().forEach((t) => {
      const stop = t.stop.bind(t);
      t.stop = () => { clearInterval(timer); return stop(); };
    });
    return stream;
  };
  const fakeEnumerate = async () => [
    { deviceId: 'echocaree-fake-cam-0', kind: 'videoinput', label: 'EchoCaree Synthetic Camera', groupId: 'fake' }
  ];
  const fakeGum = async (constraints) => {
    if (constraints && constraints.video) {
      return createFakeStream();
    }
    throw new DOMException('Only fake video constraints are supported in E2E harness', 'NotFoundError');
  };
  try {
    if (!navigator.mediaDevices) {
      Object.defineProperty(navigator, 'mediaDevices', {
        value: { getUserMedia: fakeGum, enumerateDevices: fakeEnumerate },
        configurable: true,
      });
    } else {
      Object.defineProperty(navigator.mediaDevices, 'getUserMedia', {
        value: fakeGum,
        configurable: true,
        writable: true,
      });
      Object.defineProperty(navigator.mediaDevices, 'enumerateDevices', {
        value: fakeEnumerate,
        configurable: true,
        writable: true,
      });
    }
  } catch (e) {
    // Best-effort override
  }
})();
"""

    def __init__(
        self,
        edge_exe: Optional[Path | str] = None,
        headless: bool = True,
        startup_timeout: float = 15.0,
        viewport: Tuple[int, int] = (1280, 900),
    ) -> None:
        self.edge_exe = Path(edge_exe) if edge_exe is not None else self._find_edge_executable()
        self.headless = headless
        self.startup_timeout = startup_timeout
        self.viewport = viewport

        self._temp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        self._stderr_file: Optional[Any] = None
        self._stderr_path: Optional[Path] = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._browser_ws: Optional[Any] = None
        self._page_ws: Optional[Any] = None
        self._ws_stack: Optional[ExitStack] = None
        self._msg_id = 0
        self._fire_id = 1_000_000

        self.console_messages: List[Dict[str, Any]] = []
        self.console_errors: List[Dict[str, Any]] = []
        self.exceptions: List[Dict[str, Any]] = []
        self.network_responses: List[Dict[str, Any]] = []
        self.http_5xx_responses: List[Dict[str, Any]] = []
        self.dialogs: List[Dict[str, Any]] = []

    @staticmethod
    def _find_edge_executable() -> Path:
        candidates: List[Path] = [
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        ]
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidates.append(Path(local_app_data) / "Microsoft" / "Edge" / "Application" / "msedge.exe")
        which_edge = shutil.which("msedge") or shutil.which("msedge.exe")
        if which_edge:
            candidates.append(Path(which_edge))
        for cand in candidates:
            if cand.exists():
                return cand
        raise FileNotFoundError("Microsoft Edge executable (msedge.exe) was not found on this system.")

    def __enter__(self) -> "EdgeCDPBrowser":
        self._temp_dir = tempfile.TemporaryDirectory(prefix="echocaree_edge_cdp_")
        user_data_dir = Path(self._temp_dir.name) / "profile"
        user_data_dir.mkdir(parents=True, exist_ok=True)
        self._stderr_path = Path(self._temp_dir.name) / "edge_stderr.log"
        self._stderr_file = self._stderr_path.open("wb")

        args = [
            str(self.edge_exe),
            "--remote-debugging-port=0",
            f"--user-data-dir={user_data_dir}",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-gpu",
            "--disable-extensions",
            "--disable-background-networking",
            "--autoplay-policy=no-user-gesture-required",
            f"--window-size={self.viewport[0]},{self.viewport[1]}",
        ]
        if self.headless:
            args.append("--headless=new")
        args.append("about:blank")

        self._proc = subprocess.Popen(
            args,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_file,
        )

        browser_ws_url = self._wait_for_devtools_ws(user_data_dir)
        m = re.search(r"127\.0\.0\.1:(\d+)", browser_ws_url)
        if not m:
            raise RuntimeError(f"Unexpected DevTools WS URL: {browser_ws_url}")
        cdp_port = int(m.group(1))

        self._ws_stack = ExitStack()
        self._browser_ws = self._ws_stack.enter_context(ws_sync_connect(browser_ws_url, max_size=None, open_timeout=10.0))
        page_ws_url = self._discover_page_ws(cdp_port)
        self._page_ws = self._ws_stack.enter_context(ws_sync_connect(page_ws_url, max_size=None, open_timeout=10.0))

        self._send_cdp("Page.enable")
        self._send_cdp("Runtime.enable")
        self._send_cdp("Network.enable")
        self._send_cdp("DOM.enable")
        self._send_cdp(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": int(self.viewport[0]),
                "height": int(self.viewport[1]),
                "deviceScaleFactor": 1,
                "mobile": False,
            },
        )
        self._send_cdp("Page.addScriptToEvaluateOnNewDocument", {"source": self._FAKE_GUM_INIT_JS})
        return self

    def _wait_for_devtools_ws(self, user_data_dir: Path) -> str:
        deadline = time.monotonic() + self.startup_timeout
        active_port_file = user_data_dir / "DevToolsActivePort"
        while time.monotonic() < deadline:
            if self._proc is not None and self._proc.poll() is not None:
                tail = self._stderr_path.read_text(encoding="utf-8", errors="replace")[-2000:] if self._stderr_path and self._stderr_path.exists() else ""
                raise RuntimeError(f"Edge exited early ({self._proc.returncode}).\n{tail}")
            if self._stderr_path and self._stderr_path.exists():
                txt = self._stderr_path.read_text(encoding="utf-8", errors="replace")
                m = re.search(r"DevTools listening on (ws://[^\s]+)", txt)
                if m:
                    return m.group(1).strip()
            if active_port_file.exists():
                lines = active_port_file.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(lines) >= 2 and lines[0].strip().isdigit():
                    return f"ws://127.0.0.1:{lines[0].strip()}{lines[1].strip()}"
            time.sleep(0.1)
        raise TimeoutError(f"Timed out waiting {self.startup_timeout}s for Edge DevTools endpoint.")

    def _discover_page_ws(self, cdp_port: int) -> str:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(f"http://127.0.0.1:{cdp_port}/json/list", timeout=2.0)
                if resp.status_code == 200:
                    targets = resp.json()
                    for t in targets:
                        if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                            return str(t["webSocketDebuggerUrl"])
            except Exception:
                pass
            time.sleep(0.1)
        raise RuntimeError(f"No CDP page target found on port {cdp_port}")

    def _handle_event(self, evt: Dict[str, Any]) -> None:
        method = evt.get("method")
        params = evt.get("params") or {}
        if method == "Page.javascriptDialogOpening":
            self.dialogs.append(
                {
                    "type": params.get("type"),
                    "message": params.get("message"),
                    "url": params.get("url"),
                }
            )
            if self._page_ws is not None:
                self._fire_id += 1
                try:
                    self._page_ws.send(
                        json.dumps(
                            {
                                "id": self._fire_id,
                                "method": "Page.handleJavaScriptDialog",
                                "params": {"accept": False},
                            }
                        )
                    )
                except Exception:
                    pass
        elif method == "Runtime.consoleAPICalled":
            msg_type = str(params.get("type", "log"))
            args = [
                a.get("value") if "value" in a else a.get("description", "")
                for a in (params.get("args") or [])
            ]
            entry = {"type": msg_type, "args": args}
            self.console_messages.append(entry)
            if msg_type in ("error", "assert"):
                self.console_errors.append(entry)
        elif method == "Runtime.exceptionThrown":
            self.exceptions.append(params.get("exceptionDetails") or params)
        elif method == "Network.responseReceived":
            resp = params.get("response") or {}
            status = int(resp.get("status", 0))
            entry = {
                "url": str(resp.get("url", "")),
                "status": status,
                "statusText": str(resp.get("statusText", "")),
                "resourceType": str(params.get("type", "")),
            }
            self.network_responses.append(entry)
            if status >= 500:
                self.http_5xx_responses.append(entry)

    def _send_cdp(self, method: str, params: Optional[Dict[str, Any]] = None, timeout: float = 10.0) -> Dict[str, Any]:
        if self._page_ws is None:
            raise RuntimeError("EdgeCDPBrowser is not connected.")
        self._msg_id += 1
        req_id = self._msg_id
        self._page_ws.send(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            raw = self._page_ws.recv(timeout=remaining)
            msg = json.loads(raw)
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error for {method}: {msg['error']}")
                return msg.get("result") or {}
            if "method" in msg:
                self._handle_event(msg)
        raise TimeoutError(f"Timed out waiting for CDP response to {method}")

    def pump_events(self, duration_sec: float = 0.3) -> None:
        if self._page_ws is None:
            return
        deadline = time.monotonic() + duration_sec
        while time.monotonic() < deadline:
            remaining = max(0.02, min(0.08, deadline - time.monotonic()))
            try:
                raw = self._page_ws.recv(timeout=remaining)
            except TimeoutError:
                continue
            except Exception:
                break
            msg = json.loads(raw)
            if "method" in msg:
                self._handle_event(msg)

    def clear_telemetry(self) -> None:
        self.console_messages.clear()
        self.console_errors.clear()
        self.exceptions.clear()
        self.network_responses.clear()
        self.http_5xx_responses.clear()
        self.dialogs.clear()

    def goto(self, url: str, wait_ready: bool = True, timeout: float = 15.0) -> None:
        self._send_cdp("Page.navigate", {"url": url}, timeout=timeout)
        if wait_ready:
            self.wait_for("document.readyState === 'complete'", timeout=timeout)
            self.pump_events(0.35)

    def evaluate(self, expression: str, await_promise: bool = False, timeout: float = 10.0) -> Any:
        res = self._send_cdp(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": bool(await_promise),
            },
            timeout=timeout,
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception during evaluate: {res['exceptionDetails']}")
        return (res.get("result") or {}).get("value")

    def wait_for(self, js_predicate: str, timeout: float = 10.0, poll_sec: float = 0.15) -> Any:
        deadline = time.monotonic() + timeout
        last_val: Any = None
        while time.monotonic() < deadline:
            self.pump_events(0.05)
            last_val = self.evaluate(f"Boolean({js_predicate})", timeout=min(5.0, timeout))
            if last_val:
                return last_val
            time.sleep(poll_sec)
        raise TimeoutError(f"Timed out after {timeout}s waiting for JS predicate: {js_predicate} (last={last_val!r})")

    def click(self, selector: str, timeout: float = 10.0) -> None:
        sel_json = json.dumps(selector)
        self.wait_for(f"document.querySelector({sel_json}) !== null", timeout=timeout)
        clicked = self.evaluate(
            f"""(() => {{
                const el = document.querySelector({sel_json});
                if (!el) return false;
                el.scrollIntoView({{block: 'center'}});
                el.click();
                return true;
            }})()"""
        )
        if not clicked:
            raise AssertionError(f"Element not found for click: {selector}")
        self.pump_events(0.2)

    def upload_file(self, selector: str, file_path: Path | str) -> None:
        target_path = str(Path(file_path).resolve())
        doc = self._send_cdp("DOM.getDocument", {"depth": -1})
        root_node_id = (doc.get("root") or {}).get("nodeId")
        if not root_node_id:
            raise RuntimeError("Could not obtain DOM root nodeId")
        q = self._send_cdp("DOM.querySelector", {"nodeId": root_node_id, "selector": selector})
        node_id = q.get("nodeId", 0)
        if not node_id:
            raise AssertionError(f"File input selector not found: {selector}")
        self._send_cdp("DOM.setFileInputFiles", {"nodeId": node_id, "files": [target_path]})
        self.pump_events(0.25)

    def set_fake_webcam_jpeg(self, jpeg_bytes: bytes) -> None:
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        data_url = f"data:image/jpeg;base64,{b64}"
        assign_js = f"window.__echocareeFakeCamDataUrl = {json.dumps(data_url)};"
        self.evaluate(assign_js)
        self._send_cdp("Page.addScriptToEvaluateOnNewDocument", {"source": assign_js})

    def assert_no_errors(self, allow_favicon_404: bool = True) -> None:
        assert self.console_errors == [], f"Unexpected browser console errors: {self.console_errors}"
        assert self.exceptions == [], f"Unexpected uncaught JS exceptions: {self.exceptions}"
        assert self.http_5xx_responses == [], f"Unexpected HTTP 5xx responses: {self.http_5xx_responses}"
        if not allow_favicon_404:
            bad_4xx = [r for r in self.network_responses if r.get("status", 0) >= 400]
            assert bad_4xx == [], f"Unexpected HTTP >=400 responses: {bad_4xx}"

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            if self._browser_ws is not None:
                try:
                    self._browser_ws.send(json.dumps({"id": 999999, "method": "Browser.close"}))
                except Exception:
                    pass
                try:
                    self._browser_ws.close()
                except Exception:
                    pass
                self._browser_ws = None
            if self._ws_stack is not None:
                try:
                    self._ws_stack.close()
                except Exception:
                    pass
                self._ws_stack = None
            self._page_ws = None
            self._browser_ws = None
        finally:
            if self._proc is not None:
                if self._proc.poll() is None:
                    try:
                        self._proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        if os.name == "nt":
                            subprocess.run(
                                ["taskkill", "/F", "/T", "/PID", str(self._proc.pid)],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                check=False,
                            )
                        else:
                            self._proc.kill()
                        try:
                            self._proc.wait(timeout=5.0)
                        except Exception:
                            pass
                self._proc = None
            if self._stderr_file is not None:
                try:
                    self._stderr_file.close()
                except Exception:
                    pass
                self._stderr_file = None
            if self._temp_dir is not None:
                for _ in range(10):
                    try:
                        self._temp_dir.cleanup()
                        break
                    except Exception:
                        time.sleep(0.1)
                self._temp_dir = None

