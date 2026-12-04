from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _path_setting(name: str, default: Path) -> Path:
    configured = os.getenv(name)
    if not configured:
        return default
    path = Path(configured)
    return path if path.is_absolute() else ROOT / path


def _load_local_env() -> None:
    """Load simple KEY=VALUE settings without overriding the process environment."""
    env_file = ROOT / ".env"
    if not env_file.is_file():
        return
    for raw_line in env_file.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if key:
            os.environ.setdefault(key, value)


def _model_path() -> Path:
    configured = os.getenv("ECHOCARE_MODEL_PATH")
    model_dir = ROOT / "models" / "echocare_vision"
    if configured:
        path = Path(configured)
        return path if path.is_absolute() else ROOT / path
    active_pointer = model_dir / "active.txt"
    if active_pointer.is_file():
        path = Path(active_pointer.read_text(encoding="utf-8").strip())
        return path if path.is_absolute() else model_dir / path
    merged_model = model_dir / "echocare_merged_v2_best.pt"
    if merged_model.is_file():
        return merged_model
    bundled_model = model_dir / "yolov8n-coco.pt"
    if bundled_model.is_file():
        return bundled_model
    return model_dir / "active.pt"


def _database_path() -> Path:
    path = Path(os.getenv("ECHOCARE_DATABASE_PATH", "data/echocare.db"))
    return path if path.is_absolute() else ROOT / path


@dataclass(frozen=True)
class Settings:
    model_path: Path
    confidence: float
    inference_size: int
    device: str
    depth_enabled: bool
    depth_model_path: Path
    depth_interval_frames: int
    depth_input_size: int
    max_frame_bytes: int
    event_history_size: int
    web_dir: Path
    database_path: Path
    smtp_host: str
    smtp_port: int
    smtp_username: str
    smtp_password: str
    smtp_sender: str
    acceleration_threshold: float

    @classmethod
    def from_env(cls) -> "Settings":
        _load_local_env()
        return cls(
            model_path=_model_path(),
            confidence=min(0.99, max(0.01, float(os.getenv("ECHOCARE_CONFIDENCE", "0.35")))),
            inference_size=max(320, min(1280, int(os.getenv("ECHOCARE_INFERENCE_SIZE", "416")))),
            device=os.getenv("ECHOCARE_DEVICE", "cpu"),
            depth_enabled=os.getenv("ECHOCARE_DEPTH_ENABLED", "false").strip().casefold() in {"1", "true", "yes", "on"},
            depth_model_path=_path_setting("ECHOCARE_DEPTH_MODEL_PATH", ROOT / "models" / "depth_anything_v2" / "depth_anything_v2_vits.pth"),
            depth_interval_frames=max(1, min(30, int(os.getenv("ECHOCARE_DEPTH_INTERVAL_FRAMES", "3")))),
            depth_input_size=max(224, min(700, int(os.getenv("ECHOCARE_DEPTH_INPUT_SIZE", "518")))),
            max_frame_bytes=max(64_000, int(os.getenv("ECHOCARE_MAX_FRAME_BYTES", str(4 * 1024 * 1024)))),
            event_history_size=max(20, int(os.getenv("ECHOCARE_EVENT_HISTORY", "500"))),
            web_dir=ROOT / "web",
            database_path=_database_path(),
            smtp_host=os.getenv("ECHOCARE_SMTP_HOST", ""),
            smtp_port=max(1, min(65535, int(os.getenv("ECHOCARE_SMTP_PORT", "587")))),
            smtp_username=os.getenv("ECHOCARE_SMTP_USERNAME", ""),
            smtp_password=os.getenv("ECHOCARE_SMTP_PASSWORD", ""),
            smtp_sender=os.getenv("ECHOCARE_SMTP_SENDER", ""),
            acceleration_threshold=max(10.0, min(80.0, float(os.getenv("ECHOCARE_ACCELERATION_THRESHOLD", "24")))),
        )
