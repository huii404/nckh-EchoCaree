"""Prototype music & radio platform resolver for EchoCare v2."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess

import httpx


@dataclass(frozen=True)
class MediaTrack:
    title: str
    artist: str
    stream_url: str
    source: str
    duration_sec: int | None = None


RADIO_STATIONS: list[MediaTrack] = [
    MediaTrack(title="VOV1 - Thời sự", artist="Đài Tiếng nói Việt Nam", stream_url="https://stream.vovmedia.vn/vov1", source="radio"),
    MediaTrack(title="VOV2 - Văn hóa & Đời sống", artist="Đài Tiếng nói Việt Nam", stream_url="https://stream.vovmedia.vn/vov2", source="radio"),
    MediaTrack(title="VOV3 - Âm nhạc", artist="Đài Tiếng nói Việt Nam", stream_url="https://stream.vovmedia.vn/vov3", source="radio"),
    MediaTrack(title="VOV Giao thông Hà Nội", artist="Đài Tiếng nói Việt Nam", stream_url="https://stream.vovmedia.vn/vovgt-hn", source="radio"),
]


def list_radio_stations(query: str = "") -> list[MediaTrack]:
    """Return preset radio stations, optionally filtered by keyword."""
    q = query.casefold().strip()
    if not q or q in ("radio", "vov", "bat dai", "nghe dai"):
        return list(RADIO_STATIONS)
    matches = [s for s in RADIO_STATIONS if q in s.title.casefold()]
    return matches or list(RADIO_STATIONS)


def search_itunes_music(query: str, limit: int = 5, country: str = "VN", timeout: float = 10.0) -> list[MediaTrack]:
    """Search public iTunes Search API (no API key required; returns 30s M4A/MP3 preview URLs)."""
    clean_query = query.strip()
    if not clean_query:
        return []
    params = {"term": clean_query, "media": "music", "country": country, "limit": max(1, min(limit, 15))}
    with httpx.Client(timeout=timeout, trust_env=False) as client:
        response = client.get("https://itunes.apple.com/search", params=params)
        response.raise_for_status()
        payload = response.json()
    tracks: list[MediaTrack] = []
    for item in payload.get("results", []):
        preview = item.get("previewUrl")
        if not preview:
            continue
        millis = item.get("trackTimeMillis")
        tracks.append(
            MediaTrack(
                title=item.get("trackName") or "Không rõ tên",
                artist=item.get("artistName") or "Không rõ nghệ sĩ",
                stream_url=preview,
                source="itunes_preview",
                duration_sec=round(millis / 1000) if isinstance(millis, (int, float)) else None,
            )
        )
    return tracks


def search_ytdlp_audio(query: str, timeout: float = 15.0) -> MediaTrack | None:
    """Optional resolver using yt-dlp CLI if installed in the environment."""
    exe = shutil.which("yt-dlp")
    if not exe or not query.strip():
        return None
    try:
        proc = subprocess.run(
            [exe, "--dump-json", "--no-playlist", "-f", "bestaudio", f"ytsearch1:{query.strip()}"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout.splitlines()[0])
    except json.JSONDecodeError:
        return None
    stream_url = data.get("url")
    if not stream_url:
        return None
    return MediaTrack(
        title=data.get("title") or query,
        artist=data.get("uploader") or "YouTube",
        stream_url=stream_url,
        source="yt-dlp",
        duration_sec=data.get("duration"),
    )


def list_local_music(music_dir: Path) -> list[MediaTrack]:
    """Scan a local folder for offline MP3/M4A/WAV files."""
    if not music_dir.is_dir():
        return []
    exts = {".mp3", ".m4a", ".wav", ".ogg"}
    tracks: list[MediaTrack] = []
    for file in sorted(music_dir.iterdir()):
        if file.is_file() and file.suffix.casefold() in exts:
            tracks.append(MediaTrack(title=file.stem, artist="Thư viện cục bộ", stream_url=str(file), source="local"))
    return tracks
