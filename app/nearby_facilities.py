"""Nearby medical facilities from public OpenStreetMap data."""

from functools import lru_cache
from math import asin, cos, isfinite, radians, sin, sqrt
from time import monotonic

import httpx


RADIUS_METERS = 10_000
KINDS = {"hospital": "Bệnh viện", "clinic": "Phòng khám", "pharmacy": "Nhà thuốc"}
OVERPASS_URL = "https://overpass-api.de/api/interpreter"


@lru_cache(maxsize=64)
def _fetch(latitude: float, longitude: float, cache_window: int) -> list:
    scope = f"(area.vn)(around:{RADIUS_METERS + 100},{latitude:.3f},{longitude:.3f})"
    query = f"""
        [out:json][timeout:12];
        area["ISO3166-1"="VN"]["admin_level"="2"]->.vn;
        (
            nwr{scope}["amenity"~"^(hospital|clinic|pharmacy|doctors)$"];
            nwr{scope}["healthcare"~"^(hospital|clinic|pharmacy|doctor)$"];
        );
        out center;
    """
    with httpx.Client(timeout=16, headers={"User-Agent": "EchoCare/2.0 (nearby medical facilities)"}) as client:
        response = client.post(OVERPASS_URL, data={"data": query})
        response.raise_for_status()
        payload = response.json()
    if not isinstance(payload, dict) or payload.get("remark") or not isinstance(payload.get("elements"), list):
        raise ValueError("Incomplete Overpass response")
    return payload["elements"]


def _distance(lat: float, lon: float, other_lat: float, other_lon: float) -> float:
    a = sin(radians(other_lat - lat) / 2) ** 2
    a += cos(radians(lat)) * cos(radians(other_lat)) * sin(radians(other_lon - lon) / 2) ** 2
    return 12_742_000 * asin(sqrt(min(1, a)))


def nearby_facilities(latitude: float, longitude: float) -> dict:
    elements = _fetch(round(latitude, 3), round(longitude, 3), int(monotonic() // 300))
    groups: dict[str, list] = {kind: [] for kind in KINDS}
    for element in elements:
        tags = element.get("tags", {})
        kind = tags.get("amenity")
        if kind not in KINDS and kind != "doctors":
            kind = tags.get("healthcare")
        if kind in {"doctor", "doctors"}:
            kind = "clinic"
        if kind not in groups:
            continue
        point = element.get("center", element)
        lat, lon = point.get("lat"), point.get("lon")
        if not isinstance(lat, (int, float)) or not isinstance(lon, (int, float)):
            continue
        if not (isfinite(lat) and isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
            continue
        distance = _distance(latitude, longitude, lat, lon)
        if distance <= RADIUS_METERS:
            groups[kind].append({
                "name": tags.get("name:vi") or tags.get("name") or KINDS[kind],
                "distance_m": round(distance),
                "map_url": f"https://www.openstreetmap.org/?mlat={lat}&mlon={lon}#map=18/{lat}/{lon}",
            })
    for kind, items in groups.items():
        groups[kind] = sorted(items, key=lambda item: item["distance_m"])[:5]
    return {"groups": groups, "radius_m": RADIUS_METERS}
