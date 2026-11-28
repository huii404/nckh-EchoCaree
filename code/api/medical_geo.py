"""
Tiện ích định vị cơ sở y tế & dịch ngược địa chỉ qua OpenStreetMap (Nominatim & Overpass).
Được tách từ api/server.py để giảm kích thước file chính và dễ bảo trì.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from typing import Any, Dict, List


def _haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def _format_osm_address(tags_or_addr: Dict[str, Any]) -> str:
    housenumber = tags_or_addr.get("addr:housenumber") or tags_or_addr.get("house_number") or ""
    road = tags_or_addr.get("addr:street") or tags_or_addr.get("road") or ""
    street_part = " ".join(p for p in (housenumber, road) if p).strip()
    suburb = (
        tags_or_addr.get("addr:suburb")
        or tags_or_addr.get("suburb")
        or tags_or_addr.get("quarter")
        or tags_or_addr.get("neighbourhood")
        or ""
    )
    district = (
        tags_or_addr.get("addr:district")
        or tags_or_addr.get("city_district")
        or tags_or_addr.get("county")
        or ""
    )
    city = tags_or_addr.get("addr:city") or tags_or_addr.get("city") or tags_or_addr.get("town") or ""
    parts = [p for p in (street_part, suburb, district, city) if p]
    return ", ".join(parts)


def _reverse_geocode_address(lat: float, lng: float) -> str:
    try:
        url = f"https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat={lat}&lon={lng}&zoom=18&addressdetails=1&accept-language=vi"
        req = urllib.request.Request(url, headers={"User-Agent": "nckh-EchoCaree/1.0"})
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        addr = _format_osm_address(data.get("address") or {})
        return addr or str(data.get("display_name") or "")
    except Exception:
        return ""


def _fetch_nominatim_medical(lat: float, lng: float, radius_m: int) -> List[Dict[str, Any]]:
    # ~1 deg lat = 111.32 km
    dlat = radius_m / 111320.0
    dlng = radius_m / (111320.0 * max(0.2, math.cos(math.radians(lat))))
    viewbox = f"{lng - dlng},{lat + dlat},{lng + dlng},{lat - dlat}"
    type_vi = {
        "hospital": "Bệnh viện",
        "clinic": "Phòng khám",
        "pharmacy": "Nhà thuốc",
        "doctors": "Phòng khám",
    }
    seen_names = set()
    items: List[Dict[str, Any]] = []
    for kw, amenity in (("bệnh viện", "hospital"), ("phòng khám", "clinic"), ("nhà thuốc", "pharmacy")):
        try:
            q = urllib.parse.quote(kw)
            url = (
                f"https://nominatim.openstreetmap.org/search?format=jsonv2&addressdetails=1"
                f"&q={q}&viewbox={viewbox}&bounded=1&limit=10&accept-language=vi"
            )
            req = urllib.request.Request(url, headers={"User-Agent": "nckh-EchoCaree/1.0"})
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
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
                    "type_vi": type_vi.get(amenity, "Cơ sở y tế"),
                    "lat": elat,
                    "lng": elng,
                    "distance_m": round(dist_m),
                    "distance_km": round(dist_m / 1000.0, 2),
                    "address": addr,
                    "phone": "",
                    "maps_url": f"https://www.google.com/maps/dir/?api=1&destination={elat},{elng}&destination_place_id=&travelmode=driving&query={q_dest}",
                })
        except Exception:
            continue
    items.sort(key=lambda x: x["distance_m"])
    return items[:15]


def _fetch_overpass_medical(lat: float, lng: float, radius_m: int) -> List[Dict[str, Any]]:
    query = (
        f"[out:json][timeout:6];"
        f"(node[\"amenity\"~\"hospital|clinic|pharmacy|doctors\"](around:{radius_m},{lat},{lng});"
        f"way[\"amenity\"~\"hospital|clinic|pharmacy|doctors\"](around:{radius_m},{lat},{lng}););"
        f"out center 25;"
    )
    data = urllib.parse.urlencode({"data": query}).encode("utf-8")
    mirrors = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    ]
    raw = None
    for endpoint in mirrors:
        try:
            req = urllib.request.Request(endpoint, data=data, headers={"User-Agent": "nckh-EchoCaree/1.0"})
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            if raw and isinstance(raw.get("elements"), list):
                break
        except Exception:
            raw = None

    if raw is None:
        nom_items = _fetch_nominatim_medical(lat, lng, radius_m)
        if nom_items:
            return nom_items
        raise RuntimeError("All Overpass mirrors & Nominatim search failed")

    type_vi = {
        "hospital": "Bệnh viện",
        "clinic": "Phòng khám",
        "pharmacy": "Nhà thuốc",
        "doctors": "Bác sĩ / Trạm y tế",
    }
    items: List[Dict[str, Any]] = []
    seen = set()
    for el in raw.get("elements", []):
        tags = el.get("tags") or {}
        elat = el.get("lat") or (el.get("center") or {}).get("lat")
        elng = el.get("lon") or (el.get("center") or {}).get("lon")
        if elat is None or elng is None:
            continue
        dist_m = _haversine_m(lat, lng, float(elat), float(elng))
        amenity = str(tags.get("amenity", "clinic"))
        name = tags.get("name") or f"{type_vi.get(amenity, 'Cơ sở y tế')} gần đây"
        if name.lower() in seen:
            continue
        seen.add(name.lower())
        address = _format_osm_address(tags) or "Xem vị trí chính xác trên Google Maps"
        items.append({
            "name": name,
            "type": amenity,
            "type_vi": type_vi.get(amenity, "Cơ sở y tế"),
            "lat": float(elat),
            "lng": float(elng),
            "distance_m": round(dist_m),
            "distance_km": round(dist_m / 1000.0, 2),
            "address": address,
            "phone": tags.get("phone") or tags.get("contact:phone") or "",
            "maps_url": f"https://www.google.com/maps/dir/?api=1&destination={elat},{elng}",
        })
    items.sort(key=lambda x: x["distance_m"])
    return items[:15]
