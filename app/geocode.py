"""在线地名检索，以及直接按经纬度定位。"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request

_HEADERS = {"User-Agent": "SatDroneLoc/1.0 (local visual localization)"}
_PHOTON = "https://photon.komoot.io/api/"
_NUMBER = r"[+-]?\d+(?:\.\d+)?"


def search_places(query: str, limit: int = 6) -> list[dict]:
    text = " ".join(query.split())
    if not text:
        raise ValueError("请输入地名或经纬度")
    point = parse_lonlat(text)
    if point is not None:
        lon, lat = point
        return [
            {
                "name": f"{lon:.6f}, {lat:.6f}",
                "label": f"经度 {lon:.6f}  纬度 {lat:.6f}",
                "lon": lon,
                "lat": lat,
            }
        ]
    if len(text) > 80:
        raise ValueError("地名过长")
    count = min(max(limit, 1), 8)
    url = _PHOTON + "?" + urllib.parse.urlencode({"q": text, "limit": count})
    request = urllib.request.Request(url, headers=_HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"地名检索失败：{exc}") from exc
    return places_from_photon(payload)


def parse_lonlat(text: str) -> tuple[float, float] | None:
    """解析经纬度。两个数都在 ±90 内时按「经度, 纬度」。"""
    labeled = re.search(
        rf"经度\s*[：:]?\s*({_NUMBER}).{{0,12}}?纬度\s*[：:]?\s*({_NUMBER})",
        text,
    )
    if labeled:
        return _valid_lonlat(float(labeled.group(1)), float(labeled.group(2)))
    labeled = re.search(
        rf"纬度\s*[：:]?\s*({_NUMBER}).{{0,12}}?经度\s*[：:]?\s*({_NUMBER})",
        text,
    )
    if labeled:
        return _valid_lonlat(float(labeled.group(2)), float(labeled.group(1)))
    if re.search(r"[\u4e00-\u9fff]", text):
        return None
    numbers = [float(item) for item in re.findall(_NUMBER, text)]
    if len(numbers) != 2:
        return None
    first, second = numbers
    if abs(first) > 90 and abs(second) <= 90:
        return _valid_lonlat(first, second)
    if abs(second) > 90 and abs(first) <= 90:
        return _valid_lonlat(second, first)
    return _valid_lonlat(first, second)


def _valid_lonlat(lon: float, lat: float) -> tuple[float, float] | None:
    if -180 <= lon <= 180 and -90 <= lat <= 90:
        return lon, lat
    return None


def places_from_photon(payload: dict) -> list[dict]:
    places = []
    for feature in payload.get("features") or []:
        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates") or []
        if len(coordinates) < 2:
            continue
        lon, lat = float(coordinates[0]), float(coordinates[1])
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            continue
        props = feature.get("properties") or {}
        name = str(props.get("name") or "").strip()
        if not name:
            continue
        detail = [
            str(props[key]).strip()
            for key in ("city", "state", "country")
            if props.get(key) and str(props[key]).strip() != name
        ]
        places.append(
            {
                "name": name,
                "label": " · ".join([name, *detail]),
                "lon": lon,
                "lat": lat,
            }
        )
    return places
