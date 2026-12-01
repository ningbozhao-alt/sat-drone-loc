"""从航拍 JPEG 读取经纬度、相机和姿态，并推算地面范围。"""

from __future__ import annotations

import io
import math
import re

from PIL import Image
from PIL.ExifTags import GPSTAGS

from app.declination import ground_yaw, magnetic_declination
from app.geo import gsd_m

_METERS_PER_DEG = 111_320.0


def read_photo_meta(data: bytes) -> dict:
    """有经纬度时给出中心和大致范围。读不到位置时 has_gps 为 False。"""
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (OSError, ValueError):
        return _empty_photo()
    width, height = image.size
    lonlat = _gps_lonlat(image)
    xmp = _xmp_fields(data)
    relative = _float(xmp.get("RelativeAltitude"))
    focal_px = _float(xmp.get("CalibratedFocalLength"))
    gsd = None
    if relative and focal_px and relative > 1 and focal_px > 1:
        gsd = relative / focal_px
    yaw = _float(xmp.get("GimbalYawDegree"))
    pitch = _float(xmp.get("GimbalPitchDegree"))
    roll = _float(xmp.get("GimbalRollDegree"))
    payload = {
        "has_gps": lonlat is not None,
        "gsd_m": gsd,
        "width": width,
        "height": height,
        "camera": xmp.get("Model") or "",
        "relative_altitude_m": relative,
        "gimbal_pitch_deg": pitch,
        "gimbal_roll_deg": roll if roll is not None else 0.0,
        "yaw_deg": yaw if yaw is not None else 0.0,
        "declination_deg": 0.0,
        "center": None,
        "footprint": None,
        "view_zoom": None,
    }
    if lonlat is None:
        return payload
    lon, lat = lonlat
    if yaw is not None:
        payload["declination_deg"] = magnetic_declination(lat, lon)
        payload["yaw_deg"] = ground_yaw(yaw, lat, lon)
    payload["center"] = {"lon": lon, "lat": lat}
    payload["view_zoom"] = _view_zoom(lat, gsd)
    if gsd:
        payload["footprint"] = [
            {"lon": corner[0], "lat": corner[1]}
            for corner in footprint_corners(lon, lat, width, height, gsd, payload["yaw_deg"])
        ]
    return payload


def footprint_corners(
    lon: float,
    lat: float,
    width: int,
    height: int,
    gsd_m: float,
    yaw_deg: float,
    pitch_deg: float = -90.0,
    roll_deg: float = 0.0,
    altitude_m: float | None = None,
) -> list[tuple[float, float]]:
    """图像四角。偏航相对真北顺时针，横滚和俯仰按云台姿态投到水平地面。"""
    corners = []
    for px, py in ((0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)):
        east, north = pixel_offset_meters(
            px, py, width, height, gsd_m, yaw_deg, pitch_deg, roll_deg, altitude_m
        )
        corners.append(offset_lonlat(lon, lat, east, north))
    return corners


def pixel_offset_meters(
    px: float,
    py: float,
    width: int,
    height: int,
    gsd_m: float,
    yaw_deg: float,
    pitch_deg: float = -90.0,
    roll_deg: float = 0.0,
    altitude_m: float | None = None,
) -> tuple[float, float]:
    """像素相对图像中心的地面偏移。正横滚使图像上方顺时针离开偏航方向。"""
    gsd = gsd_m if gsd_m and gsd_m > 0 else 1.0
    height_m = altitude_m if altitude_m and altitude_m > 1 else 1.0
    focal = height_m / gsd
    optical, right, down = _camera_axes(yaw_deg, pitch_deg, roll_deg)
    dx = (px - (width - 1) / 2.0) / focal
    dy = (py - (height - 1) / 2.0) / focal
    direction = (
        optical[0] + dx * right[0] + dy * down[0],
        optical[1] + dx * right[1] + dy * down[1],
        optical[2] + dx * right[2] + dy * down[2],
    )
    if direction[2] >= -1e-6:
        return 0.0, 0.0
    distance = -height_m / direction[2]
    return distance * direction[0], distance * direction[1]


def _camera_axes(yaw_deg: float, pitch_deg: float, roll_deg: float):
    """光轴、图像向右、图像向下。俯仰 -90 为垂直向下。"""
    yaw = math.radians(yaw_deg)
    tilt = math.radians(pitch_deg + 90.0)
    roll = math.radians(roll_deg)
    optical = (
        math.sin(tilt) * math.sin(yaw),
        math.sin(tilt) * math.cos(yaw),
        -math.cos(tilt),
    )
    right = (math.cos(yaw), -math.sin(yaw), 0.0)
    down = _cross(optical, right)
    if abs(roll) > 1e-8:
        right = _rotate(right, optical, roll)
        down = _rotate(down, optical, roll)
    return optical, right, down


def _cross(left: tuple[float, float, float], right: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def _rotate(vector, axis, angle: float) -> tuple[float, float, float]:
    cosine, sine = math.cos(angle), math.sin(angle)
    crossed = _cross(axis, vector)
    dot = axis[0] * vector[0] + axis[1] * vector[1] + axis[2] * vector[2]
    return tuple(
        vector[i] * cosine + crossed[i] * sine + axis[i] * dot * (1.0 - cosine) for i in range(3)
    )


def offset_lonlat(lon: float, lat: float, east_m: float, north_m: float) -> tuple[float, float]:
    lat2 = lat + north_m / _METERS_PER_DEG
    cos_lat = math.cos(math.radians(lat))
    lon2 = lon + east_m / (_METERS_PER_DEG * cos_lat) if abs(cos_lat) > 1e-6 else lon
    return lon2, lat2


def _empty_photo() -> dict:
    return {
        "has_gps": False,
        "gsd_m": None,
        "width": 0,
        "height": 0,
        "camera": "",
        "relative_altitude_m": None,
        "gimbal_pitch_deg": None,
        "gimbal_roll_deg": 0.0,
        "yaw_deg": 0.0,
        "declination_deg": 0.0,
        "center": None,
        "footprint": None,
        "view_zoom": None,
    }


def _view_zoom(lat: float, gsd: float | None) -> int:
    target = 0.2 if gsd is None else max(gsd, 0.2)
    best_zoom = 17
    best_gap = float("inf")
    for zoom in range(19, 9, -1):
        gap = abs(gsd_m(lat, zoom) - target)
        if gap < best_gap:
            best_zoom = zoom
            best_gap = gap
    return best_zoom


def _gps_lonlat(image: Image.Image) -> tuple[float, float] | None:
    gps_ifd = image.getexif().get_ifd(0x8825)
    if not gps_ifd:
        return None
    gps = {GPSTAGS.get(key, key): value for key, value in gps_ifd.items()}
    if "GPSLatitude" not in gps or "GPSLongitude" not in gps:
        return None
    lat = _dms(gps["GPSLatitude"], gps.get("GPSLatitudeRef", "N"))
    lon = _dms(gps["GPSLongitude"], gps.get("GPSLongitudeRef", "E"))
    if lat is None or lon is None:
        return None
    return lon, lat


def _dms(value, ref: str) -> float | None:
    try:
        degrees, minutes, seconds = (float(part) for part in value)
    except (TypeError, ValueError):
        return None
    sign = -1 if ref in ("S", "W") else 1
    return sign * (degrees + minutes / 60.0 + seconds / 3600.0)


def _xmp_fields(data: bytes) -> dict[str, str]:
    start = data.find(b"<x:xmpmeta")
    end = data.find(b"</x:xmpmeta>")
    if start < 0 or end < start:
        return {}
    blob = data[start : end + 12]
    fields = {}
    for key in (
        "RelativeAltitude",
        "AbsoluteAltitude",
        "CalibratedFocalLength",
        "GimbalPitchDegree",
        "GimbalYawDegree",
        "GimbalRollDegree",
        "FlightPitchDegree",
        "FlightYawDegree",
        "FlightRollDegree",
    ):
        match = re.search(rb"drone-dji:" + key.encode() + rb'="([^"]+)"', blob)
        if match:
            fields[key] = match.group(1).decode()
    model = re.search(rb'tiff:Model="([^"]+)"', blob)
    if model:
        fields["Model"] = model.group(1).decode()
    return fields


def _float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None
