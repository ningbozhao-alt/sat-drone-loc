"""把大疆云台偏航从磁北改到真北。系数是公开的 WMM2020。"""

from __future__ import annotations

import math
from datetime import date
from functools import lru_cache
from pathlib import Path

_COF = Path(__file__).with_name("wmm2020.cof")
_EARTH_A_KM = 6378.137
_EARTH_F = 1 / 298.257223563
_EARTH_E2 = _EARTH_F * (2 - _EARTH_F)
_REF_RADIUS_KM = 6371.2


def magnetic_declination(lat_deg: float, lon_deg: float, decimal_year: float | None = None) -> float:
    """磁偏角，东偏为正。真航向 = 磁航向 + 磁偏角。"""
    year = _decimal_year(date.today()) if decimal_year is None else decimal_year
    epoch, rows, max_n = _model()
    gnm = [[0.0] * (max_n + 1) for _ in range(max_n + 1)]
    hnm = [[0.0] * (max_n + 1) for _ in range(max_n + 1)]
    years = year - epoch
    for n, m, g, h, dg, dh in rows:
        gnm[n][m] = g + dg * years
        hnm[n][m] = h + dh * years

    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    radius = _EARTH_A_KM / math.sqrt(1 - _EARTH_E2 * sin_lat * sin_lat)
    xp = radius * cos_lat
    zp = radius * (1 - _EARTH_E2) * sin_lat
    geocentric_r = math.hypot(xp, zp)
    lat_gc = math.atan2(zp, xp)
    colatitude = math.pi / 2 - lat_gc
    values, slopes = _schmidt(colatitude, max_n)

    radius_ratio = _REF_RADIUS_KM / geocentric_r
    power = radius_ratio * radius_ratio
    radial = 0.0
    north_gc = 0.0
    east = 0.0
    sin_colat = math.sin(colatitude)
    for n in range(1, max_n + 1):
        power *= radius_ratio
        for m in range(n + 1):
            cosine = math.cos(m * lon)
            sine = math.sin(m * lon)
            coef = gnm[n][m] * cosine + hnm[n][m] * sine
            radial += (n + 1) * power * coef * values[n][m]
            north_gc += power * coef * slopes[n][m]
            if m and abs(sin_colat) > 1e-8:
                east += power * m * (gnm[n][m] * sine - hnm[n][m] * cosine) * values[n][m] / sin_colat

    tilt = lat - lat_gc
    north = north_gc * math.cos(tilt) - (-radial) * math.sin(tilt)
    return math.degrees(math.atan2(east, north))


def ground_yaw(magnetic_yaw: float | None, lat_deg: float, lon_deg: float, decimal_year: float | None = None) -> float:
    """图像上方相对真北的顺时针角度。没有磁航向时按正北。"""
    if magnetic_yaw is None:
        return 0.0
    return magnetic_yaw + magnetic_declination(lat_deg, lon_deg, decimal_year)


def _decimal_year(day: date) -> float:
    start = date(day.year, 1, 1)
    end = date(day.year + 1, 1, 1)
    return day.year + (day - start).days / (end - start).days


@lru_cache(maxsize=1)
def _model() -> tuple[float, tuple[tuple[int, int, float, float, float, float], ...], int]:
    epoch = 2020.0
    rows: list[tuple[int, int, float, float, float, float]] = []
    for line in _COF.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("9999"):
            if parts and parts[0].startswith("9999"):
                break
            continue
        if len(parts) < 6:
            epoch = float(parts[0])
            continue
        rows.append((int(parts[0]), int(parts[1]), *(float(part) for part in parts[2:6])))
    max_n = max(row[0] for row in rows)
    return epoch, tuple(rows), max_n


def _schmidt(colatitude: float, max_n: int) -> tuple[list[list[float]], list[list[float]]]:
    """施密特半归一化勒让德函数，以及它对余纬的导数。"""
    values = [[0.0] * (max_n + 1) for _ in range(max_n + 1)]
    slopes = [[0.0] * (max_n + 1) for _ in range(max_n + 1)]
    sin_theta = math.sin(colatitude)
    cos_theta = math.cos(colatitude)
    values[0][0] = 1.0
    for n in range(1, max_n + 1):
        factor = 1.0 if n == 1 else math.sqrt(1 - 1 / (2 * n))
        values[n][n] = sin_theta * values[n - 1][n - 1] * factor
        slopes[n][n] = factor * (cos_theta * values[n - 1][n - 1] + sin_theta * slopes[n - 1][n - 1])
        scale = math.sqrt(2 * n - 1)
        values[n][n - 1] = scale * cos_theta * values[n - 1][n - 1]
        slopes[n][n - 1] = scale * (-sin_theta * values[n - 1][n - 1] + cos_theta * slopes[n - 1][n - 1])
        for m in range(n - 2, -1, -1):
            divider = math.sqrt(n * n - m * m)
            lower = math.sqrt((n - 1) * (n - 1) - m * m)
            values[n][m] = ((2 * n - 1) * cos_theta * values[n - 1][m] - lower * values[n - 2][m]) / divider
            slopes[n][m] = (
                (2 * n - 1) * (-sin_theta * values[n - 1][m] + cos_theta * slopes[n - 1][m])
                - lower * slopes[n - 2][m]
            ) / divider
    return values, slopes
