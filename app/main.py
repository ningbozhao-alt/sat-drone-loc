"""本地 Web：态势地图、任务区镶嵌、上传定位。"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.check import run_self_check
from app.config import MAX_UPLOAD_BYTES, OFFLINE_DIR, ROOT
from app.geo import gsd_m, pixel_to_lonlat, select_zoom
from app.geocode import search_places
from app.jobs import create_job, job_dir, load_meta, load_mosaic, save_meta
from app.localize import localize, map_query_pixel
from app.mosaic import build_mosaic
from app.photo_meta import offset_lonlat, pixel_offset_meters, read_photo_meta
from app.photos import display_image, read_image_file, store_photo
from app.targets import clear_targets, delete_target, list_targets, upsert_target
from app.tiles import (
    configure_offline,
    ensure_dirs,
    load_settings,
    mosaic_from_geotiff,
    save_settings,
    tile_bgr,
    tile_png,
)

STATIC = ROOT / "static"


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    ensure_dirs()
    (ROOT / "data" / "jobs").mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="SatDroneLoc", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class AoiBody(BaseModel):
    west: float
    south: float
    east: float
    north: float
    source: str = "online"
    target_gsd_m: float | None = None


class PhotoPointBody(BaseModel):
    lon: float
    lat: float
    gsd_m: float
    yaw_deg: float = 0
    pitch_deg: float = -90
    roll_deg: float = 0
    altitude_m: float | None = None
    width: int
    height: int
    x: float
    y: float


class PointBody(BaseModel):
    job_id: str
    x: float
    y: float


class JobBody(BaseModel):
    job_id: str


class SettingsBody(BaseModel):
    tile_url: str = Field(default="")
    provider: str = Field(default="")
    tianditu_tk: str = Field(default="")


class FootprintPoint(BaseModel):
    lon: float
    lat: float


class TargetBody(BaseModel):
    id: str
    name: str
    note: str = ""
    lon: float
    lat: float
    kind: str = "target"
    image_path: str = ""
    footprint: list[FootprintPoint] = []


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/geocode")
def geocode(q: str = ""):
    try:
        return search_places(q)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/targets")
def get_targets():
    return list_targets()


@app.post("/api/targets")
def save_target(body: TargetBody):
    try:
        return upsert_target(body.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/targets/clear")
def clear_target_list():
    clear_targets()
    return {"ok": True}


@app.delete("/api/targets/{target_id}")
def remove_target(target_id: str):
    delete_target(target_id)
    return {"ok": True}


@app.get("/api/settings")
def get_settings():
    settings = load_settings()
    offline = settings.get("offline")
    return _settings_payload(settings, offline)


@app.post("/api/settings")
def update_settings(body: SettingsBody):
    patch = {}
    if body.provider:
        patch["provider"] = body.provider
    if body.tianditu_tk:
        patch["tianditu_tk"] = body.tianditu_tk
    if body.tile_url:
        patch["tile_url"] = body.tile_url
    try:
        saved = save_settings(patch)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return _settings_payload(saved, saved.get("offline"))


def _settings_payload(settings: dict, offline) -> dict:
    return {
        "provider": settings.get("provider") or "esri",
        "tile_url": settings.get("tile_url"),
        "tianditu_tk": settings.get("tianditu_tk") or "",
        "max_zoom": settings.get("max_zoom") or 19,
        "offline": offline,
    }


async def _load_upload(path: str, file: UploadFile | None) -> tuple[bytes, str]:
    """有本机路径就直接读。浏览器上传时复制一份到 data/photos。"""
    if path.strip():
        resolved, raw = read_image_file(path)
        return raw, str(resolved)
    if file is None or not file.filename:
        raise ValueError("请选择航拍图片")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("图片超过 50 MB")
    if not raw:
        raise ValueError("图片是空的")
    return raw, store_photo(raw, file.filename)


@app.get("/api/local-image")
def local_image(path: str, max_side: int = 0):
    try:
        resolved, raw = read_image_file(path)
        payload, media = display_image(resolved, raw, max_side)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(content=payload, media_type=media)


@app.get("/tiles/{z}/{x}/{y}.png")
def tiles(z: int, x: int, y: int, mode: str = "online"):
    try:
        payload = tile_png(z, x, y, mode)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
    return Response(content=payload, media_type="image/png")


@app.post("/api/aoi")
async def create_aoi(body: AoiBody):
    try:
        meta = await asyncio.to_thread(
            _build_aoi,
            body.west,
            body.south,
            body.east,
            body.north,
            body.source,
            body.target_gsd_m,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
    return meta


@app.post("/api/photo")
async def photo_info(path: str = Form(""), file: UploadFile | None = File(None)):
    try:
        raw, image_path = await _load_upload(path, file)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    photo = read_photo_meta(raw)
    photo["ok"] = True
    photo["source"] = "metadata" if photo.get("has_gps") else ""
    photo["image_path"] = image_path
    return photo


@app.post("/api/localize")
async def localize_photo(
    path: str = Form(""),
    job_id: str = Form(""),
    file: UploadFile | None = File(None),
):
    try:
        raw, image_path = await _load_upload(path, file)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    photo = read_photo_meta(raw)
    if photo.get("has_gps"):
        payload = _from_photo(photo)
        payload["image_path"] = image_path
        return payload
    if not job_id:
        raise HTTPException(400, "照片没有经纬度，请先建立搜索底图再匹配")
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "无法读取图片，请上传 jpg、png 或 tif")
    try:
        mosaic = load_mosaic(job_id)
        meta = load_meta(job_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    result = await asyncio.to_thread(
        localize, mosaic, image, photo.get("gsd_m"), meta.get("gsd_m")
    )
    payload = _place(result, meta)
    payload["source"] = "match"
    payload["gsd_m"] = photo.get("gsd_m")
    payload["image_path"] = image_path
    if result["ok"]:
        meta["transform"] = result["transform"]
        save_meta(job_id, meta)
    else:
        meta.pop("transform", None)
        save_meta(job_id, meta)
    return payload


@app.post("/api/photo-point")
def photo_point(body: PhotoPointBody):
    east, north = pixel_offset_meters(
        body.x,
        body.y,
        body.width,
        body.height,
        body.gsd_m,
        body.yaw_deg,
    )
    lon, lat = offset_lonlat(body.lon, body.lat, east, north)
    return {"ok": True, "lon": lon, "lat": lat}


@app.post("/api/point")
def point(body: PointBody):
    try:
        meta = load_meta(body.job_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    transform = meta.get("transform")
    if not transform:
        raise HTTPException(400, "请先完成一次成功的定位")
    px, py = map_query_pixel(transform, body.x, body.y)
    lon, lat = pixel_to_lonlat(px, py, meta["origin_x"], meta["origin_y"], meta["m_per_px"])
    return {"ok": True, "lon": lon, "lat": lat, "pixel": {"x": px, "y": py}}


@app.post("/api/self-check")
async def self_check(body: JobBody):
    try:
        mosaic = load_mosaic(body.job_id)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    try:
        return await asyncio.to_thread(run_self_check, mosaic)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/jobs/{job_id}/mosaic.png")
def mosaic_image(job_id: str):
    try:
        path = job_dir(job_id) / "mosaic.png"
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(404, str(exc)) from exc
    if not path.is_file():
        raise HTTPException(404, "镶嵌图不存在")
    return FileResponse(path, media_type="image/png")


@app.post("/api/offline")
async def offline(file: UploadFile | None = File(None), xyz_dir: str = Form("")):
    ensure_dirs()
    if xyz_dir.strip():
        try:
            saved = configure_offline("xyz", Path(xyz_dir.strip()))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return saved["offline"]
    if file is None or not file.filename:
        raise HTTPException(400, "请上传 MBTiles 或 GeoTIFF，或填写本机 XYZ 目录")
    suffix = Path(file.filename).suffix.lower()
    if suffix == ".mbtiles":
        kind = "mbtiles"
    elif suffix in {".tif", ".tiff"}:
        kind = "geotiff"
    else:
        raise HTTPException(400, "只接受 .mbtiles、.tif、.tiff")
    dest = OFFLINE_DIR / f"basemap{suffix}"
    written = 0
    with dest.open("wb") as handle:
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            handle.write(chunk)
    if written == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "上传文件是空的")
    saved = configure_offline(kind, dest)
    return saved["offline"]


def _build_aoi(
    west: float,
    south: float,
    east: float,
    north: float,
    source: str,
    target_gsd_m: float | None = None,
) -> dict:
    if source not in {"online", "cache", "offline"}:
        raise ValueError("底图来源无效")
    settings = load_settings()
    max_zoom = int(settings.get("max_zoom") or 19)
    offline = settings.get("offline")
    if source == "offline" and offline and offline.get("kind") == "geotiff":
        zoom = select_zoom(
            west, south, east, north, target_gsd_m=target_gsd_m, max_zoom=max_zoom
        )
        image, origin_x, origin_y, m_per_px = mosaic_from_geotiff(
            Path(offline["path"]), west, south, east, north, zoom
        )
        built = {
            "image": image,
            "zoom": zoom,
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "origin_x": origin_x,
            "origin_y": origin_y,
            "m_per_px": m_per_px,
            "gsd_m": gsd_m((south + north) / 2.0, zoom),
            "tile_count": 0,
            "west": west,
            "south": south,
            "east": east,
            "north": north,
        }
    else:
        built = build_mosaic(
            lambda z, x, y: tile_bgr(z, x, y, source),
            west,
            south,
            east,
            north,
            target_gsd_m,
            max_zoom,
        )
    image = built.pop("image")
    job_id = create_job(image, built)
    return {
        "job_id": job_id,
        "zoom": built["zoom"],
        "width": built["width"],
        "height": built["height"],
        "gsd_m": round(built["gsd_m"], 3),
        "tile_count": built["tile_count"],
    }


def _from_photo(photo: dict) -> dict:
    oblique = (
        photo.get("gimbal_pitch_deg") is not None and photo["gimbal_pitch_deg"] > -75
    )
    return {
        "ok": True,
        "source": "metadata",
        "reason": "俯仰较大，地面范围按垂直拍摄估算，中心仍在飞机位置。" if oblique else "",
        "center": photo["center"],
        "footprint": photo["footprint"],
        "gsd_m": photo["gsd_m"],
        "view_zoom": photo["view_zoom"],
        "camera": photo["camera"],
        "width": photo["width"],
        "height": photo["height"],
        "yaw_deg": photo["yaw_deg"],
        "declination_deg": photo.get("declination_deg") or 0.0,
        "relative_altitude_m": photo["relative_altitude_m"],
        "gimbal_pitch_deg": photo["gimbal_pitch_deg"],
        "gimbal_roll_deg": photo.get("gimbal_roll_deg") or 0.0,
    }


def _place(result: dict, meta: dict) -> dict:
    payload = {
        "ok": result["ok"],
        "reason": result["reason"],
        "inliers": result["inliers"],
        "reproj_error_px": result["reproj_error_px"],
        "confidence": result["confidence"],
        "ncc": result["ncc"],
        "center": None,
        "footprint": None,
    }
    if not result["ok"]:
        return payload
    payload["center"] = _lonlat(result["center_px"], meta)
    payload["footprint"] = [_lonlat(point, meta) for point in result["corners_px"]]
    return payload


def _lonlat(point, meta: dict) -> dict:
    lon, lat = pixel_to_lonlat(
        point[0], point[1], meta["origin_x"], meta["origin_y"], meta["m_per_px"]
    )
    return {"lon": lon, "lat": lat}
