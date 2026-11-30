"""读取航拍，并把浏览器上传的图片复制到 data/photos。"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from PIL import Image

from app.config import MAX_UPLOAD_BYTES, PHOTO_DIR

_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
_MEDIA = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def remember_path(stored: str) -> str:
    """记下用户选出的图片路径。不是图片路径则忽略。"""
    text = str(stored or "").strip().strip('"')
    if not text or len(text) > 500:
        return ""
    path = Path(text)
    if path.suffix.lower() not in _SUFFIXES:
        return ""
    try:
        if path.is_file():
            return str(path.resolve())
    except OSError:
        return ""
    return str(path)


def store_photo(data: bytes, filename: str) -> str:
    """把上传内容复制到 data/photos。相同内容只保留一份。"""
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename or "").suffix.lower()
    if suffix not in _SUFFIXES:
        suffix = ".jpg"
    dest = PHOTO_DIR / (hashlib.sha256(data).hexdigest()[:20] + suffix)
    if not dest.is_file():
        temporary = dest.with_suffix(dest.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(dest)
    return str(dest.resolve())


def release_photo(image_path: str, still_used: bool) -> None:
    """没有其他目标再用这份副本时，删除 data/photos 里的文件。"""
    if still_used or not image_path:
        return
    path = Path(image_path)
    try:
        resolved = path.resolve()
        root = PHOTO_DIR.resolve()
    except OSError:
        return
    if root not in resolved.parents or not resolved.is_file():
        return
    resolved.unlink()


def read_image_file(path_text: str) -> tuple[Path, bytes]:
    path = Path(str(path_text or "").strip().strip('"'))
    if path.suffix.lower() not in _SUFFIXES:
        raise ValueError("只接受 jpg、png、tif、webp")
    if not path.is_file():
        raise FileNotFoundError("找不到这张图片")
    data = path.read_bytes()
    if not data:
        raise ValueError("图片是空的")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("图片超过 50 MB")
    return path.resolve(), data


def display_image(path: Path, data: bytes, max_side: int = 0) -> tuple[bytes, str]:
    """地图贴图时缩小后放在内存里返回，不写新文件。"""
    suffix = path.suffix.lower()
    if max_side <= 0 and suffix in _MEDIA:
        return data, _MEDIA[suffix]
    limit = 4096 if max_side <= 0 else min(max_side, 2048)
    return _shrink_jpeg(data, limit), "image/jpeg"


def _shrink_jpeg(data: bytes, max_side: int) -> bytes:
    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=82)
        return out.getvalue()
