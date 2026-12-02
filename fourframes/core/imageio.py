"""Image loading and saving that keeps bit depth and respects EXIF orientation.

Images are handled as NumPy arrays in RGB channel order, either uint8 or uint16.
OpenCV is used for decoding/encoding (fast, 16-bit aware); Pillow is used for
EXIF orientation and as a fallback decoder for formats OpenCV lacks (e.g. JPEG XL
when a Pillow JXL plugin is installed).
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".tif", ".tiff", ".png", ".jxl", ".webp", ".bmp")

try:  # optional JPEG XL support for Pillow
    import pillow_jxl  # noqa: F401
except Exception:  # pragma: no cover - optional
    pass


def _exif_orientation(path: str) -> int:
    try:
        with Image.open(path) as im:
            return int(im.getexif().get(0x0112, 1) or 1)
    except Exception:
        return 1


def apply_orientation(img: np.ndarray, orientation: int) -> np.ndarray:
    """Apply an EXIF orientation value (1-8) to an image array."""
    if orientation == 2:
        return img[:, ::-1].copy()
    if orientation == 3:
        return cv2.rotate(img, cv2.ROTATE_180)
    if orientation == 4:
        return img[::-1].copy()
    if orientation == 5:
        return np.ascontiguousarray(np.swapaxes(img, 0, 1))
    if orientation == 6:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.rotate(np.ascontiguousarray(np.swapaxes(img, 0, 1)), cv2.ROTATE_180)
    if orientation == 8:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _normalise(img: np.ndarray) -> np.ndarray:
    """Convert any decoded array to RGB uint8/uint16 (alpha is dropped)."""
    if img.dtype not in (np.uint8, np.uint16):
        if np.issubdtype(img.dtype, np.floating):
            img = np.clip(img, 0.0, 1.0) * 65535.0 + 0.5
            img = img.astype(np.uint16)
        elif img.dtype == np.int16 or img.dtype == np.int32 or img.dtype == np.uint32:
            img = np.clip(img, 0, 65535).astype(np.uint16)
        else:
            img = img.astype(np.uint8)
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    elif img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    return np.ascontiguousarray(img)


def load_image(path: str | os.PathLike) -> np.ndarray:
    """Load an image as RGB uint8 or uint16, with EXIF orientation applied."""
    path = str(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    data = np.fromfile(path, dtype=np.uint8)  # works with non-ASCII paths on Windows
    img = None
    if data.size:
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is not None:
        if img.ndim == 3 and img.shape[2] >= 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA if img.shape[2] == 4 else cv2.COLOR_BGR2RGB)
        img = _normalise(img)
        return apply_orientation(img, _exif_orientation(path))
    # Fallback: Pillow (handles JPEG XL with a plugin, some exotic TIFFs)
    try:
        with Image.open(path) as im:
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)
            if im.mode in ("I;16", "I;16B", "I;16L", "I"):
                arr = np.asarray(im).astype(np.uint16)
            else:
                arr = np.asarray(im.convert("RGB"))
            return _normalise(arr)
    except Exception as exc:
        raise ValueError(f"Could not read image '{Path(path).name}': unsupported or damaged file ({exc})") from exc


def save_image(path: str | os.PathLike, img: np.ndarray, quality: int = 95) -> None:
    """Save an RGB(A) uint8/uint16 image. JPEG is always written as 8-bit."""
    path = str(path)
    ext = Path(path).suffix.lower()
    if ext in (".jpg", ".jpeg"):
        if img.dtype == np.uint16:
            img = to_uint8(img)
        if img.ndim == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    elif ext in (".tif", ".tiff"):
        params = [cv2.IMWRITE_TIFF_COMPRESSION, 5]  # LZW, lossless
    elif ext == ".png":
        params = [cv2.IMWRITE_PNG_COMPRESSION, 6]
    elif ext == ".webp":
        if img.dtype == np.uint16:
            img = to_uint8(img)
        params = [cv2.IMWRITE_WEBP_QUALITY, 101 if quality >= 100 else int(quality)]
    elif ext == ".jxl":
        _save_jxl(path, img, quality)
        return
    else:
        params = []
    if img.ndim == 3:
        code = cv2.COLOR_RGBA2BGRA if img.shape[2] == 4 else cv2.COLOR_RGB2BGR
        bgr = cv2.cvtColor(img, code)
    else:
        bgr = img
    ok, buf = cv2.imencode(ext if ext else ".png", bgr, params)
    if not ok:
        raise IOError(f"Could not encode image as {ext}")
    buf.tofile(path)


def _save_jxl(path: str, img: np.ndarray, quality: int) -> None:
    from .jxl import jxl_available, encode_still
    if jxl_available():
        encode_still(img, path, quality, lossless=quality >= 100)
        return
    try:
        import pillow_jxl  # noqa: F401
    except Exception as exc:
        raise RuntimeError("JPEG XL still export needs the optional 'pillow-jxl-plugin' package") from exc
    mode = "RGBA" if img.shape[2] == 4 else "RGB"
    Image.fromarray(to_uint8(img), mode).save(path, quality=quality, lossless=quality >= 100)


def to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return ((img.astype(np.uint32) + 128) // 257).astype(np.uint8)
    return np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)


def max_value(img: np.ndarray) -> float:
    return 65535.0 if img.dtype == np.uint16 else 255.0


def to_gray_float(img: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Grayscale float32 in [0, 1], optionally downscaled with area averaging."""
    g = img.astype(np.float32) / max_value(img)
    if g.ndim == 3:
        g = g[:, :, 0] * 0.299 + g[:, :, 1] * 0.587 + g[:, :, 2] * 0.114
    if scale != 1.0:
        h, w = g.shape
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        g = cv2.resize(g, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return np.ascontiguousarray(g, dtype=np.float32)


def downscale(img: np.ndarray, max_side: int) -> tuple[np.ndarray, float]:
    """Return a downscaled copy (area filter) whose longest side is <= max_side, and the scale."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / float(max(h, w)))
    if s >= 1.0:
        return img, 1.0
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA), s
