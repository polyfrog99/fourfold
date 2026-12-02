"""Warping frames onto the output canvas, plus optional exposure matching."""
from __future__ import annotations

import cv2
import numpy as np

from .imageio import max_value, to_gray_float

INTERPOLATION = {"lanczos": cv2.INTER_LANCZOS4, "cubic": cv2.INTER_CUBIC, "linear": cv2.INTER_LINEAR}


def canvas_matrix(H: np.ndarray, rect, out_scale: float = 1.0, src_scale: float = 1.0) -> np.ndarray:
    """Matrix from (possibly downscaled) source pixels to (possibly scaled) canvas pixels."""
    x0, y0 = rect[0], rect[1]
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    So = np.diag([out_scale, out_scale, 1.0])
    Si = np.diag([1 / src_scale, 1 / src_scale, 1.0])
    return So @ T @ H @ Si


def warp_rgba(src: np.ndarray, M: np.ndarray, out_size, interp: str = "lanczos", gain=None) -> np.ndarray:
    """Warp an RGB image to an RGBA canvas. Alpha marks where the frame has real pixels.

    ``gain`` is an optional per-channel multiplier (exposure/colour match). The dtype of
    the source is preserved (8- or 16-bit).
    """
    w, h = out_size
    flags = INTERPOLATION.get(interp, cv2.INTER_LANCZOS4)
    # Lanczos/cubic ringing can overshoot; work in float only when a gain is applied.
    img = src
    if gain is not None and np.any(np.abs(np.asarray(gain) - 1.0) > 1e-4):
        mv = max_value(src)
        img = np.clip(src.astype(np.float32) * np.asarray(gain, np.float32)[None, None, :], 0, mv).astype(src.dtype)
    rgb = cv2.warpPerspective(np.ascontiguousarray(img), M, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(0, 0, 0))
    mv = int(max_value(src))
    ones = np.full(src.shape[:2], mv, dtype=src.dtype)
    alpha = cv2.warpPerspective(ones, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0)
    # Edge pixels were blended with the black border, i.e. they are premultiplied. Convert them to
    # straight alpha so compositing onto white (or saving with transparency) shows no dark fringe.
    edge = (alpha > 0) & (alpha < mv)
    if edge.any():
        a = alpha[edge].astype(np.float32)[:, None] / mv
        rgb[edge] = np.clip(rgb[edge].astype(np.float32) / a + 0.5, 0, mv).astype(rgb.dtype)
    return np.dstack([rgb, alpha])


def flatten(rgba: np.ndarray, background=(0, 0, 0)) -> np.ndarray:
    """Composite RGBA over a solid background colour (given as 0..1 floats)."""
    mv = max_value(rgba)
    a = rgba[:, :, 3:4].astype(np.float32) / mv
    if a.min() >= 1.0:
        return np.ascontiguousarray(rgba[:, :, :3])
    bg = np.asarray(background, np.float32) * mv
    out = rgba[:, :, :3].astype(np.float32) * a + bg[None, None, :] * (1 - a)
    return np.clip(out + 0.5, 0, mv).astype(rgba.dtype)


def exposure_gains(ref: np.ndarray, mov: np.ndarray, H: np.ndarray, work: int = 800) -> np.ndarray:
    """Per-channel gains that match the mean colour of ``mov`` (aligned by H) to ``ref`` over
    their overlap. Robust to moving subjects by ignoring the most different pixels."""
    s = min(1.0, work / max(ref.shape[:2]))
    rs = cv2.resize(ref, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    S = np.diag([s, s, 1.0])
    M = S @ H @ np.linalg.inv(S)
    ms_src = cv2.resize(mov, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).astype(np.float32)
    wm = cv2.warpPerspective(ms_src, M, (rs.shape[1], rs.shape[0]), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.ones(ms_src.shape[:2], np.uint8), M, (rs.shape[1], rs.shape[0]),
                                flags=cv2.INTER_NEAREST) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if valid.sum() < 100:
        return np.ones(3)
    # drop the 30% most different pixels (moving subjects) after a first global match
    g0 = rs[valid].mean(0) / np.maximum(wm[valid].mean(0), 1e-3)
    diff = np.abs(rs - wm * g0[None, None, :]).sum(2)
    thr = np.percentile(diff[valid], 70)
    keep = valid & (diff <= thr)
    gains = rs[keep].mean(0) / np.maximum(wm[keep].mean(0), 1e-3)
    return np.clip(gains, 0.5, 2.0)
