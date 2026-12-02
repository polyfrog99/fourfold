"""Output canvas and cropping.

The canvas is defined in the reference frame's full-resolution pixel grid. Cropping is
independent of alignment: alignment only produces transforms, and the crop mode decides
how much of the (partly empty) aligned frames to keep.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import cv2
import numpy as np

CROP_MODES = ("auto", "manual", "fixed", "full")
CROP_MODE_LABELS = {
    "auto": "Automatic minimum crop (fully stable)",
    "manual": "Manual crop",
    "fixed": "Fixed output size",
    "full": "Keep everything (transparent edges)",
}
ASPECTS = {"free": None, "original": "original", "1:1": 1.0, "5:4": 5 / 4, "4:3": 4 / 3, "3:2": 3 / 2,
           "16:9": 16 / 9, "4:5": 4 / 5, "3:4": 3 / 4, "2:3": 2 / 3, "9:16": 9 / 16}


@dataclass
class CropSettings:
    mode: str = "auto"
    aspect: str = "free"
    extra_x: float = 0.0      # additional crop (fraction of width) per side; negative keeps more
    extra_y: float = 0.0
    lock_extra: bool = True   # same amount horizontally and vertically
    manual: list = field(default_factory=lambda: [0.05, 0.05, 0.95, 0.95])  # fractions of the reference frame
    fixed_w: int = 1920
    fixed_h: int = 1080
    offset_x: float = 0.0     # -1..1 shift of a fixed canvas within the frame
    offset_y: float = 0.0
    background: str = "black"  # how empty areas are flattened for formats without transparency

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


def corners(size) -> np.ndarray:
    w, h = size
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)


def project_points(H, pts):
    q = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return q[:, :2] / q[:, 2:3]


def union_bbox(frame_sizes, matrices) -> tuple[int, int, int, int]:
    """Bounding box (x0, y0, x1, y1) of all transformed frames in reference coordinates."""
    pts = np.vstack([project_points(H, corners(sz)) for sz, H in zip(frame_sizes, matrices)])
    x0, y0 = np.floor(pts.min(0)).astype(int)
    x1, y1 = np.ceil(pts.max(0)).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def common_mask(frame_sizes, matrices, ref_size, scale: float, min_cover: int | None = None,
                grow: float = 0.0) -> np.ndarray:
    """Pixels (in a downscaled reference grid) covered by every transformed frame.

    With ``min_cover`` (reconstruction), a pixel only needs that many frames to cover it, and must
    lie within ``grow`` full-resolution pixels of every frame (the maximum fill distance).
    """
    w, h = ref_size
    mw, mh = max(1, round(w * scale)), max(1, round(h * scale))
    S = np.diag([mw / w, mh / h, 1.0])
    masks = []
    for (fw, fh), H in zip(frame_sizes, matrices):
        poly = project_points(S @ H, corners((fw, fh))).astype(np.float32)
        m = np.zeros((mh, mw), np.uint8)
        cv2.fillConvexPoly(m, np.round(poly * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
        masks.append(m)
    if min_cover is None or min_cover >= len(masks):
        mask = np.ones((mh, mw), np.uint8)
        for m in masks:
            mask &= m
    else:
        count = np.sum(masks, axis=0)
        mask = (count >= max(1, min_cover)).astype(np.uint8)
        g = grow * mw / w
        if g > 0:
            for m in masks:
                d = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 3)
                mask &= (d <= g).astype(np.uint8)
    # stay a pixel inside the edge so interpolation never pulls in empty border
    return cv2.erode(mask, np.ones((3, 3), np.uint8))


def largest_rect(mask: np.ndarray, aspect: float | None) -> tuple[float, float, float, float]:
    """Largest axis-aligned rectangle (x0, y0, x1, y1) inside a mask.

    For a fixed aspect, the mask is stretched so that the rectangle becomes a square, and the
    biggest square is found with a chessboard distance transform (the mask is the intersection
    of convex quadrilaterals, for which this is exact up to a pixel). For a free aspect a range
    of aspects is tried and the largest area wins.
    """
    h, w = mask.shape
    if mask.sum() == 0:
        return (0.0, 0.0, 0.0, 0.0)
    aspects = [aspect] if aspect else list(np.geomspace(w / h / 2.5, w / h * 2.5, 41))
    best, best_area = None, -1.0
    cx, cy = w / 2.0, h / 2.0
    for a in aspects:
        # stretch so that a rectangle of aspect a (w/h) becomes a square
        nw = max(2, int(round(w / a)))
        m = cv2.resize(mask, (nw, h), interpolation=cv2.INTER_NEAREST)
        m = np.pad(m, 1)
        d = cv2.distanceTransform(m, cv2.DIST_C, 3)[1:-1, 1:-1]
        dmax = float(d.max())
        if dmax <= 0:
            continue
        ys, xs = np.nonzero(d >= dmax - 1e-6)
        # pick the candidate nearest to the centre for a balanced crop
        xs_o = (xs + 0.5) * a
        i = int(np.argmin((xs_o - cx) ** 2 + (ys + 0.5 - cy) ** 2))
        half_h = dmax - 0.5
        half_w = half_h * a
        area = half_w * half_h
        if area > best_area:
            ccx, ccy = xs_o[i], ys[i] + 0.5
            best = (ccx - half_w, ccy - half_h, ccx + half_w, ccy + half_h)
            best_area = area
    if best is None:
        return (0.0, 0.0, 0.0, 0.0)
    x0, y0, x1, y1 = best
    return (max(0.0, x0), max(0.0, y0), min(float(w), x1), min(float(h), y1))


def _aspect_value(s: CropSettings, ref_size):
    a = ASPECTS.get(s.aspect)
    if a == "original":
        return ref_size[0] / ref_size[1]
    return a


def _apply_extra(rect, s: CropSettings):
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    ex = s.extra_x
    ey = s.extra_x if s.lock_extra else s.extra_y
    return (x0 + w * ex, y0 + h * ey, x1 - w * ex, y1 - h * ey)


def _fit_aspect(rect, aspect):
    if not aspect:
        return rect
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if w / h > aspect:
        w = h * aspect
    else:
        h = w / aspect
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def compute_crop(frame_sizes, matrices, ref_size, s: CropSettings, min_cover: int | None = None,
                 grow: float = 0.0) -> tuple[int, int, int, int]:
    """Return the output rectangle (x0, y0, x1, y1) in reference pixels. May extend beyond the
    reference frame (for 'full' or negative extra crop), in which case empty areas are transparent."""
    W, H_ = ref_size
    aspect = _aspect_value(s, ref_size)
    if s.mode == "full":
        rect = union_bbox(frame_sizes, matrices)
        rect = _apply_extra(rect, s)
    elif s.mode == "manual":
        x0, y0, x1, y1 = s.manual
        rect = (x0 * W, y0 * H_, x1 * W, y1 * H_)
    elif s.mode == "fixed":
        auto = compute_crop(frame_sizes, matrices, ref_size, CropSettings(mode="auto"), min_cover, grow)
        cx, cy = (auto[0] + auto[2]) / 2, (auto[1] + auto[3]) / 2
        fw, fh = max(8, int(s.fixed_w)), max(8, int(s.fixed_h))
        # offset moves the canvas centre towards the reference frame edges
        cx += s.offset_x * max(0.0, (W - fw) / 2)
        cy += s.offset_y * max(0.0, (H_ - fh) / 2)
        x0, y0 = int(round(cx - fw / 2)), int(round(cy - fh / 2))
        return (x0, y0, x0 + fw, y0 + fh)
    else:  # auto
        scale = min(1.0, 700.0 / max(W, H_))
        mask = common_mask(frame_sizes, matrices, ref_size, scale, min_cover, grow)
        mh, mw = mask.shape
        r = largest_rect(mask, aspect)
        rect = (r[0] * W / mw, r[1] * H_ / mh, r[2] * W / mw, r[3] * H_ / mh)
        # the mask is coarse: step inward by one mask pixel so no empty pixel survives
        px, py = W / mw, H_ / mh
        rect = (rect[0] + px, rect[1] + py, rect[2] - px, rect[3] - py)
        rect = _apply_extra(rect, s)
    if s.mode != "full":
        rect = _fit_aspect(rect, aspect)
    x0, y0, x1, y1 = rect
    x0, y0 = int(np.ceil(x0 - 1e-6)), int(np.ceil(y0 - 1e-6))
    x1, y1 = int(np.floor(x1 + 1e-6)), int(np.floor(y1 + 1e-6))
    if x1 - x0 < 8 or y1 - y0 < 8:
        raise ValueError("The crop leaves almost nothing of the image. Reduce the alignment limits or crop amount.")
    return (x0, y0, x1, y1)


def coverage(frame_sizes, matrices, ref_size, rect) -> float:
    """Fraction of the output rectangle covered by every frame (1.0 = fully stable, no empty edges)."""
    x0, y0, x1, y1 = rect
    scale = min(1.0, 500.0 / max(x1 - x0, y1 - y0))
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
    mats = [T @ H for H in matrices]
    m = common_mask(frame_sizes, mats, (x1 - x0, y1 - y0), scale)
    return float(cv2.dilate(m, np.ones((3, 3), np.uint8)).mean())
