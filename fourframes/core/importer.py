"""Splitting a 2x2 ActionSampler scan into four exposures, and frame ordering."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from .imageio import to_gray_float

# Quadrant names in the order they are stored after splitting.
QUADRANTS = ("TL", "TR", "BL", "BR")
# Default ActionSampler firing order (landscape scan): TL -> BL -> BR -> TR
DEFAULT_ORDER = ["TL", "BL", "BR", "TR"]


@dataclass
class SplitSettings:
    """Split positions are fractions of the scan size so they survive rescaling."""
    split_x: float = 0.5
    split_y: float = 0.5
    gutter_x: float = 0.0   # fraction of width removed either side of the vertical split
    gutter_y: float = 0.0   # fraction of height removed either side of the horizontal split
    border: float = 0.0     # fraction trimmed from the outer edges
    order: list = field(default_factory=lambda: list(DEFAULT_ORDER))

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, list(v) if k == "order" else float(v))
        return s


def _line_profile(g: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-column (axis=1) or per-row (axis=0) evidence for a straight split line.

    Returns (edge, flat): edge is the median absolute gradient across the line
    (high when most of the line is a discontinuity); flat is how uniform the
    line itself is (high for gutters / film borders).
    """
    if axis == 0:
        g = g.T
    grad = np.abs(np.diff(g, axis=1))
    edge = np.median(grad, axis=0)
    edge = np.concatenate([edge, edge[-1:]])
    std = g.std(axis=0)
    flat = 1.0 - std / (std.max() + 1e-6)
    return edge, flat


def _find_split(profile_edge: np.ndarray, profile_flat: np.ndarray, lo=0.35, hi=0.65):
    n = len(profile_edge)
    a, b = int(n * lo), int(n * hi)
    edge = profile_edge / (np.median(profile_edge) + 1e-6)
    flat = profile_flat
    # A gutter is a flat band; a butt-join is a single strong edge.
    score = edge + 4.0 * np.clip(flat - np.median(flat), 0, None) / (flat.std() + 1e-6) * 0.25
    window = score[a:b]
    best = a + int(np.argmax(window))
    # Gutter detection: a flat band (film border / scanner gap) touching the best edge.
    thr = np.median(flat) + 2.5 * flat.std()
    is_flat = flat > thr
    left = right = best
    reach = max(3, int(n * 0.04))
    seeds = [i for i in range(max(a, best - 2), min(b, best + 3)) if is_flat[i]]
    if seeds:
        seed = min(seeds, key=lambda i: abs(i - best))
        left = right = seed
        while left > max(a, best - reach) and is_flat[left - 1]:
            left -= 1
        while right < min(b - 1, best + reach) and is_flat[right + 1]:
            right += 1
        if right - left < 1:
            left = right = best
    centre = (left + right) / 2.0
    half_gutter = (right - left + 1) / 2.0
    confidence = float(window.max() / (np.median(window) + 1e-6))
    return centre / n, half_gutter / n, confidence


def detect_split(img: np.ndarray) -> SplitSettings:
    """Guess the split lines of a 2x2 scan. Falls back to the centre when unsure."""
    h, w = img.shape[:2]
    scale = min(1.0, 1200.0 / max(h, w))
    g = to_gray_float(img, scale)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    s = SplitSettings()
    ex, fx = _line_profile(g, axis=1)
    ey, fy = _line_profile(g, axis=0)
    x, gx, cx = _find_split(ex, fx)
    y, gy, cy = _find_split(ey, fy)
    if cx > 2.0:
        s.split_x, s.gutter_x = x, gx
    if cy > 2.0:
        s.split_y, s.gutter_y = y, gy
    return s


def quadrant_rects(shape, s: SplitSettings) -> dict:
    """Pixel rectangles (x0, y0, x1, y1) of each quadrant."""
    h, w = shape[:2]
    sx, sy = s.split_x * w, s.split_y * h
    gx, gy = s.gutter_x * w, s.gutter_y * h
    bx, by = s.border * w, s.border * h
    xs = [bx, sx - gx, sx + gx, w - bx]
    ys = [by, sy - gy, sy + gy, h - by]
    xs = [int(round(min(max(v, 0), w))) for v in xs]
    ys = [int(round(min(max(v, 0), h))) for v in ys]
    return {
        "TL": (xs[0], ys[0], xs[1], ys[1]),
        "TR": (xs[2], ys[0], xs[3], ys[1]),
        "BL": (xs[0], ys[2], xs[1], ys[3]),
        "BR": (xs[2], ys[2], xs[3], ys[3]),
    }


def split_grid(img: np.ndarray, s: SplitSettings) -> list[np.ndarray]:
    """Split a scan into four frames returned in the playback order of ``s.order``.

    Frames are views into the scan (no copy), so nothing is duplicated in memory.
    """
    rects = quadrant_rects(img.shape, s)
    frames = []
    for q in s.order:
        x0, y0, x1, y1 = rects[q]
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError("Split settings leave a frame that is too small; check the split lines and gutters.")
        frames.append(img[y0:y1, x0:x1])
    return frames
