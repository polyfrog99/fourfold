"""Reconstruction of image areas that alignment moved outside a frame.

After alignment every frame lives on the same canvas, so the "donors" for a frame's missing
edge are simply the other aligned frames. The pipeline per frame:

1. Analyse at low resolution: per-donor smooth gain maps (match brightness/colour and
   vignetting across the seam), and per-frame *confidence* that a pixel shows the static scene
   (frames that cover the same spot must agree; a moving subject makes them disagree).
2. Pick a donor for each missing pixel (previous / next / nearest / best match / a chosen
   frame) among donors whose confidence passes the threshold and that are within the maximum
   fill distance. User strokes can block or force filling.
3. Composite at full resolution with a feathered seam inside the original frame.
4. Inpaint the remaining small gaps (OpenCV Telea / Navier-Stokes) with grain added back.
5. Anything still missing stays transparent (alpha 0), so it is never silently invented.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict, field

import cv2
import numpy as np

from .imageio import max_value

DONOR_MODES = {
    "best": "Best matching neighbour",
    "nearest": "Nearest in time",
    "previous": "Previous frame",
    "next": "Next frame",
    "frame": "A specific frame",
}

# fill map codes
ORIGINAL, INPAINT, UNRESOLVED = 0, 5, 6  # 1..4 = donor frame index + 1


@dataclass
class ReconSettings:
    enabled: bool = False
    donor: str = "best"
    donor_frame: int = 0            # used when donor == "frame"
    confidence: float = 0.55        # 0..1, higher = stricter (fewer, safer donor pixels)
    max_distance: float = 0.12      # how far beyond a frame's own edge donors may fill (fraction of long side)
    blend: float = 0.012            # seam feather width (fraction of long side)
    match_tone: bool = True         # smooth gain map so donor pixels match brightness/colour/vignetting
    inpaint: bool = True
    inpaint_method: str = "telea"   # telea | ns
    inpaint_size: float = 0.012     # widest gap inpainting may fill (fraction of long side)
    add_grain: bool = True          # add matched noise to inpainted areas so they don't look smooth
    min_cover: int = 2              # auto crop: frames that must cover each pixel (4 = no filling needed)
    strokes: dict = field(default_factory=dict)  # source id -> [[x, y, radius, value]] in reference px; 1 block, 2 allow

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


@dataclass
class FillStats:
    donor: float = 0.0       # fraction of the canvas filled from other frames
    inpainted: float = 0.0
    unresolved: float = 0.0
    by_donor: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers

def _small(img: np.ndarray, scale: float, interp=cv2.INTER_AREA) -> np.ndarray:
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)


def _up(img: np.ndarray, size, interp=cv2.INTER_LINEAR) -> np.ndarray:
    return cv2.resize(img, size, interpolation=interp)


def _blur(x, sigma):
    """Gaussian blur; very wide blurs run on a reduced copy (same result, a fraction of the time)."""
    if sigma <= 8:
        return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    f = sigma / 4.0
    h, w = x.shape[:2]
    small = cv2.resize(x, (max(2, round(w / f)), max(2, round(h / f))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 4.0, borderType=cv2.BORDER_REPLICATE)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _local_norm(g, sigma, floor=0.035):
    """Zero-mean, unit-contrast structure. The floor stops grain in flat areas (sky) being
    amplified into fake differences."""
    mu = _blur(g, sigma)
    var = _blur(g * g, sigma) - mu * mu
    return (g - mu) / np.sqrt(np.maximum(var, floor * floor))


def _masked_median(stack: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Median over axis 0 using only valid entries (fast path for a handful of frames)."""
    v = valid if stack.ndim == valid.ndim else valid[..., None]
    v = np.broadcast_to(v, stack.shape)
    srt = np.sort(np.where(v, stack, np.inf), axis=0)
    c = v.sum(0)
    lo = np.clip((c - 1) // 2, 0, stack.shape[0] - 1)
    hi = np.clip(c // 2, 0, stack.shape[0] - 1)
    a = np.take_along_axis(srt, lo[None], 0)[0]
    b = np.take_along_axis(srt, hi[None], 0)[0]
    med = (a + b) / 2
    return np.where(c > 0, med, 0).astype(np.float32)


def donor_order(t: int, n: int, mode: str, frame: int = 0) -> list[int]:
    """Donor preference for target t (indices are playback positions; the sequence loops)."""
    others = [j for j in range(n) if j != t]

    def cyc(j):  # cyclic temporal distance, previous wins ties
        d = (j - t) % n
        return min(d, n - d), 0 if (t - j) % n <= (j - t) % n else 1

    nearest = sorted(others, key=cyc)
    if mode == "previous":
        return [(t - k) % n for k in range(1, n)]
    if mode == "next":
        return [(t + k) % n for k in range(1, n)]
    if mode == "frame" and frame != t and 0 <= frame < n:
        return [frame] + [j for j in nearest if j != frame]
    return nearest


def rasterize_strokes(strokes, shape, rect, scale) -> np.ndarray:
    """Strokes in reference pixels -> uint8 map on a canvas (0 none, 1 block, 2 allow)."""
    m = np.zeros(shape[:2], np.uint8)
    for x, y, r, v in strokes or []:
        cx = (x - rect[0]) * scale
        cy = (y - rect[1]) * scale
        cv2.circle(m, (int(round(cx)), int(round(cy))), max(1, int(round(r * scale))), int(v), -1)
    return m


# ----------------------------------------------------------------------------- analysis

class Analysis:
    """Low-resolution measurements shared by all four targets."""

    def __init__(self, frames_rgba: list[np.ndarray], work: int = 640):
        h, w = frames_rgba[0].shape[:2]
        self.full = (w, h)
        self.scale = min(1.0, work / max(w, h))
        mv = max_value(frames_rgba[0])
        self.rgb, self.valid = [], []
        for f in frames_rgba:
            small = _small(f, self.scale).astype(np.float32) / mv
            self.rgb.append(small[:, :, :3])
            # strictly inside: a partially covered low-res pixel is not trusted
            self.valid.append(small[:, :, 3] > 0.999)
        self.n = len(frames_rgba)
        self.shape = self.valid[0].shape
        L = max(self.shape)
        self.L = L
        self.count = np.sum(self.valid, axis=0)
        self._gain = {}
        self._conf = None

    # -- smooth gain map that makes donor j look like target t near their shared area
    def gain(self, j: int, t: int, enabled=True) -> np.ndarray:
        if not enabled:
            return np.ones(self.shape + (3,), np.float32)
        key = (j, t)
        if key in self._gain:
            return self._gain[key]
        m = (self.valid[j] & self.valid[t]).astype(np.float32)
        if m.sum() < 50:
            g = np.ones(self.shape + (3,), np.float32)
        else:
            # leave moving subjects out of the colour statistics
            st = np.minimum(self.confidence()[j], self.confidence()[t])
            m = m * (st > 0.5) if (m * (st > 0.5)).sum() > 50 else m
            glob = (self.rgb[t] * m[..., None]).sum((0, 1)) / np.maximum((self.rgb[j] * m[..., None]).sum((0, 1)), 1e-4)
            sigma = self.L / 10.0
            w = _blur(m, sigma)
            num = _blur(self.rgb[t] * m[..., None], sigma)
            den = _blur(self.rgb[j] * m[..., None], sigma)
            local = num / np.maximum(den, 1e-4)
            # blend towards the global ratio where there is little overlap nearby
            a = np.clip(w / 0.25, 0, 1)[..., None]
            g = local * a + glob[None, None, :] * (1 - a)
            g = np.clip(g, 0.6, 1.6).astype(np.float32)
        self._gain[key] = g
        return g

    # -- confidence that frame j shows the static scene at each pixel
    def confidence(self) -> list[np.ndarray]:
        if self._conf is not None:
            return self._conf
        sig = max(1.5, self.L / 180.0)
        gray = [_blur(cv2.cvtColor(np.ascontiguousarray(c), cv2.COLOR_RGB2GRAY), 1.0) for c in self.rgb]
        struct = [_local_norm(g, sig * 3) for g in gray]
        # colour after removing each frame's overall exposure, so lens differences don't count as motion
        means = []
        for c, v in zip(self.rgb, self.valid):
            means.append(c[v].mean(0) if v.sum() > 10 else np.ones(3) * 0.5)
        tone = [c / np.maximum(m, 1e-3)[None, None, :] for c, m in zip(self.rgb, means)]
        stack_s = np.stack(struct)
        stack_c = np.stack(tone)
        valid = np.stack(self.valid)
        med_s = _masked_median(stack_s, valid)
        med_c = _masked_median(stack_c, valid)
        conf = []
        known = self.count >= 2
        for j in range(self.n):
            ds = np.abs(struct[j] - med_s)
            dc = np.abs(tone[j] - med_c).mean(2)
            # with only two frames the median is their mean, so halve-differences count double
            two = (self.count == 2)
            ds = np.where(two, ds * 2, ds)
            dc = np.where(two, dc * 2, dc)
            dev = np.maximum(_blur(ds, sig) / 1.1, _blur(dc, sig) / 0.18)
            c = np.exp(-dev * dev).astype(np.float32)
            c = np.where(self.valid[j] & known, c, np.nan)
            # be conservative: low confidence spreads a little around moving subjects
            filled = np.nan_to_num(c, nan=1.0)
            k = max(3, int(self.L * 0.012) | 1)
            eroded = cv2.erode(filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            eroded = np.minimum(filled, _blur(eroded, k / 2))
            c = np.where(np.isnan(c), np.nan, eroded)
            # propagate into areas only this frame covers, from the nearest measured pixel
            unknown = self.valid[j] & ~known
            if unknown.any() and (~np.isnan(c)).any():
                src = (~np.isnan(c)).astype(np.uint8)
                _, labels = cv2.distanceTransformWithLabels(1 - src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
                lab_vals = np.zeros(labels.max() + 1, np.float32)
                ys, xs = np.nonzero(src)
                lab_vals[labels[ys, xs]] = c[ys, xs]
                prop = lab_vals[labels]
                c = np.where(unknown, prop, c)
            elif unknown.any():
                c = np.where(unknown, 0.5, c)
            conf.append(np.nan_to_num(c, nan=0.0).astype(np.float32))
        self._conf = conf
        return conf


# ----------------------------------------------------------------------------- reconstruction

def _grain_std(rgb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Per-channel standard deviation of fine grain (high-pass) inside the valid area."""
    h, w = valid.shape
    if h * w > 600 * 600:  # a central window is plenty to measure grain
        y0, x0 = max(0, h // 2 - 300), max(0, w // 2 - 300)
        rgb, valid = rgb[y0:y0 + 600, x0:x0 + 600], valid[y0:y0 + 600, x0:x0 + 600]
    hp = rgb - cv2.GaussianBlur(rgb, (0, 0), 1.5)
    v = valid
    if v.sum() < 100:
        return np.zeros(3, np.float32)
    sample = hp[v]
    if len(sample) > 200000:
        sample = sample[:: len(sample) // 200000]
    return np.median(np.abs(sample - np.median(sample, 0)), 0) * 1.4826


def reconstruct(frames_rgba: list[np.ndarray], s: ReconSettings, stroke_maps=None, analysis: Analysis | None = None,
                cancelled=None) -> tuple[list[np.ndarray], list[np.ndarray], list[FillStats]]:
    """Fill missing areas of every frame. Returns (frames, fill maps, stats).

    ``frames_rgba`` are the aligned frames on a common canvas (RGBA, 8/16-bit).
    ``stroke_maps`` optional list of uint8 maps on that canvas (1 = never fill here, 2 = always
    allow donor pixels here).
    """
    n = len(frames_rgba)
    h, w = frames_rgba[0].shape[:2]
    mv = max_value(frames_rgba[0])
    dtype = frames_rgba[0].dtype
    A = analysis or Analysis(frames_rgba)
    conf = A.confidence()
    ls = A.scale
    small_size = (A.shape[1], A.shape[0])
    L_full = max(w, h)
    out_frames, maps, stats = [], [], []
    valid_full = [f[:, :, 3] >= mv for f in frames_rgba]
    partial_full = [f[:, :, 3] > 0 for f in frames_rgba]
    conf_up = [_up(c, (w, h)) for c in conf]
    gain_up = {}

    def gain_full(j, t):
        if (j, t) not in gain_up:
            gain_up[(j, t)] = _up(A.gain(j, t, s.match_tone), (w, h))
        return gain_up[(j, t)]

    for t in range(n):
        if cancelled and cancelled():
            raise InterruptedError("Cancelled")
        target = frames_rgba[t]
        vt = valid_full[t]
        gain_up.clear()  # full-size gain maps are large; keep only this target's
        fill = np.full((h, w), UNRESOLVED, np.uint8)
        fill[vt] = ORIGINAL
        missing = ~vt
        if not missing.any():
            out_frames.append(target)
            maps.append(fill)
            stats.append(FillStats())
            continue
        strokes = stroke_maps[t] if stroke_maps is not None else None
        blocked = strokes == 1 if strokes is not None else np.zeros((h, w), bool)
        forced = strokes == 2 if strokes is not None else np.zeros((h, w), bool)

        # distance (full-res px) from the target's own pixels, measured at low res
        vt_small = A.valid[t].astype(np.uint8)
        dist_small = cv2.distanceTransform(1 - vt_small, cv2.DIST_L2, 5) / ls
        within = _up(dist_small.astype(np.float32), (w, h)) <= s.max_distance * L_full

        rgb = target[:, :, :3].astype(np.float32)
        chosen = np.full((h, w), -1, np.int8)
        order = donor_order(t, n, s.donor, s.donor_frame)
        elig_full, conf_full = {}, {}
        for j in order:
            c_up = conf_up[j]
            conf_full[j] = c_up
            ok = valid_full[j] & ((c_up >= s.confidence) | forced) & ~blocked
            elig_full[j] = ok
        if s.donor == "best":
            best = np.full((h, w), -1.0, np.float32)
            for rank, j in enumerate(order):
                score = np.where(elig_full[j], conf_full[j] - rank * 1e-3, -1.0)
                better = missing & within & (score > best)
                chosen[better] = j
                best = np.maximum(best, np.where(missing & within, score, -1.0))
        else:
            for j in order:
                take = missing & within & (chosen < 0) & elig_full[j]
                chosen[take] = j

        # composite donors with their gain maps
        for j in order:
            sel = chosen == j
            if not sel.any():
                continue
            g = gain_full(j, t)
            rgb[sel] = np.clip(frames_rgba[j][:, :, :3][sel].astype(np.float32) * g[sel], 0, mv)
            fill[sel] = j + 1

        # feather the seam inside the original frame
        band = max(1.0, s.blend * L_full)
        if band > 1.0 and (chosen >= 0).any():
            dist_in = cv2.distanceTransform(vt.astype(np.uint8), cv2.DIST_L2, 5)
            near = vt & (dist_in < band)
            if near.any():
                wt = np.clip(dist_in / band, 0, 1)
                for j in order:
                    if not (chosen == j).any():
                        continue
                    sel = near & elig_full[j]
                    if not sel.any():
                        continue
                    # only blend next to where this donor actually filled
                    reach = cv2.dilate((chosen == j).astype(np.uint8), np.ones((3, 3), np.uint8),
                                       iterations=1)
                    dj = cv2.distanceTransform(1 - reach, cv2.DIST_L2, 5)
                    sel &= dj < band * 1.5
                    if not sel.any():
                        continue
                    donor = frames_rgba[j][:, :, :3][sel].astype(np.float32) * gain_full(j, t)[sel]
                    a = wt[sel][:, None]
                    rgb[sel] = rgb[sel] * a + donor * (1 - a)
                    near &= ~sel

        # inpaint small remaining gaps next to real pixels
        have = (fill != UNRESOLVED)
        if s.inpaint and (~have).any():
            radius = s.inpaint_size * L_full
            dist_have = cv2.distanceTransform((~have).astype(np.uint8), cv2.DIST_L2, 5)
            hole = (~have) & (dist_have <= radius) & ~blocked
            # never inpaint large interior holes: they are probably moving subjects (see strokes to override)
            if hole.any():
                filled_rgb = _inpaint(rgb, hole, mv, s.inpaint_method, radius)
                if s.add_grain:
                    # film grain is mostly luminance: one noise field, scaled per channel
                    std = _grain_std(rgb, vt)
                    rng = np.random.default_rng(t)
                    noise = rng.normal(0, 1, (int(hole.sum()), 1)).astype(np.float32) * std[None, :]
                    filled_rgb[hole] = filled_rgb[hole] + noise
                rgb[hole] = np.clip(filled_rgb[hole], 0, mv)
                fill[hole] = INPAINT

        alpha = np.where(fill != UNRESOLVED, mv, 0)
        # keep the soft original edge where nothing was filled in
        alpha = np.where((fill == UNRESOLVED) & partial_full[t], target[:, :, 3], alpha)
        out = np.dstack([np.clip(rgb + 0.5 if dtype != np.float32 else rgb, 0, mv), alpha]).astype(dtype)
        out_frames.append(out)
        maps.append(fill)
        total = float(h * w)
        st = FillStats(
            donor=float(((fill >= 1) & (fill <= 4)).sum()) / total,
            inpainted=float((fill == INPAINT).sum()) / total,
            unresolved=float((fill == UNRESOLVED).sum()) / total,
            by_donor={j: float((fill == j + 1).sum()) / total for j in range(n) if (fill == j + 1).any()},
        )
        stats.append(st)
    return out_frames, maps, stats


def _inpaint(rgb: np.ndarray, hole: np.ndarray, mv: float, method: str, radius: float) -> np.ndarray:
    """OpenCV inpainting (8-bit) on a working copy; large jobs are done at reduced size."""
    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    h, w = hole.shape
    # crop to the bounding box of the hole plus a margin, to keep it fast
    ys, xs = np.nonzero(hole)
    m = int(radius + 8)
    y0, y1 = max(0, ys.min() - m), min(h, ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(w, xs.max() + m + 1)
    sub = rgb[y0:y1, x0:x1]
    msk = hole[y0:y1, x0:x1].astype(np.uint8)
    scale = 1.0
    npx = int(msk.sum())
    if npx > 1_500_000:
        scale = (1_500_000 / npx) ** 0.5
    img8 = np.clip(sub / mv * 255.0 + 0.5, 0, 255).astype(np.uint8)
    if scale < 1.0:
        small = cv2.resize(img8, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sm = cv2.resize(msk, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
        res = cv2.inpaint(small, sm, 3, flag)
        res = cv2.resize(res, (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_CUBIC)
    else:
        res = cv2.inpaint(img8, msk, 3, flag)
    out = rgb.copy()
    patch = res.astype(np.float32) / 255.0 * mv
    region = out[y0:y1, x0:x1]
    sel = msk > 0
    region[sel] = patch[sel]
    return out


def coverage_mask(frame_masks: list[np.ndarray], min_cover: int, grow_px: float) -> np.ndarray:
    """Canvas pixels usable after reconstruction: covered by at least ``min_cover`` frames, and
    no further than ``grow_px`` from every frame's own edge (the maximum fill distance)."""
    count = np.sum([m > 0 for m in frame_masks], axis=0)
    ok = count >= max(1, min(min_cover, len(frame_masks)))
    if grow_px > 0:
        for m in frame_masks:
            d = cv2.distanceTransform((m == 0).astype(np.uint8), cv2.DIST_L2, 3)
            ok &= d <= grow_px
    return ok


# ----------------------------------------------------------------------------- fill-map colours

FILL_COLOURS = {1: (60, 220, 90), 2: (60, 220, 90), 3: (60, 220, 90), 4: (60, 220, 90),
                INPAINT: (255, 210, 0), UNRESOLVED: (255, 40, 40)}
TINT_STRENGTH = 0.55


def fill_overlay(fmap: np.ndarray):
    """Colour layer for a fill map: (colour * weight in 0..1, weight, opaque). Linear, so overlays of
    two frames can be blended for a generated in-between frame."""
    h, w = fmap.shape
    col = np.zeros((h, w, 3), np.float32)
    weight = np.zeros((h, w), np.float32)
    for code, c in FILL_COLOURS.items():
        m = fmap == code
        if m.any():
            col[m] = np.array(c, np.float32) / 255
            weight[m] = 1
    return col, weight, (fmap == UNRESOLVED).astype(np.float32)


def apply_overlay(img: np.ndarray, overlay) -> np.ndarray:
    """Tint an image (any bit depth, RGB or RGBA) with a fill-map overlay."""
    col, weight, opaque = overlay
    if col.shape[:2] != img.shape[:2]:
        size = (img.shape[1], img.shape[0])
        col = cv2.resize(col, size, interpolation=cv2.INTER_NEAREST)
        weight = cv2.resize(weight, size, interpolation=cv2.INTER_NEAREST)
        opaque = cv2.resize(opaque, size, interpolation=cv2.INTER_NEAREST)
    mv = max_value(img)
    out = img.copy()
    k = (TINT_STRENGTH * weight)[..., None]
    rgb = img[:, :, :3].astype(np.float32) * (1 - k) + col * (TINT_STRENGTH * mv)
    out[:, :, :3] = np.clip(rgb + (0.5 if img.dtype != np.float32 else 0), 0, mv).astype(img.dtype)
    if img.shape[2] == 4:
        out[:, :, 3] = np.where(opaque > 0.5, mv, img[:, :, 3]).astype(img.dtype)
    return out


def tint_sequence(images, maps, gen_keys=()):
    """Fill-map colours on a sequence: the first len(maps) images are the real frames; image
    len(maps)+n is the generated frame gen_keys[n] = (a, b, t), whose colours are blended from a and b."""
    overlays = [fill_overlay(m) for m in maps]
    out = [apply_overlay(im, overlays[i]) for i, im in enumerate(images[:len(maps)])]
    for n, im in enumerate(images[len(maps):]):
        a, b, t = gen_keys[n]
        oa, ob = overlays[a], overlays[b]
        ov = tuple(x * (1 - t) + y * t for x, y in zip(oa, ob))
        out.append(apply_overlay(im, ov))
    return out
