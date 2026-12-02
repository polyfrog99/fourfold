"""Image registration: ORB + RANSAC for a robust initial estimate, ECC for refinement.

All transforms are 3x3 matrices that map a pixel of a moving frame into the
pixel grid of the reference frame (full resolution). Estimation happens on a
downscaled copy; matrices are rescaled to full resolution afterwards.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from .imageio import to_gray_float

METHODS = ("translation", "euclidean", "similarity", "affine", "homography")
METHOD_LABELS = {
    "translation": "Translation (shift only)",
    "euclidean": "Euclidean (shift + rotation)",
    "similarity": "Similarity (shift + rotation + scale)",
    "affine": "Affine (+ shear)",
    "homography": "Homography (perspective)",
}


@dataclass
class AlignSettings:
    enabled: bool = True
    method: str = "similarity"
    reference: int = -1              # index into the playback order; -1 = average of all frames
    strategy: str = "sequential"     # "reference": all vs reference, "sequential": chain neighbours
    strength: float = 1.0            # 0..1 scales the transform towards identity
    max_shift: float = 0.15          # fraction of the frame's longer side
    max_rotation: float = 8.0        # degrees
    max_scale: float = 0.08          # +/- fraction
    max_perspective: float = 0.15    # normalised perspective coefficient
    features: int = 5000             # ORB feature count (matching sensitivity)
    match_ratio: float = 0.78        # Lowe ratio test; higher accepts more matches
    refine_ecc: bool = True
    ignore_motion: bool = True       # down-weight moving subjects during refinement
    anchor: list | None = None       # optional [x0, y0, x1, y1] fractions of the reference to align on
    work_size: int = 1400            # longest side used for estimation

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s

    def key(self):
        """Settings that affect the automatic estimate (strength/limits are applied afterwards)."""
        return (self.method, estimation_reference(self), self.strategy, self.features, round(self.match_ratio, 3),
                self.refine_ecc, self.ignore_motion, tuple(self.anchor) if self.anchor else None, self.work_size)


def estimation_reference(s: "AlignSettings") -> int:
    """Frame that measurements are made against. With the 'average' reference (-1), frame 1 is
    measured against and the result is re-expressed relative to the average position afterwards."""
    return int(s.reference) if int(s.reference) >= 0 else 0


def average_transform(mats, size) -> np.ndarray:
    """A transform halfway between all of ``mats`` (parameters averaged about the frame centre)."""
    ps = [decompose(m, size) for m in mats]
    avg = Params(**{k: float(np.mean([getattr(p, k) for p in ps])) for k in Params.__dataclass_fields__})
    return compose(avg, size)


@dataclass
class ManualAdjust:
    dx: float = 0.0      # pixels (reference frame, full resolution)
    dy: float = 0.0
    rotation: float = 0.0  # degrees, about the frame centre
    scale: float = 1.0

    def is_identity(self):
        return self.dx == 0 and self.dy == 0 and self.rotation == 0 and self.scale == 1

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: float(v) for k, v in (d or {}).items() if k in cls.__dataclass_fields__})


@dataclass
class AlignResult:
    matrix: np.ndarray                    # raw estimate (before limits/strength)
    method: str
    inliers: int = 0
    matches: int = 0
    confidence: float = 0.0               # correlation of the aligned frame with the reference (0..1)
    note: str = ""
    keypoints: list = field(default_factory=list)  # [(x, y)] inlier points in the moving frame, full res

    def to_dict(self):
        return {"matrix": self.matrix.tolist(), "method": self.method, "inliers": self.inliers,
                "matches": self.matches, "confidence": self.confidence, "note": self.note}

    @classmethod
    def from_dict(cls, d):
        return cls(matrix=np.array(d["matrix"], dtype=np.float64), method=d.get("method", ""),
                   inliers=d.get("inliers", 0), matches=d.get("matches", 0),
                   confidence=d.get("confidence", 0.0), note=d.get("note", ""))


# --------------------------------------------------------------------------------------
# Matrix helpers


def scale_matrix(s: float) -> np.ndarray:
    return np.diag([s, s, 1.0])


def rescale_transform(H: np.ndarray, s_src: float, s_dst: float) -> np.ndarray:
    """Convert a transform estimated between images scaled by s_src (moving) / s_dst (reference)."""
    return np.linalg.inv(scale_matrix(s_dst)) @ H @ scale_matrix(s_src)


def to3x3(m: np.ndarray) -> np.ndarray:
    if m.shape == (3, 3):
        return m.astype(np.float64)
    out = np.eye(3)
    out[:2] = m
    return out


@dataclass
class Params:
    tx: float = 0.0   # normalised: fraction of the longer side
    ty: float = 0.0
    rotation: float = 0.0  # degrees
    sx: float = 1.0
    sy: float = 1.0
    shear: float = 0.0
    px: float = 0.0
    py: float = 0.0


def _norm(w, h):
    L = float(max(w, h))
    return np.array([[1 / L, 0, -w / (2 * L)], [0, 1 / L, -h / (2 * L)], [0, 0, 1]])


def decompose(H: np.ndarray, size) -> Params:
    """Decompose a transform (in pixel coords of a frame of ``size``=(w, h)) into readable parameters
    expressed about the frame centre."""
    w, h = size
    N = _norm(w, h)
    Hn = N @ H @ np.linalg.inv(N)
    Hn = Hn / Hn[2, 2]
    M = Hn[:2, :2]
    # M = R(theta) @ [[sx, shear], [0, sy]]  (QR-style decomposition)
    a, c = M[0, 0], M[1, 0]
    sx = math.hypot(a, c)
    theta = math.atan2(c, a)
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    U = R.T @ M
    return Params(tx=Hn[0, 2], ty=Hn[1, 2], rotation=math.degrees(theta), sx=sx, sy=U[1, 1],
                  shear=U[0, 1], px=Hn[2, 0], py=Hn[2, 1])


def compose(p: Params, size) -> np.ndarray:
    w, h = size
    N = _norm(w, h)
    t = math.radians(p.rotation)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    U = np.array([[p.sx, p.shear], [0, p.sy]])
    Hn = np.eye(3)
    Hn[:2, :2] = R @ U
    Hn[0, 2], Hn[1, 2] = p.tx, p.ty
    Hn[2, 0], Hn[2, 1] = p.px, p.py
    return np.linalg.inv(N) @ Hn @ N


def constrain(H: np.ndarray, size, method: str, s: AlignSettings) -> np.ndarray:
    """Restrict a transform to the chosen model and the user's limits, then apply strength.

    Strength scales each parameter towards identity, so 50% strength means half the
    shift, half the rotation, etc. It never blends pixels.
    """
    p = decompose(H, size)
    k = float(np.clip(s.strength, 0.0, 1.0))
    if method in ("translation",):
        p.rotation, p.sx, p.sy, p.shear = 0.0, 1.0, 1.0, 0.0
    if method in ("translation", "euclidean"):
        p.sx = p.sy = 1.0
        p.shear = 0.0
    if method == "similarity":
        m = math.sqrt(abs(p.sx * p.sy))
        p.sx = p.sy = m
        p.shear = 0.0
    if method != "homography":
        p.px = p.py = 0.0
    lim = s.max_shift
    p.tx = float(np.clip(p.tx, -lim, lim)) * k
    p.ty = float(np.clip(p.ty, -lim, lim)) * k
    p.rotation = float(np.clip(p.rotation, -s.max_rotation, s.max_rotation)) * k
    ms = s.max_scale
    p.sx = 1.0 + float(np.clip(p.sx - 1.0, -ms, ms)) * k
    p.sy = 1.0 + float(np.clip(p.sy - 1.0, -ms, ms)) * k
    p.shear = float(np.clip(p.shear, -ms, ms)) * k
    mp = s.max_perspective
    p.px = float(np.clip(p.px, -mp, mp)) * k
    p.py = float(np.clip(p.py, -mp, mp)) * k
    return compose(p, size)


def manual_matrix(adj: ManualAdjust, size) -> np.ndarray:
    """Manual adjustment about the centre of the reference frame, applied after the automatic transform."""
    w, h = size
    cx, cy = w / 2.0, h / 2.0
    t = math.radians(adj.rotation)
    c, s_ = math.cos(t) * adj.scale, math.sin(t) * adj.scale
    A = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    T2 = np.array([[1, 0, cx + adj.dx], [0, 1, cy + adj.dy], [0, 0, 1]])
    return T2 @ A @ T1


# --------------------------------------------------------------------------------------
# Estimation


def _prep_features(g: np.ndarray) -> np.ndarray:
    u8 = np.clip(g * 255.0, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(u8)


MIN_PTS = {"translation": 1, "euclidean": 2, "similarity": 2, "affine": 3, "homography": 4}


def fit_model(method: str, src: np.ndarray, dst: np.ndarray):
    """Least-squares fit of a transform model to point pairs (src -> dst)."""
    n = len(src)
    src = src.astype(np.float64)
    dst = dst.astype(np.float64)
    if method == "translation":
        t = np.median(dst - src, axis=0)
        return np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1]], float)
    if method in ("euclidean", "similarity"):
        cs, cd = src.mean(0), dst.mean(0)
        a, b = src - cs, dst - cd
        za = a[:, 0] + 1j * a[:, 1]
        zb = b[:, 0] + 1j * b[:, 1]
        den = np.vdot(za, za).real
        if den < 1e-9:
            return None
        z = np.vdot(za, zb) / den
        if method == "euclidean":
            if abs(z) < 1e-9:
                return None
            z = z / abs(z)
        R = np.array([[z.real, -z.imag], [z.imag, z.real]])
        H = np.eye(3)
        H[:2, :2] = R
        H[:2, 2] = cd - R @ cs
        return H
    if method == "affine":
        A = np.hstack([src, np.ones((n, 1))])
        X, *_ = np.linalg.lstsq(A, dst, rcond=None)
        H = np.eye(3)
        H[:2] = X.T
        return H
    if n == 4:
        try:
            return cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
        except cv2.error:
            return None
    H, _ = cv2.findHomography(src, dst, 0)
    return H


def project(H: np.ndarray, p: np.ndarray) -> np.ndarray:
    q = np.hstack([p, np.ones((len(p), 1))]) @ H.T
    return q[:, :2] / q[:, 2:3]


def spatial_ransac(method, src, dst, size, thr, iters=2500, grid=10, seed=0):
    """RANSAC whose score rewards inliers that are spread across the frame, weighted towards the edges.

    Plain RANSAC picks the model with the most inliers, which on ActionSampler shots is
    often the (textured, central, moving) subject. Static background tends to be spread out
    and towards the frame edges, so coverage of a grid, weighted by distance from the
    centre, is a better proxy for "the scene that should stay still".
    """
    w, h = size
    gx = np.clip((dst[:, 0] / w * grid).astype(int), 0, grid - 1)
    gy = np.clip((dst[:, 1] / h * grid).astype(int), 0, grid - 1)
    cell = gy * grid + gx
    c = (np.arange(grid) + 0.5) / grid * 2 - 1
    weights = (0.5 + np.maximum(np.abs(c)[None, :], np.abs(c)[:, None])).ravel()
    k = MIN_PTS[method]
    n = len(src)
    if n < k + 2:
        return None
    rng = np.random.default_rng(seed)
    best_score, best_inl = -1.0, None
    for _ in range(iters):
        idx = rng.choice(n, k, replace=False)
        H = fit_model(method, src[idx], dst[idx])
        if H is None or not np.all(np.isfinite(H)):
            continue
        inl = np.linalg.norm(project(H, src) - dst, axis=1) < thr
        cnt = np.bincount(cell[inl], minlength=grid * grid)
        score = float((np.minimum(cnt, 6) / 6.0 * weights).sum()) + 1e-3 * inl.sum()
        if score > best_score:
            best_score, best_inl = score, inl
    if best_inl is None or best_inl.sum() < k:
        return None
    inl = best_inl
    H = None
    for _ in range(4):  # refit on all inliers
        Hn = fit_model(method, src[inl], dst[inl])
        if Hn is None:
            break
        H = Hn
        new = np.linalg.norm(project(H, src) - dst, axis=1) < thr
        if new.sum() < k or np.array_equal(new, inl):
            break
        inl = new
    if H is None:
        return None
    return H / H[2, 2], inl


def _feature_estimate(ref: np.ndarray, mov: np.ndarray, method: str, s: AlignSettings, ref_mask=None):
    """ORB + ratio test + spatial RANSAC. Returns (H mov->ref, inliers, matches, inlier pts mov, inlier pts ref)."""
    orb = cv2.ORB_create(nfeatures=int(s.features), scaleFactor=1.2, nlevels=8, edgeThreshold=15, patchSize=31,
                         fastThreshold=10)
    a, b = _prep_features(ref), _prep_features(mov)
    m8 = None if ref_mask is None else (ref_mask > 0).astype(np.uint8) * 255
    kr, dr = orb.detectAndCompute(a, m8)
    km, dm = orb.detectAndCompute(b, None)
    if dr is None or dm is None or len(kr) < 8 or len(km) < 8:
        return None
    knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(dm, dr, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < s.match_ratio * m[1].distance]
    if len(good) < 8:
        return None
    src = np.float32([km[m.queryIdx].pt for m in good])
    dst = np.float32([kr[m.trainIdx].pt for m in good])
    thr = max(1.5, math.hypot(*ref.shape[:2]) * 0.004)
    size = (ref.shape[1], ref.shape[0])
    if method in ("affine", "homography"):
        # Higher-order models overfit when they get to pick their own inliers (they can bend to
        # fit part of a moving subject). Find the static background with the robust similarity
        # model first, then fit the richer model only to matches near that background solution.
        base = spatial_ransac("similarity", src, dst, size, thr)
        if base is not None:
            Hs, _ = base
            near = np.linalg.norm(project(Hs, src) - dst, axis=1) < thr * 4
            if near.sum() >= 12:
                out = spatial_ransac(method, src[near], dst[near], size, thr)
                if out is not None:
                    H, inl_sub = out
                    inl = np.zeros(len(src), bool)
                    inl[np.nonzero(near)[0][inl_sub]] = True
                    out = (H, inl)
            else:
                out = base
        else:
            out = spatial_ransac(method, src, dst, size, thr)
    else:
        out = spatial_ransac(method, src, dst, size, thr)
    if out is None:
        return None
    H, inl = out
    inliers = int(inl.sum())
    if inliers < 8:
        return None
    return H, inliers, len(good), src[inl], dst[inl]


def _phase_estimate(ref: np.ndarray, mov: np.ndarray) -> np.ndarray:
    h = min(ref.shape[0], mov.shape[0])
    w = min(ref.shape[1], mov.shape[1])
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(mov[:h, :w], ref[:h, :w], win)
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float64)


_ECC_MOTION = {
    "translation": cv2.MOTION_TRANSLATION,
    "euclidean": cv2.MOTION_EUCLIDEAN,
    "similarity": cv2.MOTION_AFFINE,
    "affine": cv2.MOTION_AFFINE,
    "homography": cv2.MOTION_HOMOGRAPHY,
}


def _ecc_refine(ref, mov, H, method, mask=None):
    """Refine H (mov->ref) with ECC, coarse to fine.

    ECC finds W such that input(W(x)) ~ template(x). Using the moving frame as the
    template and the reference as the input makes W equal to H directly, and lets
    the mask (which OpenCV applies to the input image) live in reference coordinates.
    """
    motion = _ECC_MOTION[method]
    hom = motion == cv2.MOTION_HOMOGRAPHY
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    m8 = None if mask is None else (mask > 0).astype(np.uint8)
    cur = H / H[2, 2]
    ok = False
    for level in (0.5, 1.0):
        S = scale_matrix(level)
        Hl = S @ cur @ np.linalg.inv(S)
        Hl = Hl / Hl[2, 2]
        if level != 1.0:
            r = cv2.resize(ref, None, fx=level, fy=level, interpolation=cv2.INTER_AREA)
            m = cv2.resize(mov, None, fx=level, fy=level, interpolation=cv2.INTER_AREA)
            mk = None if m8 is None else cv2.resize(m8, (r.shape[1], r.shape[0]), interpolation=cv2.INTER_NEAREST)
        else:
            r, m, mk = ref, mov, m8
        w0 = Hl.astype(np.float32) if hom else Hl[:2].astype(np.float32)
        try:
            _, w_out = cv2.findTransformECC(m, r, w0, motion, criteria, mk, 5)
        except cv2.error:
            continue
        Wl = to3x3(w_out)
        if not np.all(np.isfinite(Wl)):
            continue
        cur = np.linalg.inv(S) @ Wl @ S
        cur = cur / cur[2, 2]
        ok = level == 1.0 or ok
    return cur if ok else None


def _warp_gray(mov, H, shape):
    h, w = shape[:2]
    warped = cv2.warpPerspective(mov, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpPerspective(np.ones(mov.shape[:2], np.uint8), H, (w, h), flags=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped, valid.astype(bool)


def _local_norm(g, sigma):
    mu = cv2.GaussianBlur(g, (0, 0), sigma)
    var = cv2.GaussianBlur(g * g, (0, 0), sigma) - mu * mu
    return (g - mu) / np.sqrt(np.maximum(var, 1e-5))


def motion_mask(ref, warped, valid, strictness: float = 2.5) -> np.ndarray:
    """True where the aligned frame disagrees with the reference (likely moving subjects)."""
    sigma = max(2.0, ref.shape[1] / 150.0)
    a = cv2.GaussianBlur(_local_norm(ref, sigma * 2), (0, 0), sigma / 2)
    b = cv2.GaussianBlur(_local_norm(warped, sigma * 2), (0, 0), sigma / 2)
    diff = np.abs(a - b)
    diff = cv2.GaussianBlur(diff, (0, 0), sigma)
    vals = diff[valid]
    if vals.size < 100:
        return np.zeros_like(valid)
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) + 1e-6
    moving = (diff > med + strictness * 1.4826 * mad) & valid
    k = max(3, int(sigma * 2) | 1)
    moving = cv2.dilate(moving.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    return moving


def correlation(ref, warped, mask) -> float:
    a, b = ref[mask], warped[mask]
    if a.size < 100:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def _support_mask(shape, pts, radius) -> np.ndarray:
    """Region around matched background features, used to keep refinement on the static scene."""
    m = np.zeros(shape[:2], np.uint8)
    for x, y in pts:
        cv2.circle(m, (int(x), int(y)), int(radius), 1, -1)
    return m


def estimate_pair(ref_img: np.ndarray, mov_img: np.ndarray, s: AlignSettings) -> AlignResult:
    """Estimate the transform mapping mov_img onto ref_img at full resolution."""
    method = s.method if s.method in METHODS else "similarity"
    long_side = max(ref_img.shape[:2])
    scale = min(1.0, s.work_size / float(long_side))
    ref = to_gray_float(ref_img, scale)
    mov = to_gray_float(mov_img, scale)
    s_ref = ref.shape[1] / ref_img.shape[1]
    s_mov = mov.shape[1] / mov_img.shape[1]
    size = (ref.shape[1], ref.shape[0])

    anchor = None
    if s.anchor:
        x0, y0, x1, y1 = s.anchor
        anchor = np.zeros(ref.shape, np.uint8)
        hh, ww = ref.shape
        anchor[int(y0 * hh):int(y1 * hh), int(x0 * ww):int(x1 * ww)] = 1
        if anchor.sum() < 400:
            anchor = None

    notes = []
    fe = _feature_estimate(ref, mov, method, s, anchor)
    inliers = matches = 0
    pts = np.zeros((0, 2), np.float32)
    support = anchor
    if fe is not None:
        H, inliers, matches, pts, ref_pts = fe
        support = _support_mask(ref.shape, ref_pts, max(ref.shape) * 0.04)
        if anchor is not None:
            support &= anchor
    else:
        H = _phase_estimate(ref, mov)
        notes.append("few features matched; used phase correlation")

    def score(Hc):
        warped, valid = _warp_gray(mov, Hc, ref.shape)
        m = valid if support is None else (valid & (support > 0))
        return correlation(ref, warped, m)

    if s.refine_ecc:
        best = score(H)
        Hr = _ecc_refine(ref, mov, H, method, support)
        if Hr is not None and s.ignore_motion:
            warped, valid = _warp_gray(mov, Hr, ref.shape)
            static = (~motion_mask(ref, warped, valid)).astype(np.uint8)
            if support is not None:
                static &= support
            if static.sum() > 0.05 * static.size:
                Hr2 = _ecc_refine(ref, mov, Hr, method, static)
                if Hr2 is not None:
                    Hr = Hr2
        if Hr is None:
            notes.append("fine refinement did not converge; using feature match")
        else:
            # Reject refinements that wander off (e.g. locking onto a moving subject).
            c = np.array([[size[0] / 2, size[1] / 2]])
            drift = float(np.linalg.norm(project(Hr, c) - project(H, c)))
            sc = score(Hr)
            if drift < 0.03 * max(size) and sc >= best - 0.01:
                H = Hr
            else:
                notes.append("fine refinement rejected (moved away from feature match)")

    warped, valid = _warp_gray(mov, H, ref.shape)
    conf_mask = valid if support is None else (valid & (support > 0))
    if s.ignore_motion:
        conf_mask = conf_mask & ~motion_mask(ref, warped, valid)
    conf = max(0.0, correlation(ref, warped, conf_mask))

    H_full = rescale_transform(H, s_mov, s_ref)
    return AlignResult(matrix=H_full, method=method, inliers=inliers, matches=matches, confidence=conf,
                       note="; ".join(notes), keypoints=(pts / s_mov).tolist())


def estimate_all(frames: list[np.ndarray], s: AlignSettings, progress=None, cancelled=None) -> list[AlignResult]:
    """Estimate raw transforms for every frame into the reference frame's pixel grid.
    Frames listed in ``s.skip`` (playback positions) are left out: identity, not measured."""
    n = len(frames)
    skip = set(getattr(s, "skip", []) or [])
    act = [i for i in range(n) if i not in skip] or list(range(n))
    r = int(np.clip(estimation_reference(s), 0, n - 1))
    if r not in act:
        r = act[0]
    results: list[AlignResult | None] = [None] * n
    for i in range(n):
        if i not in act:
            results[i] = AlignResult(matrix=np.eye(3), method=s.method, confidence=0.0, note="skipped")
    results[r] = AlignResult(matrix=np.eye(3), method=s.method, confidence=1.0, note="reference frame")
    k = act.index(r)
    if s.strategy == "sequential":  # chain through neighbouring frames that are in use
        order = [(act[m], act[m - 1]) for m in range(k + 1, len(act))] + \
                [(act[m], act[m + 1]) for m in range(k - 1, -1, -1)]
    else:
        order = [(i, r) for i in act if i != r]
    done = 0
    for i, j in order:
        if cancelled and cancelled():
            raise InterruptedError("Alignment cancelled")
        res = estimate_pair(frames[j], frames[i], s)
        if s.strategy == "sequential" and j != r:
            res.matrix = results[j].matrix @ res.matrix  # chain into reference coordinates
            res.confidence = min(res.confidence, results[j].confidence)
        results[i] = res
        done += 1
        if progress:
            progress(done / max(1, len(order)))
    return results


def final_matrix(raw: np.ndarray, method: str, s: AlignSettings, adj: ManualAdjust, ref_size) -> np.ndarray:
    """Raw estimate -> constrained by limits/strength -> plus manual adjustment."""
    if s.enabled:
        H = constrain(raw, ref_size, method, s)
    else:
        H = np.eye(3)
    return manual_matrix(adj, ref_size) @ H
