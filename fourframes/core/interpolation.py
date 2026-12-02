"""Optional in-between frames for smoother motion.

Two engines:

* ``flow``  – built in. Dense optical flow (OpenCV DIS) in both directions, intermediate flow
  approximation (Jiang et al., "Super SloMo"), backward warping of both neighbours and an
  occlusion-aware blend. Pixels whose motion is too large or inconsistent are not warped:
  depending on the safeguard they cross-fade or hold the nearest real frame, so no detail is
  invented where the motion can't be trusted.
* ``rife``  – optional. Runs the RIFE neural network through rife-ncnn-vulkan (GPU through
  Vulkan on NVIDIA/AMD/Intel, CPU fallback). The executable and model are downloaded once on
  request; see ``rife_status`` / ``install_rife``. The same safeguard is applied on top.

The four photographic exposures are never altered; generated frames are separate images that
are slotted between them in the playback timeline.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

from .imageio import max_value, to_uint8

ENGINES = {"flow": "Optical flow (built in)", "rife": "RIFE neural network (optional download)"}
SAFEGUARDS = {"blend": "Cross-fade", "hold": "Hold nearest real frame"}


@dataclass
class InterpSettings:
    enabled: bool = False
    factor: int = 2                 # 2x, 3x or 4x frames
    engine: str = "flow"
    safeguard: str = "blend"        # what unreliable areas do
    max_motion: float = 0.10        # motion beyond this fraction of the long side is not interpolated
    strictness: float = 0.5         # 0..1: how readily inconsistent motion falls back to the safeguard
    share: float = 1.0              # 0.1..1: share of each gap given to generated frames (1 = even split);
                                    # lower = real frames stay longer, in-betweens just soften the jump
    work_size: int = 1280           # resolution used to measure motion

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


# ----------------------------------------------------------------------------- timeline

MIN_GEN_MS = 20  # GIF players treat shorter frames as 100 ms, so never go below this


def expand_timeline(timeline, factor: int, loop: bool = True, share: float = 1.0):
    """Insert generated frames between consecutive entries of one playback cycle.

    Returns (entries, pairs): ``entries`` is a list of (key, ms) where key is either an int
    (a real frame) or a tuple (a, b, t) for a generated frame between real frames a and b.
    """
    factor = int(max(1, factor))
    if factor == 1 or len(timeline) < 2:
        return [(i, ms) for i, ms in timeline], []
    out, pairs = [], set()
    n = len(timeline)
    for k, (a, ms) in enumerate(timeline):
        nxt = k + 1
        if nxt >= n and not loop:
            out.append((a, ms))
            continue
        b = timeline[nxt % n][0]
        if a == b:
            out.append((a, ms))
            continue
        # generated frames get `share` of their even split; the real frame keeps the rest
        gen = max(MIN_GEN_MS, int(round(ms / factor * float(min(1.0, max(0.05, share))))))
        gen = min(gen, max(MIN_GEN_MS, (ms - 10) // (factor - 1)))
        out.append((a, max(10, ms - gen * (factor - 1))))
        for i in range(1, factor):
            out.append(((a, b, i / factor), gen))
        pairs.add((a, b))
    return out, sorted(pairs)


def generated_keys(timeline, factor: int, loop: bool = True):
    """(a, b, t) of each generated image, in the order ``generate`` appends them after the real frames."""
    entries, _ = expand_timeline(timeline, factor, loop)
    return sorted({canonical(k) for k, _ in entries if isinstance(k, tuple)})


def canonical(key):
    """(a, b, t) and (b, a, 1-t) are the same image; compute it once."""
    a, b, t = key
    if a > b:
        return (b, a, round(1 - t, 6))
    return (a, b, round(t, 6))


# ----------------------------------------------------------------------------- optical flow

def _gray_small(img: np.ndarray, scale: float) -> np.ndarray:
    g = img[:, :, :3].astype(np.float32) / max_value(img)
    g = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
    if scale != 1.0:
        g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # equalise so exposure differences between lenses don't look like motion
    u8 = np.clip(g * 255, 0, 255).astype(np.uint8)
    return cv2.createCLAHE(2.0, (8, 8)).apply(u8)


def _gray_raw(img: np.ndarray, scale: float) -> np.ndarray:
    g = cv2.cvtColor(img[:, :, :3].astype(np.float32) / max_value(img), cv2.COLOR_RGB2GRAY)
    return cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else g


def _flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    dis.setFinestScale(1)
    dis.setVariationalRefinementIterations(5)
    return dis.calc(a, b, None)


def _sample(field: np.ndarray, flow: np.ndarray) -> np.ndarray:
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(field, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class PairFlow:
    """Bidirectional flow and reliability for one pair of frames (low resolution)."""

    def __init__(self, f0: np.ndarray, f1: np.ndarray, s: InterpSettings):
        h, w = f0.shape[:2]
        self.full = (w, h)
        self.scale = min(1.0, s.work_size / max(w, h))
        g0, g1 = _gray_small(f0, self.scale), _gray_small(f1, self.scale)
        self.f01 = _flow(g0, g1)
        self.f10 = _flow(g1, g0)
        L = max(g0.shape)
        # The frames are already aligned, so wherever they agree without any motion (static
        # background, and featureless areas such as sky where flow is pure guesswork) the
        # correct flow is zero. Measured on brightness-matched, slightly blurred images.
        r0, r1 = _gray_raw(f0, self.scale), _gray_raw(f1, self.scale)
        big = max(8.0, L / 25)
        a = cv2.GaussianBlur(r0, (0, 0), 2) / np.maximum(cv2.GaussianBlur(r0, (0, 0), big), 1e-3)
        b = cv2.GaussianBlur(r1, (0, 0), 2) / np.maximum(cv2.GaussianBlur(r1, (0, 0), big), 1e-3)
        same = cv2.GaussianBlur(np.abs(a - b), (0, 0), 3) < 0.06
        k = max(3, int(L * 0.01) | 1)
        same = cv2.erode(same.astype(np.uint8), np.ones((k, k), np.uint8))
        still = cv2.GaussianBlur(same.astype(np.float32), (0, 0), k)[..., None]
        self.f01 = (self.f01 * (1 - still)).astype(np.float32)
        self.f10 = (self.f10 * (1 - still)).astype(np.float32)
        # forward-backward consistency: following f01 then f10 should return to the start
        err0 = np.linalg.norm(self.f01 + _sample(self.f10, self.f01), axis=2)
        err1 = np.linalg.norm(self.f10 + _sample(self.f01, self.f10), axis=2)
        tol = (0.4 + 2.6 * (1 - s.strictness)) * max(1.0, L / 500)
        mag0 = np.linalg.norm(self.f01, axis=2)
        mag1 = np.linalg.norm(self.f10, axis=2)
        lim = s.max_motion * L
        self.v0 = np.exp(-(err0 / tol) ** 2).astype(np.float32)
        self.v1 = np.exp(-(err1 / tol) ** 2).astype(np.float32)
        too_far = (mag0 > lim) | (mag1 > lim)
        unreliable = ((self.v0 < 0.3) & (self.v1 < 0.3)) | too_far
        # grow and soften the fallback region so the transition isn't visible
        k = max(3, int(L * 0.015) | 1)
        unreliable = cv2.dilate(unreliable.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        self.fallback = cv2.GaussianBlur(unreliable.astype(np.float32), (0, 0), k / 2)

    def synthesize(self, i0: np.ndarray, i1: np.ndarray, t: float, safeguard: str) -> np.ndarray:
        """Frame at time t in (0, 1) between i0 and i1 (full resolution, same dtype/channels)."""
        w, h = self.full
        s = 1.0 / self.scale
        # intermediate flows (Super SloMo approximation), low res
        ft0 = -(1 - t) * t * self.f01 + t * t * self.f10
        ft1 = (1 - t) * (1 - t) * self.f01 - t * (1 - t) * self.f10
        v0 = _sample(self.v0, ft0)
        v1 = _sample(self.v1, ft1)
        up = lambda f: cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR) * s
        upm = lambda m: cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        Ft0, Ft1 = up(ft0), up(ft1)
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        mv = max_value(i0)
        a = i0.astype(np.float32)
        b = i1.astype(np.float32)
        w0 = cv2.remap(a, gx + Ft0[..., 0], gy + Ft0[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        w1 = cv2.remap(b, gx + Ft1[..., 0], gy + Ft1[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        del gx, gy
        c0 = (1 - t) * upm(np.maximum(v0, 1e-3))
        c1 = t * upm(np.maximum(v1, 1e-3))
        warped = (w0 * c0[..., None] + w1 * c1[..., None]) / (c0 + c1)[..., None]
        if safeguard == "hold":
            fb_img = a if t < 0.5 else b
        else:
            fb_img = a * (1 - t) + b * t
        m = upm(self.fallback)[..., None]
        out = warped * (1 - m) + fb_img * m
        return np.clip(out + (0.5 if i0.dtype != np.float32 else 0), 0, mv).astype(i0.dtype)


def generate(frames: list[np.ndarray], timeline, s: InterpSettings, loop=True, progress=None, cancelled=None,
             rife_dir: str | None = None):
    """Build the interpolated sequence.

    Returns (images, new_timeline) where images = the original frames followed by generated
    ones, and new_timeline = [(index into images, ms)].
    """
    entries, pairs = expand_timeline(timeline, s.factor, loop, getattr(s, "share", 1.0))
    images = list(frames)
    if not pairs:
        return images, [(k, ms) for k, ms in entries]
    keys = generated_keys(timeline, s.factor, loop)
    flows = {}
    index = {}
    use_rife = s.engine == "rife" and rife_dir and rife_available(rife_dir)
    for n, key in enumerate(keys):
        if cancelled and cancelled():
            raise InterruptedError("Cancelled")
        a, b, t = key
        if (a, b) not in flows:
            flows[(a, b)] = PairFlow(frames[a], frames[b], s)
        pf = flows[(a, b)]
        if use_rife:
            img = _rife_frame(frames[a], frames[b], t, rife_dir)
            # keep the safeguard: unreliable areas fall back exactly as with optical flow
            fb = frames[a] if (s.safeguard == "hold" and t < 0.5) else frames[b] if s.safeguard == "hold" else None
            mvl = max_value(frames[a])
            m = cv2.resize(pf.fallback, pf.full, interpolation=cv2.INTER_LINEAR)[..., None]
            base = fb.astype(np.float32) if fb is not None else frames[a].astype(np.float32) * (1 - t) + frames[b].astype(np.float32) * t
            img = np.clip(img.astype(np.float32) * (1 - m) + base * m + 0.5, 0, mvl).astype(frames[a].dtype)
        else:
            img = pf.synthesize(frames[a], frames[b], t, s.safeguard)
        index[key] = len(images)
        images.append(img)
        if progress:
            progress((n + 1) / len(keys))
    tl = []
    for k, ms in entries:
        tl.append((index[canonical(k)] if isinstance(k, tuple) else k, ms))
    return images, tl


# ----------------------------------------------------------------------------- RIFE (optional)

RIFE_RELEASE = "20221029"
RIFE_MODEL = "rife-v4.6"
RIFE_URLS = {
    "win32": f"https://github.com/nihui/rife-ncnn-vulkan/releases/download/{RIFE_RELEASE}/rife-ncnn-vulkan-{RIFE_RELEASE}-windows.zip",
    "linux": f"https://github.com/nihui/rife-ncnn-vulkan/releases/download/{RIFE_RELEASE}/rife-ncnn-vulkan-{RIFE_RELEASE}-ubuntu.zip",
    "darwin": f"https://github.com/nihui/rife-ncnn-vulkan/releases/download/{RIFE_RELEASE}/rife-ncnn-vulkan-{RIFE_RELEASE}-macos.zip",
}


def default_rife_dir() -> str:
    return str(Path.home() / ".fourframes" / "rife")


def _rife_exe(rife_dir: str) -> Path:
    return Path(rife_dir) / ("rife-ncnn-vulkan.exe" if sys.platform == "win32" else "rife-ncnn-vulkan")


def rife_available(rife_dir: str | None = None) -> bool:
    d = rife_dir or default_rife_dir()
    return _rife_exe(d).exists() and (Path(d) / RIFE_MODEL / "flownet.param").exists()


def install_rife(rife_dir: str | None = None, progress=None, cancelled=None) -> str:
    """Download rife-ncnn-vulkan (MIT licence) and keep only the executable and one model.

    The official release archive is large (~430 MB, it bundles every model); only ~25 MB is kept.
    """
    import urllib.request
    d = Path(rife_dir or default_rife_dir())
    url = RIFE_URLS.get(sys.platform if sys.platform in RIFE_URLS else "linux")
    d.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fourframes_rife_") as td:
        zpath = Path(td) / "rife.zip"
        with urllib.request.urlopen(url, timeout=60) as r, open(zpath, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                if cancelled and cancelled():
                    raise InterruptedError("Download cancelled")
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(0.95 * done / total)
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                parts = name.split("/")
                if len(parts) < 2 or not parts[-1]:
                    continue
                rel = "/".join(parts[1:])
                keep = (rel.startswith(RIFE_MODEL + "/") or parts[-1].lower().startswith("rife-ncnn-vulkan")
                        or parts[-1].lower().endswith(".dll") or parts[-1] == "LICENSE")
                if not keep:
                    continue
                target = d / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    exe = _rife_exe(str(d))
    if sys.platform != "win32" and exe.exists():
        exe.chmod(0o755)
    if not rife_available(str(d)):
        raise RuntimeError("The RIFE download did not contain the expected files.")
    if progress:
        progress(1.0)
    return str(d)


def _rife_frame(i0: np.ndarray, i1: np.ndarray, t: float, rife_dir: str) -> np.ndarray:
    """One intermediate frame from RIFE (8-bit; upscaled back to the source bit depth)."""
    from .imageio import save_image, load_image
    with tempfile.TemporaryDirectory(prefix="fourframes_rife_") as td:
        p0, p1, po = (os.path.join(td, n) for n in ("a.png", "b.png", "out.png"))
        save_image(p0, to_uint8(i0[:, :, :3]))
        save_image(p1, to_uint8(i1[:, :, :3]))
        cmd = [str(_rife_exe(rife_dir)), "-0", p0, "-1", p1, "-o", po, "-m",
               str(Path(rife_dir) / RIFE_MODEL), "-s", f"{t:.4f}"]
        no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600, creationflags=no_window)
        if r.returncode != 0 or not os.path.exists(po):
            # try again on the CPU (e.g. no Vulkan driver)
            r = subprocess.run(cmd + ["-g", "-1"], capture_output=True, text=True, timeout=1200,
                               creationflags=no_window)
        if r.returncode != 0 or not os.path.exists(po):
            raise RuntimeError("RIFE failed: " + (r.stderr.strip().splitlines() or ["unknown error"])[-1])
        rgb = load_image(po)
    mv = max_value(i0)
    if mv > 255:
        rgb = rgb.astype(np.uint16) * 257
    rgb = rgb.astype(i0.dtype)
    if i0.shape[2] == 4:
        alpha = np.minimum(i0[:, :, 3], i1[:, :, 3])
        rgb = np.dstack([rgb, alpha])
    return rgb
