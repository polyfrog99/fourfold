"""JPEG XL export through the official libjxl encoder (cjxl).

Animated JPEG XL is written by encoding an APNG (which carries exact per-frame durations and the
loop count) with cjxl. Still images go through a PNG, so 16-bit depth and alpha are kept.

cjxl is found on PATH, or downloaded once from the libjxl GitHub release (BSD licence) into
``~/.fourframes/jxl``: only cjxl, djxl and the licence files are kept (about 10 MB).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

JXL_RELEASE = "v0.11.1"
JXL_URL = f"https://github.com/libjxl/libjxl/releases/download/{JXL_RELEASE}/jxl-x64-windows-static.zip"
_EXE = ".exe" if sys.platform == "win32" else ""
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class JxlError(RuntimeError):
    pass


def default_jxl_dir() -> str:
    return str(Path.home() / ".fourframes" / "jxl")


def cjxl_path(jxl_dir: str | None = None) -> str | None:
    local = Path(jxl_dir or default_jxl_dir()) / f"cjxl{_EXE}"
    if local.exists():
        return str(local)
    return shutil.which("cjxl")


def jxl_available(jxl_dir: str | None = None) -> bool:
    return cjxl_path(jxl_dir) is not None


def can_install() -> bool:
    """The download is the Windows x64 build; elsewhere install libjxl with the package manager."""
    return sys.platform == "win32"


def install_jxl(jxl_dir: str | None = None, progress=None, cancelled=None) -> str:
    import urllib.request
    if not can_install():
        raise JxlError("Install libjxl's tools with your package manager (for example 'libjxl-tools').")
    d = Path(jxl_dir or default_jxl_dir())
    d.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fourframes_jxl_") as td:
        zpath = Path(td) / "jxl.zip"
        with urllib.request.urlopen(JXL_URL, timeout=60) as r, open(zpath, "wb") as f:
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
                base = name.replace("\\", "/").split("/")[-1]
                if base.lower() in ("cjxl.exe", "djxl.exe") or base.startswith("LICENSE"):
                    with z.open(name) as src, open(d / base, "wb") as dst:
                        shutil.copyfileobj(src, dst)
    if not jxl_available(str(d)):
        raise JxlError("The libjxl download did not contain cjxl.")
    if progress:
        progress(1.0)
    return str(d)


def _args(quality: int, lossless: bool, effort: int) -> list[str]:
    q = ["-d", "0"] if lossless else ["-q", str(int(np.clip(quality, 1, 99)))]
    return q + ["-e", str(int(np.clip(effort, 1, 9)))]


def _run(src: str, dst: str, args: list[str], cancelled=None):
    exe = cjxl_path()
    if not exe:
        raise JxlError("JPEG XL needs the libjxl encoder. Use 'Download JPEG XL encoder…' in the Export "
                       "section (about 50 MB download, 10 MB kept).")
    tmp_out = dst + ".part"
    proc = subprocess.Popen([exe, src, tmp_out, *args, "--quiet"], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, creationflags=_NO_WINDOW)
    while True:
        try:
            out, err = proc.communicate(timeout=0.25)
            break
        except subprocess.TimeoutExpired:
            if cancelled and cancelled():
                proc.kill()
                proc.communicate()
                Path(tmp_out).unlink(missing_ok=True)
                raise InterruptedError("Export cancelled")
    if proc.returncode != 0 or not os.path.exists(tmp_out):
        msg = (err or out or "").strip().splitlines()
        Path(tmp_out).unlink(missing_ok=True)
        raise JxlError("cjxl failed: " + (msg[-1] if msg else f"exit code {proc.returncode}"))
    os.replace(tmp_out, dst)


def encode_still(img: np.ndarray, path: str, quality: int = 90, lossless: bool = False, effort: int = 7):
    """RGB/RGBA, 8 or 16 bit."""
    from .imageio import save_image
    with tempfile.TemporaryDirectory(prefix="fourframes_jxl_") as td:
        src = os.path.join(td, "in.png")
        save_image(src, img)
        _run(src, str(path), _args(quality, lossless, effort))


def encode_animation(frames: list[np.ndarray], durations_ms: list[int], path: str, quality: int = 90,
                     lossless: bool = False, loop_count: int = 0, effort: int = 7, cancelled=None):
    """8-bit RGB/RGBA frames with exact per-frame durations. loop_count 0 = forever."""
    from PIL import Image
    mode = "RGBA" if frames[0].shape[2] == 4 else "RGB"
    ims = [Image.fromarray(np.ascontiguousarray(f), mode) for f in frames]
    with tempfile.TemporaryDirectory(prefix="fourframes_jxl_") as td:
        src = os.path.join(td, "in.png")
        ims[0].save(src, format="PNG", save_all=True, append_images=ims[1:],
                    duration=[int(d) for d in durations_ms], loop=int(loop_count), disposal=0, blend=0,
                    compress_level=1)
        _run(src, str(path), _args(quality, lossless, effort), cancelled)
