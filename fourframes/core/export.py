"""Exports: MP4 (H.264/H.265), GIF, lossless video, animated WebP, animated JPEG XL and image sequences.

Video and GIF encoding goes through FFmpeg. Frames are written to a temporary folder as
PNG (16-bit when the source is 16-bit) and fed through FFmpeg's concat demuxer, which
carries exact per-frame durations.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .imageio import save_image, to_uint8
from .render import flatten

FORMATS = {
    "mp4_h264": ("MP4 video (H.264)", ".mp4"),
    "mp4_h265": ("MP4 video (H.265 / HEVC)", ".mp4"),
    "gif": ("GIF (compatibility)", ".gif"),
    "webp": ("Animated WebP", ".webp"),
    "jxl": ("Animated JPEG XL", ".jxl"),
    "mkv_ffv1": ("Lossless master (FFV1 / MKV)", ".mkv"),
    "frames": ("Individual frames (PNG/TIFF/JPEG/JPEG XL)", ""),
}


@dataclass
class ExportSettings:
    format: str = "mp4_h264"
    crf: int = 16                # video quality (lower = better, 0-51)
    quality: int = 92            # 0-100 for WebP / JPEG
    preset: str = "slow"
    chroma: str = "420"          # "420" (compatible) or "444" (best colour)
    lossless: bool = False
    max_width: int = 0           # 0 = original resolution
    gif_dither: str = "sierra2_4a"
    gif_palette: str = "global"  # "global" or "per-frame"
    gif_colors: int = 256
    frame_format: str = "png"    # png | tiff | jpg | jxl
    jxl_effort: int = 7          # JPEG XL encoder effort 1-9 (higher = smaller, slower)
    include_generated: bool = False  # frame export: also write interpolated frames (as a sequence)
    fill_map: bool = False       # colour reconstructed areas like the preview's fill map

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


class ExportError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def ffmpeg_path() -> str | None:
    """System FFmpeg if present, otherwise the binary bundled with imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


@lru_cache(maxsize=1)
def available_encoders() -> set:
    exe = ffmpeg_path()
    if not exe:
        return set()
    try:
        out = subprocess.run([exe, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20,
                             creationflags=_NO_WINDOW).stdout
    except Exception:
        return set()
    enc = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 6:
            enc.add(parts[1])
    return enc


_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def format_available(fmt: str) -> tuple[bool, str]:
    if fmt in ("frames", "webp", "jxl"):
        return True, ""  # JPEG XL: the encoder can be downloaded from the Export section
    if not ffmpeg_path():
        return False, "FFmpeg was not found. Install it or the 'imageio-ffmpeg' package."
    need = {"mp4_h264": "libx264", "mp4_h265": "libx265", "gif": "png", "mkv_ffv1": "ffv1"}.get(fmt)
    if need and need not in available_encoders():
        return False, f"This FFmpeg build has no '{need}' encoder."
    return True, ""


def _run_ffmpeg(args: list[str], cancelled=None):
    exe = ffmpeg_path()
    if not exe:
        raise ExportError("FFmpeg was not found. Install FFmpeg or the 'imageio-ffmpeg' Python package.")
    proc = subprocess.Popen([exe, "-hide_banner", "-loglevel", "error", "-y", *args], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, creationflags=_NO_WINDOW)
    while True:
        try:
            _, err = proc.communicate(timeout=0.25)
            break
        except subprocess.TimeoutExpired:
            if cancelled and cancelled():
                proc.kill()
                proc.communicate()
                raise InterruptedError("Export cancelled")
    if proc.returncode != 0:
        raise ExportError("FFmpeg failed: " + (err.strip().splitlines()[-1] if err.strip() else "unknown error"))


def _resize(img: np.ndarray, max_width: int) -> np.ndarray:
    import cv2
    if not max_width or img.shape[1] <= max_width:
        return img
    s = max_width / img.shape[1]
    return cv2.resize(img, (max_width, max(2, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)


def _video_fps(timeline) -> int:
    """Smallest standard frame rate that represents every duration exactly (else 60 fps)."""
    for fps in (10, 12, 15, 20, 24, 25, 30, 40, 50, 60):
        if all(abs(ms * fps / 1000.0 - round(ms * fps / 1000.0)) < 1e-6 for _, ms in timeline):
            return fps
    return 60


def _pipe_video(frames, timeline, repeats, fps, codec_args, path, cancelled=None, progress=None):
    """Stream raw frames to FFmpeg at a constant frame rate, repeating each frame for its duration."""
    exe = ffmpeg_path()
    if not exe:
        raise ExportError("FFmpeg was not found. Install FFmpeg or the 'imageio-ffmpeg' Python package.")
    h, w = frames[0].shape[:2]
    deep = frames[0].dtype == np.uint16
    pix = "rgb48le" if deep else "rgb24"
    cmd = [exe, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix,
           "-s", f"{w}x{h}", "-framerate", str(fps), "-i", "-", *codec_args, path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            creationflags=_NO_WINDOW)
    raw = [np.ascontiguousarray(f.astype("<u2") if deep else f).tobytes() for f in frames]
    total = max(1, repeats) * len(timeline)
    done = 0
    try:
        for _ in range(max(1, repeats)):
            for idx, ms in timeline:
                if cancelled and cancelled():
                    proc.kill()
                    proc.communicate()
                    raise InterruptedError("Export cancelled")
                for _ in range(max(1, round(ms * fps / 1000.0))):
                    proc.stdin.write(raw[idx])
                done += 1
                if progress:
                    progress(0.2 + 0.8 * done / total)
        proc.stdin.close()
    except BrokenPipeError:
        pass
    err = proc.stderr.read().decode("utf-8", "replace")
    proc.wait()
    if proc.returncode != 0:
        raise ExportError("FFmpeg failed: " + (err.strip().splitlines()[-1] if err.strip() else "unknown error"))


def _export_gif(frames, timeline, path, s: ExportSettings, loop_count, cancelled=None):
    """FFmpeg builds the palette and dithers (much better than naive quantisation); Pillow then
    assembles the GIF so every frame gets its exact duration."""
    from PIL import Image
    colors = int(np.clip(s.gif_colors, 2, 256))
    with tempfile.TemporaryDirectory(prefix="fourframes_") as td:
        tmp = Path(td)
        for i, f in enumerate(frames):
            save_image(tmp / f"in{i:03d}.png", f)
        if s.gif_palette == "per-frame":
            fc = (f"[0:v]split[a][b];[a]palettegen=stats_mode=single:max_colors={colors}[p];"
                  f"[b][p]paletteuse=new=1:dither={s.gif_dither}")
        else:
            fc = (f"[0:v]split[a][b];[a]palettegen=stats_mode=full:max_colors={colors}[p];"
                  f"[b][p]paletteuse=dither={s.gif_dither}")
        _run_ffmpeg(["-framerate", "1", "-i", str(tmp / "in%03d.png"), "-filter_complex", fc,
                     "-pix_fmt", "pal8", "-start_number", "0", str(tmp / "out%03d.png")], cancelled)
        pal = []
        for i in range(len(frames)):
            im = Image.open(tmp / f"out{i:03d}.png")
            im.load()
            if im.mode != "P":
                im = im.convert("P", palette=Image.Palette.ADAPTIVE, colors=colors)
            pal.append(im)
        seq = [pal[idx] for idx, _ in timeline]
        durs = [ms for _, ms in timeline]
        seq[0].save(path, save_all=True, append_images=seq[1:], duration=durs, loop=int(loop_count),
                    optimize=False, disposal=1)


def _export_webp(frames, timeline, path, s: ExportSettings, loop_count):
    from PIL import Image
    ims = []
    for f in frames:
        mode = "RGBA" if f.shape[2] == 4 else "RGB"
        ims.append(Image.fromarray(f, mode))
    seq = [ims[idx] for idx, _ in timeline]
    durs = [ms for _, ms in timeline]
    seq[0].save(path, save_all=True, append_images=seq[1:], duration=durs, loop=int(loop_count),
                lossless=bool(s.lossless), quality=int(np.clip(s.quality, 0, 100)), method=6,
                allow_mixed=False)


def export_animation(frames_rgba: list[np.ndarray], timeline, path: str, s: ExportSettings,
                     background=(0, 0, 0), loop_count: int = 0, video_repeats: int = 1,
                     progress=None, cancelled=None) -> str:
    """Export a looping animation. ``frames_rgba`` are the processed frames (RGBA, 8/16-bit)."""
    ok, why = format_available(s.format)
    if not ok:
        raise ExportError(why)
    path = str(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fmt = s.format
    frames = []
    any_alpha = any(f[:, :, 3].min() < f[:, :, 3].max() for f in frames_rgba)
    for f in frames_rgba:
        f = _resize(f, s.max_width)
        if fmt in ("webp", "jxl") and any_alpha and background is None:
            f = to_uint8(f)  # keep transparency
        else:
            f = flatten(f, background if background is not None else (0, 0, 0))
            if fmt in ("gif", "webp", "jxl"):
                f = to_uint8(f)
        frames.append(np.ascontiguousarray(f))
    if progress:
        progress(0.15)
    if fmt == "gif":
        _export_gif(frames, timeline, path, s, loop_count, cancelled)
    elif fmt == "webp":
        _export_webp(frames, timeline, path, s, loop_count)
    elif fmt == "jxl":
        from .jxl import encode_animation
        encode_animation([frames[i] for i, _ in timeline], [ms for _, ms in timeline], path, s.quality,
                         s.lossless, loop_count, s.jxl_effort, cancelled)
    elif fmt in ("mp4_h264", "mp4_h265", "mkv_ffv1"):
        fps = _video_fps(timeline)
        if fmt == "mkv_ffv1":
            deep = frames[0].dtype == np.uint16
            args = ["-c:v", "ffv1", "-level", "3", "-g", "1", "-pix_fmt", "gbrp16le" if deep else "gbrp"]
        else:
            chroma = "yuv444p" if (s.chroma == "444" or s.lossless) else "yuv420p"
            vf = "crop=trunc(iw/2)*2:trunc(ih/2)*2," if chroma == "yuv420p" else ""
            # full-range RGB -> limited-range BT.709 YUV with an accurate scaler
            vf += f"scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format={chroma}"
            args = ["-vf", vf]
            if fmt == "mp4_h264":
                args += ["-c:v", "libx264", "-preset", s.preset]
                args += ["-qp", "0"] if s.lossless else ["-crf", str(int(s.crf)), "-tune", "grain"]
            else:
                args += ["-c:v", "libx265", "-preset", s.preset, "-tag:v", "hvc1"]
                args += ["-x265-params", "lossless=1:log-level=error"] if s.lossless else \
                    ["-crf", str(int(s.crf)), "-x265-params", "log-level=error:tune=grain"]
            args += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
                     "-color_range", "tv", "-movflags", "+faststart"]
        _pipe_video(frames, timeline, video_repeats, fps, args, path, cancelled, progress)
    else:
        raise ExportError(f"Unknown format {fmt}")
    if progress:
        progress(1.0)
    return path


def export_frames(frames_rgba: list[np.ndarray], folder: str, stem: str, s: ExportSettings,
                  background=(0, 0, 0)) -> list[str]:
    """Write each processed frame as an image. PNG/TIFF keep alpha and 16-bit depth."""
    ext = {"png": ".png", "tiff": ".tif", "jpg": ".jpg", "jxl": ".jxl"}.get(s.frame_format, ".png")
    Path(folder).mkdir(parents=True, exist_ok=True)
    out = []
    for i, f in enumerate(frames_rgba):
        f = _resize(f, s.max_width)
        has_alpha = f[:, :, 3].min() < f[:, :, 3].max()
        if not has_alpha:
            f = f[:, :, :3]
        elif ext == ".jpg" or background is not None:
            f = flatten(f, background if background is not None else (0, 0, 0))
        p = os.path.join(folder, f"{stem}_{i + 1:02d}{ext}")
        if ext == ".jxl":
            from .jxl import encode_still
            encode_still(f, p, s.quality, s.lossless, s.jxl_effort)
        else:
            save_image(p, f, quality=int(np.clip(s.quality, 1, 100)))
        out.append(p)
    return out
