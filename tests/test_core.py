import math
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pytest
from PIL import Image

from fourframes.core import alignment as al
from fourframes.core.alignment import AlignSettings, Params, compose, decompose, constrain
from fourframes.core.animation import PlaybackSettings, sequence, timeline
from fourframes.core.canvas import CropSettings, compute_crop, coverage
from fourframes.core.export import ExportSettings, export_animation, export_frames, ffmpeg_path, format_available
from fourframes.core.imageio import load_image, save_image
from fourframes.core.importer import SplitSettings, detect_split, split_grid
from fourframes.core.project import Project, Session


def scene(w=900, h=600, seed=1):
    """Synthetic photo-like texture: smooth gradients + random shapes (plenty of features)."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = np.linspace(40, 200, w, dtype=np.uint8)[None, :, None]
    for _ in range(260):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            cv2.circle(img, (x, y), int(rng.integers(4, 30)), c, -1)
        else:
            cv2.rectangle(img, (x, y), (x + int(rng.integers(5, 50)), y + int(rng.integers(5, 50))), c, -1)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def warp(img, H, size=None):
    h, w = img.shape[:2]
    size = size or (w, h)
    return cv2.warpPerspective(img, np.linalg.inv(H), size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


# ------------------------------------------------------------------------- image io

def test_16bit_roundtrip(tmp_path):
    img = (np.random.default_rng(0).random((40, 50, 3)) * 65535).astype(np.uint16)
    for ext in (".png", ".tif"):
        p = tmp_path / f"a{ext}"
        save_image(p, img)
        back = load_image(p)
        assert back.dtype == np.uint16
        assert np.array_equal(back, img)


def test_exif_orientation(tmp_path):
    arr = np.zeros((20, 40, 3), np.uint8)
    arr[:, :10] = 255  # white band on the left
    im = Image.fromarray(arr)
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 CW when displayed
    p = tmp_path / "o.jpg"
    im.save(p, exif=exif, quality=95)
    out = load_image(p)
    assert out.shape[:2] == (40, 20)
    assert out[:10, :, 0].mean() > 200  # left band is now at the top


def test_unicode_path(tmp_path):
    p = tmp_path / "héllo ñ.png"
    save_image(p, np.full((8, 8, 3), 7, np.uint8))
    assert load_image(p)[0, 0, 0] == 7


# ------------------------------------------------------------------------- splitting

def make_grid(gutter=0, off_x=0, off_y=0):
    frames = [scene(400, 300, seed=i) for i in range(4)]
    W, H = 800 + 2 * gutter, 600 + 2 * gutter
    img = np.full((H, W, 3), 20, np.uint8)
    xs = [0, 400 + 2 * gutter]
    ys = [0, 300 + 2 * gutter]
    tl, tr, bl, br = frames
    img[ys[0]:ys[0] + 300, xs[0]:xs[0] + 400] = tl
    img[ys[0]:ys[0] + 300, xs[1]:xs[1] + 400] = tr
    img[ys[1]:ys[1] + 300, xs[0]:xs[0] + 400] = bl
    img[ys[1]:ys[1] + 300, xs[1]:xs[1] + 400] = br
    return img, frames


def test_split_detects_gutter():
    img, frames = make_grid(gutter=12)
    s = detect_split(img)
    assert abs(s.split_x * img.shape[1] - img.shape[1] / 2) < 3
    assert abs(s.split_y * img.shape[0] - img.shape[0] / 2) < 3
    assert s.gutter_x * img.shape[1] > 6
    out = split_grid(img, s)
    # default order TL, BL, BR, TR
    tl = out[0]
    assert abs(tl.shape[1] - 400) <= 3 and abs(tl.shape[0] - 300) <= 3


def test_split_order_and_views():
    img, frames = make_grid()
    s = SplitSettings(order=["TL", "BL", "BR", "TR"])
    out = split_grid(img, s)
    assert np.array_equal(out[0], frames[0]) and np.array_equal(out[1], frames[2])
    assert np.array_equal(out[2], frames[3]) and np.array_equal(out[3], frames[1])
    assert out[0].base is not None  # a view, no copy of the scan


# ------------------------------------------------------------------------- alignment

def test_decompose_compose_roundtrip():
    p = Params(tx=0.03, ty=-0.02, rotation=3.0, sx=1.04, sy=0.98, shear=0.01, px=0.02, py=-0.01)
    H = compose(p, (800, 600))
    q = decompose(H, (800, 600))
    for k in p.__dict__:
        assert abs(getattr(p, k) - getattr(q, k)) < 1e-6, k


@pytest.mark.parametrize("method,params", [
    ("translation", Params(tx=0.03, ty=-0.02)),
    ("euclidean", Params(tx=0.02, ty=0.01, rotation=2.5)),
    ("similarity", Params(tx=-0.02, ty=0.015, rotation=-1.5, sx=1.03, sy=1.03)),
    ("affine", Params(tx=0.01, ty=0.02, rotation=1.0, sx=1.02, sy=0.99, shear=0.015)),
    ("homography", Params(tx=0.01, ty=-0.01, rotation=1.0, sx=1.01, sy=1.01, px=0.04, py=-0.03)),
])
def test_alignment_recovers_known_transform(method, params):
    ref = scene()
    size = (ref.shape[1], ref.shape[0])
    H = compose(params, size)
    mov = warp(ref, H)
    res = al.estimate_pair(ref, mov, AlignSettings(method=method))
    # compare where a grid of points lands
    pts = np.array([[x, y] for x in (100, 450, 800) for y in (80, 300, 520)], float)
    err = np.linalg.norm(al.project(res.matrix, pts) - al.project(H, pts), axis=1).max()
    assert err < 1.0, f"{method}: max error {err:.2f}px"
    assert res.confidence > 0.9


def test_alignment_prefers_background_over_moving_subject():
    """A big central subject moves differently from the background; background must win."""
    ref = scene(seed=3)
    size = (ref.shape[1], ref.shape[0])
    bg = compose(Params(tx=0.02, ty=0.01), size)
    mov = warp(ref, bg)
    subject = scene(360, 300, seed=99)
    ref = ref.copy()
    ref[150:450, 270:630] = subject
    mov = mov.copy()
    mov[170:470, 330:690] = subject  # subject moved far more than the background
    res = al.estimate_pair(ref, mov, AlignSettings(method="similarity"))
    corners = np.array([[60, 60], [840, 60], [60, 540], [840, 540]], float)
    err = np.linalg.norm(al.project(res.matrix, corners) - al.project(bg, corners), axis=1).max()
    assert err < 2.0, err


def test_constraints_and_strength():
    size = (800, 600)
    H = compose(Params(tx=0.2, ty=0.0, rotation=10.0, sx=1.2, sy=1.2), size)
    s = AlignSettings(max_shift=0.05, max_rotation=2.0, max_scale=0.02, strength=1.0)
    p = decompose(constrain(H, size, "similarity", s), size)
    assert abs(p.tx - 0.05) < 1e-9 and abs(p.rotation - 2.0) < 1e-9 and abs(p.sx - 1.02) < 1e-9
    s.strength = 0.5
    p = decompose(constrain(H, size, "similarity", s), size)
    assert abs(p.tx - 0.025) < 1e-9 and abs(p.rotation - 1.0) < 1e-9 and abs(p.sx - 1.01) < 1e-9
    # translation model drops rotation entirely
    p = decompose(constrain(H, size, "translation", AlignSettings()), size)
    assert p.rotation == 0 and p.sx == 1


def test_estimate_all_sequential_chain():
    base = scene(seed=5)
    size = (base.shape[1], base.shape[0])
    Hs = [np.eye(3)] + [compose(Params(tx=0.01 * i, ty=-0.007 * i, rotation=0.5 * i), size) for i in (1, 2, 3)]
    frames = [warp(base, H) for H in Hs]
    for strategy in ("reference", "sequential"):
        res = al.estimate_all(frames, AlignSettings(method="euclidean", strategy=strategy))
        for H, r in zip(Hs, res):
            pts = np.array([[100, 100], [800, 500]], float)
            assert np.linalg.norm(al.project(r.matrix, pts) - al.project(H, pts), axis=1).max() < 1.5


# ------------------------------------------------------------------------- canvas

def test_auto_crop_is_fully_covered_and_full_keeps_everything():
    sizes = [(800, 600)] * 4
    mats = [np.eye(3)] + [compose(Params(tx=0.02 * i, ty=-0.01 * i, rotation=i), (800, 600)) for i in (1, 2, 3)]
    rect = compute_crop(sizes, mats, (800, 600), CropSettings(mode="auto"))
    assert coverage(sizes, mats, (800, 600), rect) > 0.999
    area = (rect[2] - rect[0]) * (rect[3] - rect[1])
    assert area > 0.6 * 800 * 600  # not an aggressive fixed crop
    full = compute_crop(sizes, mats, (800, 600), CropSettings(mode="full"))
    assert full[0] <= 0 and full[1] <= 0 and full[2] >= 800 and full[3] >= 600
    r169 = compute_crop(sizes, mats, (800, 600), CropSettings(mode="auto", aspect="16:9"))
    assert abs((r169[2] - r169[0]) / (r169[3] - r169[1]) - 16 / 9) < 0.02
    assert coverage(sizes, mats, (800, 600), r169) > 0.999


def test_identity_crop_keeps_whole_frame():
    sizes = [(800, 600)] * 4
    rect = compute_crop(sizes, [np.eye(3)] * 4, (800, 600), CropSettings(mode="auto"))
    assert rect[2] - rect[0] >= 790 and rect[3] - rect[1] >= 590


# ------------------------------------------------------------------------- animation / export

def test_sequences():
    assert sequence(4, "forward") == [0, 1, 2, 3]
    assert sequence(4, "reverse") == [3, 2, 1, 0]
    assert sequence(4, "pingpong") == [0, 1, 2, 3, 2, 1]
    tl = timeline(4, PlaybackSettings(duration_ms=100, hold_ms=[200, 0, 0, 0]))
    assert tl[0] == (0, 300) and tl[1] == (1, 100)


def _frames(dtype=np.uint8, size=(120, 90)):
    mv = 65535 if dtype == np.uint16 else 255
    out = []
    for i in range(4):
        f = np.zeros((size[1], size[0], 4), dtype)
        f[:, :, i % 3] = mv
        f[:, :, 3] = mv
        out.append(f)
    return out


@pytest.mark.skipif(not ffmpeg_path(), reason="ffmpeg not available")
def test_mp4_and_gif_timing(tmp_path):
    frames = _frames(size=(121, 91))  # odd sizes must still encode
    tl = timeline(4, PlaybackSettings(duration_ms=150, mode="pingpong"))
    p = export_animation(frames, tl, tmp_path / "a.mp4", ExportSettings(format="mp4_h264"), video_repeats=2)
    import shutil
    ffprobe = shutil.which("ffprobe")  # imageio-ffmpeg ships no ffprobe; skip the frame count then
    probe = subprocess.run([ffprobe, "-v", "error", "-count_frames",
                            "-show_entries", "stream=nb_read_frames,width,height", "-of", "csv=p=0", p],
                           capture_output=True, text=True) if ffprobe else None
    if probe is not None and probe.returncode == 0 and probe.stdout.strip():
        w, h, n = probe.stdout.strip().split(",")
        assert (int(w), int(h)) == (120, 90)
        assert int(n) == 2 * 6 * 3  # 2 repeats x 6 pingpong frames x 3 frames at 20 fps
    g = export_animation(frames, tl, tmp_path / "a.gif", ExportSettings(format="gif"), loop_count=0)
    im = Image.open(g)
    durs = []
    for k in range(im.n_frames):
        im.seek(k)
        durs.append(im.info["duration"])
    assert durs == [150] * 6 and im.size == (121, 91)
    # colours survive the palette step
    im.seek(0)
    px = np.asarray(im.convert("RGB"))[45, 60]
    assert px[0] > 240 and px[1] < 15


def test_webp_and_16bit_frames(tmp_path):
    frames = _frames(np.uint16)
    frames[0][:5, :5, 3] = 0  # some transparency
    tl = timeline(4, PlaybackSettings(duration_ms=200))
    w = export_animation(frames, tl, tmp_path / "a.webp", ExportSettings(format="webp", lossless=True), background=None)
    im = Image.open(w)
    im.load()
    assert im.n_frames == 4 and im.info["duration"] == 200
    assert im.mode == "RGBA"
    paths = export_frames(frames, str(tmp_path / "f"), "x", ExportSettings(frame_format="tiff"))
    back = load_image(paths[1])
    assert back.dtype == np.uint16 and back.shape[:2] == (90, 120)


# ------------------------------------------------------------------------- project

def test_project_roundtrip_and_session(tmp_path):
    img, _ = make_grid(gutter=6)
    scan = tmp_path / "scan.png"
    save_image(scan, img)
    s = Session()
    s.load_scan(str(scan))
    s.project.adjust_for("BL").dx = 3.0
    s.run_alignment()
    out = s.render_full()
    assert len(out) == 4 and out[0].shape[2] == 4
    pj = tmp_path / "p.4fs.json"
    s.project.save(str(pj))
    p2 = Project.load(str(pj))
    assert p2.manual["BL"].dx == 3.0 and p2.scan_path == str(scan.resolve())
    s2 = Session(p2)
    s2.reload_sources()
    assert s2.alignment_ready()  # cached alignment restored
    assert np.allclose(s2.matrices()[1], s.matrices()[1])


def test_defaults():
    p = Project()
    assert p.align.reference == -1 and p.align.strategy == "sequential" and p.recon.enabled


def test_average_reference_reduces_largest_correction():
    base = scene(seed=7)
    size = (base.shape[1], base.shape[0])
    Hs = [np.eye(3)] + [compose(Params(tx=0.012 * i, rotation=0.6 * i), size) for i in (1, 2, 3)]
    frames = [warp(base, H) for H in Hs]
    s = Session()
    s.files = {str(i + 1): f for i, f in enumerate(frames)}
    s.project.source_mode = "separate"
    s.project.split.order = ["1", "2", "3", "4"]
    s.project.align.method = "euclidean"
    s.project.align.reference = 0
    s.project.align.strategy = "reference"
    s.project.recon.enabled = False
    s.run_alignment()
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    fixed = area(s.crop_rect())
    rot_fixed = max(abs(decompose(m, size).rotation) for m in s.matrices())
    s.project.align.reference = -1
    avg = area(s.crop_rect())
    rot_avg = max(abs(decompose(m, size).rotation) for m in s.matrices())
    assert rot_avg < rot_fixed * 0.6
    assert avg > fixed
    assert s.coverage() > 0.999


# ------------------------------------------------------------------------- reconstruction

from fourframes.core.reconstruction import ReconSettings, reconstruct, donor_order, INPAINT, UNRESOLVED


def _canvas_frames(shifts, subject=None, seed=11):
    """Aligned frames on a common canvas: each frame only covers part of the scene."""
    scene_img = scene(700, 500, seed=seed)
    frames = []
    for i, (x0, y0) in enumerate(shifts):
        f = np.zeros((500, 700, 4), np.uint8)
        f[:, :, :3] = scene_img
        if subject is not None and subject[0] == i:
            _, (sx, sy, sw, sh) = subject
            f[sy:sy + sh, sx:sx + sw, :3] = (250, 20, 200)  # bright moving object
        f[:, :, 3] = 0
        f[max(0, y0):500 + min(0, y0), max(0, x0):700 + min(0, x0), 3] = 255
        frames.append(f)
    return scene_img, frames


def test_donor_order():
    assert donor_order(0, 4, "previous") == [3, 2, 1]
    assert donor_order(0, 4, "next") == [1, 2, 3]
    assert donor_order(1, 4, "nearest")[:2] == [0, 2]
    assert donor_order(1, 4, "frame", 3)[0] == 3


def test_reconstruction_fills_static_background_exactly():
    truth, frames = _canvas_frames([(0, 0), (30, 0), (0, 25), (-20, -10)])
    out, maps, stats = reconstruct(frames, ReconSettings(enabled=True, inpaint=False, blend=0.0))
    f1, m1 = out[1], maps[1]
    filled = (m1 >= 1) & (m1 <= 4)
    assert filled[:, :30].mean() > 0.95            # the 30 px strip frame 1 lacks was filled
    err = np.abs(f1[:, :, :3].astype(int) - truth.astype(int))[filled].mean()
    assert err < 3.0                               # and it matches the real scene
    assert (f1[:, :30, 3] == 255).mean() > 0.95


def test_reconstruction_never_copies_a_moving_subject():
    # frame 0 has a bright object exactly where frame 1 is missing pixels; frame 2 and 3 show background there
    truth, frames = _canvas_frames([(0, 0), (60, 0), (0, 0), (0, 0)], subject=(0, (5, 200, 40, 60)))
    out, maps, _ = reconstruct(frames, ReconSettings(enabled=True, donor="previous", inpaint=False))
    region = out[1][200:260, 5:45, :3].astype(int)
    magenta = (region[:, :, 0] > 200) & (region[:, :, 1] < 60) & (region[:, :, 2] > 150)
    assert magenta.mean() < 0.02, "subject was copied (ghost)"
    # the region should come from an agreeing donor instead
    assert ((maps[1][200:260, 5:45] >= 1) & (maps[1][200:260, 5:45] <= 4)).mean() > 0.8


def test_blocked_strokes_and_inpainting_limits():
    truth, frames = _canvas_frames([(0, 0), (30, 0), (0, 0), (0, 0)])
    strokes = [np.zeros((500, 700), np.uint8) for _ in range(4)]
    strokes[1][:, :30] = 1  # never fill this strip of frame 1 from donors
    out, maps, _ = reconstruct(frames, ReconSettings(enabled=True, inpaint=True, inpaint_size=0.01), strokes)
    strip = maps[1][:, :30]
    assert not ((strip >= 1) & (strip <= 4)).any()
    assert (strip == UNRESOLVED).mean() > 0.6     # too wide to inpaint: left empty, not invented
    assert (out[1][:, :30, 3][strip == UNRESOLVED] == 0).all()


def test_reconstruction_crop_keeps_more():
    sizes = [(800, 600)] * 4
    mats = [np.eye(3)] + [compose(Params(tx=0.03 * i, ty=-0.02 * i), (800, 600)) for i in (1, 2, 3)]
    strict = compute_crop(sizes, mats, (800, 600), CropSettings(mode="auto"))
    loose = compute_crop(sizes, mats, (800, 600), CropSettings(mode="auto"), min_cover=2, grow=200)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    assert area(loose) > area(strict) * 1.1


def test_export_project_with_reconstruction_uses_background(tmp_path):
    """Regression: export through the same path as the app, with reconstruction on."""
    from fourframes.core.project import export_project
    base = scene(seed=21)
    size = (base.shape[1], base.shape[0])
    Hs = [np.eye(3)] + [compose(Params(tx=0.03 * i, ty=-0.02 * i), size) for i in (1, 2, 3)]
    s = Session()
    s.files = {str(i + 1): warp(base, H) for i, H in enumerate(Hs)}
    s.project.source_mode = "separate"
    s.project.split.order = ["1", "2", "3", "4"]
    s.project.recon.enabled = True
    s.project.recon.min_cover = 1
    s.project.recon.inpaint = False
    s.project.crop.background = "white"
    s.project.export.format = "frames"
    s.project.export.frame_format = "png"
    paths = export_project(s, str(tmp_path / "f"), "x")
    imgs = [load_image(p) for p in paths]
    assert all(im.shape[2] == 3 for im in imgs)  # flattened onto the background
    s.project.crop.background = "transparent"
    paths = export_project(s, str(tmp_path / "t"), "x")
    with Image.open(paths[-1]) as im:
        assert im.mode == "RGBA"
    s.project.export.format = "gif"
    s.project.crop.background = "black"
    assert Path(export_project(s, str(tmp_path / "a.gif"))).exists()


# ----------------------------------------------------------------------------- interpolation

from fourframes.core.interpolation import InterpSettings, canonical, expand_timeline, generate


def test_expand_timeline_keeps_cycle_length():
    tl = timeline(4, PlaybackSettings(duration_ms=120, mode="pingpong"))
    for factor in (2, 3, 4):
        entries, pairs = expand_timeline(tl, factor, loop=True)
        assert len(entries) == len(tl) * factor
        assert abs(sum(ms for _, ms in entries) - sum(ms for _, ms in tl)) <= len(entries)
        assert all(isinstance(entries[k * factor][0], int) for k in range(len(tl)))
    assert canonical((2, 1, 0.25)) == canonical((1, 2, 0.75)) == (1, 2, 0.75)
    entries, _ = expand_timeline(tl, 1)
    assert entries == tl


def test_generate_static_scene_is_unchanged():
    base = scene(480, 320, seed=5)
    frames = [base.copy() for _ in range(4)]
    tl = timeline(4, PlaybackSettings(duration_ms=100))
    images, new_tl = generate(frames, tl, InterpSettings(enabled=True, factor=3))
    assert len(new_tl) == 12
    assert all(np.array_equal(images[i], frames[i]) for i in range(4))
    for im in images[4:]:
        assert np.abs(im.astype(int) - base.astype(int)).mean() < 1.0


def test_generate_small_motion_lands_between():
    base = scene(480, 320, seed=6)
    shifted = [warp(base, compose(Params(tx=0.01 * i), (480, 320))) for i in range(4)]
    tl = timeline(4, PlaybackSettings(duration_ms=100, mode="forward"))
    images, new_tl = generate(shifted, tl, InterpSettings(enabled=True, factor=2), loop=False)
    mid = images[new_tl[1][0]]  # halfway between frame 0 and 1
    target = warp(base, compose(Params(tx=0.005), (480, 320)))
    crop = (slice(40, -40), slice(40, -40))
    err_flow = np.abs(mid[crop].astype(int) - target[crop].astype(int)).mean()
    blend = (shifted[0].astype(int) + shifted[1].astype(int)) // 2
    err_blend = np.abs(blend[crop] - target[crop].astype(int)).mean()
    assert err_flow < err_blend * 0.7


def test_generate_large_motion_falls_back():
    base = scene(480, 320, seed=7)
    frames = [warp(base, compose(Params(tx=0.25 * (i % 2)), (480, 320))) for i in range(4)]
    tl = timeline(4, PlaybackSettings(duration_ms=100))
    s = InterpSettings(enabled=True, factor=2, safeguard="hold")
    images, new_tl = generate(frames, tl, s)
    mid = images[new_tl[1][0]]  # a jump far beyond max motion: hold a real frame, don't invent one
    crop = (slice(40, -40), slice(150, -40))
    assert any(np.abs(mid[crop].astype(int) - f[crop].astype(int)).mean() < 3 for f in frames[:2])


def test_export_project_with_interpolation(tmp_path):
    from fourframes.core.project import export_project
    base = scene(seed=22)
    size = (base.shape[1], base.shape[0])
    s = Session()
    s.files = {str(i + 1): warp(base, compose(Params(tx=0.004 * i), size)) for i in range(4)}
    s.project.source_mode = "separate"
    s.project.split.order = ["1", "2", "3", "4"]
    s.project.interpolation.enabled = True
    s.project.interpolation.factor = 2
    s.project.export.format = "frames"
    s.project.export.frame_format = "png"
    s.project.export.include_generated = True
    assert len(export_project(s, str(tmp_path / "f"), "x")) > 4
    s.project.export.format = "mp4_h264"
    if format_available("mp4_h264"):
        assert Path(export_project(s, str(tmp_path / "a.mp4"))).stat().st_size > 0


def test_export_with_fill_map_colours(tmp_path):
    from fourframes.core.project import export_project
    from fourframes.core.reconstruction import fill_overlay, apply_overlay, tint_sequence
    fmap = np.zeros((10, 10), np.uint8)
    fmap[:, :3] = 1
    img16 = np.full((10, 10, 4), 30000, np.uint16)
    out = apply_overlay(img16, fill_overlay(fmap))
    assert out.dtype == np.uint16 and out[0, 0, 1] > out[0, 0, 0] and (out[:, 5:] == img16[:, 5:]).all()
    # generated frame halfway between a tinted and an untinted frame gets half the tint
    seq = tint_sequence([img16] * 3, [fmap, np.zeros_like(fmap)], [(0, 1, 0.5)])
    assert img16[0, 0, 1] < seq[2][0, 0, 1] < seq[0][0, 0, 1]

    base = scene(seed=23)
    size = (base.shape[1], base.shape[0])
    s = Session()
    s.files = {str(i + 1): warp(base, compose(Params(tx=0.03 * i, ty=-0.02 * i), size)) for i in range(4)}
    s.project.source_mode = "separate"
    s.project.split.order = ["1", "2", "3", "4"]
    s.project.recon.enabled = True
    s.project.recon.min_cover = 1
    s.project.interpolation.enabled = True
    s.project.export.format = "frames"
    s.project.export.include_generated = True
    plain = [load_image(p) for p in export_project(s, str(tmp_path / "p"), "x")]
    s.project.export.fill_map = True
    tinted = [load_image(p) for p in export_project(s, str(tmp_path / "t"), "x")]
    assert len(plain) == len(tinted) > 4
    diff = [np.abs(a.astype(int) - b.astype(int)).mean() for a, b in zip(plain, tinted)]
    assert max(diff[1:]) > 1 and diff[0] < max(diff)  # frame 1 is the reference: the least filled


# ----------------------------------------------------------------------------- JPEG XL / export many

from fourframes.core import jxl as jxlmod

needs_cjxl = pytest.mark.skipif(not jxlmod.jxl_available(), reason="cjxl not installed")


def _jxlinfo(path):
    import shutil
    exe = shutil.which("jxlinfo")
    if not exe:
        pytest.skip("jxlinfo not installed")
    return subprocess.run([exe, "-v", str(path)], capture_output=True, text=True).stdout


@needs_cjxl
def test_animated_jxl_timing(tmp_path):
    frames = [np.dstack([np.full((60, 80, 3), 40 * i, np.uint8), np.full((60, 80), 255, np.uint8)])
              for i in range(4)]
    tl = [(0, 100), (1, 250), (2, 75), (3, 400), (2, 75)]
    p = export_animation(frames, tl, str(tmp_path / "a.jxl"), ExportSettings(format="jxl", quality=90),
                         loop_count=0)
    info = _jxlinfo(p)
    assert "animation" in info
    durs = [float(x) for x in __import__("re").findall(r"duration: ([\d.]+) ms", info)]
    assert durs == [100, 250, 75, 400, 75]


@needs_cjxl
def test_jxl_frames_keep_16bit(tmp_path):
    f = np.dstack([np.tile(np.linspace(0, 65535, 64, dtype=np.uint16), (48, 1))] * 3 +
                  [np.full((48, 64), 65535, np.uint16)])
    paths = export_frames([f], str(tmp_path), "x", ExportSettings(frame_format="jxl", lossless=True))
    assert paths[0].endswith(".jxl")
    assert "16-bit" in _jxlinfo(paths[0])


def test_export_many_renders_once_and_reports_failures(tmp_path, monkeypatch):
    from fourframes.core import project as pj
    base = scene(seed=24)
    s = Session()
    s.files = {str(i + 1): base for i in range(4)}
    s.project.source_mode = "separate"
    s.project.split.order = ["1", "2", "3", "4"]
    calls = []
    real = Session.render_full
    monkeypatch.setattr(Session, "render_full", lambda self, *a, **k: (calls.append(1), real(self, *a, **k))[1])
    jobs = [("gif", str(tmp_path / "a.gif")), ("webp", str(tmp_path / "a.webp")),
            ("frames", str(tmp_path / "fr")), ("bogus", str(tmp_path / "a.x"))]
    res = pj.export_many(s, jobs)
    assert len(calls) == 1
    assert [r[0] for r in res] == ["gif", "webp", "frames", "bogus"]
    assert all(err is None for _, _, err in res[:3]) and res[3][2]
    assert Path(tmp_path / "a.gif").exists() and Path(tmp_path / "a.webp").exists()
    assert len(list((tmp_path / "fr").glob("*.png"))) == 4


def test_interpolation_share_keeps_real_frames_longer():
    tl = timeline(4, PlaybackSettings(duration_ms=200))
    full, _ = expand_timeline(tl, 2, share=1.0)
    half, _ = expand_timeline(tl, 2, share=0.4)
    assert [ms for _, ms in full[:2]] == [100, 100]
    assert [ms for _, ms in half[:2]] == [160, 40]
    assert sum(ms for _, ms in half) == sum(ms for _, ms in tl)
    tiny, _ = expand_timeline(timeline(4, PlaybackSettings(duration_ms=60)), 4, share=0.1)
    assert min(ms for k, ms in tiny if isinstance(k, tuple)) >= 20  # GIF-safe
    assert all(ms >= 10 for _, ms in tiny)


def test_skip_a_frame_everywhere(tmp_path):
    from fourframes.core.project import export_project
    base = scene(seed=31)
    size = (base.shape[1], base.shape[0])
    Hs = [compose(Params(tx=0.01 * i, ty=-0.008 * i), size) for i in range(4)]
    frames = [warp(base, H) for H in Hs]
    frames[0] = np.zeros_like(base)  # stuck shutter: blank first frame
    s = Session()
    s.files = {str(i + 1): f for i, f in enumerate(frames)}
    s.project.source_mode = "separate"
    s.project.split.order = ["1", "2", "3", "4"]
    s.project.skip = ["1"]
    assert s.project.active() == [1, 2, 3]
    assert [i for i, _ in s.timeline()] == [1, 2, 3]
    s.project.playback.mode = "pingpong"
    assert [i for i, _ in s.timeline()] == [1, 2, 3, 2]
    s.project.playback.mode = "forward"
    res = s.run_alignment()
    assert res[0].note == "skipped" and all(r.confidence > 0.5 for r in res[1:])
    # the blank frame doesn't shrink the crop or count for coverage
    s.project.recon.enabled = False
    assert s.coverage() > 0.999
    s.project.recon.enabled = True
    s.project.interpolation.enabled = True
    s.project.export.format = "frames"
    s.project.export.include_generated = True
    paths = export_project(s, str(tmp_path / "f"), "x")
    assert len(paths) == 6  # 3 real + 3 generated
    imgs = [load_image(p) for p in paths]
    assert all(im.mean() > 20 for im in imgs)  # nothing from the blank frame
    s.project.export.include_generated = False
    assert len(export_project(s, str(tmp_path / "g"), "x")) == 3
    # never fewer than two frames
    s.project.skip = ["1", "2", "3"]
    assert s.project.active() == [0, 1, 2, 3]
    d = s.project.to_dict()
    assert Project.from_dict(d).skip == ["1", "2", "3"]
