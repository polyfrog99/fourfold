"""Project state (serialisable settings) and the processing session that applies it.

Everything the user can change lives in ``Project`` and is saved as JSON. Source images
are never modified; the session keeps them in memory read-only and derives everything else.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import alignment as al
from .alignment import AlignSettings, ManualAdjust, AlignResult
from .animation import PlaybackSettings, timeline, sequence
from .canvas import CropSettings, compute_crop, coverage
from .export import ExportSettings, export_animation, export_frames
from .imageio import load_image, downscale
from .importer import SplitSettings, split_grid, detect_split, quadrant_rects
from .render import canvas_matrix, warp_rgba, exposure_gains
from .reconstruction import ReconSettings, reconstruct, rasterize_strokes, Analysis, tint_sequence
from .interpolation import InterpSettings, generate as generate_inbetweens, default_rife_dir, generated_keys

PROJECT_VERSION = 1
BACKGROUNDS = {"black": (0, 0, 0), "white": (1, 1, 1), "grey": (0.5, 0.5, 0.5), "transparent": None}


@dataclass
class Project:
    source_mode: str = "grid"            # "grid" (one 2x2 scan) or "separate" (four files)
    scan_path: str = ""
    frame_paths: list = field(default_factory=list)
    split: SplitSettings = field(default_factory=SplitSettings)
    align: AlignSettings = field(default_factory=AlignSettings)
    manual: dict = field(default_factory=dict)   # source id -> ManualAdjust
    match_exposure: bool = False
    crop: CropSettings = field(default_factory=CropSettings)
    recon: ReconSettings = field(default_factory=ReconSettings)
    interpolation: InterpSettings = field(default_factory=InterpSettings)
    playback: PlaybackSettings = field(default_factory=PlaybackSettings)
    export: ExportSettings = field(default_factory=ExportSettings)
    interp: str = "lanczos"
    cached_alignment: dict = field(default_factory=dict)  # saved so reopening a project is instant
    skip: list = field(default_factory=list)     # source ids left out (e.g. a frame from a stuck shutter)

    # ---- serialisation
    def to_dict(self) -> dict:
        return {
            "version": PROJECT_VERSION,
            "source_mode": self.source_mode,
            "scan_path": self.scan_path,
            "frame_paths": list(self.frame_paths),
            "split": self.split.to_dict(),
            "align": self.align.to_dict(),
            "manual": {k: v.to_dict() for k, v in self.manual.items()},
            "match_exposure": self.match_exposure,
            "crop": self.crop.to_dict(),
            "recon": self.recon.to_dict(),
            "interpolation": self.interpolation.to_dict(),
            "playback": self.playback.to_dict(),
            "export": self.export.to_dict(),
            "interp": self.interp,
            "cached_alignment": self.cached_alignment,
            "skip": list(self.skip),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Project":
        p = cls()
        p.source_mode = d.get("source_mode", "grid")
        p.scan_path = d.get("scan_path", "")
        p.frame_paths = list(d.get("frame_paths", []))
        p.split = SplitSettings.from_dict(d.get("split"))
        p.align = AlignSettings.from_dict(d.get("align"))
        p.manual = {k: ManualAdjust.from_dict(v) for k, v in (d.get("manual") or {}).items()}
        p.match_exposure = bool(d.get("match_exposure", False))
        p.crop = CropSettings.from_dict(d.get("crop"))
        p.recon = ReconSettings.from_dict(d.get("recon"))
        p.interpolation = InterpSettings.from_dict(d.get("interpolation"))
        p.playback = PlaybackSettings.from_dict(d.get("playback"))
        p.export = ExportSettings.from_dict(d.get("export"))
        p.interp = d.get("interp", "lanczos")
        p.cached_alignment = d.get("cached_alignment") or {}
        p.skip = list(d.get("skip") or [])
        return p

    def settings_only(self) -> dict:
        """State used for undo/redo and presets (no cache)."""
        d = self.to_dict()
        d.pop("cached_alignment", None)
        return d

    def save(self, path: str):
        d = self.to_dict()
        base = Path(path).parent
        # store source paths relative to the project file when possible, so folders can move
        def rel(p):
            try:
                return os.path.relpath(p, base)
            except ValueError:
                return p
        d["scan_path"] = rel(self.scan_path) if self.scan_path else ""
        d["frame_paths"] = [rel(p) for p in self.frame_paths]
        Path(path).write_text(json.dumps(d, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "Project":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        base = Path(path).parent
        def absol(p):
            return str((base / p).resolve()) if p and not os.path.isabs(p) else p
        d["scan_path"] = absol(d.get("scan_path", ""))
        d["frame_paths"] = [absol(p) for p in d.get("frame_paths", [])]
        return cls.from_dict(d)

    def source_ids(self) -> list[str]:
        """Frame identities in playback order (quadrant names, or file numbers)."""
        return list(self.split.order)

    def active(self) -> list[int]:
        """Playback positions of the frames in use (at least two; skipping more is ignored)."""
        skip = set(self.skip)
        idx = [i for i, sid in enumerate(self.source_ids()) if sid not in skip]
        return idx if len(idx) >= 2 else list(range(len(self.source_ids())))

    def adjust_for(self, sid: str) -> ManualAdjust:
        return self.manual.setdefault(sid, ManualAdjust())


def apply_preset(project: Project, preset: dict):
    """Apply a preset (processing settings only; sources and manual tweaks are kept)."""
    for key in ("align", "crop", "recon", "interpolation", "playback", "export"):
        if key in preset:
            cls = type(getattr(project, key))
            current = getattr(project, key).to_dict()
            current.update({k: v for k, v in preset[key].items()
                            if k not in ("reference", "anchor", "manual", "strokes")})
            setattr(project, key, cls.from_dict(current))
    if "match_exposure" in preset:
        project.match_exposure = bool(preset["match_exposure"])
    if "interp" in preset:
        project.interp = preset["interp"]


def make_preset(project: Project) -> dict:
    d = project.settings_only()
    out = {k: d[k] for k in ("align", "crop", "recon", "interpolation", "playback", "export", "match_exposure",
                             "interp")}
    out["recon"] = {k: v for k, v in out["recon"].items() if k != "strokes"}
    return out


def reconstruct_active(frames, settings: ReconSettings, strokes, active, analysis=None, cancelled=None):
    """Reconstruct using only the frames in ``active``; skipped frames pass through untouched."""
    import copy
    n = len(frames)
    if len(active) == n:
        return reconstruct(frames, settings, strokes, analysis=analysis, cancelled=cancelled)
    st = copy.deepcopy(settings)
    if st.donor == "frame":
        if st.donor_frame in active:
            st.donor_frame = active.index(st.donor_frame)
        else:
            st.donor = "best"
    sub = [frames[i] for i in active]
    sub_strokes = [strokes[i] for i in active] if strokes is not None else None
    out, maps, stats = reconstruct(sub, st, sub_strokes, analysis=analysis, cancelled=cancelled)
    full_out, full_maps, full_stats = list(frames), [np.zeros(frames[0].shape[:2], np.uint8)] * n, [None] * n
    for k, i in enumerate(active):
        full_out[i], full_maps[i], full_stats[i] = out[k], maps[k], stats[k]
    return full_out, full_maps, full_stats


class Session:
    """Holds decoded images and derived results for one project."""

    PREVIEW_SIZE = 1600

    def __init__(self, project: Project | None = None):
        self.project = project or Project()
        self.scan: np.ndarray | None = None
        self.files: dict[str, np.ndarray] = {}     # separate mode: id -> image
        self._preview_cache: dict = {}
        self._align_results: dict = {}             # key -> list[AlignResult]
        self._gain_cache: dict = {}
        self.last_fill = None                      # (fill maps, stats) of the last render
        self._analysis = None                      # cached reconstruction analysis for previews

    # ---------------------------------------------------------------- loading
    def load_scan(self, path: str, detect: bool = True):
        img = load_image(path)
        self.project.source_mode = "grid"
        self.project.scan_path = str(path)
        self.project.frame_paths = []
        self.scan = img
        self.files = {}
        if detect:
            self.project.split = detect_split(img)
        self.project.manual = {}
        self.project.skip = []
        self.invalidate()

    def load_frames(self, paths: list[str]):
        if len(paths) != 4:
            raise ValueError("Please choose exactly four images (one per exposure).")
        imgs = [load_image(p) for p in paths]
        self.project.source_mode = "separate"
        self.project.scan_path = ""
        self.project.frame_paths = [str(p) for p in paths]
        self.scan = None
        self.files = {str(i + 1): im for i, im in enumerate(imgs)}
        self.project.split.order = ["1", "2", "3", "4"]
        self.project.manual = {}
        self.project.skip = []
        self.invalidate()

    def reload_sources(self):
        """Load images referenced by the project (after opening a saved project)."""
        p = self.project
        if p.source_mode == "grid":
            self.scan = load_image(p.scan_path)
            self.files = {}
        else:
            self.files = {str(i + 1): load_image(f) for i, f in enumerate(p.frame_paths)}
            self.scan = None
        self.invalidate()
        for key, val in (p.cached_alignment or {}).items():
            try:
                self._align_results[key] = [AlignResult.from_dict(r) for r in val]
            except Exception:
                pass

    @property
    def has_sources(self) -> bool:
        return self.scan is not None or len(self.files) == 4

    def invalidate(self):
        self._preview_cache.clear()
        self._gain_cache.clear()
        self._analysis = None

    # ---------------------------------------------------------------- frames
    def frames(self) -> list[np.ndarray]:
        """Full-resolution frames in playback order (views; never modified)."""
        if self.scan is not None:
            return split_grid(self.scan, self.project.split)
        return [self.files[i] for i in self.project.split.order]

    def frame_sizes(self) -> list[tuple[int, int]]:
        return [(f.shape[1], f.shape[0]) for f in self.frames()]

    def ref_index(self) -> int:
        """Frame whose pixel grid defines the output canvas (the measured reference)."""
        r = int(np.clip(al.estimation_reference(self.project.align), 0, 3))
        act = self.project.active()
        return r if r in act else act[0]

    def fixed_ref(self) -> int | None:
        """Index of the frame that stays perfectly still, or None with the 'average' reference."""
        return None if self.project.align.reference < 0 else self.ref_index()

    def ref_size(self) -> tuple[int, int]:
        return self.frame_sizes()[self.ref_index()]

    def quadrant_rects(self):
        return quadrant_rects(self.scan.shape, self.project.split) if self.scan is not None else None

    def preview_frames(self) -> tuple[list[np.ndarray], list[float]]:
        """Downscaled frames for interactive preview, cached per split/order."""
        key = ("pv", tuple(sorted(self.project.split.to_dict().items(), key=lambda kv: kv[0]).__repr__()))
        if key not in self._preview_cache:
            out, scales = [], []
            for f in self.frames():
                small, s = downscale(f, self.PREVIEW_SIZE)
                out.append(np.ascontiguousarray(small))
                scales.append(small.shape[1] / f.shape[1])
            self._preview_cache.clear()
            self._preview_cache[key] = (out, scales)
        return self._preview_cache[key]

    # ---------------------------------------------------------------- alignment
    def _align_key(self) -> str:
        p = self.project
        src = p.scan_path if p.source_mode == "grid" else "|".join(p.frame_paths)
        split = p.split.to_dict() if p.source_mode == "grid" else {"order": p.split.order}
        return repr((src, sorted(split.items()), p.align.key(), self.project.active()))

    def alignment_ready(self) -> bool:
        return not self.project.align.enabled or self._align_key() in self._align_results

    def alignment_inputs(self):
        """Snapshot for running alignment on a worker thread while the UI keeps changing settings."""
        import copy
        st = copy.deepcopy(self.project.align)
        if st.reference >= 0:
            st.reference = self.ref_index()
        st.skip = [i for i in range(4) if i not in self.project.active()]
        return self._align_key(), list(self.frames()), st

    def store_alignment(self, key, results):
        self._align_results[key] = results
        self.project.cached_alignment = {key: [r.to_dict() for r in results]}
        self._gain_cache.clear()

    def run_alignment(self, progress=None, cancelled=None) -> list[AlignResult]:
        key, frames, settings = self.alignment_inputs()
        if key not in self._align_results:
            self.store_alignment(key, al.estimate_all(frames, settings, progress, cancelled))
        return self._align_results[key]

    def align_results(self) -> list[AlignResult] | None:
        return self._align_results.get(self._align_key())

    def matrices(self) -> list[np.ndarray]:
        """Final transforms (auto estimate constrained by limits/strength, plus manual adjustment)."""
        p = self.project
        res = self.align_results() if p.align.enabled else None
        ref_size = self.ref_size()
        raws = [np.eye(3) if res is None else r.matrix for r in (res or [None] * 4)]
        average = p.align.reference < 0 and res is not None
        if average:
            # express every frame relative to the mean position, so each correction is as small as possible
            act = self.project.active()
            A_inv = np.linalg.inv(al.average_transform([raws[i] for i in act], ref_size))
            raws = [A_inv @ r for r in raws]
        out = []
        for i, sid in enumerate(p.source_ids()):
            adj = p.manual.get(sid, ManualAdjust())
            if res is None or (i == self.ref_index() and not average):
                base = np.eye(3)
            else:
                base = al.constrain(raws[i], ref_size, p.align.method, p.align)
            out.append(al.manual_matrix(adj, ref_size) @ base)
        return out

    def gains(self, mats) -> list[np.ndarray]:
        if not self.project.match_exposure:
            return [np.ones(3)] * 4
        key = tuple(np.round(np.concatenate([m.ravel() for m in mats]), 3))
        if key not in self._gain_cache:
            frames, _ = self.preview_frames()
            r = self.ref_index()
            ps = [f.shape[1] / full[0] for f, full in zip(frames, self.frame_sizes())]
            gs = []
            act = self.project.active()
            for i, (f, M) in enumerate(zip(frames, mats)):
                if i == r or i not in act:
                    gs.append(np.ones(3))
                    continue
                Mp = np.diag([ps[r], ps[r], 1]) @ M @ np.diag([1 / ps[i], 1 / ps[i], 1])
                gs.append(exposure_gains(frames[r], f, Mp))
            self._gain_cache = {key: gs}
        return self._gain_cache[key]

    # ---------------------------------------------------------------- canvas
    def crop_rect(self, mats=None) -> tuple[int, int, int, int]:
        mats = mats if mats is not None else self.matrices()
        r = self.project.recon
        act = self.project.active()
        sizes = [self.frame_sizes()[i] for i in act]
        mats = [mats[i] for i in act]
        if r.enabled and r.min_cover < len(act):
            return compute_crop(sizes, mats, self.ref_size(), self.project.crop,
                                min_cover=r.min_cover, grow=r.max_distance * max(self.ref_size()))
        return compute_crop(sizes, mats, self.ref_size(), self.project.crop)

    def coverage(self, mats=None, rect=None) -> float:
        """Fraction of the output covered by all four frames (the rest needs filling or stays empty)."""
        mats = mats if mats is not None else self.matrices()
        rect = rect or self.crop_rect(mats)
        act = self.project.active()
        return coverage([self.frame_sizes()[i] for i in act], [mats[i] for i in act], self.ref_size(), rect)

    def background(self):
        """Colour (0..1 RGB) for areas with no picture, or None to keep them transparent."""
        return BACKGROUNDS.get(self.project.crop.background, (0, 0, 0))

    def _stroke_maps(self, shape, rect, scale):
        r = self.project.recon
        if not r.strokes:
            return None
        return [rasterize_strokes(r.strokes.get(sid), shape, rect, scale) for sid in self.project.source_ids()]

    def _reconstruct(self, frames, rect, scale, cancelled=None, analysis=None):
        r = self.project.recon
        if not r.enabled:
            self.last_fill = None
            return frames
        out, maps, stats = reconstruct_active(frames, r, self._stroke_maps(frames[0].shape, rect, scale),
                                              self.project.active(), analysis, cancelled)
        self.last_fill = (maps, stats)
        return out

    def render_preview(self, max_side: int = 1200, rect=None, fill: bool = True):
        """Processed frames at preview size (RGBA), using the same transforms as the export.
        With ``fill=False`` reconstruction is skipped (the UI runs it in the background)."""
        mats = self.matrices()
        rect = rect or self.crop_rect(mats)
        frames, scales = self.preview_frames()
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        out_scale = min(1.0, max_side / max(w, h))
        size = (max(1, round(w * out_scale)), max(1, round(h * out_scale)))
        gains = self.gains(mats)
        out = []
        for f, s, M, g in zip(frames, scales, mats, gains):
            Mc = canvas_matrix(M, rect, out_scale, s)
            out.append(warp_rgba(f, Mc, size, "linear", g))
        if fill:
            out = self._reconstruct(out, rect, out_scale)
        else:
            self.last_fill = None
        return out, rect, out_scale

    def preview_fill_job(self, frames, rect, scale):
        """Everything a worker thread needs to reconstruct preview frames, as a snapshot.
        Low-resolution analysis is cached between runs while the geometry stays the same."""
        import copy
        key = (rect, round(scale, 6), frames[0].shape, tuple(np.round(np.concatenate(
            [m.ravel() for m in self.matrices()]), 4)), self.project.match_exposure)
        act = self.project.active()
        key = key + (tuple(act),)
        if self._analysis is None or self._analysis[0] != key:
            self._analysis = (key, Analysis([frames[i] for i in act]))
        analysis = self._analysis[1]
        settings = copy.deepcopy(self.project.recon)
        strokes = self._stroke_maps(frames[0].shape, rect, scale)

        def run(progress=None, cancelled=None):
            return reconstruct_active(frames, settings, strokes, act, analysis, cancelled)
        return run

    def render_full(self, progress=None, cancelled=None) -> list[np.ndarray]:
        """Processed frames at full resolution, in playback order (RGBA, source bit depth)."""
        if self.project.align.enabled and not self.alignment_ready():
            self.run_alignment(cancelled=cancelled)
        mats = self.matrices()
        rect = self.crop_rect(mats)
        size = (rect[2] - rect[0], rect[3] - rect[1])
        gains = self.gains(mats)
        out = []
        for i, (f, M, g) in enumerate(zip(self.frames(), mats, gains)):
            if cancelled and cancelled():
                raise InterruptedError("Cancelled")
            out.append(warp_rgba(f, canvas_matrix(M, rect), size, self.project.interp, g))
            if progress:
                progress((i + 1) / (8 if self.project.recon.enabled else 4))
        out = self._reconstruct(out, rect, 1.0, cancelled)
        if progress:
            progress(1.0)
        return out

    def timeline(self):
        """One playback cycle as (frame index, ms); skipped frames are left out."""
        act = self.project.active()
        if len(act) == 4:
            return timeline(4, self.project.playback)
        pb = self.project.playback
        hold = list(pb.hold_ms) + [0] * 4
        return [(act[k], max(10, int(pb.duration_ms) + int(hold[act[k]]))) for k in sequence(len(act), pb.mode)]

    def sequence(self, frames, progress=None, cancelled=None, settings=None):
        """Images and playback timeline, with generated in-between frames when interpolation is on.
        The first four images are always the real exposures."""
        st = settings or self.project.interpolation
        if not st.enabled or st.factor <= 1:
            return list(frames), self.timeline()
        return generate_inbetweens(frames, self.timeline(), st, loop=True, progress=progress,
                                   cancelled=cancelled, rife_dir=default_rife_dir())


def _render_for_export(session: "Session", progress=None, cancelled=None):
    """Full-resolution frames and sequence for export, on a snapshot of the project."""
    import copy
    project = copy.deepcopy(session.project)
    sess = Session(project)
    sess.scan, sess.files, sess._align_results = session.scan, session.files, session._align_results

    def prog(a, b):
        return (lambda v: progress(a + v * (b - a))) if progress else None

    interp = project.interpolation.enabled and project.interpolation.factor > 1
    frames = sess.render_full(progress=prog(0.0, 0.6 if interp else 1.0), cancelled=cancelled)
    images, tl = sess.sequence(frames, progress=prog(0.6, 1.0), cancelled=cancelled) if interp \
        else (frames, sess.timeline())
    if project.export.fill_map and project.recon.enabled and sess.last_fill is not None:
        keys = generated_keys(sess.timeline(), project.interpolation.factor, True) if interp else []
        images = tint_sequence(images, sess.last_fill[0], keys)
        frames = images[:4]
    return sess, frames, images, tl, interp


def _write_export(sess: "Session", frames, images, tl, interp, settings: ExportSettings, target: str,
                  stem: str = "frame", progress=None, cancelled=None):
    project = sess.project
    bg = sess.background()
    if settings.format == "frames":
        if interp and settings.include_generated:
            # every image in playback order (one loop), so the folder can be used as an image sequence
            return export_frames([images[i] for i, _ in tl], target, stem, settings, bg)
        return export_frames([frames[i] for i in project.active()], target, stem, settings, bg)
    return export_animation(images, tl, target, settings, bg,
                            loop_count=project.playback.loop_count,
                            video_repeats=project.playback.video_repeats,
                            progress=progress, cancelled=cancelled)


def export_project(session: "Session", target: str, stem: str = "frame", progress=None, cancelled=None):
    """Render at full resolution and export with the project's settings. Runs on a worker thread,
    so it works on a snapshot of the project."""
    split = 0.5
    sub = (lambda a, b: (lambda v: progress(a + v * (b - a)))) if progress else (lambda a, b: None)
    sess, frames, images, tl, interp = _render_for_export(session, sub(0.0, split), cancelled)
    return _write_export(sess, frames, images, tl, interp, sess.project.export, target, stem,
                         sub(split, 1.0), cancelled)


def export_many(session: "Session", jobs, progress=None, cancelled=None):
    """Render once, then write several formats. ``jobs`` = [(format, target)], where target is a
    file path, or a folder for "frames". Other settings come from the project's export settings.
    Returns [(format, result or None, error message or None)]: one failure doesn't stop the rest."""
    import copy
    n = len(jobs)
    split = 0.4
    sub = (lambda a, b: (lambda v: progress(a + v * (b - a)))) if progress else (lambda a, b: None)
    sess, frames, images, tl, interp = _render_for_export(session, sub(0.0, split), cancelled)
    stem = Path(jobs[0][1]).stem if jobs else "frame"
    out = []
    for k, (fmt, target) in enumerate(jobs):
        if cancelled and cancelled():
            raise InterruptedError("Cancelled")
        st = copy.deepcopy(sess.project.export)
        st.format = fmt
        a = split + (1 - split) * k / n
        b = split + (1 - split) * (k + 1) / n
        try:
            res = _write_export(sess, frames, images, tl, interp, st, target, stem, sub(a, b), cancelled)
            out.append((fmt, res, None))
        except InterruptedError:
            raise
        except Exception as exc:  # noqa: BLE001 - reported per format
            out.append((fmt, None, str(exc)))
    if progress:
        progress(1.0)
    return out
