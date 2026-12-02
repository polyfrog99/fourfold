# Four Frames Studio

A desktop app for turning four-lens ActionSampler photographs into stable, high-quality animations.
It's a much more capable successor to [4frames](https://github.com/strathausen/4frames). It finds the split
lines in a 2×2 scan, aligns the exposures on the static background, keeps as much of the photograph as you
choose, and exports high-quality MP4, GIF, WebP or lossless files. Everything runs locally and nothing is
uploaded.

**Status: phase 1 (core).** The features covered are import and splitting, configurable alignment, manual
alignment, cropping and canvas, preview, MP4/GIF export, and project save/undo. Lossless video, WebP and
frame export also work already. Phases 2 to 5 will add missing-area reconstruction, interpolation and the
rest of the spec (see "Roadmap").

## Install (Windows 10/11)

1. Install **Python 3.10 or newer** from <https://www.python.org/downloads/> and tick *Add python.exe to PATH*.
   Python 3.12 or 3.13 is recommended.
2. Double-click **`install.bat`**. It creates a private environment in `.venv` and installs the dependencies
   (about 400 MB, mostly Qt). You only need to do this once.
3. Double-click **`run.bat`** to start the app.

After installation the app works offline.

FFmpeg is included through the `imageio-ffmpeg` package. If H.265 shows as *unavailable* in the export list,
install the full FFmpeg (`winget install Gyan.FFmpeg`) and restart the app. A system FFmpeg is always
preferred when one exists.

Manual install / other platforms:

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py                # optionally: python main.py scan.jpg  |  4 files  |  project.ffproj
```

## Using it

1. **Open** a scan containing all four exposures (*File ▸ Open scan*, Ctrl+O). You can also open four
   separately scanned frames (Ctrl+Shift+O), or drag files onto the window.
2. **Split** (tab 1): the split lines and any gap between frames are detected automatically. Drag the lines
   or use the sliders if they're off. The coloured numbers show the playback order. Drag thumbnails on the
   left to reorder, or use *Reverse*. The default order is the ActionSampler firing order: top-left,
   bottom-left, bottom-right, top-right.
3. **Align** (tab 2): alignment runs automatically. Pick a frame to compare against the reference and use
   *Overlay*, *Difference* or *Flicker* to judge it. The left panel shows the transform and a match
   confidence.
   - To fix it by hand, drag the frame, Shift+drag to rotate, Ctrl+drag to scale, or use the arrow keys and
     `[` `]`.
   - If a large moving subject confuses the alignment, use *Advanced alignment ▸ Draw anchor region*. Drag
     a box around something that must stay still, such as a building.
4. **Crop & canvas**: pick how much of the photo to keep.
   - *Automatic minimum crop* gives the largest rectangle that every frame fully covers (stable edges).
   - *Extra crop* can be negative to keep more, which leaves empty corners.
   - *Manual crop*, *Fixed output size* and *Keep everything* (transparent edges) give full control.
   - Lowering alignment *Strength* reduces the correction itself, so you keep more of the frame at the cost
     of some wobble.
5. **Preview** (tab 3) plays the real processed frames. Tick *Original* to compare with the untouched
   exposures.
6. **Export** (Ctrl+E) always renders from the full-resolution originals.

Projects (`.ffproj`, JSON) store every setting, manual tweak and the alignment result, so reopening is
instant. Source images are never modified. Presets (*Edit ▸ Save settings as preset*) store processing
settings only.

### Export formats

| Format | Notes |
|---|---|
| MP4 H.264 | Plays everywhere. CRF 12–18 keeps film grain; `-tune grain` is used. 4:4:4 and lossless options exist but have limited player support. |
| MP4 H.265 | About 40% smaller files at the same quality. Needs an FFmpeg with libx265. |
| GIF | FFmpeg palette generation + Sierra dithering, with a global or per-frame palette. Exact per-frame timing. 256 colours is a hard GIF limit. |
| Animated WebP | Full colour, lossy or lossless, keeps transparency. |
| FFV1 / MKV | Lossless master for editing (16-bit if the source is 16-bit). |
| Frames | PNG/TIFF (lossless, 16-bit, alpha) or JPEG. |

Videos don't loop on their own in most players, so the animation cycle is repeated (*Repeat cycle*).

## How it works

```
fourframes/
  core/            # no Qt here; everything is testable on its own
    imageio.py     # 8/16-bit loading, EXIF orientation, Unicode paths
    importer.py    # split-line + gutter detection, quadrant extraction, frame order
    alignment.py   # ORB features → spatial RANSAC → ECC refinement, limits/strength, manual transform
    canvas.py      # crop modes, largest fully-covered rectangle, coverage
    render.py      # full-res warping to RGBA canvas, exposure matching
    animation.py   # playback sequences and timing
    export.py      # FFmpeg/Pillow encoders
    project.py     # JSON project model + processing session
  ui/              # PySide6 interface (main_window.py, widgets.py, workers.py)
tests/             # pytest suite for the processing core
```

**Alignment.**
- The frames are analysed at a reduced size (*Analysis size*). The resulting transforms are then applied to
  the full-resolution originals in a single resampling step (Lanczos by default).
- ORB features are matched between each frame and the reference.
- A custom RANSAC then chooses the transform that explains features spread across the frame, weighted
  towards the edges, rather than simply the most features. On ActionSampler shots the most-featured thing is
  often the moving subject in the middle. Plain RANSAC locks onto that subject and makes the background
  wobble.
- ECC then refines to sub-pixel accuracy, using only the area around the background features and ignoring
  regions that differ between frames (moving subjects).
- A refinement that drifts away from the feature match is rejected.
- Limits (max shift, rotation, scale, perspective) clamp the transform's parameters. *Strength* scales the
  parameters towards no correction; it never blends images.

## Limitations (phase 1)

- **Parallax.** The four lenses sit a few centimetres apart, so near and far objects shift by different
  amounts between frames. One global transform can make the background *or* a near subject perfectly
  still, not both. Alignment favours the background by default; use the anchor region to choose something
  else.
- *Homography* and *Affine* can overfit when matches are concentrated in one area. *Similarity* is the
  robust default.
- Missing edges are currently cropped or left empty. Reconstruction from neighbouring frames comes in
  phase 2.
- Processing runs on the CPU (OpenCV is multi-threaded). An 8000×5400 16-bit scan aligns in about 5 s and
  renders in about 2 s. GPU acceleration is planned only where it clearly helps (RIFE interpolation).
- JPEG XL import needs the optional `pillow-jxl-plugin` package.

## Tests

```bash
python -m pytest -q tests      # or run_tests.bat
```

The tests cover the following:
- 16-bit round trips, EXIF orientation and Unicode paths.
- Split and gutter detection.
- Recovery of known transforms for all five methods.
- Robustness to a large moving subject.
- Limits and strength.
- Sequential chaining.
- Crop coverage.
- Exact animation timing in MP4/GIF/WebP.
- Project save/load.

## Troubleshooting

- **Alignment looks wrong.** Check the match confidence on the left, then try these in order:
  1. Draw an anchor region.
  2. Switch to *Similarity* or *Translation*.
  3. Raise *Features*.
  4. Correct the frame by hand.
- **Black/empty corners.** Use *Automatic minimum crop* with *Extra crop* at 0 or above, or lower the
  alignment limits or strength.
- **Export format greyed out.** Your FFmpeg lacks that encoder. Hover over the item to see which one.
- **App doesn't start.** Run `.venv\Scripts\python main.py` from a terminal to see the error.

## Roadmap

- **Phase 2:** reconstruct missing edges from neighbouring frames, with confidence masks and inpainting.
- **Phase 3:** optical-flow and RIFE interpolation, and better perspective handling.
- **Phase 4:** animated JPEG XL.
- **Phase 5:** batch processing and a Windows installer.
