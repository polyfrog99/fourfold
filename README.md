<p align="center"><img src="assets/logo.png" width="128" alt="Fourfold logo"></p>

<h1 align="center">Fourfold</h1>

<p align="center">Turn four-lens ActionSampler photographs into stable, high-quality animations.</p>

Fourfold finds the split lines in a 2×2 scan and aligns the four exposures on the static background. It
rebuilds missing edges from the neighbouring frames, so you keep more of the photograph, and can add smooth
in-between frames. It exports MP4, GIF, WebP, JPEG XL or lossless masters. Everything runs locally and
nothing is uploaded.

It was inspired by [4frames](https://github.com/strathausen/4frames) and is a fresh, much more capable
desktop app built around the same idea.

**[Download the Windows installer](../../releases/latest)** · **[User guide](docs/GUIDE.md)**

## Features

- **Import**: a 2×2 scan with automatic split and gutter detection, or four separate frames. 8/16-bit JPEG,
  TIFF, PNG and JPEG XL. Untick a frame to leave it out, for example after a stuck shutter.
- **Alignment**: translation, Euclidean, similarity, affine or homography. Robust to moving subjects, with
  sub-pixel refinement, an average or chosen reference, limits, a *Strength* control, an anchor region and
  manual adjustment.
- **Crop & canvas**: automatic largest stable crop, manual, fixed size or keep everything, with an aspect
  ratio and background colour.
- **Reconstruction**: missing edges are filled from the other frames, with a ghost guard, inpainting of
  small gaps, a fill map and a mask brush.
- **Interpolation**: 2×/3×/4× in-between frames by optical flow or RIFE, with a safeguard for motion too
  large to follow.
- **Export**: MP4 H.264/H.265, GIF, animated WebP, animated JPEG XL, FFV1 lossless, and 16-bit frames.
  Several formats can be written in one go.
- **Workflow**: projects, presets, undo/redo and drag & drop.

## Install

### Windows installer (recommended)
Download `Fourfold-Setup-<version>.exe` from the [latest release](../../releases/latest) and run it.
No Python is needed, and it installs for your user account without admin rights. It adds a Start-menu
entry, an optional desktop icon, and can open `.ffproj` project files.

Windows may show a SmartScreen warning because the installer isn't code-signed. Choose *More info ▸ Run
anyway*.

### From source (Windows 10/11)

1. Install **Python 3.10 or newer** from <https://www.python.org/downloads/> and tick *Add python.exe to PATH*.
   Python 3.12 is recommended.
2. Double-click **`install.bat`**. It creates a private environment in `.venv` and installs the dependencies.
   You only need to do this once.
3. Double-click **`run.bat`** to start the app.

FFmpeg is included through the `imageio-ffmpeg` package. If H.265 shows as *unavailable* in the export
list, install the full FFmpeg (`winget install Gyan.FFmpeg`) and restart the app. A system FFmpeg is
always preferred when one exists.

Other platforms:

```bash
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                # optionally: python main.py scan.jpg  |  4 files  |  project.ffproj
```

### Building the installer yourself
Run `build_installer.bat`. It needs `install.bat` to have been run first, and
[Inno Setup 6](https://jrsoftware.org/isdl.php). It builds the app with PyInstaller, runs a headless
self-test of the frozen app, and writes `dist\Fourfold-Setup-<version>.exe`.

GitHub Actions does the same on every push; the installer is kept as a build artifact. To publish a
release, use *Releases ▸ Draft a new release* on GitHub with a tag such as `v1.0.0` (it must match
`__version__` in `fourframes/__init__.py`); the installer is built and attached to the release automatically.

## Using it

The [user guide](docs/GUIDE.md) explains every setting, with recipes and troubleshooting. In short:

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
   - *Reference ▸ Average of all frames* keeps every frame's correction as small as possible, which usually
     gives the largest stable crop.
4. **Crop & canvas**: pick how much of the photo to keep.
   - *Automatic minimum crop* gives the largest rectangle that every frame fully covers (stable edges).
   - *Extra crop* can be negative to keep more, which leaves empty corners.
   - *Manual crop*, *Fixed output size* and *Keep everything* (transparent edges) give full control.
   - Lowering alignment *Strength* reduces the correction itself, so you keep more of the frame at the cost
     of some wobble.
5. **Reconstruction**: turn on *Fill missing edges from the other frames*.
   - *Keep area seen by* sets how much picture the automatic crop keeps. "At least 2 frames" is a good
     balance. Any frame that lacks pixels there gets them from a neighbour.
   - *Confidence* is the ghost guard. Borrowed pixels must show the same static scene in the frames that
     overlap. Wherever something moved, they are not copied.
   - Small leftover slivers are inpainted, with matching grain. Anything wider is left empty rather than
     invented. It is shown in the *Empty areas* colour (black by default; white, grey or transparent are
     also available, also selectable as *Unfilled areas* in the Reconstruction section).
6. **Preview** (tab 3) plays the real processed frames.
   - Tick *Original* to compare with the untouched exposures.
   - *Show fill map* tints borrowed pixels green, inpainted yellow and empty red. While it's ticked, exports
     carry the same colours, which can be a nice look in its own right. The same switch is in the Export
     section as *Colour the fill map into the export*. Generated in-between frames blend the colours of
     the two real frames they sit between.
   - The *mask brush* paints, per frame, where filling is blocked (protect a moving subject) or forced (allow
     an area the ghost guard rejected).
7. **Interpolation** (optional): turn on *Generate in-between frames* and choose 2×, 3× or 4×.
   - Each real frame keeps its place in the timing, and the generated frames share its duration, so the
     loop length doesn't change. Tick *Interpolated* in the Preview to compare with the plain four frames.
   - *Optical flow* (built in) works well for small and medium motion.
   - *RIFE* is a neural interpolator and is better on large or complex motion. *Download RIFE…* fetches
     rife-ncnn-vulkan (about 430 MB download, about 25 MB kept in `%USERPROFILE%\.fourframes\rife`). It
     uses the GPU through Vulkan and falls back to the CPU.
   - *Safeguard* decides what happens where motion can't be followed (too large, or flow that isn't
     self-consistent): *Cross-fade* blends the two real frames there, *Hold* shows the nearer real frame.
     *Max motion* and *Strictness* control how quickly that happens. ActionSampler frames are far apart in
     time, so fast-moving limbs usually fall back. That is intentional: a blend is better than a smeared,
     invented limb.
   - *Include generated frames* (Export) decides whether frame-sequence exports contain the in-betweens.
8. **Export** (Ctrl+E) always renders from the full-resolution originals.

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
| Animated JPEG XL | Much smaller than GIF/WebP at the same quality, exact per-frame timing, lossy or lossless, keeps transparency. Plays in Safari, recent Chrome/Edge (behind a flag in some versions), many image viewers and editors. |
| Frames | PNG/TIFF (lossless, 16-bit, alpha), JPEG, or JPEG XL (16-bit, lossy or lossless). |

**JPEG XL** uses the official libjxl encoder (`cjxl`). The first time you pick a JPEG XL format, *Download
JPEG XL encoder…* fetches the libjxl Windows release from GitHub (about 50 MB download; only cjxl/djxl and
the licences, about 10 MB, are kept in `%USERPROFILE%\.fourframes\jxl`). A `cjxl` on your PATH is used if
present. *JPEG XL effort* trades encoding time for file size. Animated JPEG XL is 8-bit; frames keep 16-bit.

**Export several formats…** (File menu, Ctrl+Shift+E, or the button under *Export…*) renders the frames once
and writes every ticked format into one folder. Each format uses its own settings from the Export section.
If one format fails, the others are still written and the failure is listed.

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
    reconstruction.py  # donor filling, static-scene confidence, gain maps, seams, inpainting
    animation.py   # playback sequences and timing
    export.py      # FFmpeg/Pillow encoders
    project.py     # JSON project model + processing session
  ui/              # PySide6 interface (main_window.py, widgets.py, workers.py)
tests/             # pytest suite for the processing core
```

**Reconstruction.** After alignment all frames share one canvas, so every other frame is a potential donor
for a frame's missing edge.
1. A low-resolution analysis builds, for each frame, a confidence map of "this pixel shows the static
   scene". It compares local structure and exposure-normalised colour against the median of every frame
   covering that pixel. It is extended a little around anything that moved, and carried outward to areas
   only one frame sees.
2. A smooth gain map, measured where the frames overlap, matches the donor's brightness, colour and
   vignetting to the target, so seams don't show.
3. Donors are chosen per pixel: best match, nearest in time, previous, next or a fixed frame. They only
   count above the confidence threshold and within the maximum fill distance. Painted masks override this.
4. Donor pixels are composited at full resolution with a feathered seam.
5. OpenCV inpainting (Telea or Navier-Stokes) fills slivers up to the maximum inpaint width. Matched
   luminance grain is added back.
6. Everything else stays transparent, or gets the "Empty areas" colour in formats without transparency.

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

## Limitations

- **Parallax.** The four lenses sit a few centimetres apart, so near and far objects shift by different
  amounts between frames. One global transform can make the background *or* a near subject perfectly
  still, not both. Alignment favours the background by default; use the anchor region to choose something
  else.
- *Homography* and *Affine* are first fitted as a similarity, then refined only on matches that agree with
  it, which stops them tilting the image to fit a few stray matches. *Similarity* is still the most robust
  default; use homography for real perspective differences between lenses.
- **Interpolation can't see behind things.** Areas revealed or hidden between two exposures are guessed.
  Large motion falls back to a cross-fade or hold (see *Safeguard*).
- **RIFE was not tested on Windows during development** (the sandbox couldn't run the downloaded binary).
  If *Download RIFE* or RIFE interpolation fails, the error is in `%USERPROFILE%\.fourframes\error.log`.
- **Reconstruction works best on static backgrounds.** Areas that only one frame sees can't be
  cross-checked, so their confidence is borrowed from the nearest place that can be checked. If a moving
  subject reaches the frame edge there, check the fill map and paint a block mask.
- **Parallax limits reconstruction too.** Near objects sit in slightly different places in each frame, so
  borrowed foreground pixels may not line up perfectly. The ghost guard usually rejects them, and they are
  inpainted or left empty instead.
- **Inpainting is only for slivers.** It smooths texture, so it is limited to narrow gaps. It is never used
  to invent large areas.
- **Memory.** Reconstruction at full resolution of a 43 MP 16-bit scan peaks at about 2.7 GB of RAM and
  takes around 10 s.
- Processing runs on the CPU (OpenCV is multi-threaded). An 8000×5400 16-bit scan aligns in about 5 s and
  renders in about 2 s. GPU acceleration is planned only where it clearly helps (RIFE interpolation).
- JPEG XL *import* needs the optional `pillow-jxl-plugin` package (export uses cjxl, see above).
- The JPEG XL encoder download was tested with libjxl's own tools on Linux; the Windows build is the
  same official release but wasn't run during development.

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
- Reconstruction: exact background fill, no ghosting of a moving subject, masks, and wider crops.
- Interpolation: timeline expansion, static scenes, motion landing between frames, and the large-motion
  fallback.
- Fill-map colours in exports, including interpolated frames.
- Exact animation timing in MP4/GIF/WebP/JPEG XL, 16-bit JPEG XL frames, and multi-format export.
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

- Batch processing: a folder of scans with one preset.
- Code signing for the installer.

## Licence

Fourfold is released under the [MIT licence](LICENSE). The Windows installer bundles third-party
components under their own licences (Qt/PySide6 LGPLv3, FFmpeg GPL, OpenCV Apache-2.0 and others); see
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
