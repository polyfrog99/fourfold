# Fourfold user guide

Fourfold turns the four exposures of an ActionSampler (or any four-lens camera) into a smooth, stable
animation. This guide walks through the workflow, then explains what each group of settings does and how
to get the best balance between **stability** and **keeping as much of the picture as possible**.

- [Quick start](#quick-start)
- [1. Import and split](#1-import-and-split)
- [2. Alignment](#2-alignment)
- [3. Crop and canvas](#3-crop-and-canvas)
- [4. Reconstruction (fill missing edges)](#4-reconstruction-fill-missing-edges)
- [5. Interpolation (in-between frames)](#5-interpolation-in-between-frames)
- [6. Playback](#6-playback)
- [7. Export](#7-export)
- [Recipes](#recipes)
- [Troubleshooting](#troubleshooting)
- [Shortcuts](#shortcuts)

---

## Quick start

1. **File ▸ Open scan…** and pick a scan of the whole 2×2 negative, or **Open 4 frames…** for four
   separate images. You can also drag files onto the window.
2. Check the split lines on the **Split** tab. They are found automatically.
3. The frames are aligned automatically. Check the **Align** tab if you like.
4. Press play on the **Preview** tab.
5. **Export…** (Ctrl+E).

The defaults are a good starting point for most scans:
- The reference is the *average of all frames*.
- *Chain neighbouring frames* is on.
- The method is *Similarity*.
- *Fill missing edges* is on, and the automatic crop keeps everything at least two frames can see.

---

## 1. Import and split

ActionSampler negatives hold four exposures in a 2×2 grid, fired in the order **top-left → bottom-left →
bottom-right → top-right**. Fourfold uses that order by default.

| Setting | What it does |
|---|---|
| Vertical / Horizontal split | Where the frames meet, as a percentage of the scan. *Auto-detect split* finds the gaps between frames. |
| Gap (left/right, top/bottom) | Width of the unexposed strip between frames. It is removed from both sides. |
| Outer border | Trims the scan's outer edge, such as the film rebate or scanner edge. |
| Frame order | Drag the thumbnails on the left to reorder. *Reverse* and *Default order* are below them. |
| Use this frame | Untick a thumbnail's box to leave that frame out, for example a blank or double exposure from a stuck shutter. Alignment, crop, fill, interpolation, playback and export then work with the remaining frames. At least two must stay in use. |

You can drag the split lines directly on the Split tab.

---

## 2. Alignment

The four lenses sit a few millimetres apart and fire at slightly different moments, so the frames don't line
up exactly. Alignment finds a transform for each frame that makes the **static background** line up, which
is what makes the result look stable rather than wobbly.

### How it works (short version)
1. Distinctive points (features) are found in each frame and matched between frames.
2. A robust fit picks the transform that explains matches spread **across the whole frame, weighted towards
   the edges**. A moving subject in the middle usually has the most features, but it isn't what you want to
   hold still.
3. *Refine with ECC* then polishes the result to sub-pixel accuracy, ignoring areas that changed between
   frames.
4. Limits and *Strength* are applied.

### Method: which kinds of difference to correct

| Method | Corrects | Use when |
|---|---|---|
| Translation | Shift only | The frames only differ by position. This is the most robust, but leaves any rotation. |
| Euclidean | Shift + rotation | The camera was held slightly tilted between exposures. |
| **Similarity** (default) | Shift + rotation + scale | Almost always the best choice for ActionSampler scans. |
| Affine | Also shear | Rarely needed. It can correct uneven scanning or lens differences. |
| Homography | Full perspective | The lenses see the scene from noticeably different angles, such as a flat wall or a close-up. It is fitted as a similarity first, so it can't tilt the picture to fit a few stray matches. |

More freedom isn't automatically better. Each extra degree of freedom can also "correct" things that aren't
camera motion. Start with Similarity and only move up if the Align tab still shows a mismatch.

### Reference: which frame stays still
- **Average of all frames** (default). Every frame is moved part of the way, so no single frame needs a big
  correction. This keeps the most picture after cropping, because the largest correction is roughly halved.
- **Frame 1–4.** That frame stays untouched and the others are moved to match it. Use this if one frame is
  clearly the "hero" shot and you want it unchanged.

### Strategy
- **Chain neighbouring frames** (default). Each frame is matched to the one before it, then the transforms
  are chained. Neighbouring exposures look most alike, so matching is most reliable, especially when
  something moves a lot.
- **Each frame to the reference.** Each frame is matched directly to the reference. Small errors can't
  accumulate along the chain, and on some scans this gives a slightly smaller correction and so a slightly
  bigger crop. Try both if one looks better on your scans.

### Strength: stability vs. keeping the picture
*Strength* scales the correction from 0% (no alignment) to 100% (fully aligned).

Every correction pushes part of the frame outside the common area, so it costs picture after cropping. At
90%, the background moves by only 10% of the original wobble, which is often invisible, and you keep
noticeably more of the frame. Use it as your stability vs. picture slider:
- **100%**: rock-steady background, tightest crop.
- **80–90%**: a hint of the original handheld feel, more picture.
- **Below 70%**: noticeably wobbly, but it can suit some shots.

### Match exposure & colour
This corrects small brightness and colour differences between the four lenses, which reduces flicker. It is
measured on the area all frames share.

### Advanced alignment

| Setting | What it does |
|---|---|
| Max shift / rotation / scale / perspective | Hard limits. A correction larger than this is clamped. It protects against a bad match on a difficult frame. |
| Features | How many points to look for. Raise it for low-detail scenes such as sky, sand or snow. |
| Match sensitivity | How strict feature matching is. Lower is stricter, with fewer but more reliable matches. |
| Refine with ECC | Sub-pixel polishing. Leave it on unless a frame is very different (motion blur, a flash). |
| Ignore moving subjects | Masks out areas that changed between frames, so they don't pull the alignment. |
| Analysis size | Alignment runs on a downscaled copy for speed. The result is then applied at full resolution. Raise it for very fine detail. |

### Anchor region
On the **Align** tab you can draw a rectangle to tell Fourfold what to hold still. By default that's the
background. Draw it around the subject instead to make the subject stable and let the background move.

Because of parallax (the lenses are apart), near and far things can't both be perfectly still with a single
transform. The anchor chooses which one is.

### Manual adjustment
Select a frame and nudge *Move X/Y*, *Rotate* and *Scale*. You can also drag on the Align tab: drag to
move, Shift-drag to rotate, Ctrl-drag to scale. Manual changes are added on top of the automatic alignment
and saved with the project.

### Checking alignment (Align tab views)
- **Overlay**: two frames blended. Sharp edges mean good alignment; doubled edges mean a mismatch.
- **Difference**: aligned areas go dark. Bright outlines show what moved.
- **Flicker**: alternates two frames rapidly. A stable background is what you want to see.
- **Side by side**: compares two frames next to each other.
- **Features**: shows the matched points.
- **Crop outline**: shows where the final crop falls.

The match confidence for each frame is shown on the left.

---

## 3. Crop and canvas

After alignment the frames no longer cover exactly the same area, because their edges move. The crop decides
what to do about that.

| Mode | What you get |
|---|---|
| **Automatic minimum crop** (default) | The largest rectangle of the chosen aspect ratio that contains real picture in every frame, or in enough frames when reconstruction is on. |
| Manual crop | Drag the rectangle yourself on the Align tab. *Start from automatic crop* helps. |
| Fixed output size | An exact pixel size, positioned with *Position X/Y*. |
| Keep everything | No crop. Areas a frame doesn't cover are transparent, or the *Empty areas* colour. |

- **Aspect ratio**: free, the original frame's ratio, or common ratios (1:1, 4:5, 16:9…).
- **Extra crop**: crop a little further (positive) or keep a little more (negative) than the automatic
  rectangle. Negative values show some empty edge in some frames unless reconstruction fills it.
- **Empty areas**: the colour used where there's no picture: black, white, grey or transparent.
  Transparent works with WebP, JPEG XL, PNG and TIFF.
- **Resampling**: Lanczos is the sharpest. Bilinear is the softest, but has no ringing on hard edges.

### Getting the best balance: crop vs. stability
The crop is driven by the **largest correction** among the frames. In order of impact:
1. **Average reference.** This roughly halves the largest correction. It's on by default.
2. **Reconstruction**, with *Keep area seen by: at least 2 frames*. Edges that only one frame lacks are
   filled from the others, so the crop no longer has to cut them off. This typically keeps 10–20% more area.
3. **Strength at 85–95%.** This shrinks the correction itself, trading a little wobble for more picture.
4. **A simpler method.** Translation or Similarity instead of Homography means less unnecessary correction.
5. **Limits.** These cap an unusually large correction on one bad frame.

On the sample scan used during development, the result kept about 77% of the frame with no alignment at
all. The default settings keep about 88–92% while fully stabilised.

---

## 4. Reconstruction (fill missing edges)

When the automatic crop keeps area that not every frame can see, Fourfold fills the missing pixels from the
neighbouring frames. Those frames saw that part of the scene, already aligned.

- **Keep area seen by** sets how much the automatic crop keeps:

  | Option | Effect |
  |---|---|
  | All 4 frames | No filling needed. This is the classic tight crop. |
  | At least 3 frames | A little filling. |
  | **At least 2 frames** (recommended) | A good balance. |
  | Any frame | Maximum picture, with the most filling and the most inpainting. |

- **Take pixels from**: *Best matching neighbour* (default), *Nearest in time*, the previous or next frame,
  or one specific frame.
- **Confidence** is the ghost guard. Pixels are only borrowed where the frames agree that the scene there
  is static. Where something moved, such as a person or a waving arm, nothing is copied, so you don't get
  doubled limbs. Raise it if you see ghosts; lower it if too little gets filled.
- **Max fill distance**: how far in from the frame edge filling may reach.

### Advanced reconstruction

| Setting | What it does |
|---|---|
| Seam blending | Feathers the join between a frame and the borrowed pixels. |
| Match brightness/colour | Adjusts borrowed pixels to the frame's exposure, so the seam doesn't show. |
| Inpaint small remaining gaps | Narrow slivers that no frame could fill are painted in from their surroundings, with matching film grain. Wide areas are never invented: they're left as the *Unfilled areas* colour. |
| Unfilled areas | The same setting as *Crop ▸ Empty areas*: black, white, grey or transparent. |

### Fill map and mask brush (Preview tab)
- **Show fill map** colours borrowed pixels **green**, inpainted pixels **yellow** and empty pixels
  **red**. While it's ticked, exports carry the same colours, which can be a nice look in its own right. The
  same switch is in the Export section.
- **Mask brush** paints per frame:
  - *Block filling* protects an area, for example a subject near the edge.
  - *Allow filling* forces filling where the ghost guard was too cautious.
  - *Erase* removes painted strokes.

  Masks are saved with the project.

---

## 5. Interpolation (in-between frames)

ActionSampler frames are far apart in time, so the animation is naturally jerky. That's part of its charm.
Interpolation adds generated frames between the real ones for a smoother look. It is optional.

- **Frame count**: 2× (one new frame per gap), 3× or 4×. The loop length stays the same, because the real
  frames' time is shared with the generated ones.
- **Engine**:
  - *Optical flow* is built in and fast. It is good for small and medium motion.
  - *RIFE* is a neural network and better on large or complex motion. It is a one-time download (about
    430 MB, of which about 25 MB is kept) and uses the graphics card through Vulkan, or the CPU.
- **Unclear motion**: what happens where motion can't be followed. *Cross-fade* blends the two real frames
  there; *Hold* shows the nearest real frame. A soft blend is better than a smeared, invented limb.
- **Max motion**: movement larger than this, as a percentage of the frame's long side, isn't interpolated
  but falls back as above.
- **Strictness**: higher falls back sooner, with fewer warping artefacts and less smoothing.
- **In-between time**: how much of each gap the generated frames get. At 100% the time is split evenly. At
  30–50% the real exposures stay on screen most of the time and the in-betweens only flash briefly to
  soften the jump: a subtler effect than plain 2×. Generated frames never go below 20 ms, because GIF
  players slow down shorter frames.
- Tick **Interpolated** under the preview to compare with the plain four frames.

---

## 6. Playback

- **Frame duration**: time per frame. 100–200 ms is typical for the ActionSampler look.
- **Mode**:
  - *Forward loop*: 1-2-3-4-1…
  - *Reverse loop*: 4-3-2-1-4…
  - *Ping-pong (boomerang)*: 1-2-3-4-3-2-1…
- **Per-frame hold**: extra time on individual frames, for example a pause on the last one.

---

## 7. Export

Exports always render from the full-resolution originals, never from the preview.

| Format | Best for |
|---|---|
| MP4 H.264 | Sharing anywhere. CRF 12–18 keeps film grain. |
| MP4 H.265 | Smaller files at the same quality. |
| GIF | Maximum compatibility. Limited to 256 colours, so dithering keeps gradients smooth. |
| Animated WebP | Web use: full colour, transparency, small files. |
| Animated JPEG XL | Best quality per byte, with transparency. Needs a one-time encoder download (about 50 MB). Not every browser plays it yet. |
| Lossless master (FFV1/MKV) | Editing later. 16-bit if your scan is 16-bit. |
| Individual frames | PNG/TIFF (16-bit, lossless), JPEG, or JPEG XL (16-bit). Tick *Frame export includes generated frames* to also write the in-betweens as an image sequence. |

- **Max width** downsizes on export, for example 1080 px for social media.
- **Loops** sets how many times a GIF, WebP or JPEG XL plays (0 = forever).
- **Repeat cycle**: videos don't loop on their own in most players, so the cycle is repeated inside the
  file.
- **Export several formats…** (Ctrl+Shift+E) renders once and writes every format you tick into one folder.

---

## Recipes

**Classic ActionSampler GIF.** Use the defaults with Ping-pong at 150 ms, then export as GIF with Max width
800.

**Maximum picture.** Set *Keep area seen by* to *Any frame*, *Strength* to 90% and *Unfilled areas* to
white. That gives a "polaroid" feel where the frames don't reach.

**Subject locked, world moving.** On the Align tab, draw an anchor around the subject and set the method to
*Similarity*.

**Smooth motion.** Use 3× interpolation with the *RIFE* engine, set *Unclear motion* to *Cross-fade*, and
export as MP4.

**Archival master.** Export as FFV1/MKV plus 16-bit TIFF frames. Save the project too (Ctrl+S), so you can
re-export later with different settings.

---

## Troubleshooting

| Problem | Try |
|---|---|
| Background wobbles | Look at the Align tab in *Difference* view. Draw an anchor on the background, raise *Features*, or switch between the strategies. |
| One frame is badly off | Check its match confidence. Fix it with *Manual adjustment*, or lower the limits so a bad match is clamped. |
| Ghosted or doubled subject at the edges | Raise *Confidence*, or paint *Block filling* over the subject. |
| Too much black or white edge | Lower *Extra crop* to 0, use *At least 2 frames*, or lower *Strength* a little. |
| Interpolated frames look smeared | Raise *Strictness*, lower *Max motion*, or try the *RIFE* engine. |
| Export format greyed out | That encoder is missing from FFmpeg. Hover over the format to see why. |
| Something crashed | Details are in `%USERPROFILE%\.fourframes\error.log`. Please include it when reporting an issue. |

---

## Shortcuts

| Keys | Action |
|---|---|
| Ctrl+O / Ctrl+Shift+O | Open scan / Open 4 frames |
| Ctrl+S / Ctrl+Shift+S | Save project / Save as |
| Ctrl+Z / Ctrl+Y | Undo / Redo |
| Ctrl+E | Export |
| Ctrl+Shift+E | Export several formats |
| Space | Play / pause the preview |
| ← / → | Previous / next frame (Preview tab) |
| 1–4 | Select a frame |
| Arrows, [ ] | Nudge or rotate the selected frame (Align tab; Shift = bigger steps) |

*Help ▸ Keyboard shortcuts* in the app lists them all.
