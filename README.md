# Edge-Aware Interactive Photograph-to-Painting Simulator

Turns an uploaded photograph into a simulated painting made of thousands of rendered brush strokes, in
**Impressionist**, **Oil Painting** and **Watercolor** styles. Everything is classical computer vision
on the CPU (OpenCV, NumPy, scikit-learn, scikit-image). There are no pretrained models, no GPU and no
cloud services.

**Version 3 changes:**
- improved watercolor and oil rendering;
- a simplified, beginner-friendly dashboard with quality presets (Fast / Balanced / High Quality);
- plain-language metrics with a quality checklist;
- a reproducible example set.

The Impressionist style, uploads, the before/after slider, PNG download, metrics and the API are
unchanged (see [Version 3: what changed and what was tested](#version-3-what-changed-and-what-was-tested)).

## Quick start (Windows PowerShell)

```powershell
cd C:\Users\saatv\OneDrive\Desktop\photograph-to-painting
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**. One command serves both the app and its API. Stop it with `Ctrl+C`.
Requires Python 3.11 (tested with 3.11.9). If `.venv` already exists, only the last two commands are
needed.

## How to use it

1. **Upload**: drag a JPG/PNG onto the upload area, or click *browse* (30 MB maximum). Damaged files, other formats and renamed files are rejected with a message. Very large photos (tested: 6000×4000) are accepted and scaled down automatically.
2. **Check what the painter sees**: the prepared photo, the detected edges and the colour groups.
3. **Pick a quality preset**, a **painting style**, and adjust the main settings if you like.
4. Click **Generate painting**. The progress bar shows the real stage (painting layer, refinement pass).
5. Drag the **before/after slider**, read the results, tick the **quality checklist**, and click **Download PNG**. The download is exactly the painting on screen.
6. When you change any setting, a *"Settings changed"* badge appears until you regenerate.

### Quality presets

Measured on the development laptop (i5-1335U, 16 GB, no GPU) for an 800×533 landscape and an 800×800
portrait, all three styles. Your times will vary with the photo and the machine's load.

| Preset | Painted at | Detail | Brush amount | Refinement | Typical time |
|---|---|---|---|---|---|
| **Fast** | 640 px | 0.4 | 0.8 | off | about 3–6 s |
| **Balanced** (default) | 800 px | 0.6 | 1.0 | 100 passes | about 8–17 s |
| **High Quality** | 1024 px | 0.8 | 1.2 | 300 passes | about 40–55 s (the app shows a warning) |

Presets only change speed and quality settings. Your style, texture and edge choices are kept. Moving
one of the preset's sliders switches the label to *Custom*.

### Main settings

| Control | What it does | Range (default) |
|---|---|---|
| **Painting style** | Impressionist, Oil Painting or Watercolor | (Impressionist) |
| **Detail** | How much small detail is kept. Higher keeps eyes, hair, branches and lettering sharper but adds strokes and time | 0–1 (0.6) |
| **Brush amount** | How many strokes are laid down. Lower lets the background show between strokes | 0.5–2 (1.0) |
| **Brush size** | Overall brush size. Larger gives a bolder, looser look | 0.5–2.5 (1.0) |
| **Paint texture** | Depends on the style (see below) | 0–1 (0.5) |
| **Keep edges sharp** | How strictly strokes stop at object outlines. Lower lets paint flow across edges | 0–1 (0.7) |
| **Delicate outlines** | Watercolor only: thin, colour-matched lines along long, major edges | on/off (off) |

What **Paint texture** does in each style:
- **Impressionist**: canvas grain and a light raised-paint effect.
- **Oil Painting**: brush-hair grooves, raised impasto ridges, and how much each stroke's colour shifts along its length.
- **Watercolor**: paper grain, pigment settling in the paper's dips, and the slightly darker dried edge of each wash.

### Advanced settings (collapsed by default)

| Control | What it does | Range (default) |
|---|---|---|
| **Edge detail** | How many outlines are detected (see the Edges preview). Higher also finds faint edges | 0–1 (0.5) |
| **Use a limited colour palette** + **Colour variety** | Paint only with *N* colours picked by K-means. Colour variety (*N*) changes the painting **only when the palette is on** | 2–24 (8), palette off |
| **Quality refinement** | Fine-tuning passes that nudge single strokes closer to the photo. Subtle: 300 passes changed the average pixel by under 0.5 brightness levels in tests | 0–600 (100) |
| **Image quality** | Size the photo is painted at (longest side). Time grows roughly with pixel count | 256–1280 px (800) |
| **Stroke variation** | Randomness of stroke position, direction, length and colour | 0–1 (0.3) |
| **Reduce image noise** | Edge-preserving smoothing before painting | on/off (on) |
| **Repeatable result** + seed | Same seed and settings always give the same painting | on, seed 42 |

**Removed controls.** I measured each control by rendering a landscape and a portrait at its two
extremes and computing the mean per-pixel change. For comparison, merely changing the random seed moves
pixels by 5.7–7.9 levels on average.
- *Optimizer effort* (candidates per pass, 2 vs 8) changed the output by 0.06–0.16 levels, and *Edge priority* (the objective's edge weight, 0 vs 5) by 0.08–0.22 levels. Both are invisible, so they were removed from the UI.
- *Max strokes* is now set by the preset.

The API still accepts all three (`opt_candidates`, `edge_weight`, `max_strokes`) for compatibility.

### Recommended settings

- **Portraits**: Balanced; Detail 0.7–0.8; Keep edges sharp 0.7–0.9. Oil or Watercolor keep faces most natural. Impressionist is deliberately looser.
- **Landscapes and buildings**: Balanced; Detail 0.6; Brush size 1.0–1.3 for bolder skies; Keep edges sharp 0.8 for crisp rooflines.
- **Textured close-ups (fur, flowers, foliage)**: Oil with Detail 0.7. For Watercolor, lower Paint texture to about 0.3 if the washes look speckled.
- **Night or very dark photos in Watercolor**: Paint texture 0.2–0.3 (see limitations).
- **Quick experiments**: Fast, then switch to Balanced or High Quality for the final painting.

## Algorithms shown in the dashboard

The dashboard puts each algorithm's technical name in amber brackets next to the matching section or
control, with an ⓘ tooltip that explains it. A collapsible **Algorithms used** panel below the
previews lists all six and shows:
- a status from your current settings: **Active** (runs), **Optional** (implemented but off, or not used by the selected style) or **Not implemented** (none are);
- **Last painting**: whether it actually ran, as reported by the backend (`result.algorithms` in the job response).

| Algorithm | Where it is implemented | Where you see it in the dashboard | When it runs |
|---|---|---|---|
| **Canny Edge Detection** | `modules/edge_detection.py` → `canny_edges` (5×5 Gaussian blur + `cv2.Canny`, L2 gradient) | *Edges* preview; drives *Keep edges sharp* | Always |
| **K-means Clustering** | `modules/color_segmentation.py` → `kmeans_quantize` (scikit-learn `KMeans`) | *Colours* preview and palette strip; *Colour variety* (K) | Always for the preview; chooses paint colours only when *Use a limited colour palette* is on |
| **Preprocessing / Bilateral Filtering** | `modules/preprocessing.py` → `preprocess`, `bilateral_filter` (`cv2.bilateralFilter`) | *Prepared photo* preview. "Bilateral Filtering" is shown only when the backend reports it was applied | Resizing always; bilateral only when *Reduce image noise* is on |
| **Multi-scale Brush Stroke Rendering** | `modules/painting.py` → `layer_plan`, `paint`, `render_stroke` | All three style cards; *Layers & timing* table | Every style |
| **Oil-Paint Texture Simulation** | `modules/painting.py` → `render_height_map` + relief in `finish_painting` | *Oil Painting* style card; *Paint texture* | Oil Painting when Paint texture > 0 (Impressionist also gets a mild relief) |
| **Watercolor Wash Simulation** | `modules/painting.py` → watercolor `StyleSpec` (edge-preserving reference, translucent soft strokes, wet edges) + paper/granulation in `finish_painting` | *Watercolor* style card | Watercolor style only |
| **Greedy Optimization** | `modules/optimization.py` → `optimize_strokes` | *Quality refinement* card [Greedy Optimization Algorithm]; *Quality refinement* control [Greedy Optimization · Iteration Budget] | Only when Quality refinement > 0 |

Labels on the main controls, and what each maps to in the code:

| Control | Label | Code it controls |
|---|---|---|
| Detail | [Fine-detail Preservation] | `PaintingParams.detail`: adds a finer brush layer and lowers the error threshold for small strokes |
| Brush amount | [Stroke Density] | `density`: spacing of the stroke seed grid |
| Brush size | [Stroke Scale] | `stroke_scale`: multiplies all brush widths |
| Paint texture | [Paint Texture Simulation] | `texture`: relief and grooves (oil), granulation, paper and wet edges (watercolor) |
| Keep edges sharp | [Edge-guided Stroke Placement] | `edge_awareness`: Canny edge stops, thinner strokes near edges, more strokes along edges, overhang limit |

The Sobel structure tensor that orients strokes along edges is part of Multi-scale Brush Stroke
Rendering (`compute_orientation_field`); it has no separate label.

## Understanding the results

| Number | In plain words | Better = |
|---|---|---|
| **Brush strokes** | How many strokes were actually painted | (information) |
| **Generation time** | Measured on your computer | lower |
| **Edges kept (Edge F1)** | 0–1: how many of the photo's outlines reappear in the painting, and how few new ones were invented. Canny 50/150 on both images, 2-pixel tolerance | closer to the photo |
| **Structure match (SSIM)** | 0–1: similarity of shapes and shading | closer to the photo |
| **Pixel difference (MSE)** | Average squared colour difference (0–255 scale) | lower = closer to the photo |
| **Signal-to-noise (PSNR)** | The same information as MSE, on a decibel scale | higher = closer to the photo |

**Photographic similarity is not artistic quality.** A painting is *supposed* to differ from the photo.
A lower SSIM or higher MSE does **not** mean a worse painting, and a perfect score would just be the
photo. Use the numbers to compare settings on the same image, and judge the look with your eyes.

The **quality checklist** in the app is a self-assessment; nothing is scored automatically:
- Important details remain recognisable.
- Edges are reasonably preserved (the measured Edge F1 is shown next to it).
- Colours look natural.
- Brushwork is visible and suits the style.
- No excessive blur, artefacts or unnatural outlines.
- Generation time is reasonable (the measured time is shown).

## Version 3: what changed and what was tested

### Watercolor
- **Two-stage painting.** Broad translucent washes come from an edge-preserving smoothed photo. A final small-brush *detail layer* is then painted "wet-on-dry" from the unsmoothed photo, with crisper and more opaque strokes. Eyes, lettering and window frames come back without making the washes busy.
- **Dried-edge pooling inside each wash.** Each soft stroke gets a little extra pigment where it fades out, instead of dark lines drawn along image contours.
- **One shared paper texture.** A single paper height field drives both granulation (pigment settles in the paper's dips) and the paper's tooth, so they agree. Strength follows *Paint texture*.
- **Edge awareness.**
  - Washes stop at Canny edges.
  - Wide strokes cannot overhang an edge: a stroke may be at most 2·*d*+1 px wide, where *d* is its closest distance to an edge.
  - K-means borders are never outlined.
- **Delicate outlines** (off by default): thin, colour-matched lines along connected Canny edges at least 3.5% of the image size long. Short and noisy edges are skipped.

### Oil Painting
- **Elongated, directional strokes.** Strokes must run at least 1.8 brush widths before a colour change may stop them; edges and the image border still stop them at once. This replaced the round, blob-like dabs seen on fur.
- **Detail placement by structure.** Fine strokes go where a *detail map* says there is structure. The map combines edge proximity with texture energy measured at each brush's own scale, so fur, hair and foliage get fine strokes while blurred noise does not.
- **Two-tone "loaded brush" strokes** (coarse and medium layers). Each end of a stroke leans toward the photo's colour under it. This removes flat, polygon-like patches.
- **Gentle vibrance** in the finish: muted colours gain saturation, vivid ones barely change, and nothing clips.
- **Subtler impasto.** The relief is weaker (clipped at ±32 levels, previously ±45) and still comes from the stroke height map with bristle grooves.
- **No crossing at boundaries**, using the same width cap as watercolor.

### Impressionist
Kept as it was. It only shares the edge-overhang width cap and the detail map. On the portrait,
back-to-back, it ran in 10.7 s (old 11.5 s), with MSE 157.7 → 153.8, SSIM 0.658 → 0.665 and Edge F1
0.84 → 0.82.

### Performance
- Compositing now uses OpenCV's `cv2.blendLinear`, about 1.6× faster per stroke than the previous NumPy code.
- Back-to-back on a 640 px portrait (strokes, refinement and finish, average of two runs): **Oil 14.6 s vs 10.1 s before** (about 1.45× slower), **Watercolor 12.5 s vs 12.8 s**, Impressionist unchanged.

### Example images (same size and settings for every style)

Generated with `scripts\make_examples.py`. Each image's longest side is 640 px; prepare settings are
the defaults (noise reduction on, edge detail 0.5, 8 colours); painting settings are each version's own
defaults; seed 42; 150 refinement passes.

| Image | Content | Source |
|---|---|---|
| portrait | Face, hair, eyes, skin, a patch with lettering | scikit-image `astronaut` (NASA, public domain) |
| landscape | Sky, grass, tree, cottage, fence | synthetic (`tests/synthetic.py`) |
| fine | Launch gantry, thin structures, night sky | scikit-image `rocket` |
| texture | Fur close-up | scikit-image `chelsea`. No flower photo ships offline with the project's dependencies, so fur stands in for the "textured subject" |

Running `.\.venv\Scripts\python.exe scripts\make_examples.py` writes
`outputs/examples/new_<image>_grid.png` (photo plus the three styles) and the individual paintings.
`outputs/` is not tracked by Git, so rerun the script to recreate them.

Results (old = the checkpoint `checkpoint-before-style-dashboard-update`; Impressionist is the
unchanged style):

| Image / style | Old SSIM / Edge F1 | New SSIM / Edge F1 | Visual comparison (my judgement from the saved images) |
|---|---|---|---|
| portrait / Oil | 0.685 / 0.855 | 0.724 / 0.842 | Less blotchy skin, clearer eyes, richer but natural colour |
| portrait / Watercolor | 0.631 / 0.699 | 0.679 / 0.783 | Much crisper face (eyes, smile) and patch; soft washes kept |
| landscape / Oil | 0.727 / 0.940 | 0.769 / 0.933 | Similar structure; strokes more elongated and directional |
| landscape / Watercolor | 0.776 / 0.919 | 0.795 / 0.908 | Washes clean, windows and fence readable; no contour lines |
| fine / Oil | 0.718 / 0.613 | 0.750 / 0.646 | Rocket clear; thin truss lines still mostly lost |
| fine / Watercolor | 0.679 / 0.301 | 0.723 / 0.484 | Rocket and towers more visible; dark sky looks mottled |
| texture / Oil | 0.637 / 0.565 | 0.697 / 0.686 | Directional fur strokes instead of round blobs; eyes sharper |
| texture / Watercolor | 0.683 / 0.000 | 0.706 / 0.690 | Old: blurred photo with no edges left. New: crisp eyes and stripes |

All outputs were inspected. They are rendered strokes with visible brushwork in each style, not a
global blur, posterisation or colour filter. Some fidelity numbers barely moved or dropped slightly
(landscape Edge F1); the visual changes are the point.

### Tests and browser verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Result on this machine: **101 passed** (about 2 minutes). New in version 3:
- two-tone strokes blend along their length;
- wet edges add pigment only at a wash's rim;
- strokes are elongated on fur-like texture;
- wide strokes never overhang an edge;
- watercolor's detail layer is crisper than its washes and comes from the photo;
- fine strokes reach low-contrast texture that has no Canny edges;
- vibrance raises muted colours without clipping;
- the same seed gives identical output for every style;
- presets are valid and Balanced equals the API defaults;
- a 12-megapixel upload is accepted and scaled down;
- the dashboard has the simplified labels and no removed controls.

pytest prints one Starlette deprecation warning (recommending `httpx2` for the test client); it is
harmless.

In the built-in browser, with the FastAPI server running, I checked:
- **Presets:** Fast and High Quality move the sliders; High Quality shows its warning; moving a slider switches to *Custom*.
- **Style-aware controls:** the texture help text changes per style, and outlines appear only for Watercolor.
- **Portrait (512×512) and landscape (960×640), uploaded through the drop zone:** each style generated successfully.
  - Portrait on Balanced: Impressionist 15.2 s (including the first-run warm-up), Oil 12.1 s, Watercolor 8.7 s.
  - Landscape (painted at 800×533): Impressionist 9.5 s, Oil 9.3 s, Watercolor 8.2 s; with outlines 8.0 s.
- **Regeneration:** changing settings showed the stale badge before regenerating.
- **Downloads:** every PNG download was byte-identical to the painting on screen.
- **Slider and checklist:** the slider moved correctly, and the checklist showed the measured Edge F1 and time.
- **Bad and large uploads:**
  - a 31 MB file was rejected before upload;
  - a corrupt JPEG was rejected by the server, and the previous image was kept;
  - a 6000×4000 JPEG was accepted and painted at 800×533.
- **Console:** no errors except the deliberate corrupt-upload 400 responses.

The Impressionist runs above happened before Impressionist was reverted to its version 2 settings.
The final version was then re-checked in the browser on the portrait: Balanced, 8.4 s, 32,747 strokes,
download identical to the painting on screen. The browser's own save-file dialog was not exercised;
the download response was fetched and compared.

## Known limitations

- Structures thinner than the finest brush (1.5 px at the working size), such as the rocket's lattice towers, are mostly lost. Raising *Image quality* helps.
- **Watercolor on very dark or night photos** looks mottled, because granulation and dried edges are strongest where there is most pigment. Lower *Paint texture*.
- The **Quality refinement** optimiser genuinely lowers its objective (it keeps an edit only when that edit lowers the photo difference), but the visible effect is small.
- **Repeatable results** hold as long as refinement finishes within its 60 s safety limit. If the computer stalls badly, refinement stops early and the result can differ. This was observed once during testing.
- Oil is about 1.45× slower than in version 2 because of the richer strokes. High Quality portraits take close to a minute.
- Strokes are polylines with round caps; there is no real bristle or paint-fluid simulation. Styles are heuristics.
- Jobs and uploads live in server memory (8 uploads, 16 jobs); restarting the server clears them. One painting is computed at a time.
- On narrow screens, the settings panel follows the image and results.
- Browser tests used one Chromium-based browser.

## Architecture

```
photograph-to-painting/
├── backend/main.py           # FastAPI: REST API, presets, serves the frontend
├── frontend/                 # index.html, styles.css, app.js (no build step)
├── modules/
│   ├── preprocessing.py      # decoding/validation, colour conversion, resize, bilateral
│   ├── edge_detection.py     # Canny, sensitivity mapping, edge proximity
│   ├── color_segmentation.py # K-means palette, label smoothing
│   ├── painting.py           # orientation field, multi-scale strokes, rendering, styles, finish
│   ├── optimization.py       # greedy stroke refinement + objective
│   ├── evaluation.py         # MSE, PSNR, SSIM, edge F1, timer
│   └── pipeline.py           # prepare() / generate(): used by the backend, scripts and tests
├── scripts/
│   ├── benchmark.py          # timings/metrics for any photo
│   └── make_examples.py      # standard example set; --modules-root compares old versions
├── tests/                    # pytest suite (synthetic + bundled images only)
└── requirements.txt
```

The browser never processes images. Previews run in Starlette's thread pool; paintings run in a
single-worker executor, so the event loop never blocks and only one painting is computed at a time.

## API

All responses are JSON unless noted; every `/api/*` response sends `Cache-Control: no-store`.

| Method & path | Purpose |
|---|---|
| `GET /api/health` | `{"status":"ok","version":…,"active_jobs":n}` |
| `GET /api/config` | Upload limit, styles, default settings, and **presets** (with measured typical times) |
| `POST /api/images` | `multipart/form-data` field `file`. Decoded and validated; returns `{image_id, filename, width, height}`. **400** empty/damaged, **413** over 30 MB, **415** not a JPG/PNG |
| `POST /api/preview` | `{image_id, max_side, bilateral, edge_sensitivity, n_clusters}`. Returns the prepared photo, edges and colour groups as PNG data URLs |
| `POST /api/jobs` | Preview fields plus painting settings. **202** `{job_id,…}`. **404** unknown image, **422** invalid field, **429** busy |
| `GET /api/jobs/{id}` | `status`, `stage`, real `progress`; when done also `result` (metrics, strokes, timings, refinement summary, layers, warnings) and image URLs |
| `GET /api/jobs/{id}/image.png` · `/download` · `/target.png` | Painting PNG · same as an attachment · the prepared photo it painted from. **409** if not finished |

Settings are validated with Pydantic. Server errors return generic messages; tracebacks and file paths
are never sent to the browser.

## Algorithms (summary)

- **Orientation**: Sobel gradients feed a smoothed structure tensor; strokes run along edges. Flat areas use a slowly varying seeded direction field.
- **Coarse-to-fine, error-driven layers** (after Hertzmann, SIGGRAPH 1998): brush widths 2×, 1× and 0.5× of a base width (about 1/110 of the image's longest side), plus a finer layer at high Detail. Later layers paint only where the canvas still differs from a blurred reference at that brush size. Fine layers are gated by the detail map.
- **Curved strokes** are traced both ways along the orientation field. A stroke stops when it enters an edge, leaves the image or reaches its maximum length. After the style's minimum length, it also stops at a large colour change or where the canvas already matches.
- **Rendering**: anti-aliased polyline coverage masks (soft, partly transparent, and with optional wet rims for watercolor), optionally two-tone, composited with `cv2.blendLinear`. Rendering is local and deterministic, which allows exact region re-rendering for refinement (tested pixel for pixel).
- **Refinement**: bounded greedy edits (colour re-fit, small shift, rotation, scaling) that are accepted only if the edge-weighted MSE strictly decreases.
- **Finish**: impasto relief from a stroke height map (oil and impressionist), canvas grain, vibrance (oil); paper, granulation and optional outlines (watercolor).

## Research inspiration, and how this differs

Inspired by **Prévost, Jacobson, Jarosz & Sorkine-Hornung, "Large-Scale Painting of Photographs by
Interactive Optimization", *Computers & Graphics* 55 (2016)**.
[Disney Research project page](https://la.disneyresearch.com/publication/large-scale-painting-of-photographs-by-interactive-optimization/) ·
[authors' page / PDF](https://cs.dartmouth.edu/wjarosz/publications/prevost16large.html).

In the paper, a person moves a tracked, computer-actuated spray can, and the system decides in real time
how much paint to release so a physical mural approaches a photograph. **This project is a software
simulation inspired by that idea, not a reproduction.** It uses virtual strokes instead of spray paint,
offline coarse-to-fine painting plus small greedy refinement instead of real-time hardware
optimisation, and simulated styles instead of a physical paint model.

## Previous versions

| Version | Where |
|---|---|
| Version 1 (Streamlit) | Git branch `main`, commit `e7f6cfc` |
| Version 2 (before these style and dashboard changes) | Git tag `checkpoint-before-style-dashboard-update` |

To run version 1:

```powershell
git switch main
.\.venv\Scripts\python.exe -m pip install streamlit matplotlib
.\.venv\Scripts\python.exe -m streamlit run app.py
```
