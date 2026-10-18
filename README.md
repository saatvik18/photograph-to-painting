# Edge-Aware Interactive Photograph-to-Painting Simulator

Turns an uploaded photograph into a simulated painting made of thousands of rendered brush strokes,
with Impressionist, oil-inspired and watercolor-inspired looks. Everything is classical computer
vision on the CPU (OpenCV, NumPy, scikit-learn, scikit-image). There are no pretrained models, no GPU
and no cloud services.

Version 2 replaces the Streamlit dashboard with a **FastAPI backend and a plain HTML/CSS/JavaScript
frontend**. It also replaces stroke generation with an **error-driven, multi-scale, curved-stroke
painter**. The previous Streamlit version is kept on the Git branch `main` (see
[Previous version](#previous-version)).

## Research inspiration, and how this differs

Inspired by **Prévost, Jacobson, Jarosz & Sorkine-Hornung, "Large-Scale Painting of Photographs by
Interactive Optimization", *Computers & Graphics* 55 (2016)**.
[Disney Research project page](https://la.disneyresearch.com/publication/large-scale-painting-of-photographs-by-interactive-optimization/) ·
[authors' page / PDF](https://cs.dartmouth.edu/wjarosz/publications/prevost16large.html)

In the paper, a person moves a tracked, computer-actuated **spray can** in front of a wall. The system
decides in real time how much paint to release so the physical mural approaches a photograph.

**This project is a software simulation inspired by that idea. It is not a reproduction:**

| Original paper | This project |
|---|---|
| Physical spray paint, tracked hardware, camera feedback | Virtual strokes on a digital canvas |
| Spray deposition model | Anti-aliased polyline strokes: opaque, or soft and translucent |
| Real-time optimisation of the paint amount while a person moves the can | Coarse-to-fine layers placed where the canvas still differs from the photo, then a bounded greedy search over single-stroke edits |
| Human decides where to paint | User changes settings and regenerates; the algorithm picks regions by error |

The layered, error-driven stroke placement follows the classic approach of **Hertzmann, "Painterly
Rendering with Curved Brush Strokes of Multiple Sizes" (SIGGRAPH 1998)**, adapted with Canny-edge
stopping, structure-gated fine layers, soft watercolor glazes and stroke-height-map relief.

## Architecture

```
photograph-to-painting/
├── backend/
│   └── main.py               # FastAPI app: REST API + serves the frontend
├── frontend/
│   ├── index.html            # single page UI
│   ├── styles.css            # dark theme, responsive
│   └── app.js                # upload, previews, jobs, comparison slider, metrics
├── modules/                  # the image-processing algorithms (unchanged location)
│   ├── preprocessing.py      # decoding/validation, colour conversion, resize, bilateral
│   ├── edge_detection.py     # Canny, sensitivity mapping, edge proximity
│   ├── color_segmentation.py # K-means palette, label smoothing
│   ├── painting.py           # orientation field, multi-scale strokes, rendering, styles
│   ├── optimization.py       # greedy stroke optimiser + objective
│   ├── evaluation.py         # MSE, PSNR, SSIM, edge F1, timer
│   └── pipeline.py           # prepare() / generate(): used by the backend, scripts and tests
├── scripts/benchmark.py      # reproducible timing/metric run on any image
├── tests/                    # pytest suite (synthetic images only) incl. API tests
├── sample_images/README.md   # no photos bundled; use your own
├── outputs/                  # benchmark --save writes here
└── requirements.txt
```

The browser never processes images. `app.js` uploads the file, asks the backend for previews, submits a
generation job, polls its real progress, and shows the PNG the backend produced. CPU work runs off the
event loop: previews in Starlette's thread pool, paintings in a **single-worker executor**, so only one
painting is computed at a time.

## Installation (Windows PowerShell)

Requires Python 3.11 (tested with 3.11.9). From the project folder:

```powershell
cd C:\Users\saatv\OneDrive\Desktop\photograph-to-painting
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you already have the `.venv` from version 1, run the same `pip install -r requirements.txt`. It
adds FastAPI, Uvicorn, python-multipart and httpx. Streamlit and Matplotlib are no longer needed; any
leftover copies in the venv are harmless.

## Run the application

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in a browser. One command starts both the API and the frontend. Stop
it with `Ctrl+C`. Interactive API docs are at http://127.0.0.1:8000/api/docs.

## How to use it

1. Drag a JPG/PNG onto the upload area, or click **browse** (30 MB maximum). The backend decodes the file to validate it. Renamed or corrupt files are rejected with a message.
2. The **Analysis** row shows the original, the preprocessed image, the Canny edge map and the K-means segmentation with its palette. It updates when you change the working size, denoising, edge sensitivity or cluster count.
3. Choose a style and adjust:
   - **Detail preservation**: adds a finer brush layer and paints more small strokes on structures.
   - **Stroke density** and **stroke size**.
   - **Texture strength**: bristle grooves and impasto relief (oil, impressionist), or pigment granulation and paper grain (watercolor).
   - **Edge awareness**: how strictly strokes stop at edges and colour changes.
   - **Colour clusters** and **edge sensitivity**.
   - **Paint with K-means palette**: off by default, so stroke colours come from the photo.
   - **Watercolor outlines**: off by default.
   - **Optimisation iteration budget**.
   - **Advanced**: working size, randomness, seed, maximum strokes, edge weight.
4. Click **Generate painting**. The progress bar shows real backend stages (painting layer and pass, optimiser iteration). The button is disabled while a job runs.
5. Drag the **before/after slider**, read the metrics, layer table and timings, and use **Download PNG**. The download is the exact PNG produced by the job shown on screen.
6. When you change a setting, a "Settings changed" badge appears until you regenerate. During regeneration the previous painting is hidden, so it cannot be mistaken for the new one.

`scripts\benchmark.py` runs all styles on any photo from the command line:

```powershell
.\.venv\Scripts\python.exe scripts\benchmark.py C:\path\to\photo.jpg --max-side 960 --save
```

## API

All responses are JSON unless noted. Every `/api/*` response sends `Cache-Control: no-store`.

| Method & path | Purpose |
|---|---|
| `GET /api/health` | `{"status":"ok","version":…,"active_jobs":n}` |
| `GET /api/config` | Upload limit, styles and default settings (the frontend uses these) |
| `POST /api/images` | `multipart/form-data` field `file`. Decodes and validates, returns `{image_id, filename, width, height}`. Errors: **400** empty/corrupt, **413** over 30 MB, **415** not a decodable JPG/PNG |
| `POST /api/preview` | JSON `{image_id, max_side, bilateral, edge_sensitivity, n_clusters}`. Returns preprocessed, edge and segmentation PNGs as data URLs, plus the palette and Canny thresholds |
| `POST /api/jobs` | JSON with the preview fields plus painting settings (see `/api/config` defaults). Returns **202** `{job_id, status:"queued", …}`. Errors: **404** unknown image, **422** invalid or out-of-range field, **429** a job is already running or queued |
| `GET /api/jobs/{id}` | `status` (`queued`/`running`/`done`/`error`), `stage`, `progress` (0–1, from real pipeline callbacks), `error`. When done also returns `result` (metrics, strokes, timings, optimiser summary, layers, warnings) and `image_url`, `download_url`, `target_url` |
| `GET /api/jobs/{id}/image.png` | The painting (PNG). **409** if not finished |
| `GET /api/jobs/{id}/download` | Same PNG with `Content-Disposition: attachment` |
| `GET /api/jobs/{id}/target.png` | The preprocessed photo this job painted from (used for the comparison) |

Settings are validated with Pydantic (types, ranges, no unknown fields). Unexpected server errors
return a generic message; tracebacks are logged server-side only and never include file paths in
responses. Images and jobs are kept **in memory only**: the 8 most recent uploads and 16 most recent
jobs, with no files written. Uploaded originals are downscaled to at most 2048 px on arrival.

## Algorithms

**Preprocessing** (`preprocessing.py`): Pillow decoding with format checks (JPEG/PNG only), size and
megapixel limits, and EXIF orientation. Grayscale, 16-bit and palette images become RGB; RGBA is
composited onto white. Images are resized with `INTER_AREA` to the working size (default 960 px,
never upscaled), then optionally bilateral-filtered. Internally everything is RGB `uint8`; BGR is used
only at explicit OpenCV boundaries.

**Edges** (`edge_detection.py`): 5×5 Gaussian blur, then Canny with an L2 gradient. Sensitivity *s*
maps to `high = 250 − 220·s` and `low = high/2`. A distance transform gives an edge-proximity map
in [0, 1].

**Colour** (`color_segmentation.py`): K-means (scikit-learn) on up to 20,000 sampled pixels, with the
palette sorted by luminance. For display, labels are median-filtered to remove speckle. K-means borders
are **not** used for drawing anything.

**Painting** (`painting.py`):
1. *Orientation field*: Sobel gradients feed a Gaussian-smoothed structure tensor, and strokes run perpendicular to the dominant gradient (along edges). In flat areas, where the gradient direction is undefined, a smooth, seeded, slowly varying direction field is used instead of one uniform angle.
2. *Coarse-to-fine layers*: the base brush width is about 1/110 of the longest side × stroke size × a style factor. Layers use 2×, 1× and 0.5× that width, plus a finest layer at about 0.28× when detail preservation ≥ 0.45 (watercolor: 0.35× at ≥ 0.6). Each layer paints from the photo blurred in proportion to its brush size.
3. *Error-driven placement*: cells about one brush wide. The first layer covers every cell. Later layers paint only cells whose mean colour error against that layer's reference exceeds a threshold set by detail preservation, lowered near Canny edges. Layers finer than the base brush need a much higher error away from edges, so photo noise and fine texture (grass, gravel) do not attract tiny strokes; they go to structures such as window frames, branches, roof lines and faces. Each stroke starts at the worst pixel in its cell.
4. *Curved strokes*: traced in both directions along the orientation field, with a style-specific curvature filter. A stroke stops when it would:
   - enter a Canny edge,
   - reach a colour farther than a tolerance (set by edge awareness) from its own colour,
   - reach a pixel the canvas already matches better,
   - leave the image, or
   - exceed its maximum length (shorter in high-gradient areas).

   Strokes also get thinner near edges.
5. *Colour*: sampled from the (blurred) photo by default, with small style-dependent value and hue jitter. Optionally snapped to the nearest K-means palette colour.
6. *Rendering*: each stroke becomes a coverage mask, an anti-aliased thick polyline (Gaussian-blurred and partly transparent for watercolor), composited as `out = under + (colour − under)·mask`. Masks are cached and independent of where they are composited, so the optimiser can re-render any region **exactly**. Tests check this pixel for pixel.
7. *Styles*:
   - **Impressionist**: long (up to 5 widths), lively broken-colour strokes on a toned ground; light canvas grain and mild relief.
   - **Oil-inspired**: shorter, opaque strokes in four layers on a toned ground; impasto relief and bristle grooves computed from a *stroke height map* (each stroke has its own height and later strokes cover earlier ones), scaled by texture strength.
   - **Watercolor-inspired**: paints from an edge-preserving smoothed photo (OpenCV recursive edge-preserving filter, used only as the colour reference). The paper gets a first wash, then soft translucent glazes are added (two passes on the coarsest layer). Pigment variation is restrained: low-frequency flow plus fine granulation and paper tooth. No global blur and no K-means outlines. Optional outlines follow only connected Canny edge chains at least 3.5% of the image size long.

**Greedy optimisation** (`optimization.py`):
- *Objective*: edge-weighted MSE, `E = Σ w·Σ_c (P−T)² / (3·Σ w)`, with `w = 1 + edge_weight·proximity` and RGB in [0, 1].
- *Each iteration*:
  1. Sample a 16×16 block in proportion to its error.
  2. Take the top-most stroke covering a pixel in that block.
  3. Test *k* candidate edits: colour re-fit, shift of about one width, rotation within ±0.6 rad, length ×0.7–1.4, width within ½× to 2× of the original.
  4. Re-render the affected rectangle exactly, and accept the best edit **only if E strictly decreases**.

  E is therefore non-increasing, and the tests check this.
- *Bounds*: edits are bounded so the optimiser refines strokes rather than turning the painting into the photo. The budget is capped (0–600 iterations in the UI, 60 s time limit).
- *Reported*: E before and after, iterations, accepted edits and candidates. E is measured before the style finish. **A lower E means closer to the photo, not a better painting.**

## Interpreting the metrics

All metrics compare the final painting with the **preprocessed** photo it was painted from:
- **MSE** (0–255 scale; lower is closer) and **PSNR** (dB; higher is closer).
- **SSIM**: scikit-image, 7×7 window, averaged over channels; 1 means identical.
- **Edge F1**: Canny with fixed thresholds 50/150 on both images, 2 px tolerance. Precision is the share of painting edges near a photo edge; recall is the share of photo edges reproduced. The thresholds are fixed so scores are comparable across settings.
- **Generation time** (wall clock for strokes, optimisation, finish and evaluation) and **brush strokes** (strokes actually rendered).

These measure **fidelity to the photograph**, not artistic quality. A deliberately loose painting
should score lower. Use them to compare settings, and judge the look visually.

## Tests and verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Result on this machine: **87 passed** in about 50 s. The tests cover:
- preprocessing and invalid inputs;
- edges and K-means, including label smoothing;
- all three styles;
- coarse-to-fine layering, with fine strokes concentrating near edges and more detail meaning more strokes and higher edge F1;
- curved strokes;
- edge stopping, isolated with an independent edge map;
- watercolor on a synthetic image with very noisy K-means boundaries: no darkening along them, outlines optional and limited to long edges, major boundaries kept;
- palette mode, the reported stroke budget, and texture strength;
- exact region re-rendering for every style;
- optimiser monotonicity, a strict-improvement controlled case and bounded edits;
- metrics;
- every API endpoint: upload validation, 400/404/409/413/415/422/429 paths, a full generation round trip with PNG checks, changed settings giving a new result, and frontend serving.

pytest shows one deprecation warning from Starlette recommending `httpx2` for its TestClient; the tests
pass with `httpx`.

**Browser verification** (built-in browser, FastAPI server running): the page loaded with no console
errors. These interactions were checked:
- a renamed text file was rejected by the server (415), and a `.gif` by the client-side check;
- a JPEG was dropped onto the upload area and the previews appeared;
- Generate showed real stage progress;
- three rapid clicks sent exactly **one** `POST /api/jobs` (confirmed in the server log);
- the comparison slider dragged correctly;
- metrics, the optimiser curve and the layer table rendered;
- switching to Watercolor showed the stale badge, and regenerating with outlines produced a new painting;
- the download endpoint returned a valid PNG byte-identical to the displayed painting, with an attachment filename;
- at 375 px width the layout is a single column with no horizontal scroll.

The browser's own "save file" dialog was not exercised; the download response was fetched and checked
instead.

## Measured results: old vs new (same inputs and settings)

Inputs: the synthetic cottage scene (`tests/synthetic.py`, 960×640, seed 0, with a cottage, a busy tree,
a fence and a textured field) and scikit-image's bundled `coffee` photo resized to 960×640. Working
size 960, bilateral on, edge sensitivity 0.5, K = 8, each version's default painting settings,
seed 42, 150 optimiser iterations × 4 candidates. Time = strokes + optimisation + finish. Measured on
the development laptop (i5-1335U, 16 GB) on 2026-10-19.

| Image / style | Version | Strokes | Time | MSE ↓ | PSNR ↑ | SSIM ↑ | Edge F1 ↑ |
|---|---|---|---|---|---|---|---|
| Cottage / Impressionist | old | 13,653 | 2.53 s | 587.4 | 20.44 | 0.372 | 0.443 |
| | **new** | 20,062 | 6.95 s | 225.4 | 24.60 | 0.658 | 0.905 |
| Cottage / Oil | old | 20,000 ¹ | 4.01 s | 463.8 | 21.47 | 0.371 | 0.778 |
| | **new** | 15,682 | 5.88 s | 194.7 | 25.24 | 0.714 | 0.904 |
| Cottage / Watercolor | old | 6,206 | 3.17 s | 869.2 | 18.74 | 0.673 | 0.239 |
| | **new** | 9,198 | 7.46 s | 219.1 | 24.72 | 0.777 | 0.868 |
| Coffee / Impressionist | old | 13,653 | 2.67 s | 505.5 | 21.09 | 0.372 | 0.502 |
| | **new** | 25,856 | 8.04 s | 191.4 | 25.31 | 0.609 | 0.696 |
| Coffee / Oil | old | 20,000 ¹ | 5.83 s | 374.1 | 22.40 | 0.414 | 0.660 |
| | **new** | 18,926 | 6.50 s | 171.3 | 25.79 | 0.652 | 0.665 |
| Coffee / Watercolor | old | 6,206 | 2.41 s | 1119.3 | 17.64 | 0.486 | 0.156 |
| | **new** | 9,306 | 8.59 s | 263.3 | 23.93 | 0.640 | 0.410 |

¹ The old version silently hit its 20,000-stroke cap. The new version reports a warning when its budget
is reached; none were reached here.

**Speed:** the new painter is roughly 1.1–3.6× slower, taking about 6–9 s per painting at 960 px
including 150 optimiser iterations. In the browser test, a 900×600 image took 7.25 s (Impressionist,
18,063 strokes) and 8.75 s (Watercolor, 8,290 strokes), including evaluation. A one-time warm-up of
about 3 s happens on the first K-means call after the server starts. To speed things up, lower the
working size, iteration budget or detail.

**Visual assessment** (judged separately from the numbers):
- *Watercolor*: the old output was blurred overall, drew dark contour lines along noisy K-means regions (cloud edges, horizon), lost the windows and painted the trunk red because of palette snapping. The new output has soft washes with no contour lines, and the windows, door, fence and trunk stay readable with natural colours.
- *Oil*: the old output turned the fence, window muntins, roof edge and branches into mush. The new output keeps them, using large calm strokes in sky and hills, smaller strokes only on structure, and visible stroke relief.
- *Impressionist*: directional strokes that vary across the sky instead of one uniform angle, with detail kept on the cottage and tree.
- Better fidelity metrics partly reflect *more accurate structure*, not necessarily *better art*. The new paintings are closer to the photo by design: details are preserved and broad areas stay painterly.

The optimiser lowered its objective by 0.85–1.65% in these runs and the browser test, with the
default budget. That is a modest,
genuine refinement, not a visible transformation.

## Known limitations

- Strokes are polylines with round caps; there is no real bristle simulation or paint mixing. Styles are heuristics.
- The watercolor look comes from soft glazes and texture, not fluid simulation. With highly textured photos (wood grain, foliage) it simplifies texture into washes by design.
- The greedy optimiser is local, keeps the stroke order fixed, and does not add or remove strokes. Its effect at default budgets is small.
- Python loops over strokes dominate runtime. 20–30k strokes at 960 px take a few seconds; the 80k maximum is slower.
- Jobs and uploads live in server memory. Restarting the server clears them, and the frontend asks you to re-upload.
- The server is single-user by design: one painting at a time, at most 2 queued or running jobs (429 otherwise).
- On narrow screens the settings panel follows the image and results, so you scroll down to reach the Generate button.
- Browser testing was done in one Chromium-based browser; other browsers were not tested.

## Previous version

The Streamlit version is preserved, unchanged, on the Git branch `main` (commit `e7f6cfc`). The new
work is on `feature/painting-quality-web-frontend`. To run the old version:

```powershell
git switch main
.\.venv\Scripts\python.exe -m pip install streamlit matplotlib
.\.venv\Scripts\python.exe -m streamlit run app.py
```
