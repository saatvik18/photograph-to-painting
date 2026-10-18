# Edge-Aware Interactive Photograph-to-Painting Simulator

Turns an uploaded photograph into a simulated painting. The painting is built from thousands of
rendered brush strokes, not from a built-in cartoon or oil filter. Everything runs on the CPU with
classical image processing (OpenCV, NumPy, scikit-learn, scikit-image) behind a Streamlit interface.
There are no pretrained models, no GPU and no cloud services.

## Objectives

- Turn photos into stroke-based paintings in three simulated styles: Impressionist, oil-painting-inspired and watercolor-inspired.
- Keep object boundaries intact with Canny edges and gradient-guided stroke orientation.
- Offer a real, budgeted greedy optimiser that moves the strokes closer to the photo.
- Report measured quality numbers (MSE, PSNR, SSIM, edge F1), processing time and stroke counts.
- Run on an ordinary Windows laptop (developed on an Intel i5-1335U with 16 GB RAM and integrated graphics).

## Research inspiration, and how this differs

Inspired by **Prévost, Jacobson, Jarosz & Sorkine-Hornung, "Large-Scale Painting of Photographs by
Interactive Optimization", *Computers & Graphics* 55 (2016)**.
[Disney Research project page](https://la.disneyresearch.com/publication/large-scale-painting-of-photographs-by-interactive-optimization/) ·
[authors' page / PDF](https://cs.dartmouth.edu/wjarosz/publications/prevost16large.html)

In the paper, a person moves a tracked, computer-actuated **spray can** in front of a real wall. Cameras
track the can, and an optimiser decides in real time how much paint to release so that the physical
mural approaches the photograph.

**This project is a research-inspired software simulation, not a reproduction:**

| Original paper | This project |
|---|---|
| Physical spray paint, tracked hardware, camera feedback | Virtual strokes drawn on a digital canvas |
| Spray-paint deposition model | Anti-aliased line strokes, with optional alpha and bristle texture |
| Real-time optimisation of the paint amount while a person moves the can | Offline greedy search over single-stroke edits (colour, position, angle, size) under a fixed budget |
| Human in the loop decides where to paint | The user changes parameters and regenerates; the optimiser picks regions by error |

The "styles" are simulated looks produced by algorithms. They are not physically accurate models of paint media.

## System requirements

- Windows 10/11 (also works on Linux/macOS with the usual path changes)
- Python 3.11 (tested with 3.11.9; 3.12 should also work)
- About 1 GB of disk space for the virtual environment
- No GPU and no internet connection needed at runtime

## Installation (Windows PowerShell)

```powershell
cd C:\Users\saatv\OneDrive\Desktop\photograph-to-painting
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `Activate.ps1` is blocked by the execution policy, either run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or skip activation and call
`.\.venv\Scripts\python.exe` directly, as in the commands below.

## Run the app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open http://localhost:8501 in a browser.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Example workflow

1. Upload a JPG or PNG. Previews of the preprocessed photo, the Canny edge map and the K-means segmentation (with its palette) appear right away.
2. Adjust the preprocessing, edge sensitivity and number of colour clusters. The previews update live.
3. Choose a style, then tune stroke density, length, width, randomness, edge awareness and the optimisation budget.
4. Click **Generate painting**. You get a before/after view, metrics, the optimiser's error curve and a timing breakdown.
5. Click **Download painting (PNG)**. If you change a setting afterwards, the app warns you that the result shown is out of date until you regenerate.

## Algorithms

**Preprocessing** (`modules/preprocessing.py`): Pillow decoding of JPG/PNG, with format checks, a
30 MB / 50 MP limit and EXIF orientation. Grayscale, 16-bit and palette images are converted to RGB;
RGBA is composited onto white. The image is resized with `INTER_AREA` so the longest side is at most
the chosen maximum (it is never upscaled). An optional OpenCV bilateral filter reduces noise while
keeping edges. Internally all images are RGB `uint8`; BGR conversion is explicit (`rgb_to_bgr`).

**Edge detection** (`modules/edge_detection.py`): 5×5 Gaussian blur followed by Canny (L2 gradient).
Sensitivity *s* in [0, 1] maps to `high = 250 − 220·s` and `low = high/2`. A distance transform turns
the edges into a soft "edge proximity" map in [0, 1].

**Colour segmentation** (`modules/color_segmentation.py`): scikit-learn K-means is fitted on up to
20,000 randomly sampled pixels (seeded), then every pixel is assigned to its nearest centre. K is
reduced automatically when the image has fewer distinct colours. The palette is sorted by luminance.

**Adaptive brush strokes** (`modules/painting.py`):
- *Orientation*: Sobel gradients feed a Gaussian-smoothed structure tensor. The stroke direction is perpendicular to the dominant gradient, so strokes run along edges. In flat regions (where the gradient is weak) a 45° default plus random jitter is used.
- *Placement*: three coarse-to-fine layers. The coarse layers use stratified, jittered-grid positions for full coverage. The fine layer samples positions in proportion to gradient magnitude, so detail areas get small strokes.
- *Colour*: sampled at the stroke centre from the photo (lightly blurred) or from the K-means image, plus style-dependent jitter.
- *Edge awareness*: near edges, strokes get up to 60% shorter and 50% thinner. Each stroke is then marched outward from its centre and cut off just before it *enters* a Canny edge, or reaches a pixel whose colour differs from the centre by more than a tolerance (in the spirit of Hertzmann-style stroke termination). Both effects scale with the *edge awareness* slider.
- *Count*: `n ≈ density × style_multiplier × H × W / (length × width)`, capped by *Max strokes* (20,000 by default, 40,000 at most).
- *Rendering*: each stroke is an anti-aliased thick `cv2.line` drawn on a tile that holds its whole footprint, then alpha-composited onto the canvas. Rendering is local and deterministic, so the optimiser can re-render any rectangle exactly. A test checks that the result is pixel-identical to a full render.
- *Styles*:
  - **Impressionist**: opaque, medium-length strokes with noticeable colour jitter and light canvas grain.
  - **Oil-painting-inspired**: about 1.6× denser, shorter and wider strokes with light and dark "bristle" lines, plus an emboss-based relief that simulates impasto.
  - **Watercolor-inspired**: broad strokes at 40% opacity from the K-means palette, on a light paper-toned ground. Then a Gaussian soften, slight desaturation and lightening, darkening along region borders (simulated pigment pooling) and paper grain.
- *Underpainting*: a heavily down- and up-sampled copy of the colour source, which acts as a toned ground under the strokes.

**Greedy optimisation** (`modules/optimization.py`):
- *Objective*: edge-weighted MSE with RGB scaled to [0, 1], `E = Σ w·Σ_c (P−T)² / (3·Σ w)`, where `w = 1 + edge_weight × edge_proximity`.
- *Each iteration*:
  1. Sample a 16×16 block in proportion to its current error.
  2. Pick the top-most stroke covering a pixel in that block.
  3. Propose *k* candidate edits: colour re-fit to the mean target colour along the stroke, position shift, rotation, length/width scaling, or a combination.
  4. Re-render only the affected rectangle exactly and compute ΔE.
  5. Accept the best candidate only if ΔE < 0.

  E therefore never increases, and the tests check this.
- *Reported*: E before and after, iterations, accepted changes, candidates evaluated, time and the per-iteration curve. E is measured on the stroke canvas *before* the style finish.

## Evaluation methodology (`modules/evaluation.py`)

All metrics compare the final painting with the **preprocessed** photo (the resized and denoised image the strokes were fitted to):

- **MSE**: mean over all pixels and channels on the 0–255 scale. **PSNR** is derived from it.
- **SSIM**: `skimage.metrics.structural_similarity`, 7×7 window, `data_range=255`, averaged over channels. Reported as *n/a* if a side is smaller than 7 px.
- **Edge preservation (F1)**: Canny with fixed thresholds 50/150 on both images.
  - *Precision*: the share of painting edge pixels that lie within 2 px of a photo edge.
  - *Recall*: the share of photo edge pixels that lie within 2 px of a painting edge.
  - The score is undefined (*n/a*) if the photo has no edges.
  - The thresholds are fixed so scores are comparable across settings.
- **Processing time**: wall-clock `perf_counter` per stage. **Stroke count**: strokes actually rendered.

**These metrics measure fidelity to the photograph, not artistic quality.** A deliberately painterly
result scores worse than the photo itself. Use the metrics to compare settings, not to judge art.

### Measured example (this development machine, not a benchmark)

Default settings (800 px max side, density 2, length 18, width 5, randomness 0.3, edge awareness 0.7,
150 optimisation iterations × 4 candidates, seed 42). The input was scikit-image's bundled `coffee`
sample upscaled to 1200×800, so the working size was 800×533:

| Style | Strokes | Generate + render | Optimise | Objective change | MSE | SSIM | Edge F1 |
|---|---|---|---|---|---|---|---|
| Impressionist | 9,476 | 0.72 s | 1.45 s | −2.6% | 504.7 | 0.374 | 0.500 |
| Oil | 14,974 | 1.48 s | 5.27 s | −1.7% | 387.3 | 0.412 | 0.669 |
| Watercolor | 4,307 | 0.55 s | 2.76 s | −4.3% | 1163.5 | 0.481 | 0.106 |

The first K-means call in a new process takes about 3 s longer while scikit-learn initialises its
thread pool; later calls took about 0.2 s. Timings vary with image content and machine load.

## Project architecture

```
photograph-to-painting/
├── app.py                     # Streamlit UI
├── modules/
│   ├── preprocessing.py       # loading, validation, colour conversion, resize, bilateral
│   ├── edge_detection.py      # Canny, sensitivity mapping, edge proximity
│   ├── color_segmentation.py  # K-means quantisation, palette swatch
│   ├── painting.py            # orientation field, stroke generation, rendering, styles
│   ├── optimization.py        # greedy stroke optimiser + objective
│   └── evaluation.py          # MSE, PSNR, SSIM, edge F1, timer
├── tests/                     # pytest suite on synthetic images (no external data)
├── sample_images/README.md    # no photos bundled; use your own
├── outputs/                   # optional place for saved results
├── .streamlit/config.toml     # 30 MB upload limit
├── requirements.txt
└── README.md
```

## Known limitations

- The optimiser is a small local greedy search. It cannot add, remove or reorder strokes, and with the default budget it changes only a few percent of the strokes, so the visual difference is usually subtle (a few percent lower objective). Larger budgets cost about 10–35 ms per iteration.
- Strokes are straight lines. There are no curved spline strokes or real brush-footprint textures.
- Styles are heuristic looks. The watercolor border darkening follows K-means region edges, so it can trace texture in busy backgrounds.
- Stroke generation and rendering run in a Python loop over strokes. Up to the 40,000 cap this takes seconds, not milliseconds.
- Very low-contrast photos produce few Canny edges, so edge awareness has less effect, and edge F1 can be undefined or unstable.
- The app's UI was tested by hand in a browser with synthetic images. There are no automated browser tests; `AppTest` only covers the initial, pre-upload state.

## Future improvements

- Curved strokes that follow the orientation field (Hertzmann 1998-style spline strokes).
- Optimiser moves that add and delete strokes, plus a perceptual (Lab or SSIM-based) objective.
- Vectorised or batched rendering for higher stroke counts.
- Interactive region masks, so the user can tell the optimiser where to spend its budget, closer to the paper's human-in-the-loop idea.
- A side-by-side gallery for comparing several parameter sets.
