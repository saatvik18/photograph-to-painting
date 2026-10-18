"""Adaptive, edge-aware brush-stroke generation and rendering.

Pipeline (all CPU, classical image processing):

1. ``compute_orientation_field`` - Sobel gradients -> smoothed structure tensor
   -> per-pixel stroke direction *perpendicular* to the gradient, i.e. strokes
   run along edges/isophotes instead of across them.
2. ``generate_strokes`` - coarse-to-fine layers. Coarse layers use stratified
   (jittered-grid) positions for full coverage; the fine layer samples positions
   with probability proportional to gradient magnitude (detail regions).
   Colours are sampled from the original or K-means-quantised image.
3. Edge awareness - near Canny edges strokes become thinner and shorter, and
   every stroke is clipped where it would *enter* an edge or reach a pixel
   whose colour differs strongly from the stroke's centre (Hertzmann-style
   stroke termination), which keeps paint from bleeding across boundaries.
4. ``render_strokes`` - each stroke is an anti-aliased thick line drawn with
   OpenCV onto a tile covering its whole footprint, then (alpha-)composited.
   Rendering is purely local and deterministic, which lets the optimiser
   re-render small regions exactly (``render_region``).
5. ``finish_painting`` - a light, style-specific post-process (canvas grain,
   impasto relief, watercolour wash/pigment pooling).

The three styles are *simulated* artistic looks, not physical paint models.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from .edge_detection import edge_proximity
from .preprocessing import to_gray

MAX_STROKES_LIMIT = 40_000


@dataclass(frozen=True)
class StyleSpec:
    key: str
    label: str
    description: str
    length_mult: float
    width_mult: float
    density_mult: float
    alpha: float
    color_jitter: float  # std-dev of per-stroke colour noise, as a fraction of 255
    bristle: float  # 0 = plain stroke; >0 = two thin light/dark bristle lines
    use_palette_default: bool
    # (size scale, fraction of strokes, detail-weighted placement?)
    layers: tuple[tuple[float, float, bool], ...]


STYLES: dict[str, StyleSpec] = {
    "impressionist": StyleSpec(
        key="impressionist",
        label="Impressionist",
        description="Visible, directional, medium-length opaque strokes with lively colour variation.",
        length_mult=1.0,
        width_mult=1.0,
        density_mult=1.0,
        alpha=1.0,
        color_jitter=0.07,
        bristle=0.0,
        use_palette_default=False,
        layers=((1.6, 0.30, False), (1.0, 0.50, False), (0.6, 0.20, True)),
    ),
    "oil": StyleSpec(
        key="oil",
        label="Oil-painting-inspired",
        description="Denser, shorter, wider strokes with bristle texture and simulated impasto relief.",
        length_mult=0.75,
        width_mult=1.35,
        density_mult=1.6,
        alpha=1.0,
        color_jitter=0.04,
        bristle=0.12,
        use_palette_default=False,
        layers=((1.5, 0.35, False), (1.0, 0.45, False), (0.55, 0.20, True)),
    ),
    "watercolor": StyleSpec(
        key="watercolor",
        label="Watercolor-inspired",
        description="Broad translucent washes from a reduced palette, softened, with pigment pooling at region borders.",
        length_mult=1.2,
        width_mult=2.2,
        density_mult=1.2,
        alpha=0.4,
        color_jitter=0.02,
        bristle=0.0,
        use_palette_default=True,
        layers=((2.0, 0.45, False), (1.3, 0.40, False), (0.8, 0.15, True)),
    ),
}


@dataclass
class PaintingParams:
    style: str = "impressionist"
    stroke_length: float = 18.0  # px, before style multiplier
    stroke_width: float = 5.0  # px, before style multiplier
    density: float = 2.0  # approx. how many times each pixel is covered
    randomness: float = 0.3  # 0..1 jitter of position, angle, size
    edge_awareness: float = 0.7  # 0..1 strength of edge clipping / thinning
    use_palette: Optional[bool] = None  # None -> style default
    seed: Optional[int] = 0  # None -> non-deterministic
    max_strokes: int = 20_000

    def validate(self) -> None:
        if self.style not in STYLES:
            raise ValueError(f"Unknown style '{self.style}'. Choose from {list(STYLES)}.")
        if not 2.0 <= self.stroke_length <= 120.0:
            raise ValueError("stroke_length must be in [2, 120] px.")
        if not 1.0 <= self.stroke_width <= 40.0:
            raise ValueError("stroke_width must be in [1, 40] px.")
        if not 0.05 <= self.density <= 10.0:
            raise ValueError("density must be in [0.05, 10].")
        if not 0.0 <= self.randomness <= 1.0:
            raise ValueError("randomness must be in [0, 1].")
        if not 0.0 <= self.edge_awareness <= 1.0:
            raise ValueError("edge_awareness must be in [0, 1].")
        if not 1 <= self.max_strokes <= MAX_STROKES_LIMIT:
            raise ValueError(f"max_strokes must be in [1, {MAX_STROKES_LIMIT}].")

    @property
    def spec(self) -> StyleSpec:
        return STYLES[self.style]

    def palette_enabled(self) -> bool:
        return self.spec.use_palette_default if self.use_palette is None else bool(self.use_palette)


@dataclass(slots=True)
class Stroke:
    """A straight brush stroke centred at (cx, cy) running along ``angle``."""

    cx: float
    cy: float
    angle: float  # radians, image coords (x right, y down)
    ext_fwd: float  # extent from centre along +direction, px
    ext_back: float  # extent from centre along -direction, px
    width: int
    color: tuple[int, int, int]  # RGB
    alpha: float = 1.0
    bristle: float = 0.0

    def endpoints(self) -> tuple[int, int, int, int]:
        dx, dy = math.cos(self.angle), math.sin(self.angle)
        return (
            int(round(self.cx - dx * self.ext_back)),
            int(round(self.cy - dy * self.ext_back)),
            int(round(self.cx + dx * self.ext_fwd)),
            int(round(self.cy + dy * self.ext_fwd)),
        )

    def bbox(self, ends: Optional[tuple[int, int, int, int]] = None) -> tuple[int, int, int, int]:
        """Conservative footprint (x0, y0, x1, y1), end-exclusive, global coords."""
        x0, y0, x1, y1 = self.endpoints() if ends is None else ends
        pad = self.width // 2 + 2 + (self.width // 3 + 1 if self.bristle > 0 else 0)
        return min(x0, x1) - pad, min(y0, y1) - pad, max(x0, x1) + pad + 1, max(y0, y1) + pad + 1

    @property
    def length(self) -> float:
        return self.ext_fwd + self.ext_back


@dataclass
class PaintingResult:
    base: np.ndarray  # underpainting the strokes are drawn on
    strokes: list[Stroke]
    canvas: np.ndarray  # base + strokes (before style finish)
    color_source: np.ndarray
    orientation: np.ndarray = field(repr=False)
    magnitude: np.ndarray = field(repr=False)


# ---------------------------------------------------------------- orientation

def compute_orientation_field(
    img: np.ndarray, sigma: Optional[float] = None, flat_threshold: float = 0.03
) -> tuple[np.ndarray, np.ndarray]:
    """Return (stroke_angle, gradient_magnitude) maps of shape (H, W), float32.

    Sobel gradients are combined into a structure tensor smoothed with a
    Gaussian of ``sigma`` px; its dominant orientation is the local gradient
    direction, and the stroke direction is perpendicular to it. Magnitude is
    normalised to [0, 1] by its 99th percentile. In flat regions (normalised
    magnitude below ``flat_threshold``) the direction is undefined, so a
    default 45-degree angle is used and the caller adds random jitter.
    """
    gray = to_gray(img).astype(np.float32) / 255.0
    h, w = gray.shape
    if sigma is None:
        sigma = max(2.0, min(h, w) / 150.0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    grad_angle = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    stroke_angle = grad_angle + np.float32(np.pi / 2.0)

    mag = np.sqrt(gx * gx + gy * gy)
    mag = cv2.GaussianBlur(mag, (0, 0), 1.0)
    p99 = float(np.percentile(mag, 99)) if mag.size else 0.0
    mag = np.clip(mag / p99, 0.0, 1.0) if p99 > 1e-8 else np.zeros_like(mag)
    stroke_angle = np.where(mag < flat_threshold, np.float32(np.pi / 4.0), stroke_angle)
    return stroke_angle.astype(np.float32), mag.astype(np.float32)


# ---------------------------------------------------------------- generation

def estimate_stroke_count(shape: Sequence[int], params: PaintingParams) -> int:
    """Number of strokes so the canvas is covered roughly ``density`` times."""
    params.validate()
    spec = params.spec
    h, w = int(shape[0]), int(shape[1])
    length = max(params.stroke_length * spec.length_mult, params.stroke_width * spec.width_mult)
    width = params.stroke_width * spec.width_mult
    n = params.density * spec.density_mult * h * w / max(length * width, 1.0)
    return int(np.clip(round(n), 1, params.max_strokes))


def _stratified_positions(n: int, h: int, w: int, jitter: float, rng: np.random.Generator) -> np.ndarray:
    gx = max(1, int(math.ceil(math.sqrt(n * w / h))))
    gy = max(1, int(math.ceil(n / gx)))
    cells = rng.choice(gx * gy, size=n, replace=False) if gx * gy > n else np.arange(gx * gy)[:n]
    col, row = cells % gx, cells // gx
    off = (rng.random((n, 2)) - 0.5) * jitter
    xs = (col + 0.5 + off[:, 0]) * (w / gx)
    ys = (row + 0.5 + off[:, 1]) * (h / gy)
    return np.stack([np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)], axis=1)


def _weighted_positions(n: int, weight: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = weight.shape
    p = weight.ravel().astype(np.float64) + 0.05  # floor keeps flat areas reachable
    p /= p.sum()
    idx = rng.choice(h * w, size=n, p=p)
    xs = idx % w + rng.random(n) - 0.5
    ys = idx // w + rng.random(n) - 0.5
    return np.stack([np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)], axis=1)


def _clip_extents(
    cx: np.ndarray,
    cy: np.ndarray,
    ang: np.ndarray,
    half: np.ndarray,
    sign: float,
    edge_mask: np.ndarray,
    target_blur: np.ndarray,
    ref_color: np.ndarray,
    color_tol: float,
) -> np.ndarray:
    """Vectorised stroke termination: march from the centre in one direction and
    stop just before the stroke enters an edge, reaches a pixel whose colour
    differs from ``ref_color`` by more than ``color_tol`` (RGB L2), or leaves
    the image. Returns the allowed extent per stroke."""
    h, w = edge_mask.shape
    t_max = int(math.ceil(float(half.max()))) if half.size else 0
    if t_max < 1:
        return half.copy()
    ts = np.arange(1, t_max + 1, dtype=np.float32)[None, :]
    xs = cx[:, None] + sign * np.cos(ang)[:, None] * ts
    ys = cy[:, None] + sign * np.sin(ang)[:, None] * ts
    xi = np.rint(xs).astype(np.int32)
    yi = np.rint(ys).astype(np.int32)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    xi_c, yi_c = np.clip(xi, 0, w - 1), np.clip(yi, 0, h - 1)

    on_edge = edge_mask[yi_c, xi_c] & inside
    cxi = np.clip(np.rint(cx).astype(np.int32), 0, w - 1)
    cyi = np.clip(np.rint(cy).astype(np.int32), 0, h - 1)
    prev = np.concatenate([edge_mask[cyi, cxi][:, None], on_edge[:, :-1]], axis=1)
    entering = on_edge & ~prev

    diff = target_blur[yi_c, xi_c].astype(np.float32) - ref_color[:, None, :]
    color_break = np.sqrt((diff * diff).sum(axis=2)) > color_tol

    stop = (entering | color_break | ~inside) & (ts <= half[:, None])
    has_stop = stop.any(axis=1)
    first = np.argmax(stop, axis=1)
    return np.where(has_stop, first.astype(np.float32), half).astype(np.float32)  # ts[first]-1 == first


def generate_strokes(
    target: np.ndarray,
    color_source: np.ndarray,
    edges: np.ndarray,
    params: PaintingParams,
    rng: np.random.Generator,
    orientation: Optional[np.ndarray] = None,
    magnitude: Optional[np.ndarray] = None,
) -> list[Stroke]:
    """Generate an ordered list of strokes (coarse layers first, fine last)."""
    params.validate()
    if target.shape != color_source.shape or target.shape[:2] != edges.shape:
        raise ValueError("target, color_source and edges must share the same height/width.")
    spec = params.spec
    h, w = target.shape[:2]
    if orientation is None or magnitude is None:
        orientation, magnitude = compute_orientation_field(target)

    n_total = estimate_stroke_count(target.shape, params)
    ea, rnd = params.edge_awareness, params.randomness
    prox = edge_proximity(edges, radius=max(2, int(round(params.stroke_width))))
    edge_mask = cv2.dilate((edges > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    target_blur = cv2.GaussianBlur(target, (3, 3), 0)
    source_blur = cv2.GaussianBlur(color_source, (3, 3), 0) if not params.palette_enabled() else color_source
    color_tol = 70.0 + 300.0 * (1.0 - ea)

    strokes: list[Stroke] = []
    fractions = np.array([f for _, f, _ in spec.layers], dtype=np.float64)
    counts = np.floor(fractions / fractions.sum() * n_total).astype(int)
    counts[0] += n_total - counts.sum()

    for (scale, _, detail), n in zip(spec.layers, counts):
        if n <= 0:
            continue
        pos = _weighted_positions(n, magnitude, rng) if detail else _stratified_positions(n, h, w, rnd, rng)
        pos = pos[rng.permutation(n)]
        cx, cy = pos[:, 0].astype(np.float32), pos[:, 1].astype(np.float32)
        xi = np.clip(np.rint(cx).astype(np.int32), 0, w - 1)
        yi = np.clip(np.rint(cy).astype(np.int32), 0, h - 1)

        ang = orientation[yi, xi] + rng.normal(0.0, 0.12 + 0.6 * rnd, n).astype(np.float32)
        length = params.stroke_length * spec.length_mult * scale * (1.0 + rnd * rng.uniform(-0.4, 0.4, n))
        width = params.stroke_width * spec.width_mult * scale * (1.0 + rnd * rng.uniform(-0.25, 0.25, n))

        p = prox[yi, xi]
        length = length * (1.0 - 0.6 * ea * p)
        width = np.maximum(1.0, width * (1.0 - 0.5 * ea * p))
        half = (np.maximum(length, 1.0) / 2.0).astype(np.float32)

        ref = target_blur[yi, xi].astype(np.float32)
        if ea > 0:
            fwd = _clip_extents(cx, cy, ang, half, 1.0, edge_mask, target_blur, ref, color_tol)
            back = _clip_extents(cx, cy, ang, half, -1.0, edge_mask, target_blur, ref, color_tol)
            # Blend between unclipped (ea=0) and fully clipped (ea=1).
            fwd = half - ea * (half - fwd)
            back = half - ea * (half - back)
        else:
            fwd, back = half, half

        colors = source_blur[yi, xi].astype(np.float32)
        if spec.color_jitter > 0:
            j = spec.color_jitter * 255.0
            colors += rng.normal(0.0, j, (n, 1)) + rng.normal(0.0, j * 0.5, (n, 3))
        colors = np.clip(np.rint(colors), 0, 255).astype(np.int32)
        widths = np.maximum(1, np.rint(width)).astype(np.int32)

        for i in range(n):
            strokes.append(
                Stroke(
                    cx=float(cx[i]),
                    cy=float(cy[i]),
                    angle=float(ang[i]),
                    ext_fwd=float(fwd[i]),
                    ext_back=float(back[i]),
                    width=int(widths[i]),
                    color=(int(colors[i, 0]), int(colors[i, 1]), int(colors[i, 2])),
                    alpha=spec.alpha,
                    bristle=spec.bristle,
                )
            )
    return strokes


# ---------------------------------------------------------------- rendering

def render_stroke(canvas: np.ndarray, s: Stroke, ox: int = 0, oy: int = 0) -> None:
    """Draw one stroke in place. ``canvas`` covers global pixels starting at (ox, oy).

    The stroke is drawn on a temporary tile that contains its entire footprint,
    so the result for any pixel is independent of which canvas/patch it is
    rendered into (needed for exact local re-rendering during optimisation).
    """
    ends = s.endpoints()
    bx0, by0, bx1, by1 = s.bbox(ends)
    ch, cw = canvas.shape[:2]
    x0, y0 = max(bx0 - ox, 0), max(by0 - oy, 0)
    x1, y1 = min(bx1 - ox, cw), min(by1 - oy, ch)
    if x0 >= x1 or y0 >= y1:
        return
    tile = np.zeros((by1 - by0, bx1 - bx0, 3), dtype=np.uint8)
    tx0, ty0 = x0 + ox - bx0, y0 + oy - by0
    tx1, ty1 = tx0 + (x1 - x0), ty0 + (y1 - y0)
    under = canvas[y0:y1, x0:x1]
    tile[ty0:ty1, tx0:tx1] = under

    ex0, ey0, ex1, ey1 = ends
    p0, p1 = (ex0 - bx0, ey0 - by0), (ex1 - bx0, ey1 - by0)
    cv2.line(tile, p0, p1, s.color, int(s.width), cv2.LINE_AA)
    if s.bristle > 0 and s.width >= 3:
        off = s.width / 3.0
        nx, ny = int(round(-math.sin(s.angle) * off)), int(round(math.cos(s.angle) * off))
        thin = max(1, s.width // 4)
        light = tuple(int(min(255, c * (1 + s.bristle) + 4)) for c in s.color)
        dark = tuple(int(max(0, c * (1 - s.bristle))) for c in s.color)
        cv2.line(tile, (p0[0] + nx, p0[1] + ny), (p1[0] + nx, p1[1] + ny), light, thin, cv2.LINE_AA)
        cv2.line(tile, (p0[0] - nx, p0[1] - ny), (p1[0] - nx, p1[1] - ny), dark, thin, cv2.LINE_AA)

    patch = tile[ty0:ty1, tx0:tx1]
    if s.alpha < 1.0:
        patch = cv2.addWeighted(
            np.ascontiguousarray(patch), float(s.alpha), np.ascontiguousarray(under), 1.0 - float(s.alpha), 0.0
        )
    canvas[y0:y1, x0:x1] = patch


def render_strokes(base: np.ndarray, strokes: Sequence[Stroke]) -> np.ndarray:
    canvas = np.ascontiguousarray(base.copy())
    for s in strokes:
        render_stroke(canvas, s)
    return canvas


def stroke_bboxes(strokes: Sequence[Stroke]) -> np.ndarray:
    if not strokes:
        return np.zeros((0, 4), dtype=np.int32)
    return np.array([s.bbox() for s in strokes], dtype=np.int32)


def render_region(
    base: np.ndarray, strokes: Sequence[Stroke], bboxes: np.ndarray, rect: tuple[int, int, int, int]
) -> np.ndarray:
    """Re-render global rectangle ``rect`` = (x0, y0, x1, y1) from the base layer,
    drawing (in order) only the strokes whose footprint intersects it."""
    x0, y0, x1, y1 = rect
    patch = base[y0:y1, x0:x1].copy()
    if len(strokes):
        hit = (bboxes[:, 0] < x1) & (bboxes[:, 2] > x0) & (bboxes[:, 1] < y1) & (bboxes[:, 3] > y0)
        for i in np.flatnonzero(hit):
            render_stroke(patch, strokes[i], x0, y0)
    return patch


# ---------------------------------------------------------------- base & finish

def build_underpainting(color_source: np.ndarray, style: str) -> np.ndarray:
    """Coarse toned ground: a heavily downsampled/upsampled colour source.
    For watercolor it is mixed with off-white paper so washes stay light."""
    h, w = color_source.shape[:2]
    small = cv2.resize(color_source, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA)
    base = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    base = cv2.GaussianBlur(base, (0, 0), 3)
    if style == "watercolor":
        paper = np.empty_like(base)
        paper[:] = (252, 250, 244)
        base = cv2.addWeighted(base, 0.45, paper, 0.55, 0.0)
    return np.ascontiguousarray(base)


def _grain(shape: tuple[int, int], seed: int, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, 1.0, shape).astype(np.float32)
    return cv2.GaussianBlur(noise, (0, 0), sigma)


def finish_painting(
    canvas: np.ndarray, style: str, seed: Optional[int] = 0, labels: Optional[np.ndarray] = None
) -> np.ndarray:
    """Style-specific post-processing applied after all strokes are rendered."""
    if style not in STYLES:
        raise ValueError(f"Unknown style '{style}'.")
    seed = 0 if seed is None else int(seed)
    h, w = canvas.shape[:2]
    img = canvas.astype(np.float32)

    if style == "impressionist":
        g = _grain((h, w), seed, 0.8)
        img += (g * 6.0)[:, :, None]
    elif style == "oil":
        gray = cv2.GaussianBlur(cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), 1.0)
        emboss = np.array([[-2, -1, 0], [-1, 0, 1], [0, 1, 2]], dtype=np.float32) / 8.0
        relief = cv2.filter2D(gray, cv2.CV_32F, emboss)  # light from the top-left
        img += (relief * 0.9)[:, :, None]
        img += (_grain((h, w), seed, 0.7) * 5.0)[:, :, None]
    elif style == "watercolor":
        img = cv2.GaussianBlur(img, (0, 0), 1.2)
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] *= 0.85
        img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
        img = img * 0.9 + 255.0 * 0.1
        if labels is not None and labels.shape == (h, w):
            # Median-filter the labels first so texture noise does not create
            # spurious borders; darken only along the larger region boundaries.
            lab = cv2.medianBlur(labels.astype(np.uint8), 7)
            k = np.ones((3, 3), np.uint8)
            border = (cv2.dilate(lab, k) != cv2.erode(lab, k)).astype(np.float32)
            border = cv2.GaussianBlur(border, (0, 0), 1.0)
            img *= (1.0 - 0.14 * border)[:, :, None]
        paper = 1.0 + 0.035 * _grain((h, w), seed, 1.5) / 0.3
        img *= np.clip(paper, 0.85, 1.15)[:, :, None]
    return np.ascontiguousarray(np.clip(np.rint(img), 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- pipeline

def paint(
    target: np.ndarray,
    edges: np.ndarray,
    params: PaintingParams,
    color_source: Optional[np.ndarray] = None,
) -> PaintingResult:
    """Generate and render strokes (no optimisation, no finish).

    ``color_source`` is where stroke colours come from: pass the K-means
    quantised image to paint with the reduced palette, otherwise ``target``.
    """
    params.validate()
    if color_source is None or not params.palette_enabled():
        color_source = target
    rng = np.random.default_rng(params.seed)
    orientation, magnitude = compute_orientation_field(target)
    strokes = generate_strokes(target, color_source, edges, params, rng, orientation, magnitude)
    base = build_underpainting(color_source, params.style)
    canvas = render_strokes(base, strokes)
    return PaintingResult(base, strokes, canvas, color_source, orientation, magnitude)
