"""Edge-aware, error-driven multi-scale brush-stroke painting.

Algorithm (classical CV, CPU only). It follows the layered approach of
Hertzmann, "Painterly Rendering with Curved Brush Strokes of Multiple Sizes"
(SIGGRAPH 1998), adapted and extended:

1. Orientation field: Sobel gradients -> Gaussian-smoothed structure tensor.
   Strokes run *perpendicular* to the dominant gradient, i.e. along edges.
2. Coarse-to-fine layers with brush widths ``2x, 1x, 0.5x`` (plus ``~0.27x``
   when detail preservation is high) of a base width that scales with image
   size. For each layer a reference image is made by blurring the photo in
   proportion to the brush size.
3. Error-driven placement: the canvas is divided into cells about one brush
   width wide. The first layer covers every cell; later layers place a stroke
   only in cells whose mean colour error against that layer's reference exceeds
   a threshold set by *detail preservation* (lower near Canny edges). So broad,
   smooth regions keep large strokes and fine structures get small ones.
4. Curved strokes: from each seed (the worst pixel in its cell) a stroke is
   traced in both directions along the orientation field, smoothed by a
   style-specific curvature filter. Tracing stops when the stroke would:
   enter a Canny edge, reach a colour differing from the stroke colour by more
   than a tolerance (*edge awareness*), reach a pixel the canvas already matches
   better than this stroke would, leave the image, or exceed its maximum
   length (shorter in high-gradient areas).
5. Rendering: anti-aliased thick polylines drawn on a tile covering the whole
   stroke footprint. Watercolor strokes use a soft (Gaussian-blurred) mask and
   partial opacity. Rendering is local and deterministic, so the optimiser can
   re-render any region exactly.
6. Finish: style texture only. Impasto relief is computed from a stroke
   *height map* (not by embossing the photo), watercolor gets pigment
   granulation and paper grain, and optional outlines use long Canny edge
   chains only (never K-means region borders).

The three styles are *simulated* looks, not physical models of paint.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Sequence

import cv2
import numpy as np

from .edge_detection import edge_proximity
from .preprocessing import to_gray

MAX_STROKES_LIMIT = 80_000
ProgressFn = Optional[Callable[[str, float], None]]


@dataclass(frozen=True)
class StyleSpec:
    key: str
    label: str
    description: str
    width_mult: float  # brush width multiplier
    length_mult: float  # max stroke length, in brush widths
    alpha: float  # stroke opacity
    softness: float  # Gaussian mask sigma as a fraction of width (0 = hard edge)
    curvature: float  # 0..1, how strongly strokes follow the orientation field per step
    value_jitter: float  # std of shared RGB offset, fraction of 255
    hue_jitter: float  # std of per-channel offset, fraction of 255
    bristle: float  # max bristle-line contrast (scaled by texture strength)
    layer_scales: tuple[float, ...]  # brush widths relative to base, coarse -> fine
    layer_passes: tuple[int, ...]  # passes per layer (watercolor glazes)
    fine_scale: float  # extra finest layer added when detail >= fine_detail_min
    fine_detail_min: float
    ground: str  # "toned" (blurred photo) or "paper" (off-white)
    smooth_reference: bool  # paint from an edge-preserving smoothed photo (washes)
    relief: float  # impasto relief amplitude (x texture)
    edge_thin: float  # how much strokes thin near edges (x edge awareness)
    ground_wash: float  # watercolor: opacity of the initial wash on the paper


STYLES: dict[str, StyleSpec] = {
    "impressionist": StyleSpec(
        key="impressionist",
        label="Impressionist",
        description="Visible, directional, curved strokes of varied length with lively broken colour; "
        "large strokes in broad areas, small ones on details.",
        width_mult=0.9,
        length_mult=5.0,
        alpha=1.0,
        softness=0.0,
        curvature=0.5,
        value_jitter=0.055,
        hue_jitter=0.03,
        bristle=0.0,
        layer_scales=(2.0, 1.0, 0.5),
        layer_passes=(1, 1, 1),
        fine_scale=0.28,
        fine_detail_min=0.45,
        ground="toned",
        smooth_reference=False,
        relief=0.45,
        edge_thin=0.35,
        ground_wash=0.0,
    ),
    "oil": StyleSpec(
        key="oil",
        label="Oil-inspired",
        description="Opaque, directional strokes in coarse, medium and fine layers with bristle texture and "
        "impasto relief from the stroke height map.",
        width_mult=1.0,
        length_mult=3.2,
        alpha=1.0,
        softness=0.0,
        curvature=0.75,
        value_jitter=0.025,
        hue_jitter=0.012,
        bristle=0.16,
        layer_scales=(2.2, 1.1, 0.55),
        layer_passes=(1, 1, 1),
        fine_scale=0.28,
        fine_detail_min=0.45,
        ground="toned",
        smooth_reference=False,
        relief=1.0,
        edge_thin=0.35,
        ground_wash=0.0,
    ),
    "watercolor": StyleSpec(
        key="watercolor",
        label="Watercolor-inspired",
        description="Soft translucent washes glazed on white paper, painted from an edge-preserving smoothed "
        "photo, with restrained pigment granulation. Outlines optional.",
        width_mult=1.2,
        length_mult=3.0,
        alpha=0.45,
        softness=0.15,
        curvature=0.4,
        value_jitter=0.012,
        hue_jitter=0.008,
        bristle=0.0,
        layer_scales=(2.0, 1.0, 0.5),
        layer_passes=(2, 1, 1),
        fine_scale=0.35,
        fine_detail_min=0.6,
        ground="paper",
        smooth_reference=True,
        relief=0.0,
        edge_thin=0.6,
        ground_wash=0.5,
    ),
}

PAPER_RGB = (250, 248, 242)


@dataclass
class PaintingParams:
    style: str = "impressionist"
    stroke_scale: float = 1.0  # multiplies the base brush width (which scales with image size)
    detail: float = 0.6  # 0..1: more and finer strokes where the canvas misses detail
    density: float = 1.0  # 0.25..3: seed-grid density (cells per brush width squared)
    texture: float = 0.5  # 0..1: bristle / relief / granulation / grain strength
    edge_awareness: float = 0.7  # 0..1: how strictly strokes stop at edges and colour changes
    randomness: float = 0.3  # 0..1: jitter of seed position, direction, length, colour
    use_palette: bool = False  # snap stroke colours to the K-means palette
    outlines: bool = False  # watercolor only: soft outlines along long Canny edges
    seed: Optional[int] = 0  # None -> non-deterministic
    max_strokes: int = 40_000

    def validate(self) -> None:
        if self.style not in STYLES:
            raise ValueError(f"Unknown style '{self.style}'. Choose from {list(STYLES)}.")
        checks = {
            "stroke_scale": (self.stroke_scale, 0.3, 3.0),
            "detail": (self.detail, 0.0, 1.0),
            "density": (self.density, 0.25, 3.0),
            "texture": (self.texture, 0.0, 1.0),
            "edge_awareness": (self.edge_awareness, 0.0, 1.0),
            "randomness": (self.randomness, 0.0, 1.0),
        }
        for name, (v, lo, hi) in checks.items():
            if not (isinstance(v, (int, float)) and math.isfinite(v) and lo <= v <= hi):
                raise ValueError(f"{name} must be in [{lo}, {hi}]; got {v}.")
        if not 1 <= int(self.max_strokes) <= MAX_STROKES_LIMIT:
            raise ValueError(f"max_strokes must be in [1, {MAX_STROKES_LIMIT}].")

    @property
    def spec(self) -> StyleSpec:
        return STYLES[self.style]


# ---------------------------------------------------------------- strokes

@dataclass(slots=True)
class Stroke:
    """A (possibly curved) brush stroke: a polyline of float points."""

    points: np.ndarray  # (k, 2) float32, global (x, y); k >= 2
    width: int
    color: tuple[int, int, int]  # RGB
    alpha: float = 1.0
    bristle: float = 0.0
    softness: float = 0.0

    @staticmethod
    def line(cx: float, cy: float, angle: float, ext_fwd: float, ext_back: float, width: int,
             color: tuple[int, int, int], alpha: float = 1.0, bristle: float = 0.0,
             softness: float = 0.0) -> "Stroke":
        dx, dy = math.cos(angle), math.sin(angle)
        pts = np.array([[cx - dx * ext_back, cy - dy * ext_back], [cx + dx * ext_fwd, cy + dy * ext_fwd]],
                       dtype=np.float32)
        return Stroke(pts, int(width), color, alpha, bristle, softness)

    def ipoints(self) -> np.ndarray:
        return np.rint(self.points).astype(np.int32)

    def endpoints(self) -> tuple[int, int, int, int]:
        p = self.ipoints()
        return int(p[0, 0]), int(p[0, 1]), int(p[-1, 0]), int(p[-1, 1])

    def pad(self) -> int:
        p = self.width // 2 + 2
        if self.softness > 0:
            # OpenCV's float Gaussian kernel radius is ~4 sigma.
            p += int(math.ceil(4.0 * max(0.3, self.softness * self.width))) + 1
        return p

    def bbox(self, ip: Optional[np.ndarray] = None) -> tuple[int, int, int, int]:
        """Conservative footprint (x0, y0, x1, y1), end-exclusive, global coords."""
        p = self.ipoints() if ip is None else ip
        pad = self.pad()
        lo, hi = p.min(axis=0), p.max(axis=0)
        return int(lo[0]) - pad, int(lo[1]) - pad, int(hi[0]) + pad + 1, int(hi[1]) + pad + 1

    @property
    def center(self) -> np.ndarray:
        return self.points.mean(axis=0)

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.points, axis=0), axis=1).sum())

    def translated(self, dx: float, dy: float) -> "Stroke":
        return replace(self, points=(self.points + np.array([dx, dy], np.float32)).astype(np.float32))

    def rotated(self, theta: float) -> "Stroke":
        c, s = math.cos(theta), math.sin(theta)
        ctr = self.center
        rel = self.points - ctr
        rot = np.stack([rel[:, 0] * c - rel[:, 1] * s, rel[:, 0] * s + rel[:, 1] * c], axis=1)
        return replace(self, points=(rot + ctr).astype(np.float32))

    def scaled(self, length_factor: float) -> "Stroke":
        ctr = self.center
        return replace(self, points=((self.points - ctr) * length_factor + ctr).astype(np.float32))


@dataclass
class LayerStats:
    width: float
    passes: int
    cells: int
    strokes: int
    mean_length: float


@dataclass
class PaintingResult:
    base: np.ndarray  # ground the strokes are drawn on
    strokes: list[Stroke]
    canvas: np.ndarray  # base + strokes (before style finish)
    orientation: np.ndarray = field(repr=False)
    magnitude: np.ndarray = field(repr=False)
    layers: list[LayerStats] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    base_width: float = 0.0
    cache: Optional["MaskCache"] = field(default=None, repr=False)  # stroke masks, reusable by the optimiser


# ---------------------------------------------------------------- orientation

def compute_orientation_field(
    img: np.ndarray, sigma: Optional[float] = None, flat_threshold: float = 0.03
) -> tuple[np.ndarray, np.ndarray]:
    """Return (stroke_angle, gradient_magnitude) maps of shape (H, W), float32.

    Sobel gradients -> structure tensor smoothed with a Gaussian of ``sigma``
    px; the stroke direction is perpendicular to the dominant gradient.
    Magnitude is normalised to [0, 1] by its 99th percentile. Where it is below
    ``flat_threshold`` the direction is undefined and a 45-degree default is
    returned (tracing keeps the previous direction there instead).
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

    mag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 1.0)
    p99 = float(np.percentile(mag, 99)) if mag.size else 0.0
    mag = np.clip(mag / p99, 0.0, 1.0) if p99 > 1e-8 else np.zeros_like(mag)
    stroke_angle = np.where(mag < flat_threshold, np.float32(np.pi / 4.0), stroke_angle)
    return stroke_angle.astype(np.float32), mag.astype(np.float32)


# ---------------------------------------------------------------- generation helpers

def base_brush_width(shape: Sequence[int], params: PaintingParams) -> float:
    """Base brush width in px: ~1/110 of the longest side, times scale and style multiplier."""
    return float(params.stroke_scale * max(shape[0], shape[1]) / 110.0 * params.spec.width_mult)


def layer_plan(shape: Sequence[int], params: PaintingParams) -> list[tuple[float, int]]:
    """List of (brush width px, passes), coarse to fine."""
    spec = params.spec
    bw = base_brush_width(shape, params)
    plan = [(max(1.5, bw * s), p) for s, p in zip(spec.layer_scales, spec.layer_passes)]
    if params.detail >= spec.fine_detail_min:
        plan.append((max(1.5, bw * spec.fine_scale), 1))
    # Drop layers that collapsed to the same minimum width.
    out: list[tuple[float, int]] = []
    for w, p in plan:
        if not out or w < out[-1][0] - 0.25:
            out.append((w, p))
    return out


def _cell_stats(err: np.ndarray, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per g x g cell: mean error and (x, y) of the max-error pixel."""
    h, w = err.shape
    ph, pw = -h % g, -w % g
    e = np.pad(err, ((0, ph), (0, pw)), constant_values=-1.0)
    gh, gw = e.shape[0] // g, e.shape[1] // g
    blocks = e.reshape(gh, g, gw, g).transpose(0, 2, 1, 3).reshape(gh, gw, g * g)
    valid = blocks >= 0
    mean = np.where(valid, blocks, 0).sum(axis=2) / np.maximum(valid.sum(axis=2), 1)
    am = blocks.argmax(axis=2)
    ys = np.arange(gh)[:, None] * g + am // g
    xs = np.arange(gw)[None, :] * g + am % g
    return mean, np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)


def _cell_max(img: np.ndarray, g: int, shape: tuple[int, int]) -> np.ndarray:
    """Max of ``img`` over each g x g cell, cropped to ``shape`` cells."""
    h, w = img.shape
    ph, pw = -h % g, -w % g
    e = np.pad(img, ((0, ph), (0, pw)))
    out = e.reshape(e.shape[0] // g, g, e.shape[1] // g, g).max(axis=(1, 3))
    return out[: shape[0], : shape[1]]


def _trace(
    seeds: np.ndarray, d0: np.ndarray, step: np.ndarray, max_steps: np.ndarray, ref: np.ndarray,
    canvas: Optional[np.ndarray], colors: np.ndarray, orientation: np.ndarray, magnitude: np.ndarray,
    edge_mask: Optional[np.ndarray], color_tol: float, curvature: float, flat_thr: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised one-directional stroke tracing for N seeds.

    Returns (points (N, S+1, 2), n_points (N,)). See module doc for stop rules.
    """
    n = seeds.shape[0]
    h, w = ref.shape[:2]
    s_max = int(max_steps.max()) if n else 0
    pts = np.empty((n, s_max + 1, 2), np.float32)
    pts[:, 0] = seeds
    npts = np.ones(n, np.int32)
    if n == 0 or s_max == 0:
        return pts, npts
    pos = seeds.astype(np.float32).copy()
    d = d0.astype(np.float32).copy()
    sx = np.clip(np.rint(pos[:, 0]).astype(np.int32), 0, w - 1)
    sy = np.clip(np.rint(pos[:, 1]).astype(np.int32), 0, h - 1)
    prev_edge = edge_mask[sy, sx] if edge_mask is not None else np.zeros(n, bool)
    active = max_steps > 0
    ref_f = ref.astype(np.float32) if ref.dtype != np.float32 else ref
    can_f = canvas.astype(np.float32) if canvas is not None and canvas.dtype != np.float32 else canvas

    for k in range(1, s_max + 1):
        if not active.any():
            break
        idx = np.flatnonzero(active)
        nxt = pos[idx] + d[idx] * step[idx, None]
        xi = np.rint(nxt[:, 0]).astype(np.int32)
        yi = np.rint(nxt[:, 1]).astype(np.int32)
        inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        xc, yc = np.clip(xi, 0, w - 1), np.clip(yi, 0, h - 1)
        stop = ~inside | (k > max_steps[idx])
        if edge_mask is not None:
            on_edge = edge_mask[yc, xc]
            stop |= on_edge & ~prev_edge[idx]
        else:
            on_edge = np.zeros(idx.size, bool)
        r = ref_f[yc, xc]
        dcol = np.sqrt(((r - colors[idx]) ** 2).sum(axis=1))
        stop |= dcol > color_tol
        if can_f is not None and k > 1:
            dcan = np.sqrt(((r - can_f[yc, xc]) ** 2).sum(axis=1))
            stop |= dcan < dcol
        go = ~stop
        gi = idx[go]
        pts[gi, k] = nxt[go]
        npts[gi] += 1
        pos[gi] = nxt[go]
        prev_edge[gi] = on_edge[go]
        active[idx[stop]] = False
        # Update direction for continuing strokes.
        if gi.size:
            a = orientation[yc[go], xc[go]]
            nd = np.stack([np.cos(a), np.sin(a)], axis=1)
            flip = (nd * d[gi]).sum(axis=1) < 0
            nd[flip] *= -1.0
            flat = magnitude[yc[go], xc[go]] < flat_thr
            nd[flat] = d[gi][flat]
            nd = curvature * nd + (1.0 - curvature) * d[gi]
            nd /= np.maximum(np.linalg.norm(nd, axis=1, keepdims=True), 1e-6)
            d[gi] = nd
    return pts, npts


def _nearest_palette(colors: np.ndarray, palette: np.ndarray) -> np.ndarray:
    p = palette.astype(np.float32)
    d = ((colors[:, None, :] - p[None, :, :]) ** 2).sum(axis=2)
    return p[d.argmin(axis=1)]


def build_ground(target: np.ndarray, style: str, wash_reference: Optional[np.ndarray] = None) -> np.ndarray:
    """Ground under the strokes.

    * "toned": heavily down/up-sampled photo (a classic imprimatura).
    * "paper": off-white paper; if ``wash_reference`` (an edge-preserving
      smoothed photo) is given, a 35% first wash of it is laid down so gaps
      between strokes show the local wash colour instead of bright paper
      halos. The wash keeps sharp object boundaries (no global blur).
    """
    h, w = target.shape[:2]
    spec = STYLES[style]
    if spec.ground == "paper":
        g = np.empty_like(target)
        g[:] = PAPER_RGB
        if wash_reference is not None and spec.ground_wash > 0:
            g = cv2.addWeighted(g, 1.0 - spec.ground_wash, wash_reference, spec.ground_wash, 0.0)
        return g
    small = cv2.resize(target, (max(1, w // 16), max(1, h // 16)), interpolation=cv2.INTER_AREA)
    base = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(cv2.GaussianBlur(base, (0, 0), 3))


# Backwards-compatible name used by earlier code/tests.
build_underpainting = build_ground


# ---------------------------------------------------------------- generation

def paint(
    target: np.ndarray,
    edges: np.ndarray,
    params: PaintingParams,
    palette: Optional[np.ndarray] = None,
    progress: ProgressFn = None,
) -> PaintingResult:
    """Generate and render strokes layer by layer (no optimisation, no finish).

    ``palette`` (k, 3) is only used when ``params.use_palette`` is true.
    """
    params.validate()
    if target.ndim != 3 or target.shape[2] != 3 or target.dtype != np.uint8:
        raise ValueError("target must be an RGB uint8 image.")
    if target.shape[:2] != edges.shape:
        raise ValueError("target and edges must share the same height/width.")
    if params.use_palette and (palette is None or len(palette) == 0):
        raise ValueError("use_palette is set but no palette was provided.")

    spec = params.spec
    h, w = target.shape[:2]
    rng = np.random.default_rng(params.seed)
    ea, rnd, det = params.edge_awareness, params.randomness, params.detail
    bw = base_brush_width(target.shape, params)
    orientation, magnitude = compute_orientation_field(target, sigma=max(2.0, 0.5 * bw))
    # Flat regions have no reliable gradient direction: use a smooth, seeded,
    # slowly varying field around 45 degrees instead of one uniform angle.
    flat = magnitude < 0.03
    if flat.any():
        nseed = 0 if params.seed is None else int(params.seed)
        drift = _noise((h, w), nseed + 101, max(8.0, max(h, w) / 10.0))
        flat_field = np.float32(np.pi / 4.0) + (0.35 + 0.5 * rnd) * drift
        orientation = np.where(flat, flat_field, orientation).astype(np.float32)
    prox = edge_proximity(edges, radius=max(2, int(round(bw / 2))))
    edge_mask = None
    if ea > 0:
        edge_mask = cv2.dilate((edges > 0).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

    ref_src = target
    if spec.smooth_reference:
        # Edge-preserving smoothing flattens texture into washes but keeps
        # object boundaries (used only as the colour reference for strokes).
        ref_src = cv2.edgePreservingFilter(target, flags=cv2.RECURS_FILTER, sigma_s=40, sigma_r=0.3)

    base = build_ground(target, params.style, ref_src if spec.smooth_reference else None)
    canvas = base.copy()
    cache = MaskCache()
    strokes: list[Stroke] = []
    layers: list[LayerStats] = []
    warnings: list[str] = []
    color_tol = 22.0 + 110.0 * (1.0 - ea)
    threshold = 40.0 * (1.0 - 0.85 * det) + 3.0
    plan = layer_plan(target.shape, params)
    total_passes = sum(p for _, p in plan)
    done_passes = 0
    budget_warned = False

    for li, (lw, passes) in enumerate(plan):
        ref = cv2.GaussianBlur(ref_src, (0, 0), max(0.5, 0.5 * lw)).astype(np.float32)
        g = max(2, int(round(lw * 0.9 / math.sqrt(params.density))))
        layer_count, layer_cells, lengths = 0, 0, []
        for pi in range(passes):
            if progress:
                progress(f"Layer {li + 1}/{len(plan)} (brush {lw:.1f}px, pass {pi + 1})",
                         done_passes / max(total_passes, 1))
            first = li == 0 and pi == 0
            diff = canvas.astype(np.float32) - ref
            err = np.sqrt((diff * diff).sum(axis=2))
            mean, sx, sy = _cell_stats(err, g)
            if first:
                sel = np.ones(mean.shape, bool)
            else:
                cell_prox = _cell_max(prox, g, mean.shape)
                t_cell = threshold * (1.0 - 0.5 * ea * cell_prox)
                if lw < bw * 0.9:
                    # Layers finer than the base brush are for *structure*: away
                    # from edges they need a much larger error, so photo noise and
                    # fine texture (grass, gravel) do not attract tiny strokes.
                    t_cell = t_cell * (1.0 + 2.0 * (1.0 - cell_prox))
                sel = mean > t_cell
            ys_c, xs_c = np.nonzero(sel)
            layer_cells += int(sel.sum())
            remaining = int(params.max_strokes) - len(strokes)
            if ys_c.size > remaining:
                if not budget_warned:
                    warnings.append(
                        f"Stroke budget ({params.max_strokes:,}) reached in layer {li + 1}; "
                        "the highest-error cells were painted first and the rest skipped. "
                        "Raise 'max strokes' or lower density/detail for full coverage."
                    )
                    budget_warned = True
                order = np.argsort(-mean[ys_c, xs_c], kind="stable")[: max(remaining, 0)]
                ys_c, xs_c = ys_c[order], xs_c[order]
            n = ys_c.size
            done_passes += 1
            if n == 0:
                continue

            seeds = np.stack([sx[ys_c, xs_c], sy[ys_c, xs_c]], axis=1).astype(np.float32)
            seeds += (rng.random((n, 2)).astype(np.float32) - 0.5) * (0.5 * rnd * lw)
            seeds[:, 0] = np.clip(seeds[:, 0], 0, w - 1)
            seeds[:, 1] = np.clip(seeds[:, 1], 0, h - 1)
            xi = np.rint(seeds[:, 0]).astype(np.int32)
            yi = np.rint(seeds[:, 1]).astype(np.int32)

            colors = ref[yi, xi].copy()
            if params.use_palette:
                colors = _nearest_palette(colors, palette)
            jit = (rng.normal(0, spec.value_jitter * 255, (n, 1)) + rng.normal(0, spec.hue_jitter * 255, (n, 3)))
            colors = np.clip(colors + (0.4 + rnd) * jit.astype(np.float32), 0, 255)

            p = prox[yi, xi]
            m = magnitude[yi, xi]
            widths = np.maximum(1, np.rint(lw * (1.0 - spec.edge_thin * ea * p) * (1 + 0.3 * rnd * rng.uniform(-1, 1, n))))
            max_len = spec.length_mult * lw * (1.0 - 0.5 * m) * (1.0 + 0.4 * rnd * rng.uniform(-1, 1, n))
            step = np.maximum(1.0, 0.5 * widths).astype(np.float32)
            half_steps = np.maximum(1, np.floor(max_len / 2.0 / step)).astype(np.int32)

            a0 = orientation[yi, xi] + rng.normal(0, 0.05 + 0.35 * rnd, n).astype(np.float32)
            d0 = np.stack([np.cos(a0), np.sin(a0)], axis=1).astype(np.float32)
            cmp_canvas = None if first else canvas
            fwd, nf = _trace(seeds, d0, step, half_steps, ref, cmp_canvas, colors, orientation, magnitude,
                             edge_mask, color_tol, spec.curvature)
            back, nb = _trace(seeds, -d0, step, half_steps, ref, cmp_canvas, colors, orientation, magnitude,
                              edge_mask, color_tol, spec.curvature)

            colors_i = np.rint(colors).astype(np.int32)
            alphas = np.clip(spec.alpha * (1.0 + 0.15 * rnd * rng.uniform(-1, 1, n)), 0.05, 1.0)
            bristle = spec.bristle * params.texture
            new: list[Stroke] = []
            for i in rng.permutation(n):
                b = back[i, 1:nb[i]][::-1]
                pts = np.concatenate([b, fwd[i, :nf[i]]], axis=0)
                if pts.shape[0] < 2:
                    pts = np.repeat(pts, 2, axis=0)
                new.append(Stroke(
                    points=np.ascontiguousarray(pts, dtype=np.float32),
                    width=int(widths[i]),
                    color=(int(colors_i[i, 0]), int(colors_i[i, 1]), int(colors_i[i, 2])),
                    alpha=float(alphas[i]) if spec.alpha < 1.0 else 1.0,
                    bristle=bristle if widths[i] >= 3 else 0.0,
                    softness=spec.softness,
                ))
            for s in new:
                render_stroke(canvas, s, cache=cache)
            lengths.extend(((nf - 1) + (nb - 1)) * step)
            strokes.extend(new)
            layer_count += len(new)
        layers.append(LayerStats(lw, passes, layer_cells, layer_count, float(np.mean(lengths)) if lengths else 0.0))

    if progress:
        progress("Strokes rendered", 1.0)
    return PaintingResult(base, strokes, canvas, orientation, magnitude, layers, warnings, bw, cache)


# ---------------------------------------------------------------- rendering

def stroke_mask(s: Stroke, ip: Optional[np.ndarray] = None,
                bb: Optional[tuple[int, int, int, int]] = None) -> np.ndarray:
    """Coverage x opacity of a stroke as a uint8 tile covering ``s.bbox()``.

    An anti-aliased thick polyline is rasterised into the tile; soft strokes
    are Gaussian-blurred (sigma = softness * width). The tile covers the whole
    footprint, so the mask never depends on where the stroke is composited.
    """
    ip = s.ipoints() if ip is None else ip
    bx0, by0, bx1, by1 = s.bbox(ip) if bb is None else bb
    mask = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
    local = (ip - np.array([bx0, by0], np.int32)).reshape(-1, 1, 2)
    cv2.polylines(mask, [local], False, 255, int(s.width), cv2.LINE_AA)
    if s.softness <= 0 and s.alpha >= 1.0:
        return mask
    m = mask.astype(np.float32)
    if s.softness > 0:
        m = cv2.GaussianBlur(m, (0, 0), max(0.3, s.softness * s.width))
    return np.clip(np.rint(m * float(s.alpha)), 0, 255).astype(np.uint8)


class MaskCache:
    """Maps stroke objects to their masks (identity-checked, so a recycled
    ``id`` can never return a stale mask)."""

    def __init__(self) -> None:
        self._d: dict[int, tuple[Stroke, np.ndarray, tuple[int, int, int, int]]] = {}

    def get(self, s: Stroke) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        e = self._d.get(id(s))
        if e is not None and e[0] is s:
            return e[1], e[2]
        ip = s.ipoints()
        bb = s.bbox(ip)
        m = stroke_mask(s, ip, bb)
        self._d[id(s)] = (s, m, bb)
        return m, bb

    def discard(self, s: Stroke) -> None:
        e = self._d.get(id(s))
        if e is not None and e[0] is s:
            del self._d[id(s)]

    def __len__(self) -> int:
        return len(self._d)


def _composite(canvas: np.ndarray, color: tuple[int, int, int], mask: np.ndarray,
               bb: tuple[int, int, int, int], ox: int, oy: int) -> None:
    bx0, by0, bx1, by1 = bb
    ch, cw = canvas.shape[:2]
    x0, y0 = max(bx0 - ox, 0), max(by0 - oy, 0)
    x1, y1 = min(bx1 - ox, cw), min(by1 - oy, ch)
    if x0 >= x1 or y0 >= y1:
        return
    tx0, ty0 = x0 + ox - bx0, y0 + oy - by0
    m = mask[ty0:ty0 + (y1 - y0), tx0:tx0 + (x1 - x0)]
    a = m.astype(np.float32)[:, :, None] * np.float32(1.0 / 255.0)
    under = canvas[y0:y1, x0:x1].astype(np.float32)
    out = under + (np.array(color, np.float32) - under) * a
    canvas[y0:y1, x0:x1] = np.rint(out).astype(np.uint8)


def render_stroke(canvas: np.ndarray, s: Stroke, ox: int = 0, oy: int = 0,
                  cache: Optional[MaskCache] = None) -> None:
    """Composite one stroke in place. ``canvas`` covers global pixels from (ox, oy).

    out = under + (colour - under) * mask/255, evaluated identically whether
    the stroke is drawn on the full canvas or on a patch, which makes exact
    local re-rendering possible during optimisation.
    """
    if cache is not None:
        m, bb = cache.get(s)
    else:
        ip = s.ipoints()
        bb = s.bbox(ip)
        m = stroke_mask(s, ip, bb)
    _composite(canvas, s.color, m, bb, ox, oy)


def render_strokes(base: np.ndarray, strokes: Sequence[Stroke], cache: Optional[MaskCache] = None) -> np.ndarray:
    canvas = np.ascontiguousarray(base.copy())
    for s in strokes:
        render_stroke(canvas, s, cache=cache)
    return canvas


def stroke_bboxes(strokes: Sequence[Stroke]) -> np.ndarray:
    if not strokes:
        return np.zeros((0, 4), dtype=np.int32)
    return np.array([s.bbox() for s in strokes], dtype=np.int32)


def render_region(
    base: np.ndarray, strokes: Sequence[Stroke], bboxes: np.ndarray, rect: tuple[int, int, int, int],
    cache: Optional[MaskCache] = None,
) -> np.ndarray:
    """Re-render global rectangle ``rect`` = (x0, y0, x1, y1) from the base layer,
    compositing (in order) only the strokes whose footprint intersects it."""
    x0, y0, x1, y1 = rect
    patch = base[y0:y1, x0:x1].copy()
    if len(strokes):
        hit = (bboxes[:, 0] < x1) & (bboxes[:, 2] > x0) & (bboxes[:, 1] < y1) & (bboxes[:, 3] > y0)
        for i in np.flatnonzero(hit):
            render_stroke(patch, strokes[i], x0, y0, cache)
    return patch


# ---------------------------------------------------------------- finish

def _noise(shape: tuple[int, int], seed: int, sigma: float) -> np.ndarray:
    """Zero-mean, unit-std smoothed noise."""
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(0.0, 1.0, shape).astype(np.float32), (0, 0), sigma)
    sd = float(n.std())
    return n / sd if sd > 1e-8 else n


def render_height_map(strokes: Sequence[Stroke], shape: tuple[int, int], seed: int = 0) -> np.ndarray:
    """Paint height (float32, 0..1): later opaque strokes cover earlier ones and
    each stroke gets its own height. Strokes with ``bristle > 0`` also get two
    grooves along the stroke (offset polylines), simulating brush hairs."""
    rng = np.random.default_rng(seed + 7919)
    heights = rng.uniform(0.55, 1.0, len(strokes))
    hm = np.zeros(shape, np.uint8)
    for s, hv in zip(strokes, heights):
        v = int(hv * 230)
        ip = s.ipoints().reshape(-1, 1, 2)
        cv2.polylines(hm, [ip], False, v, int(s.width), cv2.LINE_8)
        if s.bristle > 0 and s.width >= 3:
            pts = s.points
            tang = np.gradient(pts, axis=0)
            tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
            normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1) * (s.width / 4.0)
            groove = int(v * (1.0 - 2.5 * s.bristle))
            for sign in (1.0, -1.0):
                q = np.rint(pts + sign * normal).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(hm, [q], False, groove, 1, cv2.LINE_8)
    return hm.astype(np.float32) / 255.0


def long_edge_mask(edges: np.ndarray, min_length: int) -> np.ndarray:
    """Keep only Canny edge chains with at least ``min_length`` pixels."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((edges > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_length
    return keep[lab]


def finish_painting(
    canvas: np.ndarray,
    params: PaintingParams,
    edges: Optional[np.ndarray] = None,
    strokes: Optional[Sequence[Stroke]] = None,
) -> np.ndarray:
    """Style-specific texture applied after all strokes are rendered.

    No global blur is applied. Watercolor outlines (optional) follow long
    Canny edge chains only; K-means region borders are never used.
    """
    params.validate()
    spec = params.spec
    seed = 0 if params.seed is None else int(params.seed)
    tex = float(params.texture)
    h, w = canvas.shape[:2]
    img = canvas.astype(np.float32)

    if spec.key in ("impressionist", "oil"):
        if strokes and tex > 0 and spec.relief > 0:
            hm = cv2.GaussianBlur(render_height_map(strokes, (h, w), seed), (0, 0), 0.8)
            gx = cv2.Sobel(hm, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(hm, cv2.CV_32F, 0, 1, ksize=3)
            shade = np.clip(-(gx + gy) * 22.0 * spec.relief * tex, -45, 45)  # light from top-left
            img += shade[:, :, None]
        img += (_noise((h, w), seed, 0.7) * 3.5 * tex)[:, :, None]  # canvas grain
    elif spec.key == "watercolor":
        paper = np.array(PAPER_RGB, np.float32)
        pigment = paper - img  # how much colour was deposited
        # Restrained pigment variation: mostly low-frequency "flow" density
        # changes, a little fine granulation, and a faint paper tooth.
        flow = _noise((h, w), seed, max(4.0, max(h, w) / 120.0))
        gran = _noise((h, w), seed + 1, 1.0)
        dens = 1.0 + tex * (0.06 * flow + 0.04 * gran)
        img = paper - pigment * np.clip(dens, 0.75, 1.25)[:, :, None]
        img *= np.clip(1.0 + 0.012 * tex * _noise((h, w), seed + 2, 0.8), 0.95, 1.05)[:, :, None]
        if params.outlines and edges is not None:
            keep = long_edge_mask(edges, max(20, int(0.035 * max(h, w))))
            line = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 0.7)
            line = np.clip(line * 2.0, 0.0, 1.0)
            img *= (1.0 - 0.38 * line)[:, :, None]
    return np.ascontiguousarray(np.clip(np.rint(img), 0, 255).astype(np.uint8))
