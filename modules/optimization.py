"""Greedy, budgeted stroke optimisation.

Objective (documented, reproducible): edge-weighted mean squared error between
the stroke canvas P and the target photograph T, with RGB values in [0, 1]::

    E(P) = sum_x w(x) * sum_c (P_c(x) - T_c(x))^2  /  (3 * sum_x w(x))
    w(x) = 1 + edge_weight * proximity(x)

``proximity`` is 1 on Canny edges and falls to 0 within a few pixels, so
errors near object boundaries count more. ``edge_weight = 0`` gives plain MSE.

Each iteration:
1. Sample an image block with probability proportional to its current error,
   then a pixel inside it.
2. Select the top-most (most recently drawn, hence most visible) stroke whose
   footprint covers that pixel.
3. Propose ``candidates`` modified versions of that stroke: colour re-fit to the
   target along the stroke, position shift, rotation, length/width scaling,
   or a combination.
4. For each candidate, re-render *exactly* the affected rectangle from the base
   layer (all overlapping strokes, in order) and compute the change in E.
5. Accept the best candidate only if it strictly lowers E; otherwise keep the
   stroke unchanged.

Because rejected moves change nothing and accepted moves lower E, E is
non-increasing. Limitations: it is a local greedy search on a fixed stroke
order with a small budget; it does not add/remove strokes, reorder them, or
optimise the style post-process (E is measured before ``finish_painting``).
A lower E means "closer to the photo", not "better painting"; edits are
bounded in size (see ``_propose``) so strokes stay strokes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Callable, Optional, Sequence

import numpy as np

from .edge_detection import edge_proximity
from .painting import MaskCache, Stroke, render_region, stroke_bboxes

MAX_ITERATIONS = 2000
BLOCK = 16


@dataclass
class OptimizationResult:
    strokes: list[Stroke]
    canvas: np.ndarray
    error_before: float
    error_after: float
    iterations: int
    accepted: int
    candidates_evaluated: int
    history: list[float] = field(default_factory=list)  # E after each iteration
    seconds: float = 0.0

    @property
    def improvement_pct(self) -> float:
        if self.error_before <= 0:
            return 0.0
        return 100.0 * (self.error_before - self.error_after) / self.error_before


def objective_weights(edges: np.ndarray, edge_weight: float = 1.0, radius: int = 3) -> np.ndarray:
    if edge_weight < 0:
        raise ValueError("edge_weight must be >= 0.")
    return (1.0 + edge_weight * edge_proximity(edges, radius)).astype(np.float32)


def weighted_error_map(canvas: np.ndarray, target: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per-pixel w(x) * sum_c (P_c - T_c)^2 with values scaled to [0, 1]."""
    diff = (canvas.astype(np.float32) - target.astype(np.float32)) / 255.0
    return weights * np.einsum("ijk,ijk->ij", diff, diff)


def objective(canvas: np.ndarray, target: np.ndarray, weights: np.ndarray) -> float:
    if canvas.shape != target.shape or canvas.shape[:2] != weights.shape:
        raise ValueError("canvas, target and weights must have matching shapes.")
    denom = 3.0 * float(weights.sum())
    if denom <= 0:
        raise ValueError("Weights must have a positive sum.")
    return float(weighted_error_map(canvas, target, weights).sum(dtype=np.float64) / denom)


def _block_errors(err: np.ndarray) -> np.ndarray:
    h, w = err.shape
    ph, pw = -h % BLOCK, -w % BLOCK
    padded = np.pad(err, ((0, ph), (0, pw)))
    return padded.reshape(padded.shape[0] // BLOCK, BLOCK, padded.shape[1] // BLOCK, BLOCK).sum(axis=(1, 3))


def _mean_color_along(s: Stroke, target: np.ndarray, n: int = 9) -> tuple[int, int, int]:
    """Mean target colour sampled at ``n`` points evenly spaced along the polyline."""
    h, w = target.shape[:2]
    pts = s.points.astype(np.float64)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        samples = pts[:1]
    else:
        t = np.linspace(0.0, cum[-1], n)
        samples = np.stack([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])], axis=1)
    xs = np.clip(np.rint(samples[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.rint(samples[:, 1]).astype(int), 0, h - 1)
    c = target[ys, xs].astype(np.float64).mean(axis=0)
    return int(round(c[0])), int(round(c[1])), int(round(c[2]))


def _propose(s: Stroke, target: np.ndarray, rng: np.random.Generator, w_lo: int, w_hi: int) -> Stroke:
    """One random candidate edit. Edits are bounded (shift ~1 width, rotation
    ~20 degrees, length x0.7-1.4, width within [w_lo, w_hi]) so the optimiser
    refines strokes but cannot turn them into a photo-like smear."""
    h, w = target.shape[:2]
    kind = int(rng.integers(0, 5))
    c = s
    if kind in (0, 4):  # colour re-fit (mean target colour under the stroke) + small noise
        r, g, b = _mean_color_along(c, target)
        noise = rng.normal(0.0, 4.0, 3)
        new_mean = np.array([r, g, b], np.float64) + noise
        if c.color2 is None:
            c = replace(c, color=tuple(int(np.clip(round(v), 0, 255)) for v in new_mean))
        else:
            # Two-tone stroke: move both ends by the same amount (keeps its gradient).
            shift = new_mean - (np.array(c.color, np.float64) + np.array(c.color2, np.float64)) / 2.0
            c = replace(
                c,
                color=tuple(int(np.clip(round(v + d), 0, 255)) for v, d in zip(c.color, shift)),
                color2=tuple(int(np.clip(round(v + d), 0, 255)) for v, d in zip(c.color2, shift)),
            )
    if kind in (1, 4):  # position shift (centre kept inside the image)
        step = max(1.0, s.width * 0.75)
        dx, dy = rng.normal(0, step, 2)
        ctr = c.center
        dx = float(np.clip(ctr[0] + dx, 0, w - 1) - ctr[0])
        dy = float(np.clip(ctr[1] + dy, 0, h - 1) - ctr[1])
        c = c.translated(dx, dy)
    if kind == 2:  # orientation
        c = c.rotated(float(np.clip(rng.normal(0.0, 0.35), -0.6, 0.6)))
    if kind == 3:  # size
        ls = float(np.clip(np.exp(rng.normal(0.0, 0.25)), 0.7, 1.4))
        ws = float(np.exp(rng.normal(0.0, 0.25)))
        c = replace(c.scaled(ls), width=int(np.clip(round(c.width * ws), w_lo, w_hi)))
    if kind == 4:
        c = c.rotated(float(np.clip(rng.normal(0.0, 0.2), -0.4, 0.4)))
    return c


def optimize_strokes(
    target: np.ndarray,
    base: np.ndarray,
    strokes: Sequence[Stroke],
    canvas: np.ndarray,
    edges: np.ndarray,
    iterations: int = 150,
    candidates: int = 4,
    edge_weight: float = 1.0,
    seed: Optional[int] = 0,
    time_limit_s: float = 60.0,
    progress: Optional[Callable[[int, int, float], None]] = None,
    cache: Optional[MaskCache] = None,
) -> OptimizationResult:
    """Greedy hill-climbing over individual stroke parameters (see module doc).

    ``canvas`` must equal ``render_strokes(base, strokes)``. Inputs are not
    modified; the optimised stroke list and canvas are returned.
    """
    if not 0 <= iterations <= MAX_ITERATIONS:
        raise ValueError(f"iterations must be in [0, {MAX_ITERATIONS}].")
    if not 1 <= candidates <= 16:
        raise ValueError("candidates must be in [1, 16].")
    if target.shape != base.shape or target.shape != canvas.shape or target.shape[:2] != edges.shape:
        raise ValueError("target, base, canvas and edges must have matching shapes.")

    t0 = time.perf_counter()
    h, w = target.shape[:2]
    rng = np.random.default_rng(seed)
    strokes = list(strokes)
    canvas = canvas.copy()
    weights = objective_weights(edges, edge_weight)
    denom = 3.0 * float(weights.sum())
    err = weighted_error_map(canvas, target, weights)
    total = float(err.sum(dtype=np.float64))
    error_before = total / denom
    history: list[float] = []
    accepted = evaluated = done = 0

    if not strokes or iterations == 0:
        return OptimizationResult(strokes, canvas, error_before, error_before, 0, 0, 0, [], time.perf_counter() - t0)

    if cache is None:
        cache = MaskCache()
    bboxes = stroke_bboxes(strokes)
    # Width bounds per stroke, fixed from the initial painting (keeps brush scale).
    w_lo = [max(1, s.width // 2) for s in strokes]
    w_hi = [max(2, s.width * 2) for s in strokes]
    blocks = _block_errors(err)

    for it in range(iterations):
        if time.perf_counter() - t0 > time_limit_s:
            break
        if progress and it % 25 == 0:
            progress(it, iterations, total / denom)
        done += 1
        flat = blocks.ravel().astype(np.float64)
        s_flat = flat.sum()
        if s_flat <= 0:
            history.append(total / denom)
            break
        b = int(rng.choice(flat.size, p=flat / s_flat))
        by, bx = divmod(b, blocks.shape[1])
        px = int(min(w - 1, bx * BLOCK + rng.integers(0, BLOCK)))
        py = int(min(h - 1, by * BLOCK + rng.integers(0, BLOCK)))
        covering = np.flatnonzero(
            (bboxes[:, 0] <= px) & (bboxes[:, 2] > px) & (bboxes[:, 1] <= py) & (bboxes[:, 3] > py)
        )
        if covering.size == 0:
            history.append(total / denom)
            continue
        i = int(covering[-1])
        old = strokes[i]
        old_bbox = bboxes[i].copy()

        best_delta, best = 0.0, None
        for _ in range(candidates):
            cand = _propose(old, target, rng, w_lo[i], w_hi[i])
            cb = np.array(cand.bbox(), dtype=np.int32)
            rx0, ry0 = max(0, min(old_bbox[0], cb[0])), max(0, min(old_bbox[1], cb[1]))
            rx1, ry1 = min(w, max(old_bbox[2], cb[2])), min(h, max(old_bbox[3], cb[3]))
            if rx0 >= rx1 or ry0 >= ry1:
                continue
            strokes[i], bboxes[i] = cand, cb
            patch = render_region(base, strokes, bboxes, (rx0, ry0, rx1, ry1), cache)
            strokes[i], bboxes[i] = old, old_bbox
            evaluated += 1
            new_err = weighted_error_map(patch, target[ry0:ry1, rx0:rx1], weights[ry0:ry1, rx0:rx1])
            delta = float(new_err.sum(dtype=np.float64) - err[ry0:ry1, rx0:rx1].sum(dtype=np.float64))
            if delta < best_delta - 1e-9:
                if best is not None:
                    cache.discard(best[0])
                best_delta, best = delta, (cand, cb, (rx0, ry0, rx1, ry1), patch, new_err)
            else:
                cache.discard(cand)

        if best is not None:
            cand, cb, (rx0, ry0, rx1, ry1), patch, new_err = best
            cache.discard(old)
            strokes[i], bboxes[i] = cand, cb
            canvas[ry0:ry1, rx0:rx1] = patch
            err[ry0:ry1, rx0:rx1] = new_err
            total += best_delta
            accepted += 1
            # Refresh only the error blocks touched by the accepted change.
            bb0, bb1 = ry0 // BLOCK, (ry1 - 1) // BLOCK + 1
            bc0, bc1 = rx0 // BLOCK, (rx1 - 1) // BLOCK + 1
            blocks[bb0:bb1, bc0:bc1] = _block_errors(err[bb0 * BLOCK : bb1 * BLOCK, bc0 * BLOCK : bc1 * BLOCK])
        history.append(total / denom)

    # Recompute exactly (avoids accumulated floating-point drift in `total`).
    error_after = objective(canvas, target, weights)
    return OptimizationResult(
        strokes, canvas, error_before, error_after, done, accepted, evaluated, history, time.perf_counter() - t0
    )
