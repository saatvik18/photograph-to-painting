"""End-to-end pipeline shared by the web backend, scripts and tests.

``prepare`` (preprocess -> Canny edges -> K-means) is separate from
``generate`` (strokes -> optimisation -> finish -> evaluation) so previews can
be computed without painting.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np

from .color_segmentation import QuantizationResult, kmeans_quantize
from .edge_detection import canny_edges, sensitivity_to_thresholds
from .evaluation import EvaluationReport, Timer, evaluate
from .optimization import OptimizationResult, optimize_strokes
from .painting import PaintingParams, finish_painting, paint
from .preprocessing import PreprocessConfig, preprocess

EVAL_CANNY = (50, 150)  # fixed thresholds so edge scores are comparable across settings
ProgressFn = Optional[Callable[[str, float], None]]


@dataclass(frozen=True)
class PrepareSettings:
    max_side: int = 960
    bilateral: bool = True
    edge_sensitivity: float = 0.5
    n_clusters: int = 8
    seed: int = 0


@dataclass
class Prepared:
    target: np.ndarray  # preprocessed RGB uint8
    edges: np.ndarray  # Canny, uint8 0/255
    quant: QuantizationResult  # K-means (labels smoothed for display)
    canny: tuple[int, int]
    bilateral_applied: bool = False  # True only if the bilateral filter actually ran


@dataclass
class GenerationResult:
    painting: np.ndarray
    report: EvaluationReport
    optimization: Optional[OptimizationResult]
    timings: dict[str, float]
    layers: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    base_width: float = 0.0


def prepare(original: np.ndarray, s: PrepareSettings) -> Prepared:
    target = preprocess(original, PreprocessConfig(max_side=int(s.max_side), apply_bilateral=bool(s.bilateral)))
    low, high = sensitivity_to_thresholds(float(s.edge_sensitivity))
    edges = canny_edges(target, low, high)
    quant = kmeans_quantize(target, int(s.n_clusters), seed=int(s.seed), smooth=5)
    return Prepared(target, edges, quant, (low, high), bilateral_applied=bool(s.bilateral))


def generate(
    prep: Prepared,
    params: PaintingParams,
    opt_iterations: int = 150,
    opt_candidates: int = 4,
    edge_weight: float = 1.0,
    progress: ProgressFn = None,
) -> GenerationResult:
    """Run strokes -> optimisation -> finish -> evaluation and time each stage.

    ``progress(stage, fraction)`` is called with genuine stage information:
    per painting layer/pass and every 25 optimisation iterations.
    """
    params.validate()
    timer = Timer()

    def p_paint(stage: str, frac: float) -> None:
        if progress:
            progress(stage, 0.05 + 0.55 * frac)

    def p_opt(it: int, total: int, err: float) -> None:
        if progress:
            progress(f"Optimising: iteration {it}/{total}", 0.6 + 0.3 * (it / max(total, 1)))

    with timer.section("Stroke generation + rendering"):
        pres = paint(prep.target, prep.edges, params, palette=prep.quant.palette, progress=p_paint)
    strokes, canvas, opt = pres.strokes, pres.canvas, None
    if opt_iterations > 0:
        with timer.section("Greedy optimisation"):
            opt = optimize_strokes(
                prep.target, pres.base, strokes, canvas, prep.edges, iterations=int(opt_iterations),
                candidates=int(opt_candidates), edge_weight=float(edge_weight), seed=params.seed,
                progress=p_opt, cache=pres.cache,
            )
        strokes, canvas = opt.strokes, opt.canvas
    pres.cache = None  # release stroke masks
    if progress:
        progress("Applying style finish", 0.92)
    with timer.section("Style finish"):
        painting = finish_painting(canvas, params, prep.edges, strokes)
    if progress:
        progress("Evaluating", 0.97)
    with timer.section("Evaluation"):
        report = evaluate(prep.target, painting, len(strokes), 0.0, *EVAL_CANNY)
    report.processing_seconds = timer.total
    return GenerationResult(
        painting=painting,
        report=report,
        optimization=opt,
        timings=dict(timer.durations),
        layers=[asdict(layer) for layer in pres.layers],
        warnings=list(pres.warnings),
        base_width=pres.base_width,
    )
