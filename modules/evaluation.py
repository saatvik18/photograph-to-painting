"""Quantitative comparison between the painting and the (preprocessed) photo.

These metrics measure *fidelity* to the photograph - pixel error, structural
similarity and edge agreement. They do not measure artistic quality; a
painting that scores lower can still look better.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from dataclasses import dataclass, asdict
from typing import Iterator, Optional

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from .edge_detection import canny_edges

SSIM_MIN_SIDE = 7  # default SSIM window size in scikit-image


def _check_pair(a: np.ndarray, b: np.ndarray) -> None:
    if not isinstance(a, np.ndarray) or not isinstance(b, np.ndarray):
        raise TypeError("Inputs must be numpy arrays.")
    if a.size == 0 or b.size == 0:
        raise ValueError("Inputs must not be empty.")
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}.")


def mse(a: np.ndarray, b: np.ndarray) -> float:
    """Mean squared error over all pixels and channels, on the 0-255 scale."""
    _check_pair(a, b)
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(d * d))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB (inf for identical images)."""
    m = mse(a, b)
    return math.inf if m == 0 else 10.0 * math.log10(255.0 ** 2 / m)


def ssim(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """SSIM (scikit-image, 7x7 window, data_range=255, averaged over channels).

    Returns ``None`` when the image is smaller than the SSIM window.
    """
    _check_pair(a, b)
    if min(a.shape[:2]) < SSIM_MIN_SIDE:
        return None
    if a.ndim == 3:
        return float(structural_similarity(a, b, channel_axis=2, data_range=255))
    return float(structural_similarity(a, b, data_range=255))


@dataclass
class EdgeScore:
    precision: float  # fraction of painting edges within `tolerance` px of a photo edge
    recall: float  # fraction of photo edges within `tolerance` px of a painting edge
    f1: float


def edge_preservation(
    original: np.ndarray, painting: np.ndarray, low: int = 50, high: int = 150, tolerance: int = 2
) -> Optional[EdgeScore]:
    """Tolerance-based edge F1 score.

    Canny (same thresholds, same 5x5 pre-blur) is run on both images. An edge
    pixel counts as matched if the other edge map has an edge within
    ``tolerance`` pixels (square dilation of size 2*tolerance+1). Returns
    ``None`` if the original has no edges (score undefined).
    """
    _check_pair(original, painting)
    if tolerance < 0:
        raise ValueError("tolerance must be >= 0.")
    e_o = canny_edges(original, low, high) > 0
    e_p = canny_edges(painting, low, high) > 0
    n_o, n_p = int(e_o.sum()), int(e_p.sum())
    if n_o == 0:
        return None
    k = np.ones((2 * tolerance + 1, 2 * tolerance + 1), np.uint8)
    near_o = cv2.dilate(e_o.astype(np.uint8), k) > 0
    near_p = cv2.dilate(e_p.astype(np.uint8), k) > 0
    recall = float((e_o & near_p).sum()) / n_o
    precision = float((e_p & near_o).sum()) / n_p if n_p else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return EdgeScore(precision, recall, f1)


@dataclass
class EvaluationReport:
    mse: float
    psnr: float
    ssim: Optional[float]
    edge_precision: Optional[float]
    edge_recall: Optional[float]
    edge_f1: Optional[float]
    n_strokes: int
    processing_seconds: float

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate(
    original: np.ndarray,
    painting: np.ndarray,
    n_strokes: int,
    processing_seconds: float,
    canny_low: int = 50,
    canny_high: int = 150,
) -> EvaluationReport:
    es = edge_preservation(original, painting, canny_low, canny_high)
    return EvaluationReport(
        mse=mse(original, painting),
        psnr=psnr(original, painting),
        ssim=ssim(original, painting),
        edge_precision=None if es is None else es.precision,
        edge_recall=None if es is None else es.recall,
        edge_f1=None if es is None else es.f1,
        n_strokes=int(n_strokes),
        processing_seconds=float(processing_seconds),
    )


class Timer:
    """Collects named wall-clock durations (``time.perf_counter``)."""

    def __init__(self) -> None:
        self.durations: dict[str, float] = {}

    @contextmanager
    def section(self, name: str) -> Iterator[None]:
        t = time.perf_counter()
        try:
            yield
        finally:
            self.durations[name] = self.durations.get(name, 0.0) + time.perf_counter() - t

    @property
    def total(self) -> float:
        return float(sum(self.durations.values()))
