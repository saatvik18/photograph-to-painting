"""K-means colour quantisation (scikit-learn)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning

MIN_CLUSTERS = 2
MAX_CLUSTERS = 32


@dataclass
class QuantizationResult:
    quantized: np.ndarray  # (H, W, 3) uint8 RGB, every pixel replaced by its centre
    labels: np.ndarray  # (H, W) int32 cluster index
    palette: np.ndarray  # (k, 3) uint8 RGB, sorted by luminance (dark -> light)

    @property
    def n_colors(self) -> int:
        return int(self.palette.shape[0])


def smooth_labels(labels: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Median-filter a label map to remove speckle from textured regions.

    Labels are sorted by palette luminance, so the median of neighbouring
    labels is a neighbouring (similar-brightness) cluster. ``ksize`` must be odd.
    """
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError("ksize must be an odd integer >= 3.")
    if labels.max(initial=0) > 255:
        raise ValueError("At most 256 labels are supported.")
    return cv2.medianBlur(labels.astype(np.uint8), ksize).astype(np.int32)


def kmeans_quantize(
    img: np.ndarray, n_clusters: int = 8, sample_size: int = 20_000, seed: int = 0, smooth: int = 0
) -> QuantizationResult:
    """Cluster pixel colours with K-means and map every pixel to its centre.

    K-means is fitted on a random subsample of at most ``sample_size`` pixels
    (for CPU speed) and then used to label every pixel. If the image contains
    fewer distinct colours than ``n_clusters``, the cluster count is reduced so
    K-means does not produce duplicate/empty centres.
    """
    if not MIN_CLUSTERS <= n_clusters <= MAX_CLUSTERS:
        raise ValueError(f"n_clusters must be in [{MIN_CLUSTERS}, {MAX_CLUSTERS}]; got {n_clusters}.")
    if img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        raise ValueError(f"Expected a non-empty (H, W, 3) image; got {img.shape}.")
    h, w = img.shape[:2]
    pixels = img.reshape(-1, 3).astype(np.float32)

    rng = np.random.default_rng(seed)
    if pixels.shape[0] > sample_size:
        sample = pixels[rng.choice(pixels.shape[0], sample_size, replace=False)]
    else:
        sample = pixels
    n_unique = np.unique(sample.astype(np.uint8), axis=0).shape[0]
    k = max(1, min(n_clusters, n_unique))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = KMeans(n_clusters=k, n_init=3, max_iter=100, random_state=seed)
        model.fit(sample)
        labels = model.predict(pixels)

    centres = np.clip(np.rint(model.cluster_centers_), 0, 255).astype(np.uint8)
    # Sort palette by luminance so the swatch display is stable and readable.
    lum = centres.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    order = np.argsort(lum, kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(k)
    palette = centres[order]
    labels = remap[labels].astype(np.int32).reshape(h, w)
    if smooth:
        labels = smooth_labels(labels, smooth)

    quantized = palette[labels]
    return QuantizationResult(np.ascontiguousarray(quantized), labels, palette)


def palette_swatch(palette: np.ndarray, swatch: int = 40) -> np.ndarray:
    """Render the palette as a horizontal strip of square swatches (RGB uint8)."""
    if palette.ndim != 2 or palette.shape[1] != 3 or palette.shape[0] == 0:
        raise ValueError("palette must have shape (k, 3) with k >= 1.")
    strip = np.repeat(palette[np.newaxis, :, :], swatch, axis=0)
    return np.ascontiguousarray(np.repeat(strip, swatch, axis=1))
