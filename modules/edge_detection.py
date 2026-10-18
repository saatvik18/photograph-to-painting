"""Canny edge detection and edge-derived helper maps."""

from __future__ import annotations

import cv2
import numpy as np

from .preprocessing import to_gray


def sensitivity_to_thresholds(sensitivity: float) -> tuple[int, int]:
    """Map a user-facing sensitivity in [0, 1] to Canny (low, high) thresholds.

    Higher sensitivity -> lower thresholds -> more edges. The mapping is linear:
    ``high = 250 - 220 * sensitivity`` (so 250 .. 30) and ``low = high // 2``
    (the usual 1:2 hysteresis ratio).
    """
    if not 0.0 <= sensitivity <= 1.0:
        raise ValueError(f"Edge sensitivity must be in [0, 1]; got {sensitivity}.")
    high = int(round(250 - 220 * sensitivity))
    return max(1, high // 2), high


def canny_edges(
    img: np.ndarray, low: int, high: int, blur_ksize: int = 5
) -> np.ndarray:
    """Canny edge map of an RGB (or grayscale) uint8 image.

    Returns a uint8 array (H, W) with values 0 or 255. A Gaussian pre-blur of
    ``blur_ksize`` (odd, or 0 to disable) suppresses noise edges.
    """
    if low < 0 or high <= 0 or low > high:
        raise ValueError(f"Invalid Canny thresholds low={low}, high={high}.")
    if blur_ksize and blur_ksize % 2 == 0:
        raise ValueError("blur_ksize must be odd or 0.")
    gray = img if img.ndim == 2 else to_gray(img)
    if blur_ksize:
        gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    return cv2.Canny(gray, int(low), int(high), L2gradient=True)


def detect_edges(img: np.ndarray, sensitivity: float = 0.5) -> np.ndarray:
    low, high = sensitivity_to_thresholds(sensitivity)
    return canny_edges(img, low, high)


def edge_proximity(edges: np.ndarray, radius: int = 4) -> np.ndarray:
    """Soft map in [0, 1] that is 1 on edges and decays to 0 within ~``radius`` px.

    Computed with a distance transform: ``prox = max(0, 1 - d / radius)`` where
    ``d`` is the Euclidean distance to the nearest edge pixel.
    """
    if radius <= 0:
        raise ValueError("radius must be positive.")
    if not np.any(edges):
        return np.zeros(edges.shape, dtype=np.float32)
    non_edge = np.where(edges > 0, 0, 255).astype(np.uint8)
    dist = cv2.distanceTransform(non_edge, cv2.DIST_L2, 3)
    return np.clip(1.0 - dist / float(radius), 0.0, 1.0).astype(np.float32)
