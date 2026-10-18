"""Shared deterministic synthetic test images (no external photos needed)."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_scene(h: int = 120, w: int = 160, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Gradient background with a red disc and a green rectangle (RGB uint8)."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.stack(
        [xx * 200 // max(w - 1, 1) + 30, yy * 200 // max(h - 1, 1) + 30, np.full_like(xx, 120)], axis=-1
    ).astype(np.uint8)
    img = np.ascontiguousarray(img)
    cv2.circle(img, (w // 3, h // 2), min(h, w) // 4, (220, 40, 40), -1)
    cv2.rectangle(img, (w * 3 // 5, h // 5), (w * 9 // 10, h * 4 // 5), (30, 160, 60), -1)
    if noise > 0:
        rng = np.random.default_rng(seed)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


@pytest.fixture
def scene() -> np.ndarray:
    return make_scene()
