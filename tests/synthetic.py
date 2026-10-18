"""Deterministic synthetic test images (no external photographs required)."""

from __future__ import annotations

import cv2
import numpy as np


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


def make_cottage_scene(w: int = 960, h: int = 640, seed: int = 0) -> np.ndarray:
    """Procedural landscape with fine structures: a cottage (roof, windows, door,
    chimney), a tree with busy foliage and thin branches, a fence and a
    textured field. Used to check detail preservation and busy-texture
    behaviour. RGB uint8, fully deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    s = w / 960.0
    img = np.zeros((h, w, 3), np.float32)

    # Sky gradient with soft clouds.
    t = np.linspace(0, 1, int(h * 0.55))[:, None]
    sky = (1 - t) * np.array([110, 160, 220]) + t * np.array([200, 222, 240])
    img[: sky.shape[0]] = sky[:, None, :]
    clouds = np.zeros((h, w), np.float32)
    for _ in range(7):
        cx, cy = rng.integers(0, w), rng.integers(int(0.05 * h), int(0.35 * h))
        cv2.ellipse(clouds, (int(cx), int(cy)), (int(rng.integers(60, 140) * s), int(rng.integers(18, 35) * s)),
                    0, 0, 360, 1.0, -1)
    clouds = cv2.GaussianBlur(clouds, (0, 0), 14 * s)
    img += clouds[:, :, None] * (250 - img) * 0.8

    # Hills.
    hills = np.array([[0, int(0.50 * h)], [int(0.25 * w), int(0.40 * h)], [int(0.55 * w), int(0.47 * h)],
                      [int(0.80 * w), int(0.38 * h)], [w, int(0.46 * h)], [w, h], [0, h]], np.int32)
    cv2.fillPoly(img, [hills], (95, 130, 100))

    # Textured field (busy, noisy texture -> noisy K-means boundaries).
    field = np.array([[0, int(0.58 * h)], [w, int(0.55 * h)], [w, h], [0, h]], np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [field], 1)
    tex = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 1.2)
    tex2 = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 6)
    grass = np.stack([80 + 30 * tex + 20 * tex2, 140 + 40 * tex + 25 * tex2, 60 + 20 * tex], axis=-1)
    img[mask > 0] = grass[mask > 0]

    # Path.
    path = np.array([[int(0.47 * w), h], [int(0.62 * w), h], [int(0.545 * w), int(0.66 * h)],
                     [int(0.515 * w), int(0.66 * h)]], np.int32)
    cv2.fillPoly(img, [path], (200, 180, 140))

    # Cottage.
    x0, x1, y0, y1 = int(0.42 * w), int(0.68 * w), int(0.42 * h), int(0.67 * h)
    cv2.rectangle(img, (x0, y0), (x1, y1), (232, 220, 190), -1)
    roof = np.array([[x0 - int(20 * s), y0], [x1 + int(20 * s), y0], [x1 - int(20 * s), int(0.30 * h)],
                     [x0 + int(20 * s), int(0.30 * h)]], np.int32)
    cv2.fillPoly(img, [roof], (150, 55, 45))
    for yy in range(int(0.30 * h) + 8, y0, max(3, int(9 * s))):  # shingle lines
        cv2.line(img, (x0 - int(20 * s), yy), (x1 + int(20 * s), yy), (110, 40, 35), max(1, int(1.5 * s)))
    cv2.rectangle(img, (x1 - int(70 * s), int(0.22 * h)), (x1 - int(45 * s), int(0.32 * h)), (120, 60, 50), -1)
    for wx in (x0 + int(30 * s), x1 - int(80 * s)):  # windows with frames and muntins
        cv2.rectangle(img, (wx, y0 + int(30 * s)), (wx + int(50 * s), y0 + int(80 * s)), (250, 250, 245), -1)
        cv2.rectangle(img, (wx + 4, y0 + int(30 * s) + 4), (wx + int(50 * s) - 4, y0 + int(80 * s) - 4),
                      (40, 60, 100), -1)
        cv2.line(img, (wx + int(25 * s), y0 + int(30 * s)), (wx + int(25 * s), y0 + int(80 * s)), (250, 250, 245), 2)
        cv2.line(img, (wx, y0 + int(55 * s)), (wx + int(50 * s), y0 + int(55 * s)), (250, 250, 245), 2)
    dx = (x0 + x1) // 2
    cv2.rectangle(img, (dx - int(18 * s), y1 - int(70 * s)), (dx + int(18 * s), y1), (100, 60, 35), -1)

    # Fence (thin posts).
    for fx in range(int(0.70 * w), int(0.98 * w), max(6, int(16 * s))):
        cv2.rectangle(img, (fx, int(0.62 * h)), (fx + max(2, int(4 * s)), int(0.70 * h)), (235, 235, 230), -1)
    cv2.line(img, (int(0.70 * w), int(0.645 * h)), (int(0.98 * w), int(0.645 * h)), (235, 235, 230), max(2, int(3 * s)))

    # Tree: trunk, thin branches and busy foliage of many small leaf clusters.
    tx, ty = int(0.22 * w), int(0.72 * h)
    cv2.rectangle(img, (tx - int(10 * s), int(0.42 * h)), (tx + int(10 * s), ty), (85, 60, 40), -1)
    for _ in range(14):
        a = rng.uniform(-2.6, -0.5)
        L = rng.uniform(40, 110) * s
        sy = int(rng.uniform(0.30, 0.50) * h)
        cv2.line(img, (tx, sy), (int(tx + np.cos(a) * L), int(sy + np.sin(a) * L)), (75, 55, 38), max(1, int(3 * s)))
    for _ in range(int(900 * s * s)):
        r = rng.uniform(0, 1) ** 0.6
        a = rng.uniform(0, 2 * np.pi)
        cx = int(tx + np.cos(a) * r * 130 * s)
        cy = int(0.30 * h + np.sin(a) * r * 95 * s)
        g = rng.uniform(0.6, 1.25)
        cv2.circle(img, (cx, cy), int(rng.integers(3, 9) * s) + 1, (40 * g, 105 * g, 45 * g), -1)

    img += rng.normal(0, 3, img.shape)
    return np.ascontiguousarray(np.clip(np.rint(img), 0, 255).astype(np.uint8))
