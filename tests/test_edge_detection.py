import numpy as np
import pytest

from modules.color_segmentation import kmeans_quantize, palette_swatch
from modules.edge_detection import canny_edges, detect_edges, edge_proximity, sensitivity_to_thresholds


def test_canny_shape_dtype_values(scene):
    e = canny_edges(scene, 50, 150)
    assert e.shape == scene.shape[:2] and e.dtype == np.uint8
    assert set(np.unique(e)).issubset({0, 255})
    assert e.any()


def test_flat_image_has_no_edges():
    flat = np.full((64, 64, 3), 128, np.uint8)
    assert not detect_edges(flat, 1.0).any()


def test_sensitivity_monotonic(scene):
    lo, hi = sensitivity_to_thresholds(0.0), sensitivity_to_thresholds(1.0)
    assert lo[1] > hi[1] and lo[0] < lo[1]
    noisy = np.clip(scene + np.random.default_rng(0).normal(0, 20, scene.shape), 0, 255).astype(np.uint8)
    assert (detect_edges(noisy, 1.0) > 0).sum() >= (detect_edges(noisy, 0.0) > 0).sum()
    with pytest.raises(ValueError):
        sensitivity_to_thresholds(1.5)
    with pytest.raises(ValueError):
        canny_edges(scene, 200, 100)


def test_edge_proximity_range():
    e = np.zeros((30, 30), np.uint8)
    e[15, :] = 255
    p = edge_proximity(e, radius=4)
    assert p.dtype == np.float32 and p.shape == e.shape
    assert p[15, 10] == pytest.approx(1.0) and p[0, 0] == 0.0
    assert 0.0 < p[17, 10] < 1.0
    assert not edge_proximity(np.zeros((5, 5), np.uint8)).any()


# ---- colour segmentation -------------------------------------------------

def test_kmeans_quantize_basic(scene):
    q = kmeans_quantize(scene, 6, seed=0)
    assert q.quantized.shape == scene.shape and q.quantized.dtype == np.uint8
    assert q.labels.shape == scene.shape[:2]
    assert q.palette.shape == (6, 3)
    # Every output pixel is a palette colour, consistent with its label.
    assert np.array_equal(q.quantized, q.palette[q.labels])
    assert len(np.unique(q.quantized.reshape(-1, 3), axis=0)) <= 6


def test_kmeans_deterministic(scene):
    a, b = kmeans_quantize(scene, 5, seed=3), kmeans_quantize(scene, 5, seed=3)
    assert np.array_equal(a.quantized, b.quantized)


def test_kmeans_recovers_exact_colours_and_reduces_k():
    img = np.zeros((20, 20, 3), np.uint8)
    img[:, 10:] = (250, 10, 10)
    q = kmeans_quantize(img, 8, seed=0)  # only 2 distinct colours exist
    assert q.n_colors == 2
    assert np.array_equal(q.quantized, img)


def test_kmeans_invalid_args(scene):
    with pytest.raises(ValueError):
        kmeans_quantize(scene, 1)
    with pytest.raises(ValueError):
        kmeans_quantize(np.zeros((4, 4), np.uint8), 3)


def test_palette_swatch():
    s = palette_swatch(np.array([[0, 0, 0], [255, 255, 255]], np.uint8), swatch=10)
    assert s.shape == (10, 20, 3) and s[0, 15, 0] == 255


def test_smooth_labels_removes_speckle():
    from modules.color_segmentation import smooth_labels

    rng = np.random.default_rng(0)
    lab = np.zeros((40, 40), np.int32)
    lab[:, 20:] = 3
    noisy = lab.copy()
    flip = rng.random(lab.shape) < 0.08
    noisy[flip] = rng.integers(0, 4, flip.sum())
    sm = smooth_labels(noisy, 5)
    changes = lambda a: int((a[:, 1:] != a[:, :-1]).sum() + (a[1:] != a[:-1]).sum())
    assert changes(sm) < changes(noisy) / 3
    assert sm.dtype == np.int32 and sm.shape == lab.shape
    with pytest.raises(ValueError):
        smooth_labels(noisy, 4)


def test_kmeans_smooth_option(scene):
    noisy = np.clip(scene + np.random.default_rng(1).normal(0, 25, scene.shape), 0, 255).astype(np.uint8)
    raw = kmeans_quantize(noisy, 6, seed=0)
    smooth = kmeans_quantize(noisy, 6, seed=0, smooth=5)
    assert np.array_equal(raw.palette, smooth.palette)
    assert np.array_equal(smooth.quantized, smooth.palette[smooth.labels])
    edges = lambda q: int((q.labels[:, 1:] != q.labels[:, :-1]).sum())
    assert edges(smooth) < edges(raw)
