import math
import time

import numpy as np
import pytest

from modules.evaluation import Timer, edge_preservation, evaluate, mse, psnr, ssim


def test_mse_known_values():
    a = np.zeros((4, 4, 3), np.uint8)
    b = np.full((4, 4, 3), 10, np.uint8)
    assert mse(a, a) == 0.0
    assert mse(a, b) == pytest.approx(100.0)
    c = a.copy()
    c[0, 0, 0] = 48  # one of 48 values differs by 48 -> 48^2 / 48 = 48
    assert mse(a, c) == pytest.approx(48.0)


def test_mse_no_uint8_overflow():
    a = np.zeros((2, 2, 3), np.uint8)
    b = np.full((2, 2, 3), 255, np.uint8)
    assert mse(a, b) == pytest.approx(255.0 ** 2)


def test_psnr():
    a = np.zeros((4, 4, 3), np.uint8)
    assert psnr(a, a) == math.inf
    assert psnr(a, np.full_like(a, 10)) == pytest.approx(10 * math.log10(255 ** 2 / 100))


def test_ssim_identity_and_degradation(scene):
    assert ssim(scene, scene) == pytest.approx(1.0)
    noisy = np.clip(scene + np.random.default_rng(0).normal(0, 30, scene.shape), 0, 255).astype(np.uint8)
    assert ssim(scene, noisy) < 0.9


def test_ssim_too_small_returns_none():
    a = np.zeros((5, 5, 3), np.uint8)
    assert ssim(a, a) is None


def test_metric_input_validation():
    a = np.zeros((4, 4, 3), np.uint8)
    with pytest.raises(ValueError):
        mse(a, np.zeros((4, 5, 3), np.uint8))
    with pytest.raises(ValueError):
        mse(np.zeros((0, 0, 3), np.uint8), np.zeros((0, 0, 3), np.uint8))
    with pytest.raises(TypeError):
        mse([1, 2], [1, 2])


def test_edge_preservation(scene):
    perfect = edge_preservation(scene, scene)
    assert perfect.precision == pytest.approx(1.0) and perfect.recall == pytest.approx(1.0)
    assert perfect.f1 == pytest.approx(1.0)
    flat = np.full_like(scene, 128)
    lost = edge_preservation(scene, flat)
    assert lost.recall == 0.0 and lost.f1 == 0.0
    assert edge_preservation(flat, scene) is None  # undefined: reference has no edges
    shifted = np.roll(scene, 1, axis=1)
    assert edge_preservation(scene, shifted, tolerance=2).f1 > 0.9


def test_evaluate_report(scene):
    r = evaluate(scene, scene, n_strokes=123, processing_seconds=1.5)
    assert r.mse == 0 and r.ssim == pytest.approx(1.0) and r.edge_f1 == pytest.approx(1.0)
    assert r.n_strokes == 123 and r.processing_seconds == 1.5
    assert set(r.as_dict()) >= {"mse", "ssim", "edge_f1", "n_strokes", "processing_seconds"}


def test_timer():
    t = Timer()
    with t.section("a"):
        time.sleep(0.01)
    with t.section("a"):
        pass
    assert t.durations["a"] >= 0.009 and t.total == pytest.approx(t.durations["a"])
