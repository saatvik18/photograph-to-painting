import math

import numpy as np
import pytest

from modules.edge_detection import detect_edges
from modules.optimization import objective, objective_weights, optimize_strokes
from modules.painting import (
    STYLES,
    PaintingParams,
    Stroke,
    build_underpainting,
    compute_orientation_field,
    estimate_stroke_count,
    finish_painting,
    paint,
    render_region,
    render_strokes,
    stroke_bboxes,
)

SMALL = dict(stroke_length=10.0, stroke_width=3.0, density=1.5)


@pytest.mark.parametrize("style", list(STYLES))
def test_paint_each_style_produces_valid_image(scene, style):
    edges = detect_edges(scene, 0.5)
    params = PaintingParams(style=style, seed=1, **SMALL)
    res = paint(scene, edges, params)
    assert len(res.strokes) == estimate_stroke_count(scene.shape, params) > 0
    out = finish_painting(res.canvas, style, 1)
    assert out.shape == scene.shape and out.dtype == np.uint8
    assert not np.array_equal(res.canvas, res.base)  # strokes actually changed the canvas


def test_seed_determinism_and_variation(scene):
    edges = detect_edges(scene, 0.5)
    a = paint(scene, edges, PaintingParams(seed=7, **SMALL)).canvas
    b = paint(scene, edges, PaintingParams(seed=7, **SMALL)).canvas
    c = paint(scene, edges, PaintingParams(seed=8, **SMALL)).canvas
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_orientation_follows_edges():
    # Horizontal boundary -> vertical gradient -> strokes should run horizontally.
    img = np.zeros((60, 60, 3), np.uint8)
    img[30:] = 255
    ang, mag = compute_orientation_field(img)
    a = ang[30, 30]
    assert abs(math.sin(a)) < 0.2
    assert mag[30, 30] > 0.5 and mag[5, 5] == 0.0


def test_render_single_stroke_colour_and_alpha():
    base = np.zeros((40, 40, 3), np.uint8)
    s = Stroke(20, 20, 0.0, 8, 8, 5, (200, 100, 50))
    out = render_strokes(base, [s])
    assert tuple(out[20, 20]) == (200, 100, 50)
    assert tuple(out[2, 2]) == (0, 0, 0)
    half = render_strokes(base, [Stroke(20, 20, 0.0, 8, 8, 5, (200, 100, 50), alpha=0.5)])
    assert tuple(half[20, 20]) == (100, 50, 25)


def test_stroke_partially_outside_canvas_is_clipped():
    base = np.zeros((20, 20, 3), np.uint8)
    out = render_strokes(base, [Stroke(-3, 10, 0.0, 10, 10, 3, (255, 255, 255))])
    assert out[10, 0].max() == 255 and out.shape == base.shape
    out2 = render_strokes(base, [Stroke(-100, -100, 0.0, 5, 5, 3, (255, 255, 255))])
    assert not out2.any()


def test_render_region_matches_full_render(scene):
    edges = detect_edges(scene, 0.5)
    for style in STYLES:
        res = paint(scene, edges, PaintingParams(style=style, seed=3, **SMALL))
        bb = stroke_bboxes(res.strokes)
        for rect in [(10, 10, 50, 40), (0, 0, 160, 120), (100, 70, 160, 120)]:
            x0, y0, x1, y1 = rect
            patch = render_region(res.base, res.strokes, bb, rect)
            assert np.array_equal(patch, res.canvas[y0:y1, x0:x1]), style


def test_edge_awareness_stops_strokes_at_boundary():
    # Left half black, right half white; vertical edge at x=40. Strokes centred
    # left of the edge should not extend past it when edge awareness is on.
    img = np.zeros((80, 80, 3), np.uint8)
    img[:, 40:] = 255
    edges = detect_edges(img, 0.5)

    def crossing(ea: float) -> float:
        p = PaintingParams(stroke_length=40, stroke_width=3, density=2.0, randomness=0.5, edge_awareness=ea, seed=0)
        res = paint(img, edges, p)
        n = 0
        for s in res.strokes:
            x0, _, x1, _ = s.endpoints()
            if 30 <= s.cx < 38 and max(x0, x1) > 42:
                n += 1
        return n

    assert crossing(1.0) < crossing(0.0)
    assert crossing(1.0) == 0


def test_invalid_params_rejected(scene):
    edges = detect_edges(scene, 0.5)
    for bad in [dict(style="cubist"), dict(stroke_length=0.5), dict(density=0), dict(randomness=2),
                dict(edge_awareness=-0.1), dict(max_strokes=0)]:
        with pytest.raises(ValueError):
            paint(scene, edges, PaintingParams(**bad))
    with pytest.raises(ValueError):
        paint(scene, edges[:10], PaintingParams())
    with pytest.raises(ValueError):
        finish_painting(scene, "cubist")


def test_watercolor_underpainting_is_lighter(scene):
    assert build_underpainting(scene, "watercolor").mean() > build_underpainting(scene, "impressionist").mean()


def test_max_strokes_cap(scene):
    p = PaintingParams(stroke_length=2, stroke_width=1, density=10, max_strokes=500)
    assert estimate_stroke_count(scene.shape, p) == 500


# ---- optimisation ---------------------------------------------------------

def test_optimization_never_increases_objective(scene):
    edges = detect_edges(scene, 0.5)
    res = paint(scene, edges, PaintingParams(seed=2, **SMALL))
    opt = optimize_strokes(scene, res.base, res.strokes, res.canvas, edges, iterations=80, candidates=4, seed=2)
    assert opt.error_after <= opt.error_before + 1e-12
    assert all(b <= a + 1e-9 for a, b in zip(opt.history, opt.history[1:]))
    assert opt.iterations == 80 and len(opt.history) == 80
    # Returned canvas is exactly the render of the returned strokes.
    assert np.array_equal(opt.canvas, render_strokes(res.base, opt.strokes))
    w = objective_weights(edges, 1.0)
    assert opt.error_after == pytest.approx(objective(opt.canvas, scene, w), rel=1e-9)


def test_optimization_strictly_improves_controlled_case():
    # Target: uniform orange. Initial strokes are painted blue -> colour re-fit
    # candidates must be accepted and reduce the objective substantially.
    target = np.zeros((48, 48, 3), np.uint8)
    target[:] = (240, 140, 20)
    base = np.full_like(target, 128)
    strokes = [Stroke(float(x), float(y), 0.0, 6, 6, 8, (20, 40, 220)) for y in range(4, 48, 8) for x in range(4, 48, 12)]
    canvas = render_strokes(base, strokes)
    edges = np.zeros(target.shape[:2], np.uint8)
    opt = optimize_strokes(target, base, strokes, canvas, edges, iterations=200, candidates=4, seed=0)
    assert opt.accepted > 0
    assert opt.error_after < 0.5 * opt.error_before


def test_optimization_zero_iterations_and_inputs_unchanged(scene):
    edges = detect_edges(scene, 0.5)
    res = paint(scene, edges, PaintingParams(seed=4, **SMALL))
    canvas_copy, first = res.canvas.copy(), res.strokes[0]
    opt0 = optimize_strokes(scene, res.base, res.strokes, res.canvas, edges, iterations=0)
    assert opt0.error_after == opt0.error_before and opt0.accepted == 0
    optimize_strokes(scene, res.base, res.strokes, res.canvas, edges, iterations=30, seed=4)
    assert np.array_equal(res.canvas, canvas_copy) and res.strokes[0] is first
    with pytest.raises(ValueError):
        optimize_strokes(scene, res.base, res.strokes, res.canvas, edges, iterations=-1)
    with pytest.raises(ValueError):
        optimize_strokes(scene, res.base, res.strokes, res.canvas, edges, candidates=0)
