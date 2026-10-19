import math

import cv2
import numpy as np
import pytest

from modules.color_segmentation import kmeans_quantize
from modules.edge_detection import detect_edges, edge_proximity
from modules.evaluation import edge_preservation
from modules.optimization import objective, objective_weights, optimize_strokes
from modules.painting import (
    STYLES,
    MaskCache,
    PaintingParams,
    _vibrance,
    Stroke,
    build_ground,
    compute_orientation_field,
    finish_painting,
    layer_plan,
    long_edge_mask,
    paint,
    render_height_map,
    render_region,
    render_strokes,
    stroke_bboxes,
)
from modules.preprocessing import to_gray
from synthetic import make_cottage_scene

FAST = dict(stroke_scale=1.0, detail=0.6)


def _lum(img):
    return to_gray(img).astype(np.float32)


@pytest.mark.parametrize("style", list(STYLES))
def test_each_style_produces_valid_painting(cottage, style):
    edges = detect_edges(cottage, 0.5)
    params = PaintingParams(style=style, seed=1, **FAST)
    res = paint(cottage, edges, params)
    assert len(res.strokes) > 0 and len(res.layers) >= 3
    assert sum(l.strokes for l in res.layers) == len(res.strokes)
    assert res.canvas.shape == cottage.shape and res.canvas.dtype == np.uint8
    assert not np.array_equal(res.canvas, res.base)
    out = finish_painting(res.canvas, params, edges, res.strokes)
    assert out.shape == cottage.shape and out.dtype == np.uint8
    assert all(s.points.shape[0] >= 2 and s.width >= 1 for s in res.strokes)


def test_seed_determinism_and_variation(cottage):
    edges = detect_edges(cottage, 0.5)
    a = paint(cottage, edges, PaintingParams(seed=7)).canvas
    b = paint(cottage, edges, PaintingParams(seed=7)).canvas
    c = paint(cottage, edges, PaintingParams(seed=8)).canvas
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_orientation_follows_edges():
    img = np.zeros((60, 60, 3), np.uint8)
    img[30:] = 255  # horizontal boundary -> strokes should run horizontally
    ang, mag = compute_orientation_field(img)
    assert abs(math.sin(ang[30, 30])) < 0.2
    assert mag[30, 30] > 0.5 and mag[5, 5] == 0.0


def test_curved_strokes_follow_a_circle():
    # Concentric rings: strokes traced along the field should bend.
    h = w = 160
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx - 80, yy - 80)
    img = np.repeat((127 + 100 * np.sin(r / 6.0)).astype(np.uint8)[:, :, None], 3, axis=2)
    res = paint(img, np.zeros((h, w), np.uint8), PaintingParams(style="oil", edge_awareness=0.0, seed=0))
    turning = []
    for s in res.strokes:
        if s.points.shape[0] >= 4:
            d = np.diff(s.points, axis=0)
            a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            turning.append(abs(a[-1] - a[0]))
    assert turning and np.mean(turning) > 0.05  # strokes are genuinely curved


def test_layer_plan_coarse_to_fine():
    p = PaintingParams(style="impressionist", detail=0.8)
    plan = layer_plan((640, 960), p)
    widths = [w for w, _ in plan]
    assert widths == sorted(widths, reverse=True) and len(widths) == 4
    assert len(layer_plan((640, 960), PaintingParams(detail=0.2))) == 3


def test_fine_strokes_concentrate_on_structure(cottage):
    """Multi-scale behaviour: the finest layer is placed near edges, the
    coarsest layer covers the image uniformly."""
    edges = detect_edges(cottage, 0.5)
    res = paint(cottage, edges, PaintingParams(style="oil", detail=0.8, seed=0))
    prox = edge_proximity(edges, radius=4)
    bounds = np.cumsum([0] + [l.strokes for l in res.layers])
    coarse = res.strokes[bounds[0]:bounds[1]]
    fine = res.strokes[bounds[-2]:bounds[-1]]
    assert len(fine) > 0

    def mean_prox(ss):
        c = np.array([s.center for s in ss])
        return float(prox[np.clip(c[:, 1].astype(int), 0, prox.shape[0] - 1),
                          np.clip(c[:, 0].astype(int), 0, prox.shape[1] - 1)].mean())

    assert mean_prox(fine) > mean_prox(coarse) + 0.1
    assert np.mean([s.width for s in fine]) < np.mean([s.width for s in coarse]) / 3


def test_detail_preservation_increases_fine_strokes_and_edge_fidelity():
    # Needs a realistic size: at ~320 px the brushes are already at their 1.5 px
    # minimum, so "detail" cannot add a finer layer and its effect is noise.
    img = make_cottage_scene(640, 427, seed=1)
    edges = detect_edges(img, 0.5)
    lo = paint(img, edges, PaintingParams(style="oil", detail=0.1, seed=0))
    hi = paint(img, edges, PaintingParams(style="oil", detail=0.9, seed=0))
    assert len(hi.strokes) > len(lo.strokes) and len(hi.layers) > len(lo.layers)
    e_lo, e_hi = edge_preservation(img, lo.canvas), edge_preservation(img, hi.canvas)
    assert e_hi.recall > e_lo.recall and e_hi.f1 > e_lo.f1


def test_render_single_stroke_colour_alpha_and_softness():
    base = np.zeros((40, 40, 3), np.uint8)
    out = render_strokes(base, [Stroke.line(20, 20, 0.0, 8, 8, 5, (200, 100, 50))])
    assert tuple(out[20, 20]) == (200, 100, 50) and tuple(out[2, 2]) == (0, 0, 0)
    half = render_strokes(base, [Stroke.line(20, 20, 0.0, 8, 8, 5, (200, 100, 50), alpha=0.5)])
    assert tuple(half[20, 20]) == (100, 50, 25)
    soft = render_strokes(base, [Stroke.line(20, 20, 0.0, 8, 8, 6, (200, 200, 200), softness=0.4)])
    # Soft stroke: weaker in the centre than a hard one and spreads further out.
    assert soft[20, 20, 0] < 200 and soft[26, 20, 0] > out[26, 20, 0]


def test_stroke_partially_outside_canvas_is_clipped():
    base = np.zeros((20, 20, 3), np.uint8)
    out = render_strokes(base, [Stroke.line(-3, 10, 0.0, 10, 10, 3, (255, 255, 255))])
    assert out[10, 0].max() == 255 and out.shape == base.shape
    assert not render_strokes(base, [Stroke.line(-100, -100, 0.0, 5, 5, 3, (255, 255, 255))]).any()


@pytest.mark.parametrize("style", list(STYLES))
def test_render_region_matches_full_render(cottage, style):
    edges = detect_edges(cottage, 0.5)
    res = paint(cottage, edges, PaintingParams(style=style, seed=3))
    assert np.array_equal(render_strokes(res.base, res.strokes), res.canvas)
    bb = stroke_bboxes(res.strokes)
    h, w = cottage.shape[:2]
    for cache in (None, res.cache, MaskCache()):
        for rect in [(10, 10, 60, 50), (0, 0, w, h), (w - 50, h - 40, w, h), (100, 30, 101, 31)]:
            x0, y0, x1, y1 = rect
            patch = render_region(res.base, res.strokes, bb, rect, cache)
            assert np.array_equal(patch, res.canvas[y0:y1, x0:x1])


def test_edge_awareness_stops_strokes_at_boundary():
    # Faint horizontal stripes everywhere make strokes run horizontally. An
    # independent edge map marks a vertical boundary at x = 64. The colours on
    # both sides are identical, so only the edge rule can stop strokes there.
    # (On real images strokes are also *redirected* to run along strong edges,
    # because the orientation field follows them.)
    h, w = 96, 128
    stripes = (100 + 8 * np.sign(np.sin(np.arange(h) / 2.0)))[:, None]
    img = np.ascontiguousarray(np.repeat(np.repeat(stripes, w, axis=1)[:, :, None], 3, axis=2).astype(np.uint8))
    edges = np.zeros((h, w), np.uint8)
    edges[:, 64] = 255

    def crossings(ea):
        res = paint(img, edges, PaintingParams(style="impressionist", stroke_scale=3.0, randomness=0.0,
                                               edge_awareness=ea, seed=0))
        return sum(1 for s in res.strokes if s.points[:, 0].min() < 58 and s.points[:, 0].max() > 70)

    assert crossings(0.0) > 0
    assert crossings(1.0) == 0


def test_palette_mode_uses_kmeans_colours(cottage):
    edges = detect_edges(cottage, 0.5)
    q = kmeans_quantize(cottage, 6, seed=0)
    pal = q.palette.astype(np.float32)

    def palette_dist(res):
        c = np.array([s.color for s in res.strokes], np.float32)
        return float(np.sqrt(((c[:, None] - pal[None]) ** 2).sum(-1)).min(1).mean())

    with_pal = paint(cottage, edges, PaintingParams(use_palette=True, randomness=0.0, seed=0), palette=q.palette)
    without = paint(cottage, edges, PaintingParams(use_palette=False, randomness=0.0, seed=0))
    assert palette_dist(with_pal) < 0.5 * palette_dist(without)
    with pytest.raises(ValueError):
        paint(cottage, edges, PaintingParams(use_palette=True))


def _noisy_texture_image(seed=0):
    rng = np.random.default_rng(seed)
    h, w = 160, 240
    base = np.zeros((h, w, 3), np.float32)
    base[:] = (90, 140, 70)
    noise = rng.normal(0, 28, (h, w, 1))
    img = base + noise * np.array([0.8, 1.0, 0.6])
    img[40:120, 80:160] = (220, 210, 180)  # one large object with a real boundary
    return np.clip(img, 0, 255).astype(np.uint8)


def test_watercolor_does_not_outline_noisy_segmentation_boundaries():
    img = _noisy_texture_image()
    edges = detect_edges(img, 0.5)
    q = kmeans_quantize(img, 8, seed=0)  # raw labels: very noisy in the texture
    lab = q.labels
    raw_border = np.zeros(lab.shape, bool)
    raw_border[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    raw_border[1:, :] |= lab[1:, :] != lab[:-1, :]
    assert raw_border.mean() > 0.2  # the segmentation really is noisy here

    params = PaintingParams(style="watercolor", outlines=False, seed=0)
    res = paint(img, edges, params, palette=q.palette)
    out = finish_painting(res.canvas, params, edges, res.strokes)
    d = _lum(out) - _lum(img)
    # No systematic darkening along K-means borders (the old behaviour darkened
    # them by up to 14%). Border pixels may come out slightly *lighter* because
    # texture noise is smoothed, so the check is one-sided.
    assert float(d[raw_border].mean()) >= float(d[~raw_border].mean()) - 1.0


def test_watercolor_outlines_optional_and_follow_long_edges_only():
    img = _noisy_texture_image()
    edges = detect_edges(img, 0.5)
    res = paint(img, edges, PaintingParams(style="watercolor", seed=0))
    off = finish_painting(res.canvas, PaintingParams(style="watercolor", outlines=False, seed=0), edges, res.strokes)
    on = finish_painting(res.canvas, PaintingParams(style="watercolor", outlines=True, seed=0), edges, res.strokes)
    keep = long_edge_mask(edges, 20)
    assert keep.any()
    assert _lum(on)[keep].mean() < _lum(off)[keep].mean() - 5
    far = ~np.asarray(keep)
    far[30:130, 70:170] = False  # exclude the object boundary neighbourhood
    assert abs(_lum(on)[far].mean() - _lum(off)[far].mean()) < 1.0
    assert PaintingParams().outlines is False  # disabled by default


def test_watercolor_keeps_major_boundaries():
    img = np.zeros((120, 180, 3), np.uint8)
    img[:] = (70, 110, 170)
    img[30:90, 50:130] = (230, 200, 120)
    edges = detect_edges(img, 0.5)
    p = PaintingParams(style="watercolor", seed=0)
    res = paint(img, edges, p)
    out = finish_painting(res.canvas, p, edges, res.strokes)
    es = edge_preservation(img, out, tolerance=2)
    assert es.recall > 0.8
    # Colours stay recognisable (inside vs outside the rectangle).
    assert np.abs(out[60, 90].astype(int) - img[60, 90]).mean() < 40
    assert np.abs(out[10, 10].astype(int) - img[10, 10]).mean() < 40


def test_texture_strength_changes_oil_finish(cottage):
    edges = detect_edges(cottage, 0.5)
    res = paint(cottage, edges, PaintingParams(style="oil", seed=0))
    flat = finish_painting(res.canvas, PaintingParams(style="oil", texture=0.0), edges, res.strokes)
    rough = finish_painting(res.canvas, PaintingParams(style="oil", texture=1.0), edges, res.strokes)
    # texture 0 = no relief / grain: only the (texture-independent) vibrance step remains
    expected = np.clip(np.rint(_vibrance(res.canvas.astype(np.float32), STYLES["oil"].vibrance)), 0, 255).astype(np.uint8)
    assert np.array_equal(flat, expected)
    assert np.abs(rough.astype(int) - flat.astype(int)).mean() > 1.0
    hm = render_height_map(res.strokes, cottage.shape[:2])
    assert hm.shape == cottage.shape[:2] and hm.dtype == np.float32 and 0 <= hm.min() and hm.max() <= 1


def test_invalid_params_rejected(cottage):
    edges = detect_edges(cottage, 0.5)
    for bad in [dict(style="cubist"), dict(stroke_scale=0.1), dict(density=0), dict(randomness=2),
                dict(edge_awareness=-0.1), dict(detail=1.5), dict(texture=float("nan")), dict(max_strokes=0)]:
        with pytest.raises(ValueError):
            paint(cottage, edges, PaintingParams(**bad))
    with pytest.raises(ValueError):
        paint(cottage, edges[:10], PaintingParams())
    with pytest.raises(ValueError):
        finish_painting(cottage, PaintingParams(style="cubist"))


def test_stroke_budget_is_reported_not_silent(cottage):
    edges = detect_edges(cottage, 0.5)
    res = paint(cottage, edges, PaintingParams(max_strokes=300, seed=0))
    assert len(res.strokes) == 300
    assert res.warnings and "budget" in res.warnings[0].lower()


def test_ground_styles(cottage):
    assert build_ground(cottage, "watercolor").mean() > build_ground(cottage, "impressionist").mean()


# ---- optimisation ---------------------------------------------------------

def test_optimization_never_increases_objective(cottage):
    edges = detect_edges(cottage, 0.5)
    res = paint(cottage, edges, PaintingParams(seed=2))
    opt = optimize_strokes(cottage, res.base, res.strokes, res.canvas, edges, iterations=60, candidates=4,
                           seed=2, cache=res.cache)
    assert opt.error_after <= opt.error_before + 1e-12
    assert all(b <= a + 1e-9 for a, b in zip(opt.history, opt.history[1:]))
    assert opt.iterations == 60 and len(opt.history) == 60
    assert np.array_equal(opt.canvas, render_strokes(res.base, opt.strokes))
    w = objective_weights(edges, 1.0)
    assert opt.error_after == pytest.approx(objective(opt.canvas, cottage, w), rel=1e-9)


def test_optimization_watercolor_soft_strokes_exact(cottage):
    edges = detect_edges(cottage, 0.5)
    res = paint(cottage, edges, PaintingParams(style="watercolor", seed=5))
    opt = optimize_strokes(cottage, res.base, res.strokes, res.canvas, edges, iterations=40, seed=5, cache=res.cache)
    assert np.array_equal(opt.canvas, render_strokes(res.base, opt.strokes))
    assert opt.error_after <= opt.error_before


def test_optimization_strictly_improves_controlled_case():
    target = np.zeros((48, 48, 3), np.uint8)
    target[:] = (240, 140, 20)
    base = np.full_like(target, 128)
    strokes = [Stroke.line(float(x), float(y), 0.0, 6, 6, 8, (20, 40, 220)) for y in range(4, 48, 8) for x in range(4, 48, 12)]
    canvas = render_strokes(base, strokes)
    edges = np.zeros(target.shape[:2], np.uint8)
    opt = optimize_strokes(target, base, strokes, canvas, edges, iterations=200, candidates=4, seed=0)
    assert opt.accepted > 0
    assert opt.error_after < 0.5 * opt.error_before


def test_optimization_edits_are_bounded(cottage):
    edges = detect_edges(cottage, 0.5)
    res = paint(cottage, edges, PaintingParams(seed=6))
    opt = optimize_strokes(cottage, res.base, res.strokes, res.canvas, edges, iterations=200, seed=6)
    for a, b in zip(res.strokes, opt.strokes):
        if a is not b:
            assert max(1, a.width // 2) <= b.width <= max(2, a.width * 2)


def test_optimization_zero_iterations_and_inputs_unchanged(cottage):
    edges = detect_edges(cottage, 0.5)
    res = paint(cottage, edges, PaintingParams(seed=4))
    canvas_copy, first = res.canvas.copy(), res.strokes[0]
    opt0 = optimize_strokes(cottage, res.base, res.strokes, res.canvas, edges, iterations=0)
    assert opt0.error_after == opt0.error_before and opt0.accepted == 0
    optimize_strokes(cottage, res.base, res.strokes, res.canvas, edges, iterations=30, seed=4)
    assert np.array_equal(res.canvas, canvas_copy) and res.strokes[0] is first
    with pytest.raises(ValueError):
        optimize_strokes(cottage, res.base, res.strokes, res.canvas, edges, iterations=-1)
    with pytest.raises(ValueError):
        optimize_strokes(cottage, res.base, res.strokes, res.canvas, edges, candidates=0)


# ---- v3: richer oil / better watercolor -----------------------------------

def test_two_tone_stroke_blends_along_its_length():
    base = np.zeros((40, 80, 3), np.uint8)
    s = Stroke.line(40, 20, 0.0, 30, 30, 9, (250, 0, 0), color2=(0, 0, 250))
    out = render_strokes(base, [s])
    assert out[20, 12, 0] > 200 and out[20, 12, 2] < 50     # near the first point: colour
    assert out[20, 68, 2] > 200 and out[20, 68, 0] < 50     # near the last point: colour2
    assert 60 < out[20, 40, 0] < 190 and 60 < out[20, 40, 2] < 190  # blended in the middle


def test_wet_edge_adds_pigment_at_the_rim_only():
    base = np.full((60, 60, 3), 255, np.uint8)
    plain = Stroke.line(30, 30, 0.0, 10, 10, 16, (0, 0, 0), alpha=0.5, softness=0.2)
    wet = Stroke.line(30, 30, 0.0, 10, 10, 16, (0, 0, 0), alpha=0.5, softness=0.2, wet=0.5)
    a, b = render_strokes(base, [plain]), render_strokes(base, [wet])
    assert abs(int(a[30, 30, 0]) - int(b[30, 30, 0])) <= 2      # centre (full coverage) unchanged
    rim = int(np.argmin(np.abs(a[:, 30, 0].astype(int) - 190)))  # a pixel in the fading rim
    assert b[rim, 30, 0] < a[rim, 30, 0] - 3                     # darker there with wet edge


def test_strokes_are_elongated_not_dabs():
    # Textured image (like fur): colour changes quickly, which used to stop
    # strokes almost immediately. Coarse strokes must now be clearly elongated.
    rng = np.random.default_rng(0)
    h, w = 200, 300
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = 120 + 40 * np.sin(xx / 3.0 + 3 * np.sin(yy / 25.0)) + rng.normal(0, 12, (h, w))
    img = np.clip(np.stack([stripes, stripes * 0.8, stripes * 0.6], -1), 0, 255).astype(np.uint8)
    res = paint(img, detect_edges(img, 0.5), PaintingParams(style="oil", seed=0))
    coarse = res.strokes[: res.layers[0].strokes]
    ratio = np.array([s.length / s.width for s in coarse])
    assert np.median(ratio) >= 1.5


def test_wide_strokes_do_not_overhang_edges():
    img = np.zeros((120, 160, 3), np.uint8)
    img[:, :80] = (90, 90, 90)
    img[:, 80:] = (110, 110, 110)  # weak step: colour rules alone would not stop strokes
    edges = np.zeros((120, 160), np.uint8)
    edges[:, 80] = 255
    res = paint(img, edges, PaintingParams(style="oil", stroke_scale=2.5, edge_awareness=1.0, seed=0))
    over = 0
    for s in res.strokes:
        xs = s.points[:, 0]
        if xs.max() < 77:  # stroke entirely left of the edge ...
            over += xs.max() + s.width / 2.0 > 81.5  # ... but its paint would cross it
    assert over == 0


def test_watercolor_detail_layer_is_crisper_and_from_the_photo(cottage):
    edges = detect_edges(cottage, 0.5)
    res = paint(cottage, edges, PaintingParams(style="watercolor", detail=0.8, seed=0))
    spec = STYLES["watercolor"]
    bounds = np.cumsum([0] + [l.strokes for l in res.layers])
    first = res.strokes[bounds[0]:bounds[1]]
    last = res.strokes[bounds[-2]:bounds[-1]]
    assert last and all(s.softness == spec.detail_softness for s in last)
    assert all(s.softness == spec.softness and s.wet > 0 for s in first)
    assert np.mean([s.alpha for s in last]) > np.mean([s.alpha for s in first])


def test_fine_strokes_reach_texture_without_canny_edges():
    # Low-contrast fine stripes (fur-like) in the left half produce no Canny
    # edges, but the texture-energy detail map still sends fine strokes there.
    h, w = 240, 360
    img = np.full((h, w, 3), 150, np.uint8)
    xx = np.arange(w // 2)
    stripe = (150 + 22 * np.sign(np.sin(xx / 1.6))).astype(np.uint8)
    img[:, : w // 2] = stripe[None, :, None]
    edges = detect_edges(img, 0.5)
    assert not edges[:, : w // 2 - 10].any()
    res = paint(img, edges, PaintingParams(style="oil", detail=0.9, seed=0))
    bounds = np.cumsum([0] + [l.strokes for l in res.layers])
    fine = res.strokes[bounds[-2]:bounds[-1]]
    xs = np.array([s.center[0] for s in fine])
    assert len(fine) > 20 and (xs < w // 2).mean() > 0.8


def test_oil_vibrance_raises_muted_saturation_without_clipping():
    img = np.array([[[150, 130, 120], [250, 20, 20]]], np.uint8).repeat(4, 0)
    out = _vibrance(img.astype(np.float32), 0.15)
    hsv_in = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(int)
    hsv_out = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(int)
    assert hsv_out[0, 0, 1] > hsv_in[0, 0, 1]          # muted colour gets richer
    assert hsv_out[0, 1, 1] - hsv_in[0, 1, 1] <= 6     # already vivid colour barely changes


def test_same_seed_is_deterministic_for_every_style(cottage):
    edges = detect_edges(cottage, 0.5)
    for style in STYLES:
        p = PaintingParams(style=style, seed=11)
        a = finish_painting(paint(cottage, edges, p).canvas, p, edges)
        b = finish_painting(paint(cottage, edges, p).canvas, p, edges)
        assert np.array_equal(a, b), style
