"""Streamlit UI for the Edge-Aware Interactive Photograph-to-Painting Simulator.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from modules.color_segmentation import kmeans_quantize, palette_swatch  # noqa: E402
from modules.edge_detection import canny_edges, sensitivity_to_thresholds  # noqa: E402
from modules.evaluation import Timer, evaluate  # noqa: E402
from modules.optimization import optimize_strokes  # noqa: E402
from modules.painting import STYLES, PaintingParams, estimate_stroke_count, finish_painting, paint  # noqa: E402
from modules.preprocessing import (  # noqa: E402
    ImageLoadError,
    PreprocessConfig,
    encode_png,
    load_image,
    preprocess,
)

PAPER_URL = "https://la.disneyresearch.com/publication/large-scale-painting-of-photographs-by-interactive-optimization/"
EVAL_CANNY = (50, 150)  # fixed thresholds so edge scores are comparable across runs

st.set_page_config(page_title="Photograph-to-Painting Simulator", page_icon="🎨", layout="wide")


# ------------------------------------------------------------------ cached steps

@st.cache_data(show_spinner=False, max_entries=8)
def cached_load(data: bytes) -> np.ndarray:
    return load_image(data)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_preprocess(data: bytes, cfg: PreprocessConfig) -> np.ndarray:
    return preprocess(cached_load(data), cfg)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_edges(img: np.ndarray, low: int, high: int) -> np.ndarray:
    return canny_edges(img, low, high)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_quantize(img: np.ndarray, k: int, seed: int):
    q = kmeans_quantize(img, k, seed=seed)
    return q.quantized, q.labels, q.palette


# ------------------------------------------------------------------ header

st.title("🎨 Edge-Aware Photograph-to-Painting Simulator")
st.caption(
    "Adaptive brush-stroke rendering with Canny edges, K-means palettes, Sobel-guided stroke "
    "orientation and a budgeted greedy optimiser - classical computer vision, CPU only."
)
with st.expander("Research motivation and how this differs from the original paper"):
    st.markdown(
        f"""
This project is **inspired by** *Large-Scale Painting of Photographs by Interactive Optimization*
([Disney Research]({PAPER_URL})), where a computer drives a physical spray-paint system and repeatedly
chooses paint actions that move the real canvas closer to a target photograph, with a human in the loop.

**What this app does instead (a research-inspired simulation, not a reproduction):**
- Paints *virtual* strokes on a digital canvas; there is no spray-paint hardware, camera feedback or physical paint model.
- Strokes are generated from classical image analysis (Canny edges, Sobel structure tensor, K-means colours).
- The "interactive optimisation" is a small greedy search: candidate edits of single strokes are kept only if they
  lower an edge-weighted MSE against the photograph. You interact by changing parameters and regenerating.
- The Impressionist / Oil / Watercolor looks are **simulated styles**, not physically accurate media.
"""
    )

# ------------------------------------------------------------------ sidebar controls

with st.sidebar:
    st.header("Settings")
    st.subheader("1 · Preprocessing")
    max_side = st.select_slider("Max image side (px)", options=[400, 600, 800, 1000, 1200], value=800,
                                help="Larger images look sharper but take longer to paint.")
    use_bilateral = st.checkbox("Bilateral denoising", value=True, help="Smooths noise while keeping edges.")
    bil_d = st.slider("Bilateral diameter", 3, 15, 7, step=2, disabled=not use_bilateral)
    bil_sigma = st.slider("Bilateral sigma (colour & space)", 10, 150, 50, disabled=not use_bilateral)

    st.subheader("2 · Edges")
    edge_sens = st.slider("Edge sensitivity", 0.0, 1.0, 0.5, 0.05, help="Higher = more (weaker) edges detected.")

    st.subheader("3 · Colour segmentation")
    n_clusters = st.slider("Colour clusters (K)", 2, 24, 8)

    st.subheader("4 · Painting")
    style = st.selectbox("Style", list(STYLES), format_func=lambda k: STYLES[k].label)
    st.caption(STYLES[style].description)
    colour_mode = st.radio(
        "Stroke colours from",
        ["Style default", "Original photo", "K-means palette"],
        horizontal=False,
        help=f"Style default for {STYLES[style].label}: "
        f"{'K-means palette' if STYLES[style].use_palette_default else 'original photo'}.",
    )
    density = st.slider("Stroke density (coverage)", 0.5, 5.0, 2.0, 0.25,
                        help="Approximately how many times each pixel is covered by strokes.")
    stroke_length = st.slider("Stroke length (px)", 4, 60, 18)
    stroke_width = st.slider("Stroke width (px)", 1, 20, 5)
    randomness = st.slider("Randomness", 0.0, 1.0, 0.3, 0.05)
    edge_awareness = st.slider("Edge awareness", 0.0, 1.0, 0.7, 0.05,
                               help="How strongly strokes shrink and stop at edges / colour boundaries.")
    max_strokes = st.slider("Max strokes", 1_000, 40_000, 20_000, 1_000)

    st.subheader("5 · Optimisation")
    opt_iters = st.slider("Optimisation iterations", 0, 1000, 150, 10, help="0 disables the optimiser.")
    opt_cands = st.slider("Candidates per iteration", 2, 8, 4)
    edge_weight = st.slider("Edge weight in objective", 0.0, 5.0, 1.0, 0.5)

    st.subheader("Reproducibility")
    fixed_seed = st.checkbox("Fixed random seed", value=True)
    seed_value = int(st.number_input("Seed", 0, 2**31 - 1, 42, disabled=not fixed_seed))

seed = seed_value if fixed_seed else None
use_palette = {"Style default": None, "Original photo": False, "K-means palette": True}[colour_mode]
params = PaintingParams(
    style=style,
    stroke_length=float(stroke_length),
    stroke_width=float(stroke_width),
    density=float(density),
    randomness=float(randomness),
    edge_awareness=float(edge_awareness),
    use_palette=use_palette,
    seed=seed,
    max_strokes=int(max_strokes),
)
pre_cfg = PreprocessConfig(max_side=int(max_side), apply_bilateral=use_bilateral, bilateral_d=int(bil_d),
                           bilateral_sigma_color=float(bil_sigma), bilateral_sigma_space=float(bil_sigma))
canny_low, canny_high = sensitivity_to_thresholds(edge_sens)

# ------------------------------------------------------------------ upload & previews

uploaded = st.file_uploader("Upload a photograph (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.info("Upload a photograph to begin. Everything runs locally on your CPU; nothing is sent anywhere.")
    st.session_state.pop("result", None)
    st.stop()

data = uploaded.getvalue()
file_id = hashlib.sha1(data).hexdigest()
try:
    original = cached_load(data)
    target = cached_preprocess(data, pre_cfg)
    edges = cached_edges(target, canny_low, canny_high)
    quantized, labels, palette = cached_quantize(target, n_clusters, 0 if seed is None else seed)
except ImageLoadError as exc:
    st.error(f"Could not use this file: {exc}")
    st.session_state.pop("result", None)
    st.stop()
except Exception as exc:  # unexpected - show the real error, do not continue
    st.error("Preprocessing failed unexpectedly.")
    st.exception(exc)
    st.session_state.pop("result", None)
    st.stop()

h, w = target.shape[:2]
st.caption(
    f"Original: {original.shape[1]}×{original.shape[0]} px · Working size: {w}×{h} px · "
    f"Canny thresholds: {canny_low}/{canny_high} · Edge pixels: {100 * (edges > 0).mean():.1f}% · "
    f"Palette: {palette.shape[0]} colours"
)
c1, c2, c3 = st.columns(3)
c1.image(target, caption="Preprocessed photograph", width="stretch")
c2.image(edges, caption="Canny edge map", width="stretch", clamp=True)
c3.image(quantized, caption=f"K-means colour segmentation (K={palette.shape[0]})", width="stretch")
c3.image(palette_swatch(palette, 24), caption="Palette (dark → light)", width="stretch")

n_est = estimate_stroke_count(target.shape, params)
signature = (file_id, asdict(pre_cfg), canny_low, canny_high, n_clusters, asdict(params), opt_iters, opt_cands, edge_weight)

st.divider()
generate = st.button("🖌️ Generate painting", type="primary")
st.markdown(
    f"Planned strokes: **{n_est:,}** · Style: **{STYLES[style].label}** · "
    f"Optimisation: **{opt_iters}** iterations × {opt_cands} candidates"
    + ("" if seed is not None else " · Seed: random (not reproducible)")
)

# ------------------------------------------------------------------ generation

if generate:
    st.session_state.pop("result", None)
    timer = Timer()
    try:
        with st.status("Painting…", expanded=False) as status:
            status.write(f"Generating and rendering {n_est:,} strokes…")
            with timer.section("Stroke generation + rendering"):
                pres = paint(target, edges, params, color_source=quantized)
            strokes, canvas = pres.strokes, pres.canvas
            opt = None
            if opt_iters > 0:
                status.write(f"Optimising ({opt_iters} iterations)…")
                with timer.section("Greedy optimisation"):
                    opt = optimize_strokes(target, pres.base, strokes, canvas, edges, iterations=opt_iters,
                                           candidates=opt_cands, edge_weight=edge_weight, seed=seed)
                strokes, canvas = opt.strokes, opt.canvas
            status.write("Applying style finish…")
            with timer.section("Style finish"):
                painting = finish_painting(canvas, style, seed, labels)
            with timer.section("Evaluation"):
                report = evaluate(target, painting, len(strokes), 0.0, *EVAL_CANNY)
            report.processing_seconds = timer.total
            status.update(label=f"Done in {timer.total:.2f} s", state="complete")
        st.session_state["result"] = {
            "signature": signature,
            "file_id": file_id,
            "painting": painting,
            "target": target,
            "report": report,
            "opt": opt,
            "timings": dict(timer.durations),
            "style": style,
            "name": Path(uploaded.name).stem,
        }
    except Exception as exc:
        st.error("Painting failed - no result was produced.")
        st.exception(exc)

# ------------------------------------------------------------------ results

res = st.session_state.get("result")
if res is not None and res["file_id"] != file_id:
    st.session_state.pop("result", None)
    res = None

if res is None:
    if not generate:
        st.info("Adjust the settings, then click **Generate painting**.")
    st.stop()

if res["signature"] != signature:
    st.warning("Settings changed since this painting was generated. Click **Generate painting** to update it.")

st.subheader("Before / after")
b1, b2 = st.columns(2)
b1.image(res["target"], caption="Photograph (preprocessed)", width="stretch")
b2.image(res["painting"], caption=f"Painting - {STYLES[res['style']].label}", width="stretch")

st.download_button(
    "⬇️ Download painting (PNG)",
    data=encode_png(res["painting"]),
    file_name=f"{res['name']}_{res['style']}_painting.png",
    mime="image/png",
)

st.subheader("Evaluation")
r = res["report"]
m = st.columns(3) + st.columns(3)
m[0].metric("MSE", f"{r.mse:.1f}", help="Mean squared error vs. preprocessed photo, 0-255 scale. Lower = closer.")
m[1].metric("PSNR", f"{r.psnr:.2f} dB")
m[2].metric("SSIM", "n/a" if r.ssim is None else f"{r.ssim:.3f}", help="Structural similarity, 1 = identical.")
m[3].metric("Edge F1", "n/a" if r.edge_f1 is None else f"{r.edge_f1:.3f}",
            help=f"Canny {EVAL_CANNY[0]}/{EVAL_CANNY[1]} on both images, 2-px tolerance.")
m[4].metric("Strokes", f"{r.n_strokes:,}")
m[5].metric("Processing time", f"{r.processing_seconds:.2f} s")
if r.edge_f1 is not None:
    st.caption(f"Edge precision {r.edge_precision:.3f} · recall {r.edge_recall:.3f}")
st.caption(
    "These metrics measure fidelity to the photograph (pixel error, structure, edge agreement). "
    "They do not measure artistic quality - a deliberately painterly result will score lower than the photo itself."
)

o = res["opt"]
oc1, oc2 = st.columns([1, 1])
with oc1:
    st.markdown("**Greedy optimisation**")
    if o is None:
        st.write("Disabled (0 iterations).")
    else:
        st.write(
            f"Objective (edge-weighted MSE, RGB in [0,1]): **{o.error_before:.6f} → {o.error_after:.6f}** "
            f"({o.improvement_pct:.2f}% lower)"
        )
        st.write(f"Iterations run: {o.iterations} · accepted changes: {o.accepted} · "
                 f"candidates evaluated: {o.candidates_evaluated} · time: {o.seconds:.2f} s")
        st.caption("The objective is measured on the stroke canvas before the style finish is applied.")
with oc2:
    if o is not None and o.history:
        fig, ax = plt.subplots(figsize=(5, 2.6))
        ax.plot(np.arange(1, len(o.history) + 1), o.history, color="#4c72b0", linewidth=1.5)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Objective")
        ax.set_title("Objective during optimisation", fontsize=10)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

with st.expander("Timing breakdown"):
    for name, sec in res["timings"].items():
        st.write(f"{name}: {sec:.3f} s")
