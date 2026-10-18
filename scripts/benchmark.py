"""Reproducible benchmark: run every style on a test image and print metrics/timings.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe scripts\\benchmark.py                 # synthetic cottage scene
    .\\.venv\\Scripts\\python.exe scripts\\benchmark.py path\\to\\photo.jpg --max-side 960 --save

With --save, paintings are written to outputs/. Numbers are measured on the
machine running the script; nothing is hard-coded.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from PIL import Image  # noqa: E402

from modules.color_segmentation import kmeans_quantize  # noqa: E402
from modules.painting import STYLES, PaintingParams  # noqa: E402
from modules.pipeline import PrepareSettings, generate, prepare  # noqa: E402
from modules.preprocessing import encode_png, load_image  # noqa: E402
from synthetic import make_cottage_scene  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", nargs="?", help="JPG/PNG path (default: synthetic cottage scene 960x640)")
    ap.add_argument("--max-side", type=int, default=960)
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save", action="store_true", help="write PNGs to outputs/")
    args = ap.parse_args()

    img = load_image(args.image) if args.image else make_cottage_scene(960, 640, seed=0)
    name = Path(args.image).stem if args.image else "synthetic_cottage"
    kmeans_quantize(img[:64, :64], 4)  # warm up scikit-learn's thread pool (one-time ~seconds)

    t = time.perf_counter()
    prep = prepare(img, PrepareSettings(max_side=args.max_side))
    t_prep = time.perf_counter() - t
    h, w = prep.target.shape[:2]
    print(f"{name}: working size {w}x{h}, prepare (preprocess+Canny+K-means) {t_prep:.2f}s")
    print(f"{'style':<14}{'strokes':>8}{'total s':>9}{'paint s':>9}{'opt s':>7}{'MSE':>8}{'PSNR':>7}{'SSIM':>7}{'EdgeF1':>8}{'objective':>22}")
    for style in STYLES:
        res = generate(prep, PaintingParams(style=style, seed=args.seed), opt_iterations=args.iterations)
        r, o = res.report, res.optimization
        obj = f"{o.error_before:.5f}->{o.error_after:.5f}" if o else "-"
        print(f"{style:<14}{r.n_strokes:>8}{r.processing_seconds:>9.2f}"
              f"{res.timings['Stroke generation + rendering']:>9.2f}{(o.seconds if o else 0):>7.2f}"
              f"{r.mse:>8.1f}{r.psnr:>7.2f}{(r.ssim or 0):>7.3f}{(r.edge_f1 or 0):>8.3f}{obj:>22}")
        for wmsg in res.warnings:
            print("   warning:", wmsg)
        if args.save:
            out = ROOT / "outputs" / f"{name}_{style}.png"
            out.write_bytes(encode_png(res.painting))
    if args.save:
        Image.fromarray(prep.target).save(ROOT / "outputs" / f"{name}_target.png")
        print("Saved to", ROOT / "outputs")


if __name__ == "__main__":
    main()
