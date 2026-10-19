"""Render the standard test images in every style and save labelled comparison grids.

Test set (all resized so the longest side is exactly --size px, default 640):
  portrait   scikit-image `astronaut` (NASA, public domain): hair, eyes, skin
  landscape  synthetic cottage scene (tests/synthetic.py): sky, grass, tree, building
  fine       scikit-image `rocket`: launch gantry, trees, thin structures
  texture    scikit-image `chelsea`: cat fur close-up (no flower photo ships offline)

Usage (project root):
    .\\.venv\\Scripts\\python.exe scripts\\make_examples.py               # -> outputs/examples/
    .\\.venv\\Scripts\\python.exe scripts\\make_examples.py --tag old --modules-root C:\\path\\to\\old_export

``--modules-root`` renders with another copy of the ``modules`` package (for
example one exported from an earlier Git tag) so old and new versions can be
compared on identical inputs and settings. Only settings shared by both
versions are passed (style, seed, iteration budget), i.e. each version's own
defaults for everything else.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--tag", default="new")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "examples"))
    ap.add_argument("--modules-root", default=None)
    ap.add_argument("--iterations", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--images", nargs="*", default=["portrait", "landscape", "fine", "texture"])
    args = ap.parse_args()

    sys.path.insert(0, args.modules_root or str(ROOT))
    sys.path.insert(1, str(ROOT / "tests"))
    import cv2
    import numpy as np
    from skimage import data

    from modules.color_segmentation import kmeans_quantize
    from modules.painting import STYLES, PaintingParams
    from modules.pipeline import PrepareSettings, generate, prepare
    from synthetic import make_cottage_scene

    sources = {
        "portrait": data.astronaut,
        "landscape": lambda: make_cottage_scene(960, 640, seed=0),
        "fine": data.rocket,
        "texture": data.chelsea,
    }

    def fit(img: np.ndarray, size: int) -> np.ndarray:
        h, w = img.shape[:2]
        s = size / max(h, w)
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
        return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)

    def label(img: np.ndarray, text: str) -> np.ndarray:
        out = img.copy()
        cv2.rectangle(out, (0, 0), (min(out.shape[1], 12 + 11 * len(text)), 26), (0, 0, 0), -1)
        cv2.putText(out, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    kmeans_quantize(np.zeros((32, 32, 3), np.uint8) + np.arange(32, dtype=np.uint8)[:, None, None], 4)  # warm-up
    records = {}
    for name in args.images:
        src = fit(sources[name](), args.size)
        prep = prepare(src, PrepareSettings(max_side=args.size))
        tiles = [label(prep.target, f"{name}: photo")]
        for style in STYLES:
            t = time.perf_counter()
            res = generate(prep, PaintingParams(style=style, seed=args.seed), opt_iterations=args.iterations)
            dt = time.perf_counter() - t
            r = res.report
            records[f"{name}/{style}"] = {
                "size": [int(prep.target.shape[1]), int(prep.target.shape[0])],
                "strokes": r.n_strokes, "seconds": round(dt, 2), "mse": round(r.mse, 1),
                "psnr": round(r.psnr, 2), "ssim": round(r.ssim or 0, 3), "edge_f1": round(r.edge_f1 or 0, 3),
            }
            print(args.tag, name, style, records[f"{name}/{style}"], flush=True)
            cv2.imwrite(str(out / f"{args.tag}_{name}_{style}.png"), cv2.cvtColor(res.painting, cv2.COLOR_RGB2BGR))
            tiles.append(label(res.painting, f"{args.tag} {style}  {dt:.1f}s"))
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        cv2.imwrite(str(out / f"{args.tag}_{name}_grid.png"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out / f"{name}_photo.png"), cv2.cvtColor(prep.target, cv2.COLOR_RGB2BGR))
    settings = {"size": args.size, "seed": args.seed, "opt_iterations": args.iterations,
                "prepare": "defaults (bilateral on, edge sensitivity 0.5, K=8)", "painting": "version defaults"}
    (out / f"{args.tag}_results.json").write_text(json.dumps({"settings": settings, "results": records}, indent=1))


if __name__ == "__main__":
    main()
