"""FastAPI backend: wraps the existing Python image-processing modules.

Run from the project root:
    .\\.venv\\Scripts\\python.exe -m uvicorn backend.main:app --port 8000

Design notes
* CPU-heavy work (preview, painting) never runs on the event loop: previews use
  Starlette's thread pool, paintings run in a single-worker executor so only one
  painting is computed at a time (bounded CPU use on a laptop).
* Uploaded bytes are validated by decoding them (Pillow), not by extension or
  MIME type. Size is capped before and while reading.
* Images, prepared previews and jobs live in small in-memory LRU stores; no
  files are written to disk.
* Errors return safe messages; tracebacks are only logged server-side.
"""

from __future__ import annotations

import base64
import logging
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from modules.color_segmentation import palette_swatch
from modules.painting import STYLES, PaintingParams
from modules.pipeline import Prepared, PrepareSettings, generate, prepare
from modules.preprocessing import (
    MAX_UPLOAD_BYTES,
    ImageLoadError,
    encode_png,
    ensure_rgb,
    load_image,
    resize_max_side,
)

log = logging.getLogger("painting.backend")
ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = ROOT / "frontend"
STORE_MAX_SIDE = 2048  # originals are downscaled to this on upload (working size is <= 1280)
MAX_ACTIVE_JOBS = 2  # queued + running

app = FastAPI(title="Photograph-to-Painting Simulator API", version="2.0.0", docs_url="/api/docs",
              openapi_url="/api/openapi.json", redoc_url=None)


# ------------------------------------------------------------------ stores

class LRUStore:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._d: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._d[key] = value
            self._d.move_to_end(key)
            while len(self._d) > self.capacity:
                self._d.popitem(last=False)

    def get(self, key: str) -> Any:
        with self._lock:
            v = self._d.get(key)
            if v is not None:
                self._d.move_to_end(key)
            return v

    def values(self) -> list:
        with self._lock:
            return list(self._d.values())


@dataclass
class StoredImage:
    image: Any  # RGB uint8 ndarray (<= STORE_MAX_SIDE)
    filename: str
    original_size: tuple[int, int]  # (w, h) as uploaded


@dataclass
class Job:
    id: str
    image_id: str
    settings: dict
    status: str = "queued"  # queued | running | done | error
    stage: str = "Queued"
    progress: float = 0.0
    created: float = field(default_factory=time.time)
    started: Optional[float] = None
    finished: Optional[float] = None
    error: Optional[str] = None
    png: Optional[bytes] = None
    target_png: Optional[bytes] = None  # the preprocessed photo this job painted from
    result: Optional[dict] = None


images = LRUStore(8)
prepared_cache = LRUStore(4)
jobs = LRUStore(16)
executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="painter")
job_admission = threading.Lock()


# ------------------------------------------------------------------ request models

class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: str = Field(min_length=1, max_length=64)
    max_side: int = Field(800, ge=256, le=1280)
    bilateral: bool = True
    edge_sensitivity: float = Field(0.5, ge=0.0, le=1.0)
    n_clusters: int = Field(8, ge=2, le=24)


class GenerateRequest(PreviewRequest):
    style: Literal["impressionist", "oil", "watercolor"] = "impressionist"
    stroke_scale: float = Field(1.0, ge=0.5, le=2.5)
    detail: float = Field(0.6, ge=0.0, le=1.0)
    density: float = Field(1.0, ge=0.25, le=3.0)
    texture: float = Field(0.5, ge=0.0, le=1.0)
    edge_awareness: float = Field(0.7, ge=0.0, le=1.0)
    randomness: float = Field(0.3, ge=0.0, le=1.0)
    use_palette: bool = False
    outlines: bool = False
    seed: Optional[int] = Field(42, ge=0, le=2**31 - 1)
    max_strokes: int = Field(60_000, ge=1_000, le=80_000)
    opt_iterations: int = Field(100, ge=0, le=600)
    opt_candidates: int = Field(4, ge=2, le=8)
    edge_weight: float = Field(1.0, ge=0.0, le=5.0)


# ------------------------------------------------------------------ presets
# Quality presets only change speed/quality settings; style, texture and edge
# choices are left as the user set them. typical_seconds = measured on the development
# laptop (i5-1335U, 16 GB) for an 800x533 landscape and 800x800 portrait at that preset's
# size, all three styles (see README); shown in the UI.
PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "label": "Fast",
        "description": "Quick preview: smaller working image, fewer strokes, no refinement.",
        "typical_seconds": "about 3-6 s",
        "settings": {"max_side": 640, "detail": 0.4, "density": 0.8, "opt_iterations": 0,
                     "opt_candidates": 2, "max_strokes": 20_000},
    },
    "balanced": {
        "label": "Balanced",
        "description": "Recommended everyday settings.",
        "typical_seconds": "about 8-17 s",
        "settings": {"max_side": 800, "detail": 0.6, "density": 1.0, "opt_iterations": 100,
                     "opt_candidates": 4, "max_strokes": 60_000},
    },
    "high": {
        "label": "High Quality",
        "description": "Larger working image, more detail and strokes, more refinement. Takes noticeably longer.",
        "typical_seconds": "about 40-55 s",
        "settings": {"max_side": 1024, "detail": 0.8, "density": 1.2, "opt_iterations": 300,
                     "opt_candidates": 6, "max_strokes": 80_000},
    },
}


# ------------------------------------------------------------------ helpers

def _data_url(img) -> str:
    return "data:image/png;base64," + base64.b64encode(encode_png(ensure_rgb(img))).decode("ascii")


def _prepare_key(req: PreviewRequest) -> str:
    return f"{req.image_id}|{req.max_side}|{int(req.bilateral)}|{req.edge_sensitivity:.4f}|{req.n_clusters}"


def _get_prepared(req: PreviewRequest) -> Prepared:
    stored: Optional[StoredImage] = images.get(req.image_id)
    if stored is None:
        raise HTTPException(404, "Image not found. Please upload it again.")
    key = _prepare_key(req)
    prep = prepared_cache.get(key)
    if prep is None:
        prep = prepare(stored.image, PrepareSettings(max_side=req.max_side, bilateral=req.bilateral,
                                                     edge_sensitivity=req.edge_sensitivity,
                                                     n_clusters=req.n_clusters, seed=0))
        prepared_cache.put(key, prep)
    return prep


def _job_public(job: Job) -> dict:
    out: dict[str, Any] = {
        "job_id": job.id,
        "image_id": job.image_id,
        "status": job.status,
        "stage": job.stage,
        "progress": round(job.progress, 3),
        "settings": job.settings,
        "error": job.error,
    }
    if job.status == "done" and job.result is not None:
        out["result"] = job.result
        out["image_url"] = f"/api/jobs/{job.id}/image.png"
        out["download_url"] = f"/api/jobs/{job.id}/download"
        out["target_url"] = f"/api/jobs/{job.id}/target.png"
    return out


def _run_job(job: Job) -> None:
    job.status, job.started, job.stage = "running", time.time(), "Preparing image"
    try:
        req = GenerateRequest(**job.settings)
        prep = _get_prepared(req)

        def progress(stage: str, frac: float) -> None:
            job.stage, job.progress = stage, max(job.progress, min(1.0, frac))

        params = PaintingParams(
            style=req.style, stroke_scale=req.stroke_scale, detail=req.detail, density=req.density,
            texture=req.texture, edge_awareness=req.edge_awareness, randomness=req.randomness,
            use_palette=req.use_palette, outlines=req.outlines, seed=req.seed, max_strokes=req.max_strokes,
        )
        res = generate(prep, params, opt_iterations=req.opt_iterations, opt_candidates=req.opt_candidates,
                       edge_weight=req.edge_weight, progress=progress)
        png = encode_png(res.painting)
        target_png = encode_png(prep.target)
        r, o = res.report, res.optimization
        job.result = {
            "width": int(res.painting.shape[1]),
            "height": int(res.painting.shape[0]),
            "metrics": {
                "mse": r.mse,
                "psnr": None if r.psnr == float("inf") else r.psnr,
                "ssim": r.ssim,
                "edge_precision": r.edge_precision,
                "edge_recall": r.edge_recall,
                "edge_f1": r.edge_f1,
            },
            "n_strokes": r.n_strokes,
            "processing_seconds": r.processing_seconds,
            "timings": res.timings,
            "optimization": None if o is None else {
                "error_before": o.error_before,
                "error_after": o.error_after,
                "improvement_pct": o.improvement_pct,
                "iterations": o.iterations,
                "accepted": o.accepted,
                "candidates_evaluated": o.candidates_evaluated,
                "seconds": o.seconds,
                "history": o.history[:: max(1, len(o.history) // 200)],
            },
            "layers": res.layers,
            "warnings": res.warnings,
            "base_brush_width": res.base_width,
            # What actually ran for this painting (derived from the run, not from labels).
            "algorithms": {
                "canny_edge_detection": True,
                "kmeans_clustering": {"ran": True, "k": int(len(prep.quant.palette)),
                                      "used_for_stroke_colours": bool(req.use_palette)},
                "bilateral_filtering": bool(prep.bilateral_applied),
                "multiscale_brush_strokes": {"layers": len(res.layers),
                                             "brush_widths_px": [round(l["width"], 1) for l in res.layers]},
                "watercolor_wash_simulation": req.style == "watercolor",
                "oil_paint_texture": req.style == "oil" and req.texture > 0,
                "greedy_optimization": {"ran": bool(o is not None and o.iterations > 0),
                                        "iterations": 0 if o is None else int(o.iterations),
                                        "accepted": 0 if o is None else int(o.accepted)},
            },
        }
        job.png, job.target_png = png, target_png
        job.stage, job.progress, job.status = "Done", 1.0, "done"
    except HTTPException as exc:
        job.status, job.error = "error", str(exc.detail)
    except (ValueError, ImageLoadError) as exc:
        job.status, job.error = "error", f"Invalid settings or image: {exc}"
    except Exception:  # never leak tracebacks/paths to the client
        log.exception("Painting job %s failed", job.id)
        job.status, job.error = "error", "Painting failed due to an internal error."
    finally:
        job.finished = time.time()


# ------------------------------------------------------------------ middleware & errors

@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    if request.url.path == "/api/images" and request.method == "POST":
        length = request.headers.get("content-length")
        if length is not None:
            try:
                too_big = int(length) > MAX_UPLOAD_BYTES + 64 * 1024
            except ValueError:
                return JSONResponse({"detail": "Invalid Content-Length header."}, status_code=400)
            if too_big:
                return JSONResponse({"detail": f"File too large. Limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."},
                                    status_code=413)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    else:  # frontend files: always revalidate (ETag) so updates are picked up
        response.headers.setdefault("Cache-Control", "no-cache")
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse({"detail": "Internal server error."}, status_code=500)


# ------------------------------------------------------------------ endpoints

@app.get("/api/health")
def health() -> dict:
    active = sum(1 for j in jobs.values() if j.status in ("queued", "running"))
    return {"status": "ok", "version": app.version, "active_jobs": active}


@app.get("/api/config")
def config() -> dict:
    return {
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "formats": ["image/jpeg", "image/png"],
        "styles": {k: {"label": s.label, "description": s.description} for k, s in STYLES.items()},
        "defaults": GenerateRequest(image_id="x").model_dump(exclude={"image_id"}),
        "presets": PRESETS,
        "default_preset": "balanced",
    }


@app.post("/api/images", status_code=201)
async def upload_image(file: UploadFile = File(...)) -> dict:
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"File too large. Limit is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    try:
        img = await run_in_threadpool(load_image, data)
    except ImageLoadError as exc:
        msg = str(exc)
        raise HTTPException(415 if "Unsupported" in msg or "not a readable" in msg else 400, msg)
    h, w = img.shape[:2]
    stored = await run_in_threadpool(resize_max_side, img, STORE_MAX_SIDE)
    image_id = uuid.uuid4().hex
    name = Path(file.filename or "image").name[:120]
    images.put(image_id, StoredImage(stored, name, (w, h)))
    return {"image_id": image_id, "filename": name, "width": w, "height": h}


@app.post("/api/preview")
async def preview(req: PreviewRequest) -> dict:
    prep = await run_in_threadpool(_get_prepared, req)
    q = prep.quant
    return {
        "image_id": req.image_id,
        "width": int(prep.target.shape[1]),
        "height": int(prep.target.shape[0]),
        "canny": list(prep.canny),
        "bilateral_applied": bool(prep.bilateral_applied),
        "edge_fraction": float((prep.edges > 0).mean()),
        "palette": [[int(c) for c in rgb] for rgb in q.palette],
        "preprocessed": await run_in_threadpool(_data_url, prep.target),
        "edges": await run_in_threadpool(_data_url, prep.edges),
        "segmentation": await run_in_threadpool(_data_url, q.quantized),
        "palette_swatch": await run_in_threadpool(_data_url, palette_swatch(q.palette, 24)),
    }


@app.post("/api/jobs", status_code=202)
def create_job(req: GenerateRequest) -> dict:
    if images.get(req.image_id) is None:
        raise HTTPException(404, "Image not found. Please upload it again.")
    with job_admission:  # check-and-insert atomically so parallel requests cannot exceed the limit
        active = sum(1 for j in jobs.values() if j.status in ("queued", "running"))
        if active >= MAX_ACTIVE_JOBS:
            raise HTTPException(429, "A painting is already being generated. Please wait for it to finish.")
        job = Job(id=uuid.uuid4().hex, image_id=req.image_id, settings=req.model_dump())
        jobs.put(job.id, job)
    executor.submit(_run_job, job)
    return _job_public(job)


def _get_job(job_id: str) -> Job:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "Job not found (it may have expired).")
    return job


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str) -> dict:
    return _job_public(_get_job(job_id))


def _png_response(job: Job, download: bool) -> Response:
    if job.status != "done" or job.png is None:
        raise HTTPException(409, "The painting is not ready.")
    headers = {"Cache-Control": "no-store"}
    if download:
        stored = images.get(job.image_id)
        stem = Path(stored.filename).stem if stored else "photo"
        safe = "".join(c for c in stem if c.isalnum() or c in "-_")[:60] or "photo"
        headers["Content-Disposition"] = f'attachment; filename="{safe}_{job.settings["style"]}_{job.id[:8]}.png"'
    return Response(job.png, media_type="image/png", headers=headers)


@app.get("/api/jobs/{job_id}/image.png")
def job_image(job_id: str) -> Response:
    return _png_response(_get_job(job_id), download=False)


@app.get("/api/jobs/{job_id}/target.png")
def job_target(job_id: str) -> Response:
    job = _get_job(job_id)
    if job.status != "done" or job.target_png is None:
        raise HTTPException(409, "The painting is not ready.")
    return Response(job.target_png, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.get("/api/jobs/{job_id}/download")
def job_download(job_id: str) -> Response:
    return _png_response(_get_job(job_id), download=True)


if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
