"""FastAPI endpoint tests (in-process, via Starlette's TestClient)."""

import base64
import io
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import backend.main as backend
from synthetic import make_cottage_scene


@pytest.fixture(scope="module")
def client():
    with TestClient(backend.app) as c:
        yield c


def _png(arr: np.ndarray, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture(scope="module")
def image_id(client):
    img = make_cottage_scene(360, 240, seed=2)
    r = client.post("/api/images", files={"file": ("cottage.png", _png(img), "image/png")})
    assert r.status_code == 201, r.text
    return r.json()["image_id"]


FAST = {"max_side": 320, "opt_iterations": 20, "opt_candidates": 2}


def _wait(client, job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.2)
    raise AssertionError("job did not finish in time")


def _decode_data_url(url: str) -> Image.Image:
    assert url.startswith("data:image/png;base64,")
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def test_health_and_config(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    assert r.headers["cache-control"] == "no-store"
    c = client.get("/api/config").json()
    assert set(c["styles"]) == {"impressionist", "oil", "watercolor"}
    assert c["defaults"]["outlines"] is False and c["defaults"]["use_palette"] is False
    assert c["max_upload_mb"] == 30


def test_upload_valid_jpeg_reports_size(client):
    img = make_cottage_scene(200, 120)
    r = client.post("/api/images", files={"file": ("x.jpg", _png(img, "JPEG"), "image/jpeg")})
    assert r.status_code == 201
    body = r.json()
    assert body["width"] == 200 and body["height"] == 120 and len(body["image_id"]) == 32


@pytest.mark.parametrize(
    "name,data,ctype,status",
    [
        ("fake.png", b"this is not an image", "image/png", 415),  # content checked, not extension
        ("empty.png", b"", "image/png", 400),
        ("anim.gif", b"GIF89a\x01\x00\x01\x00\x00\x00\x00;", "image/gif", 415),
    ],
)
def test_upload_rejects_invalid_files(client, name, data, ctype, status):
    r = client.post("/api/images", files={"file": (name, data, ctype)})
    assert r.status_code == status
    detail = r.json()["detail"]
    assert "Traceback" not in detail and "\\" not in detail and "/Users" not in detail


def test_upload_rejects_bmp_even_with_png_name(client):
    r = client.post("/api/images", files={"file": ("photo.png", _png(np.zeros((32, 32, 3), np.uint8), "BMP"), "image/png")})
    assert r.status_code == 415


def test_upload_too_large(client):
    big = b"\x00" * (30 * 1024 * 1024 + 200_000)
    r = client.post("/api/images", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413


def test_preview_returns_real_images(client, image_id):
    r = client.post("/api/preview", json={"image_id": image_id, "max_side": 320, "n_clusters": 5})
    assert r.status_code == 200, r.text
    b = r.json()
    assert (b["width"], b["height"]) == (320, 213)
    assert len(b["palette"]) == 5
    for key in ("preprocessed", "edges", "segmentation"):
        im = _decode_data_url(b[key])
        assert im.size == (320, 213)
    assert 0 < b["edge_fraction"] < 0.5


@pytest.mark.parametrize(
    "payload,status",
    [
        ({"image_id": "nope"}, 404),
        ({"n_clusters": 1}, 422),
        ({"max_side": 99999}, 422),
        ({"edge_sensitivity": "high"}, 422),
        ({"unexpected": 1}, 422),
    ],
)
def test_preview_validation(client, image_id, payload, status):
    body = {"image_id": image_id, **payload}
    assert client.post("/api/preview", json=body).status_code == status


def test_generate_end_to_end(client, image_id):
    r = client.post("/api/jobs", json={"image_id": image_id, "style": "oil", **FAST})
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    j = _wait(client, job_id)
    assert j["status"] == "done", j
    res = j["result"]
    assert res["n_strokes"] > 0 and res["processing_seconds"] > 0
    m = res["metrics"]
    assert m["mse"] > 0 and 0 < m["ssim"] < 1 and 0 <= m["edge_f1"] <= 1
    assert res["optimization"]["iterations"] == 20
    assert res["optimization"]["error_after"] <= res["optimization"]["error_before"]
    assert len(res["layers"]) >= 3

    png = client.get(j["image_url"])
    assert png.status_code == 200 and png.headers["content-type"] == "image/png"
    im = Image.open(io.BytesIO(png.content))
    assert im.format == "PNG" and im.size == (res["width"], res["height"]) == (320, 213)

    dl = client.get(j["download_url"])
    assert dl.status_code == 200 and dl.content == png.content
    assert "attachment" in dl.headers["content-disposition"] and ".png" in dl.headers["content-disposition"]
    tgt = client.get(j["target_url"])
    assert Image.open(io.BytesIO(tgt.content)).size == (320, 213)


def test_changed_settings_produce_a_new_result(client, image_id):
    a = _wait(client, client.post("/api/jobs", json={"image_id": image_id, "style": "watercolor", **FAST}).json()["job_id"])
    b = _wait(client, client.post("/api/jobs", json={"image_id": image_id, "style": "impressionist", **FAST}).json()["job_id"])
    assert a["status"] == b["status"] == "done"
    assert a["job_id"] != b["job_id"]
    assert a["settings"]["style"] == "watercolor" and b["settings"]["style"] == "impressionist"
    assert client.get(a["image_url"]).content != client.get(b["image_url"]).content


@pytest.mark.parametrize(
    "payload",
    [{"style": "cubist"}, {"detail": 2}, {"opt_iterations": 100000}, {"seed": -1}, {"density": "lots"}],
)
def test_generate_rejects_malformed_parameters(client, image_id, payload):
    r = client.post("/api/jobs", json={"image_id": image_id, **payload})
    assert r.status_code == 422


def test_generate_unknown_image_and_job(client):
    assert client.post("/api/jobs", json={"image_id": "missing"}).status_code == 404
    assert client.get("/api/jobs/doesnotexist").status_code == 404
    assert client.get("/api/jobs/doesnotexist/image.png").status_code == 404


def test_job_limit_returns_429(client, image_id, monkeypatch):
    monkeypatch.setattr(backend, "MAX_ACTIVE_JOBS", 0)
    r = client.post("/api/jobs", json={"image_id": image_id, **FAST})
    assert r.status_code == 429


def test_image_not_ready_returns_409(client, image_id):
    job = backend.Job(id="pending123", image_id=image_id, settings={"style": "oil"})
    backend.jobs.put(job.id, job)
    assert client.get("/api/jobs/pending123/image.png").status_code == 409
    assert client.get("/api/jobs/pending123/download").status_code == 409


def test_frontend_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Generate painting" in r.text
    for path in ("/app.js", "/styles.css"):
        assert client.get(path).status_code == 200


def test_presets_are_valid_and_balanced_is_default(client):
    c = client.get("/api/config").json()
    assert set(c["presets"]) == {"fast", "balanced", "high"} and c["default_preset"] == "balanced"
    for key, p in c["presets"].items():
        assert p["label"] and p["description"]
        backend.GenerateRequest(image_id="x", **p["settings"])  # every preset passes validation
    for k, v in c["presets"]["balanced"]["settings"].items():
        assert c["defaults"][k] == v
    fast, high = c["presets"]["fast"]["settings"], c["presets"]["high"]["settings"]
    assert fast["max_side"] < high["max_side"] and fast["opt_iterations"] < high["opt_iterations"]


def test_large_image_upload_is_accepted_and_downscaled(client):
    rng = np.random.default_rng(0)
    big = np.clip(rng.normal(128, 40, (3000, 4000, 3)), 0, 255).astype(np.uint8)  # 12 MP
    data = _png(big, "JPEG")
    assert len(data) < 30 * 1024 * 1024
    r = client.post("/api/images", files={"file": ("big.jpg", data, "image/jpeg")})
    assert r.status_code == 201 and (r.json()["width"], r.json()["height"]) == (4000, 3000)
    stored = backend.images.get(r.json()["image_id"])
    assert max(stored.image.shape[:2]) == backend.STORE_MAX_SIDE
    p = client.post("/api/preview", json={"image_id": r.json()["image_id"], "max_side": 640}).json()
    assert (p["width"], p["height"]) == (640, 480)


def test_frontend_has_simplified_controls(client):
    html = client.get("/").text
    for label in ["Detail", "Brush amount", "Brush size", "Paint texture", "Keep edges sharp",
                  "Advanced settings", "Fast", "Balanced", "High Quality", "Quality checklist"]:
        assert label in html, label
    for removed in ["Optimizer effort", "Edge priority", 'id="max_strokes"', 'id="opt_candidates"']:
        assert removed not in html, removed


def test_preview_reports_whether_bilateral_filter_ran(client, image_id):
    on = client.post("/api/preview", json={"image_id": image_id, "max_side": 320, "bilateral": True}).json()
    off = client.post("/api/preview", json={"image_id": image_id, "max_side": 320, "bilateral": False}).json()
    assert on["bilateral_applied"] is True and off["bilateral_applied"] is False
    assert on["preprocessed"] != off["preprocessed"]  # the filter really changed the prepared photo


def test_job_reports_algorithms_that_actually_ran(client, image_id):
    a = _wait(client, client.post("/api/jobs", json={"image_id": image_id, "style": "watercolor", "bilateral": False,
                                                     "max_side": 320, "opt_iterations": 0}).json()["job_id"])
    b = _wait(client, client.post("/api/jobs", json={"image_id": image_id, "style": "oil", "use_palette": True,
                                                     "max_side": 320, "opt_iterations": 10, "opt_candidates": 2}).json()["job_id"])
    al, bl = a["result"]["algorithms"], b["result"]["algorithms"]
    assert al["canny_edge_detection"] and al["kmeans_clustering"]["ran"]
    assert al["watercolor_wash_simulation"] is True and bl["watercolor_wash_simulation"] is False
    assert al["bilateral_filtering"] is False and bl["bilateral_filtering"] is True
    assert al["greedy_optimization"]["ran"] is False and al["greedy_optimization"]["iterations"] == 0
    assert bl["greedy_optimization"]["ran"] is True and bl["greedy_optimization"]["iterations"] == 10
    assert al["kmeans_clustering"]["used_for_stroke_colours"] is False and bl["kmeans_clustering"]["used_for_stroke_colours"] is True
    assert bl["oil_paint_texture"] is True and al["oil_paint_texture"] is False
    assert al["multiscale_brush_strokes"]["layers"] == len(a["result"]["layers"]) >= 3


def test_frontend_shows_algorithm_names(client):
    html = client.get("/").text
    for label in ["[Canny Edge Detection]", "[K-means Clustering]", "[Multi-scale Brush Stroke Rendering]",
                  "[Multi-scale Brush Stroke Rendering + Oil-Paint Texture Simulation]", "[Watercolor Wash Simulation]",
                  "[Fine-detail Preservation]", "[Stroke Density]", "[Stroke Scale]", "[Paint Texture Simulation]",
                  "[Edge-guided Stroke Placement]", "[Greedy Optimization Algorithm]", "Iteration Budget]",
                  "[Bilateral Filtering]", "Algorithms used"]:
        assert label in html, label
    js = client.get("/app.js").text
    for name in ["Canny Edge Detection", "K-means Clustering", "Multi-scale Brush Stroke Rendering",
                 "Watercolor Wash Simulation", "Bilateral Filtering", "Greedy Optimization", "bilateral_applied"]:
        assert name in js, name
