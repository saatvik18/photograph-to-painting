import io

import numpy as np
import pytest
from PIL import Image

from modules.preprocessing import (
    ImageLoadError,
    PreprocessConfig,
    bgr_to_rgb,
    bilateral_filter,
    encode_png,
    ensure_rgb,
    load_image,
    preprocess,
    resize_max_side,
    rgb_to_bgr,
)


def _encode(arr: np.ndarray, fmt: str, mode: str | None = None) -> bytes:
    img = Image.fromarray(arr)
    if mode:
        img = img.convert(mode)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_load_png_rgb_roundtrip(scene):
    out = load_image(_encode(scene, "PNG"))
    assert out.dtype == np.uint8 and out.shape == scene.shape
    assert np.array_equal(out, scene)


def test_load_jpeg(scene):
    out = load_image(_encode(scene, "JPEG"))
    assert out.shape == scene.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - scene.astype(int)).mean() < 10  # lossy but close


def test_load_grayscale_png_becomes_rgb():
    gray = np.tile(np.arange(64, dtype=np.uint8), (32, 1))
    out = load_image(_encode(gray, "PNG"))
    assert out.shape == (32, 64, 3)
    assert np.array_equal(out[:, :, 0], gray) and np.array_equal(out[:, :, 1], gray)


def test_load_rgba_composited_on_white():
    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba[..., 0] = 200
    rgba[:10, :, 3] = 255  # top half opaque red, bottom half fully transparent
    out = load_image(_encode(rgba, "PNG"))
    assert out.shape == (20, 20, 3)
    assert tuple(out[0, 0]) == (200, 0, 0)
    assert tuple(out[19, 19]) == (255, 255, 255)


def test_load_from_path_and_extension_check(tmp_path, scene):
    p = tmp_path / "x.png"
    p.write_bytes(_encode(scene, "PNG"))
    assert load_image(p).shape == scene.shape
    bad = tmp_path / "x.gif"
    bad.write_bytes(b"GIF89a")
    with pytest.raises(ImageLoadError):
        load_image(bad)


@pytest.mark.parametrize("payload", [b"", b"not an image at all", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20])
def test_invalid_bytes_raise(payload):
    with pytest.raises(ImageLoadError):
        load_image(payload)


def test_unsupported_format_raises(scene):
    with pytest.raises(ImageLoadError, match="Unsupported image format"):
        load_image(_encode(scene, "BMP"))


def test_too_small_image_raises():
    with pytest.raises(ImageLoadError, match="too small"):
        load_image(_encode(np.zeros((8, 8, 3), np.uint8), "PNG"))


def test_ensure_rgb_variants():
    assert ensure_rgb(np.zeros((5, 6), np.uint8)).shape == (5, 6, 3)
    assert ensure_rgb(np.zeros((5, 6, 1), np.uint8)).shape == (5, 6, 3)
    f = ensure_rgb(np.ones((4, 4, 3), np.float32))
    assert f.dtype == np.uint8 and f.max() == 255
    u16 = ensure_rgb(np.full((4, 4, 3), 65535, np.uint16))
    assert u16.max() == 255
    with pytest.raises(ImageLoadError):
        ensure_rgb(np.zeros((0, 0, 3), np.uint8))
    with pytest.raises(ImageLoadError):
        ensure_rgb(np.zeros((4, 4, 2), np.uint8))
    with pytest.raises(ImageLoadError):
        ensure_rgb(np.full((4, 4), np.nan, np.float32))


def test_resize_preserves_aspect_and_never_upscales():
    img = np.zeros((300, 1200, 3), np.uint8)
    out = resize_max_side(img, 600)
    assert out.shape == (150, 600, 3)
    small = np.zeros((100, 50, 3), np.uint8)
    assert resize_max_side(small, 800).shape == small.shape
    with pytest.raises(ValueError):
        resize_max_side(img, 4)


def test_bgr_rgb_conversion_roundtrip(scene):
    bgr = rgb_to_bgr(scene)
    assert np.array_equal(bgr[..., 0], scene[..., 2])
    assert np.array_equal(bgr_to_rgb(bgr), scene)


def test_bilateral_and_preprocess(scene):
    out = bilateral_filter(scene, 5, 40, 40)
    assert out.shape == scene.shape and out.dtype == np.uint8
    with pytest.raises(ValueError):
        bilateral_filter(scene, 0)
    big = np.repeat(np.repeat(scene, 10, axis=0), 10, axis=1)  # 1200 x 1600
    pre = preprocess(big, PreprocessConfig(max_side=400))
    assert max(pre.shape[:2]) == 400 and pre.flags["C_CONTIGUOUS"]


def test_encode_png_roundtrip(scene):
    back = np.asarray(Image.open(io.BytesIO(encode_png(scene))).convert("RGB"))
    assert np.array_equal(back, scene)
