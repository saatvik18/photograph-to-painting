"""Image loading, validation, colour conversion, resizing and denoising.

Convention used throughout the project: every image passed between modules is a
C-contiguous ``numpy.uint8`` array of shape ``(H, W, 3)`` in **RGB** order.
OpenCV's BGR order is only used at explicit boundaries (see ``rgb_to_bgr``).
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")
SUPPORTED_PIL_FORMATS = {"JPEG", "PNG", "MPO"}  # MPO = multi-picture JPEG from some phones
MAX_UPLOAD_BYTES = 30 * 1024 * 1024  # 30 MB
MAX_INPUT_PIXELS = 50_000_000  # reject decompression bombs / huge scans
MIN_IMAGE_SIDE = 16
DEFAULT_MAX_SIDE = 800

ImageSource = Union[bytes, bytearray, str, Path, BinaryIO]


class ImageLoadError(ValueError):
    """Raised when an input cannot be decoded into a valid RGB image."""


@dataclass(frozen=True)
class PreprocessConfig:
    max_side: int = DEFAULT_MAX_SIDE
    apply_bilateral: bool = True
    bilateral_d: int = 7
    bilateral_sigma_color: float = 50.0
    bilateral_sigma_space: float = 50.0


def _read_bytes(source: ImageSource) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    elif isinstance(source, (str, Path)):
        path = Path(source)
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ImageLoadError(
                f"Unsupported file extension '{path.suffix}'. Use JPG, JPEG or PNG."
            )
        if not path.is_file():
            raise ImageLoadError(f"File not found: {path}")
        data = path.read_bytes()
    elif hasattr(source, "getvalue"):
        data = source.getvalue()  # Streamlit UploadedFile / BytesIO
    elif hasattr(source, "read"):
        data = source.read()
    else:
        raise ImageLoadError(f"Unsupported image source type: {type(source).__name__}")
    if not data:
        raise ImageLoadError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageLoadError(
            f"File is too large ({len(data) / 1e6:.1f} MB). Limit is {MAX_UPLOAD_BYTES / 1e6:.0f} MB."
        )
    return data


def _pil_to_rgb_array(img: Image.Image) -> np.ndarray:
    """Convert any PIL mode to RGB uint8, compositing transparency onto white."""
    mode = img.mode
    if mode in ("I;16", "I;16L", "I;16B", "I;16N"):
        arr = np.asarray(img, dtype=np.float64) / 257.0
        return ensure_rgb(np.clip(np.rint(arr), 0, 255).astype(np.uint8))
    if mode in ("I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        hi = float(arr.max()) if arr.size else 0.0
        arr = arr / hi * 255.0 if hi > 0 else np.zeros_like(arr)
        return ensure_rgb(np.clip(np.rint(arr), 0, 255).astype(np.uint8))
    has_alpha = mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in img.info)
    if has_alpha:
        return ensure_rgb(np.asarray(img.convert("RGBA")))
    return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))


def load_image(source: ImageSource) -> np.ndarray:
    """Decode a JPG/JPEG/PNG from bytes, a path or a file-like object.

    Returns an RGB uint8 array. Raises ``ImageLoadError`` with a user-friendly
    message for unsupported, corrupt, empty, too-small or too-large inputs.
    """
    data = _read_bytes(source)
    try:
        with Image.open(io.BytesIO(data)) as img:
            if img.format not in SUPPORTED_PIL_FORMATS:
                raise ImageLoadError(
                    f"Unsupported image format '{img.format}'. Use JPG, JPEG or PNG."
                )
            w, h = img.size
            if w * h > MAX_INPUT_PIXELS:
                raise ImageLoadError(
                    f"Image has {w * h / 1e6:.1f} megapixels; limit is {MAX_INPUT_PIXELS / 1e6:.0f}."
                )
            img.load()
            img = ImageOps.exif_transpose(img)
            arr = _pil_to_rgb_array(img)
    except ImageLoadError:
        raise
    except UnidentifiedImageError as exc:
        raise ImageLoadError(
            "The file is not a readable JPG/PNG image (it may be corrupt or another format renamed)."
        ) from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise ImageLoadError(f"The image file looks damaged or incomplete and could not be read ({exc}).") from exc
    validate_image(arr)
    return arr


def ensure_rgb(arr: np.ndarray) -> np.ndarray:
    """Normalise grayscale / RGBA / float / uint16 arrays to RGB uint8 (H, W, 3).

    RGBA is alpha-composited onto a white background. Float arrays are assumed
    to be in [0, 1] when their maximum is <= 1, otherwise in [0, 255].
    """
    if not isinstance(arr, np.ndarray):
        raise ImageLoadError("Expected a numpy array.")
    if arr.size == 0:
        raise ImageLoadError("Image array is empty.")
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (3, 4)):
        raise ImageLoadError(f"Unsupported image array shape {arr.shape}.")

    if arr.dtype == np.bool_:
        arr = arr.astype(np.uint8) * 255
    elif arr.dtype == np.uint16:
        arr = np.rint(arr / 257.0).astype(np.uint8)
    elif np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ImageLoadError("Image contains NaN or infinite values.")
        scale = 255.0 if float(arr.max()) <= 1.0 else 1.0
        arr = np.clip(np.rint(arr * scale), 0, 255).astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] == 4:
        rgb = arr[:, :, :3].astype(np.float32)
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        arr = np.rint(rgb * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(arr)


def validate_image(img: np.ndarray, min_side: int = MIN_IMAGE_SIDE) -> None:
    """Raise ``ImageLoadError`` unless ``img`` is an RGB uint8 image of usable size."""
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
        raise ImageLoadError("Image must be a uint8 numpy array.")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ImageLoadError(f"Image must have shape (H, W, 3); got {img.shape}.")
    h, w = img.shape[:2]
    if min(h, w) < min_side:
        raise ImageLoadError(f"Image is too small ({w}x{h}); minimum side is {min_side} px.")


def rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[:, :, ::-1])


def bgr_to_rgb(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(img[:, :, ::-1])


def to_gray(img: np.ndarray) -> np.ndarray:
    """RGB uint8 -> single-channel uint8 luminance."""
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def resize_max_side(img: np.ndarray, max_side: int = DEFAULT_MAX_SIDE) -> np.ndarray:
    """Downscale so the longest side is at most ``max_side`` (never upscales)."""
    if max_side < MIN_IMAGE_SIDE:
        raise ValueError(f"max_side must be >= {MIN_IMAGE_SIDE}; got {max_side}.")
    h, w = img.shape[:2]
    scale = max_side / float(max(h, w))
    if scale >= 1.0:
        return img.copy()
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def bilateral_filter(
    img: np.ndarray, d: int = 7, sigma_color: float = 50.0, sigma_space: float = 50.0
) -> np.ndarray:
    """Edge-preserving smoothing (OpenCV bilateral filter; channel order agnostic)."""
    if not 1 <= d <= 15:
        raise ValueError(f"Bilateral diameter must be in [1, 15]; got {d}.")
    if sigma_color <= 0 or sigma_space <= 0:
        raise ValueError("Bilateral sigmas must be positive.")
    return cv2.bilateralFilter(img, d, float(sigma_color), float(sigma_space))


def preprocess(img: np.ndarray, config: PreprocessConfig = PreprocessConfig()) -> np.ndarray:
    """Validate, resize and optionally denoise an RGB image."""
    img = ensure_rgb(img)
    validate_image(img)
    out = resize_max_side(img, config.max_side)
    if config.apply_bilateral:
        out = bilateral_filter(
            out, config.bilateral_d, config.bilateral_sigma_color, config.bilateral_sigma_space
        )
    return np.ascontiguousarray(out)


def encode_png(img: np.ndarray) -> bytes:
    """Encode an RGB uint8 image as PNG bytes (for downloads)."""
    validate_image(img, min_side=1)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()
