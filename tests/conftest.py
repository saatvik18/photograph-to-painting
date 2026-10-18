"""Shared deterministic synthetic test images (no external photos needed)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from synthetic import make_cottage_scene, make_scene  # noqa: E402


@pytest.fixture
def scene() -> np.ndarray:
    return make_scene()


@pytest.fixture(scope="session")
def cottage() -> np.ndarray:
    return make_cottage_scene(320, 214, seed=1)
