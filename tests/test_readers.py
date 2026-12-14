"""Lecteurs des deux sources (tests ignorés si la source n'est pas téléchargée)."""

import sys

import numpy as np
import pytest

from firetrace import PROJECT_ROOT
from firetrace.data import readers


def test_cems_format():
    if not (readers.RAW / "wildfires_cems").exists():
        pytest.skip("wildfires_cems non téléchargé")
    s = next(readers.iter_cems())
    c, h, w = s["post"].shape
    assert c == 6 and s["post"].dtype == np.float32
    assert s["mask"].shape == (h, w) and set(np.unique(s["mask"]).tolist()) <= {-1, 0, 1}
    assert 0 <= float(np.median(s["post"])) < 1.5, "réflectance attendue entre 0 et ~1"
    assert 5 < s["pixel_size_m"] < 15 and s["group"].startswith("EMSR")
    if s["severity"] is not None:
        assert s["severity"].shape == (h, w) and s["severity"].max() <= 3
    if s["pre"] is not None:
        assert s["pre"].shape == s["post"].shape and s["pre_clear"].shape == (h, w)
        assert 0 <= float(np.median(s["pre"])) < 1.5


def test_fire_photos_format():
    if not (readers.RAW / "fire_photos").exists():
        pytest.skip("fire_photos non téléchargé")
    s = next(readers.iter_fire_photos())
    h, w, c = s["image"].shape
    assert c == 3 and s["image"].dtype == np.uint8
    assert s["mask"].shape == (h, w) and set(np.unique(s["mask"]).tolist()) <= {0, 1}
    assert (s["n_instances"] > 0) == bool(s["mask"].any())


def test_dnbr_thresholds():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import eda

    assert eda.dnbr_class(np.array([0.0, 0.2, 0.5, 0.9])).tolist() == [0, 1, 2, 3]


def test_dhash_identical_images():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import eda_photos

    img = (np.random.default_rng(0).random((60, 80, 3)) * 255).astype(np.uint8)
    assert eda_photos.dhash(img) == eda_photos.dhash(img.copy())
