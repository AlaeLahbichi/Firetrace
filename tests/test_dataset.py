"""Phases 3 et 4 : prétraitement (données synthétiques) et jeux d'entraînement (si construits)."""

import sys

import numpy as np
import pandas as pd
import pytest

from firetrace import PROJECT_ROOT, load_config
from firetrace.data.dataset import IGNORE, Augment
from firetrace.preprocess import CHANNELS, Normalizer, compute_stats, dnbr_offset, nbr, preprocess

PROCESSED = PROJECT_ROOT / load_config()["dataset"]["processed_dir"]


def scene(h=64, w=64, offset=0.1, seed=0):
    """Scène synthétique : végétation avant, zone brûlée au centre après, dNBR décalé de `offset` partout."""
    rng = np.random.default_rng(seed)
    pre = np.full((6, h, w), 0.05, np.float32)
    pre[3], pre[5] = 0.40, 0.10  # NBR élevé
    pre += rng.normal(0, 0.003, pre.shape).astype(np.float32)
    post = pre.copy()
    n = nbr(pre) - offset
    post[5] = pre[3] * (1 - n) / (1 + n)  # NBR après = NBR avant - offset, partout
    burned = np.zeros((h, w), bool)
    burned[20:40, 20:40] = True
    post[3][burned], post[5][burned] = 0.15, 0.25
    return {"post": post, "pre": pre, "pre_clear": np.ones((h, w), np.int8), "cloud": np.zeros((h, w), np.int8),
            "mask": burned.astype(np.int8)}


def test_features_shape_and_channels():
    out = preprocess(scene())
    assert out["image"].shape == (len(CHANNELS), 64, 64) and out["valid"].all()
    assert len(CHANNELS) == 19 and CHANNELS[13] == "dNBR"


def test_dnbr_offset_without_labels():
    s = scene(offset=0.1)
    est = dnbr_offset(s["post"], s["pre"], np.ones((64, 64), bool))
    assert abs(est - 0.1) < 0.02  # le pic non brûlé est retrouvé malgré la zone brûlée
    d = preprocess(s)["image"][CHANNELS.index("dNBR")]
    assert abs(np.median(d[s["mask"] == 0])) < 0.02 and np.median(d[s["mask"] == 1]) > 0.5


def test_missing_pre_and_clouds():
    s = scene()
    s["pre"] = None
    s["cloud"][:10] = 1
    out = preprocess(s)
    assert not out["valid"][:10].any() and out["valid"][10:].all()
    assert out["dnbr_offset"] == 0.0 and (out["image"][CHANNELS.index("pre_valid")] == 0).all()


def test_normalizer_train_stats():
    feat = preprocess(scene())["image"]
    stats = compute_stats(feat.reshape(len(CHANNELS), -1))
    x = Normalizer(stats)(feat.copy(), np.ones((64, 64), bool))
    assert np.isfinite(x).all() and abs(float(x[CHANNELS.index("NBR")].mean())) < 0.5
    assert set(np.unique(x[CHANNELS.index("pre_valid")])) <= {0.0, 1.0}  # drapeaux non normalisés


def test_augment_keeps_image_and_labels_aligned():
    cfg = {"rot90": True, "flip": True, "noise_std": 0.0, "cloud_dropout_p": 0.0}
    img = np.zeros((len(CHANNELS), 32, 32), np.float32)
    img[:, 3:9, 20:30] = 1
    labels = np.zeros((3, 32, 32), np.int64)
    labels[0, 3:9, 20:30] = 1
    labels[2] = 1
    for seed in range(8):
        a, b = Augment(cfg, seed)(img.copy(), labels.copy())
        assert np.array_equal(a[0] > 0, b[0] == 1)


def test_augment_simulated_clouds_are_ignored():
    cfg = {"rot90": False, "flip": False, "noise_std": 0.0, "cloud_dropout_p": 1.0, "cloud_holes": [2, 2],
           "cloud_size": [8, 8]}
    a, b = Augment(cfg, 0)(np.ones((len(CHANNELS), 32, 32), np.float32), np.ones((3, 32, 32), np.int64))
    hole = b[2] == 0
    assert hole.any() and (b[0][hole] == IGNORE).all() and (a[:, hole] == 0).all()


def test_tile_positions_cover_image():
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import build_dataset as b

    for n in (100, 256, 600, 1000):
        starts = b.tile_starts(n)
        assert starts[0] == 0 and starts[-1] + b.TILE >= n
        assert all(0 < y - x <= b.STRIDE for x, y in zip(starts, starts[1:]))


@pytest.mark.skipif(not (PROCESSED / "index.csv").exists(), reason="lancer scripts/build_dataset.py")
def test_no_fire_in_two_splits():
    """Critère de fin de phase 4 : aucun incendie (activation CEMS) dans deux jeux différents."""
    split = pd.read_csv(PROCESSED / "split.csv")
    assert (split.groupby("group").split.nunique() == 1).all()
    kept = pd.read_csv(PROCESSED / "index.csv").query("kept")
    assert (kept.groupby("group").split.nunique() == 1).all()
    geo = pd.read_csv(PROCESSED / "test_geo.csv")
    assert set(geo.id) <= set(split[split.split == "test"].id)


@pytest.mark.skipif(not (PROCESSED / "index.csv").exists(), reason="lancer scripts/build_dataset.py")
def test_dataset_item_and_sampler():
    from firetrace.data.dataset import CemsTiles, make_sampler

    item = CemsTiles("val")[0]
    assert tuple(item["image"].shape) == (len(CHANNELS), 256, 256)
    assert set(item["mask"].unique().tolist()) <= {0, 1, IGNORE}
    assert bool(((item["mask"] == IGNORE) | (item["valid"] > 0)).all())
    train = CemsTiles("train")
    idx = list(make_sampler(train))[:2000]
    assert 0.35 < train.index.has_fire.to_numpy()[idx].mean() < 0.65  # ≈ 50 % de tuiles avec feu
