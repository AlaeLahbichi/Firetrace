"""Phase 4 : Dataset PyTorch des tuiles CEMS, augmentations et échantillonnage équilibré.

Prérequis : python scripts/build_dataset.py (écrit data/processed/cems/).

    from firetrace.data.dataset import CemsTiles, make_sampler
    train = CemsTiles("train")                    # augmentations activées par défaut sur le train
    loader = DataLoader(train, batch_size=16, sampler=make_sampler(train))

Chaque élément :
    image    (19, 256, 256) float32, canaux de firetrace.preprocess.CHANNELS, normalisés
    mask     (256, 256) int64 : 0 non brûlé, 1 brûlé, 255 ignoré (invalide, nuage, nuage simulé)
    severity (256, 256) int64 : 0-3, 255 ignoré (pas de sévérité sur l'image ou pixel invalide)
    valid    (256, 256) float32 : 1 pixel utilisable
    id, row, col : origine de la tuile (pour recoller les prédictions)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from firetrace import PROJECT_ROOT, load_config
from firetrace.preprocess import CHANNELS, FLAGS, Normalizer, features

IGNORE = 255


class Augment:
    """Augmentations du train (4.7). Mêmes transformations géométriques sur l'image et les labels."""

    def __init__(self, cfg: dict, seed: int | None = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.noisy = [i for i in range(len(CHANNELS)) if i not in FLAGS]

    def __call__(self, image: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """image : (C, H, W) normalisée ; labels : (3, H, W) mask, severity, valid."""
        r, c = self.rng, self.cfg
        if c.get("rot90", True):
            k = int(r.integers(4))
            image, labels = np.rot90(image, k, (1, 2)), np.rot90(labels, k, (1, 2))
        if c.get("flip", True) and r.random() < 0.5:
            image, labels = image[:, :, ::-1], labels[:, :, ::-1]
        image, labels = np.ascontiguousarray(image), np.ascontiguousarray(labels)
        valid = labels[2] > 0
        if c.get("noise_std", 0) > 0:
            noise = r.normal(0, c["noise_std"], (len(self.noisy), *image.shape[1:])).astype(np.float32)
            image[self.noisy] += noise * valid
        if r.random() < c.get("cloud_dropout_p", 0):  # nuages simulés : zone mise à 0 et ignorée
            h, w = image.shape[1:]
            for _ in range(int(r.integers(c["cloud_holes"][0], c["cloud_holes"][1] + 1))):
                s = int(r.integers(c["cloud_size"][0], c["cloud_size"][1] + 1))
                y, x = int(r.integers(0, max(h - s, 1))), int(r.integers(0, max(w - s, 1)))
                image[:, y:y + s, x:x + s] = 0
                labels[0:2, y:y + s, x:x + s] = IGNORE
                labels[2, y:y + s, x:x + s] = 0
        return image, labels


class CemsTiles:
    """Tuiles 256x256 gardées (index.csv, kept) d'un split : 'train', 'val', 'test' ou 'test_geo'."""

    def __init__(self, split: str, augment: bool | None = None, processed_dir: str | Path | None = None,
                 cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.root = Path(processed_dir) if processed_dir else PROJECT_ROOT / self.cfg["dataset"]["processed_dir"]
        self.tile = self.cfg["data"]["tile_size"]
        index = pd.read_csv(self.root / "index.csv")
        index = index[index.kept]
        if split == "test_geo":
            index = index[index.id.isin(pd.read_csv(self.root / "test_geo.csv").id)]
        else:
            index = index[index.split == split]
        self.index = index.reset_index(drop=True)
        self.images = pd.read_csv(self.root / "images.csv").set_index("id")
        self.norm = Normalizer(json.loads((self.root / "stats.json").read_text()))
        do_aug = (split == "train") if augment is None else augment
        self.augment = Augment(self.cfg["dataset"]["augment"]) if do_aug else None

    def __len__(self) -> int:
        return len(self.index)

    def _read(self, path: Path, row: int, col: int, labels: bool) -> np.ndarray:
        import rasterio
        from rasterio.windows import Window

        with rasterio.open(path) as src:
            a = src.read(window=Window(col, row, self.tile, self.tile))
        if a.shape[1:] != (self.tile, self.tile):  # image plus petite qu'une tuile : on complète
            out = np.zeros((a.shape[0], self.tile, self.tile), a.dtype)
            if labels:
                out[:2] = IGNORE  # masque et sévérité ignorés, validité 0
            out[:, : a.shape[1], : a.shape[2]] = a
            a = out
        return a

    def __getitem__(self, i: int) -> dict:
        import torch

        t = self.index.iloc[i]
        meta = self.images.loc[t.id]
        base = self.root / t.split / t.id
        img = self._read(Path(f"{base}_img.tif"), t.row, t.col, labels=False).astype(np.float32) / 10000.0
        lbl = self._read(Path(f"{base}_lbl.tif"), t.row, t.col, labels=True)
        valid, pre_valid = lbl[2] > 0, lbl[3] > 0
        pre = img[6:] if meta.has_pre else None
        image = self.norm(features(img[:6], pre, pre_valid, float(meta.dnbr_offset)), valid)
        labels = lbl[:3].astype(np.int64)
        if self.augment is not None:
            image, labels = self.augment(image, labels)
        return {"image": torch.from_numpy(image), "mask": torch.from_numpy(labels[0]),
                "severity": torch.from_numpy(labels[1]), "valid": torch.from_numpy(labels[2].astype(np.float32)),
                "id": t.id, "row": int(t.row), "col": int(t.col)}


def make_sampler(ds: CemsTiles, fire_fraction: float | None = None, seed: int = 42):
    """4.8 : WeightedRandomSampler qui donne environ `fire_fraction` de tuiles avec feu par batch."""
    import torch
    from torch.utils.data import WeightedRandomSampler

    frac = ds.cfg["dataset"]["fire_tile_fraction"] if fire_fraction is None else fire_fraction
    fire = ds.index.has_fire.to_numpy()
    n_fire, n_other = fire.sum(), (~fire).sum()
    if n_fire == 0 or n_other == 0:
        weights = np.ones(len(fire))
    else:
        weights = np.where(fire, frac / n_fire, (1 - frac) / n_other)
    g = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), num_samples=len(ds),
                                 replacement=True, generator=g)
