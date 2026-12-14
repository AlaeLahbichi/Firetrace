"""Phase 3 : prétraitement d'une scène Wildfires-CEMS (image après feu + image avant feu).

Une seule fonction d'entrée, `preprocess(scene, stats)`, sert à l'entraînement (via le Dataset) et à
l'inférence. Elle renvoie l'image d'entrée du modèle (canaux ci-dessous, normalisés) et le masque de validité.

Étapes (numéros du plan « Phases et étapes ») :
  3.1 réflectance      : déjà faite par le lecteur (CEMS est en réflectance 0-1 ; avant feu = valeur / 10 000)
  3.2 validité         : pixel sans donnée ou nuageux (CloudSen12) -> invalide ; avant feu nuageux (SCL) -> pre_valid = 0
  3.3 alignement       : avant et après feu sont déjà sur la même grille (scripts/download_cems_pre.py)
  3.4-3.6 débruitage   : désactivé par défaut (aucun bruit mesuré en phase 2) ; médian / bilatéral / rayures en option
  3.7 saturation       : pixel saturé marqué dans un canal, jamais supprimé
  3.8 indices          : NBR, dNBR corrigé de l'offset, NDVI, dNDVI, NDWI
  3.9-3.10 écrêtage percentiles 1-99 puis z-score, statistiques du train uniquement (stats.json)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]
B02, B03, B04, B8A, B11, B12 = range(6)
INDICES = ["NBR", "dNBR", "NDVI", "dNDVI", "NDWI"]
CHANNELS = [f"post_{b}" for b in BANDS] + [f"pre_{b}" for b in BANDS] + INDICES + ["pre_valid", "saturated"]
PRE_DEPENDENT = [CHANNELS.index(c) for c in CHANNELS if c.startswith("pre_") and c != "pre_valid"] + [
    CHANNELS.index("dNBR"), CHANNELS.index("dNDVI")]
FLAGS = [CHANNELS.index("pre_valid"), CHANNELS.index("saturated")]  # canaux 0/1, non normalisés
SATURATION = 1.0  # réflectance au-delà de laquelle un pixel est considéré saturé
MAX_OFFSET = 0.15  # offset dNBR plafonné : au-delà, c'est un changement non lié au feu (moissons), pas un biais


# ----------------------------------------------------------------------------- indices
def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a - b) / (a + b + 1e-6)


def nbr(x: np.ndarray) -> np.ndarray:
    return _ratio(x[B8A], x[B12])


def ndvi(x: np.ndarray) -> np.ndarray:
    return _ratio(x[B8A], x[B04])


def ndwi(x: np.ndarray) -> np.ndarray:
    return _ratio(x[B03], x[B8A])


def dnbr_offset(post: np.ndarray, pre: np.ndarray | None, ok: np.ndarray) -> float:
    """Offset du dNBR (Key & Benson) estimé SANS label : mode de la distribution du dNBR de l'image.

    Les pixels non brûlés forment le pic principal (médiane de 13 % de brûlé par image en phase 2) ;
    le mode suit ce pic même quand une grande partie de l'image a brûlé, contrairement à la médiane.
    L'eau (NDWI > 0) est exclue : son NBR n'a pas de sens. Résultat plafonné à ±MAX_OFFSET.
    """
    if pre is None:
        return 0.0
    ok = ok & (ndwi(post) < 0) & (ndwi(pre) < 0)
    if ok.sum() < 100:
        return 0.0
    d = (nbr(pre) - nbr(post))[ok]
    d = d[(d > -0.5) & (d < 0.5)]
    if d.size < 100:
        return 0.0
    hist, edges = np.histogram(d, bins=100, range=(-0.5, 0.5))
    hist = np.convolve(hist, np.ones(5) / 5, mode="same")
    i = int(hist.argmax())
    return float(np.clip((edges[i] + edges[i + 1]) / 2, -MAX_OFFSET, MAX_OFFSET))


# ----------------------------------------------------------------------------- débruitage (optionnel)
def denoise(x: np.ndarray, method: str = "none") -> np.ndarray:
    """x : (C, H, W). 'none' (défaut), 'median' (3x3, bruit impulsionnel), 'bilateral' (lissage qui garde les bords)."""
    if method == "none":
        return x
    if method == "median":
        from scipy.ndimage import median_filter

        return np.stack([median_filter(b, size=3) for b in x])
    if method == "bilateral":
        import cv2

        return np.stack([cv2.bilateralFilter(b.astype(np.float32), d=5, sigmaColor=0.05, sigmaSpace=2) for b in x])
    raise ValueError(f"débruitage inconnu : {method}")


def destripe(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Égalisation par colonne : retire à chaque colonne l'écart de sa médiane à la médiane de la bande."""
    out = x.copy()
    for c in range(x.shape[0]):
        b = np.where(valid, x[c], np.nan)
        col = np.nanmedian(b, axis=0)
        out[c] -= np.nan_to_num(col - np.nanmedian(b), nan=0.0)[None, :]
    return out


# ----------------------------------------------------------------------------- canaux
def valid_mask(post: np.ndarray, cloud: np.ndarray | None) -> np.ndarray:
    ok = ~(post == 0).all(axis=0) & np.isfinite(post).all(axis=0)
    if cloud is not None:
        ok &= cloud == 0
    return ok


def features(post: np.ndarray, pre: np.ndarray | None, pre_valid: np.ndarray, offset: float) -> np.ndarray:
    """Canaux bruts (non normalisés) dans l'ordre de CHANNELS. post / pre : (6, H, W) réflectance 0-1."""
    h, w = post.shape[1:]
    pre_ = pre if pre is not None else np.zeros_like(post)
    pv = pre_valid.astype(bool) if pre is not None else np.zeros((h, w), bool)
    n_post, n_pre = nbr(post), nbr(pre_)
    v_post, v_pre = ndvi(post), ndvi(pre_)
    out = np.empty((len(CHANNELS), h, w), np.float32)
    out[:6], out[6:12] = post, pre_
    out[12] = n_post
    out[13] = np.where(pv, n_pre - n_post - offset, 0)
    out[14] = v_post
    out[15] = np.where(pv, v_pre - v_post, 0)
    out[16] = ndwi(post)
    out[17] = pv
    out[18] = (post >= SATURATION).any(axis=0)
    return out


# ----------------------------------------------------------------------------- normalisation (3.9-3.10)
class Normalizer:
    """Écrêtage aux percentiles 1-99 puis z-score, avec les statistiques du train (stats.json)."""

    def __init__(self, stats: dict):
        assert stats["channels"] == CHANNELS, "stats.json ne correspond pas aux canaux actuels"
        self.lo = np.array(stats["p1"], np.float32)[:, None, None]
        self.hi = np.array(stats["p99"], np.float32)[:, None, None]
        self.mean = np.array(stats["mean"], np.float32)[:, None, None]
        self.std = np.array(stats["std"], np.float32)[:, None, None]

    @classmethod
    def load(cls, path: str | Path) -> Normalizer:
        return cls(json.loads(Path(path).read_text()))

    def __call__(self, feat: np.ndarray, valid: np.ndarray) -> np.ndarray:
        x = (np.clip(feat, self.lo, self.hi) - self.mean) / self.std
        x[FLAGS] = feat[FLAGS]
        pv = feat[CHANNELS.index("pre_valid")] > 0
        x[PRE_DEPENDENT] *= pv  # sans image avant feu claire : valeur moyenne (0)
        x *= valid  # pixels invalides : 0, ignorés par la perte
        return x.astype(np.float32)


def compute_stats(samples: np.ndarray) -> dict:
    """samples : (C, N) pixels valides du train. Statistiques calculées après écrêtage.

    Les canaux qui dépendent de l'image avant feu n'utilisent que les pixels où elle est claire.
    """
    pv = samples[CHANNELS.index("pre_valid")] > 0
    p1, p99, mean, std = (np.zeros(len(CHANNELS)) for _ in range(4))
    for c in range(len(CHANNELS)):
        v = samples[c, pv] if c in PRE_DEPENDENT and pv.any() else samples[c]
        p1[c], p99[c] = np.percentile(v, 1), np.percentile(v, 99)
        clipped = np.clip(v, p1[c], p99[c])
        mean[c], std[c] = clipped.mean(), clipped.std()
    std[std < 1e-6] = 1.0
    return {"channels": CHANNELS, "p1": p1.tolist(), "p99": p99.tolist(), "mean": mean.tolist(),
            "std": std.tolist(), "n_pixels": int(samples.shape[1])}


# ----------------------------------------------------------------------------- point d'entrée
def preprocess(scene: dict, stats: dict | Normalizer | None = None, denoise_method: str = "none",
               fix_stripes: bool = False) -> dict:
    """Scène (dict de readers.iter_cems) -> image d'entrée du modèle + masque de validité.

    Sans `stats`, renvoie les canaux bruts (utile pour calculer les statistiques du train).
    """
    post, pre = scene["post"], scene.get("pre")
    valid = valid_mask(post, scene.get("cloud"))
    if scene.get("mask") is not None:
        valid &= scene["mask"] >= 0
    pre_valid = np.zeros(valid.shape, bool)
    if pre is not None:
        pre_valid = valid & (scene["pre_clear"] > 0) & (pre > 0).any(axis=0)
    if denoise_method != "none":
        post = denoise(post, denoise_method)
        pre = denoise(pre, denoise_method) if pre is not None else None
    if fix_stripes:
        post = destripe(post, valid)
    offset = dnbr_offset(post, pre, pre_valid)
    feat = features(post, pre, pre_valid, offset)
    if stats is not None:
        norm = stats if isinstance(stats, Normalizer) else Normalizer(stats)
        feat = norm(feat, valid)
    return {"image": feat, "valid": valid, "pre_valid": pre_valid, "dnbr_offset": offset, "channels": CHANNELS}
