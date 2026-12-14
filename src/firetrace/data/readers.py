"""Lecteur de la source du projet : Wildfires-CEMS + image avant feu (scripts/download_cems_pre.py).
    id, source, fire_id, group, split, date, pixel_size_m, lon, lat (centre), crs, transform,
    post     : (6, H, W) float32, réflectance 0-1, bandes B02 B03 B04 B8A B11 B12
    pre      : idem ou None (image avant feu, même grille)
    mask     : (H, W) int8 : 1 brûlé, 0 non brûlé, -1 sans donnée
    severity : (H, W) int8 0 non brûlé / 1 faible / 2 modérée / 3 forte, ou None
    cloud    : (H, W) int8 1 = nuage ou ombre (CloudSen12) ; pre_clear : 1 = pixel clair avant feu (SCL)
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from firetrace import load_config

RAW = Path(load_config()["paths"]["raw"])
BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]

# Sentinel-2 L2A, 12 bandes dans cet ordre -> indices des 6 bandes utiles
S2_ALL = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
S2_IDX = [S2_ALL.index(b) for b in BANDS]  # [1, 2, 3, 8, 10, 11]

# GRA (dégâts Copernicus EMS) : 0 aucun, 1 négligeable, 2 modéré, 3 fort, 4 détruit ; autre valeur = inconnu
# -> severity : 1 faible, 2 modérée, 3 forte (échelle visuelle des dégâts, pas les seuils dNBR)
GRA_TO_SEVERITY = np.array([0, 1, 2, 3, 3], dtype=np.int8)
SCL_BAD = [0, 1, 3, 8, 9, 10, 11]  # sans donnée, saturé, ombre, nuages, cirrus, neige


# ----------------------------------------------------------------------------- Wildfires-CEMS
def _deg_to_m(transform, lat: float) -> float:
    """Taille moyenne d'un pixel en mètres pour une grille en degrés."""
    dx = abs(transform.a) * 111_320 * np.cos(np.radians(lat))
    dy = abs(transform.e) * 110_540
    return float(np.sqrt(dx * dy))


def cems_paths(splits: tuple[str, ...] = ("train", "val", "test")) -> list[tuple[Path, str]]:
    """(chemin de l'image après feu, split) pour toutes les images CEMS téléchargées."""
    root = RAW / "wildfires_cems"
    return [(p, split) for split in splits for p in sorted((root / split).rglob("*_S2L2A.tif"))]


def iter_cems(splits: tuple[str, ...] = ("train", "val", "test"), with_pre: bool = True) -> Iterator[dict]:
    for img_path, split in cems_paths(splits):
        yield read_cems(img_path, split, with_pre)


def read_cems(img_path: Path, split: str, with_pre: bool = True) -> dict:
    """Lit une image CEMS (après feu), ses masques et son image avant feu (format en tête de module)."""
    import json

    import rasterio

    stem = img_path.name[: -len("_S2L2A.tif")]  # EMSR378_AOI01_01

    def read(suffix: str) -> np.ndarray | None:
        p = img_path.with_name(f"{stem}_{suffix}.tif")
        if not p.exists():
            return None
        with rasterio.open(p) as src:
            return src.read(1)

    with rasterio.open(img_path) as src:
        post = np.nan_to_num(src.read(), nan=0).astype(np.float32)[S2_IDX].clip(0, None)
        lat = (src.bounds.top + src.bounds.bottom) / 2
        lon = (src.bounds.left + src.bounds.right) / 2
        crs, transform = src.crs, src.transform
        pixel_m = _deg_to_m(src.transform, lat)
    mask = (read("DEL") > 0).astype(np.int8)
    mask[(post == 0).all(axis=0)] = -1
    gra = read("GRA")
    severity = None
    if gra is not None and 0 < gra.max() <= 4:
        severity = GRA_TO_SEVERITY[gra]
        severity[mask == -1] = 0
    cm = read("CM")

    pre, pre_clear, pre_date = None, None, None
    pre_path = img_path.with_name(f"{stem}_PRE.tif")
    if with_pre and pre_path.exists():
        with rasterio.open(pre_path) as src:
            a = src.read()
        pre = a[:6].astype(np.float32) / 10000.0
        pre_clear = (~np.isin(a[6], SCL_BAD)).astype(np.int8)
        pre_date = json.loads(pre_path.with_suffix(".json").read_text()).get("pre_date")

    date = None
    meta = img_path.with_suffix(".json")
    if meta.exists():
        acq = json.loads(meta.read_text()).get("payload", {}).get("acquisition_date") or [None]
        date = acq[0][:10].replace("/", "-") if acq[0] else None
    return {
        "id": stem, "source": "cems", "fire_id": stem.rsplit("_", 1)[0], "group": stem.split("_")[0],
        "region": "Europe (CEMS)", "split": split, "date": date, "pre_date": pre_date,
        "pixel_size_m": round(pixel_m, 2), "lon": lon, "lat": lat, "crs": crs, "transform": transform,
        "post": post, "pre": pre, "pre_clear": pre_clear,
        "mask": mask, "severity": severity, "cloud": None if cm is None else (cm > 0).astype(np.int8),
    }

