"""Lecteurs des deux sources du projet, une par modèle.

Modèle A (satellite, zones brûlées) : Wildfires-CEMS + image avant feu (scripts/download_cems_pre.py).
    id, source, fire_id, group, split, date, pixel_size_m,
    post     : (6, H, W) float32, réflectance 0-1, bandes B02 B03 B04 B8A B11 B12
    pre      : idem ou None (image avant feu, même grille)
    mask     : (H, W) int8 : 1 brûlé, 0 non brûlé, -1 sans donnée
    severity : (H, W) int8 0 non brûlé / 1 faible / 2 modérée / 3 forte, ou None
    cloud    : (H, W) int8 1 = nuage ou ombre (CloudSen12) ; pre_clear : 1 = pixel clair avant feu (SCL)

Modèle B (photos terrain, flammes) : Fire Segmentation (Hugging Face).
    id, source, split, image (H, W, 3) uint8 RGB, mask (H, W) uint8 1 = flamme, n_instances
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


# ----------------------------------------------------------------------------- Modèle A : Wildfires-CEMS
def _deg_to_m(transform, lat: float) -> float:
    """Taille moyenne d'un pixel en mètres pour une grille en degrés."""
    dx = abs(transform.a) * 111_320 * np.cos(np.radians(lat))
    dy = abs(transform.e) * 110_540
    return float(np.sqrt(dx * dy))


def iter_cems(splits: tuple[str, ...] = ("train", "val", "test"), with_pre: bool = True) -> Iterator[dict]:
    import json

    import rasterio

    root = RAW / "wildfires_cems"
    for split in splits:
        for img_path in sorted((root / split).rglob("*_S2L2A.tif")):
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
            yield {
                "id": stem, "source": "cems", "fire_id": stem.rsplit("_", 1)[0], "group": stem.split("_")[0],
                "region": "Europe (CEMS)", "split": split, "date": date, "pre_date": pre_date,
                "pixel_size_m": round(pixel_m, 2), "post": post, "pre": pre, "pre_clear": pre_clear,
                "mask": mask, "severity": severity, "cloud": None if cm is None else (cm > 0).astype(np.int8),
            }


# ----------------------------------------------------------------------------- Modèle B : photos de feu
def _polygons_to_mask(label: Path, h: int, w: int) -> tuple[np.ndarray, int]:
    """Étiquettes YOLO-seg (« classe x1 y1 x2 y2 ... » normalisés) -> masque binaire."""
    import cv2

    mask = np.zeros((h, w), np.uint8)
    n = 0
    if label.exists():
        for line in label.read_text().split("\n"):
            v = line.split()
            if len(v) < 7:
                continue
            pts = np.array(v[1:], np.float32).reshape(-1, 2) * [w, h]
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
            n += 1
    return mask, n


def iter_fire_photos(splits: tuple[str, ...] = ("train", "val")) -> Iterator[dict]:
    from PIL import Image

    root = RAW / "fire_photos"
    for split in splits:
        for img_path in sorted((root / "images" / split).iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                continue
            image = np.asarray(Image.open(img_path).convert("RGB"))
            mask, n = _polygons_to_mask(root / "labels" / split / f"{img_path.stem}.txt", *image.shape[:2])
            yield {"id": img_path.stem, "source": "fire_photos", "split": split, "path": str(img_path),
                   "image": image, "mask": mask, "n_instances": n}
