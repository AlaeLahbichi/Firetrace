"""Lecteurs communs : chaque source est rendue dans le même format.

Chaque échantillon est un dict :
    id, source, fire_id, group, split, date, pixel_size_m,
    post   : (6, H, W) float32, réflectance 0-1, bandes B02 B03 B04 B8A B11 B12
    pre    : idem ou None (image avant le feu, CaBuAr seulement)
    mask   : (H, W) int8 : 1 brûlé, 0 non brûlé, -1 sans donnée
    comments : codes qualité CaBuAr (liste d'entiers) ou []
"""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from firetrace import load_config

RAW = Path(load_config()["paths"]["raw"])
BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12"]

# CaBuAr : 12 bandes L2A dans cet ordre -> indices des 6 bandes communes
CABUAR_ALL = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
CABUAR_IDX = [CABUAR_ALL.index(b) for b in BANDS]  # [1, 2, 3, 8, 10, 11]

# Codes de contrôle manuel (article CaBuAr, tableau II) ; -1 non documenté = sans commentaire
CABUAR_COMMENTS = {
    0: "zone touchée dans la partie incomplète", 1: "image incomplète", 2: "petite zone brûlée",
    3: "masque légèrement décalé", 4: "masque totalement faux", 5: "zone brûlée étendue",
    6: "nuages sur la zone brûlée", 7: "trop de nuages sur l'image", 8: "feu en cours",
    9: "neige sur la zone brûlée", 10: "masque plus petit que la zone brûlée",
    11: "masque plus grand que la zone brûlée", 12: "masque dans la zone sans données",
    13: "masque en partie hors de la zone",
}


# ----------------------------------------------------------------------------- HLS Burn Scars
def _hls_meta(path: Path) -> dict:
    # subsetted_512x512_HLS.S30.T10SEH.2018245.v1.4_merged.tif
    parts = path.name.split(".")
    tile, yday = parts[2], parts[3]
    date = pd.to_datetime(yday, format="%Y%j").date().isoformat()
    return {"region": tile, "date": date, "group": f"{tile}_{yday[:4]}"}


def iter_hls(splits: tuple[str, ...] = ("training", "validation")) -> Iterator[dict]:
    import rasterio

    root = RAW / "hls_burn_scars"
    for split in splits:
        for img_path in sorted((root / split).glob("*_merged.tif")):
            mask_path = img_path.with_name(img_path.name.replace("_merged.tif", ".mask.tif"))
            with rasterio.open(img_path) as src:
                post = src.read().astype(np.float32)
            with rasterio.open(mask_path) as src:
                mask = src.read(1).astype(np.int8)
            meta = _hls_meta(img_path)
            yield {
                "id": img_path.name.replace("_merged.tif", ""), "source": "hls", "fire_id": None,
                "group": meta["group"], "region": meta["region"], "split": split, "date": meta["date"],
                "pixel_size_m": 30.0, "post": post, "pre": None, "mask": mask, "comments": [],
            }


# ----------------------------------------------------------------------------- CaBuAr
def _cabuar_scene_info() -> pd.DataFrame:
    """Par (uuid, post) : date, baseline de traitement et offset à appliquer."""
    m = pd.read_parquet(RAW / "cabuar" / "metadata.parquet", columns=["uuid", "name", "timestamp", "post"])
    m = m.drop_duplicates(["uuid", "post"]).copy()
    m["baseline"] = m["name"].str.extract(r"_N(\d{4})_")[0].astype(int)
    m["offset"] = np.where(m["baseline"] >= 400, -1000, 0)  # baseline >= 04.00 : réflectance = (DN - 1000) / 1e4
    return m.set_index(["uuid", "post"])


def _to_reflectance(dn: np.ndarray, offset: int) -> np.ndarray:
    """(H, W, 12) uint16 -> (6, H, W) float32 réflectance ; DN = 0 reste 0 (sans donnée)."""
    x = dn[..., CABUAR_IDX].astype(np.float32)
    nodata = x == 0
    x = np.clip((x + offset) / 10000.0, 0, None)
    x[nodata] = 0
    return np.moveaxis(x, -1, 0)


def iter_cabuar(files: tuple[str, ...] = ("512x512.hdf5", "chabud_test.h5")) -> Iterator[dict]:
    import h5py
    import hdf5plugin  # noqa: F401 - décompression BZip2

    info = _cabuar_scene_info()
    for fname in files:
        with h5py.File(RAW / "cabuar" / "raw" / "patched" / fname, "r") as f:
            for key in f.keys():
                g = f[key]
                uuid = key.rsplit("_", 1)[0]

                def scene(post: bool):
                    try:
                        return info.loc[(uuid, post)]
                    except KeyError:
                        return None

                s_post, s_pre = scene(True), scene(False)
                mask = (g["mask"][..., 0] > 0).astype(np.int8)
                post = _to_reflectance(g["post_fire"][...], int(s_post["offset"]) if s_post is not None else 0)
                pre = None
                if "pre_fire" in g:
                    pre = _to_reflectance(g["pre_fire"][...], int(s_pre["offset"]) if s_pre is not None else 0)
                nodata = (post == 0).all(axis=0)
                mask[nodata] = -1
                comments = [int(c) for c in np.atleast_1d(g.attrs.get("comments", [-1])) if int(c) >= 0]
                yield {
                    "id": key, "source": "cabuar" if fname.startswith("512") else "cabuar_test",
                    "fire_id": uuid, "group": uuid, "region": "California", "split": str(g.attrs.get("fold")),
                    "date": None if s_post is None else str(s_post["timestamp"])[:10],
                    "baseline_post": None if s_post is None else int(s_post["baseline"]),
                    "pixel_size_m": 20.0, "post": post, "pre": pre, "mask": mask, "comments": comments,
                }
