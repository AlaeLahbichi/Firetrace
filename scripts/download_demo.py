"""Phase 1 (étape 1.7) : scènes Sentinel-2 L2A de démonstration, avant / après un incendie réel.

    python scripts/download_demo.py

Cas choisi : incendies de Gironde, été 2022 (Landiras + La Teste-de-Buch) : plusieurs zones brûlées
distinctes sur la même image, idéal pour tester segmentation + séparation des zones + sévérité.
Source : Microsoft Planetary Computer (gratuit, sans compte). Seule la zone utile est lue (lecture fenêtrée).
Sortie : data/raw/demo/<nom>/{pre,post}.tif (B02 B03 B04 B8A B11 B12 SCL, 20 m, valeurs brutes) + meta.json
"""

import json
from pathlib import Path

import numpy as np
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from shapely.geometry import box, shape

from firetrace import load_config

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12", "SCL"]

SCENES = {
    "gironde_2022": {
        "bbox": [-1.30, 44.25, -0.40, 44.70],          # lon_min, lat_min, lon_max, lat_max
        "crs": "EPSG:32630",                          # UTM 30N
        "pre": "2022-06-01/2022-07-10",               # avant le début des feux (12 juillet)
        "post": "2022-08-25/2022-09-30",              # après Landiras 2 (août)
        "note": "Landiras (~21 000 ha au total, deux départs) et La Teste-de-Buch (~7 000 ha), juillet-août 2022",
    },
}


def best_item(catalog: Client, bbox: list[float], dates: str):
    """Scène la moins nuageuse qui couvre entièrement la zone."""
    items = catalog.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=dates,
                           query={"eo:cloud_cover": {"lt": 20}}).item_collection()
    aoi = box(*bbox)
    full = [it for it in items if shape(it.geometry).contains(aoi)]
    if not full:
        raise RuntimeError(f"Aucune scène ne couvre toute la zone sur {dates}")
    return min(full, key=lambda it: it.properties["eo:cloud_cover"])


def read_on_grid(item, crs: str, bounds: tuple, res: float = 20.0) -> tuple[np.ndarray, rasterio.Affine]:
    """Lit chaque bande sur une grille commune (20 m) : bilinéaire pour l'image, plus proche voisin pour SCL."""
    left, bottom, right, top = bounds
    width, height = int((right - left) // res), int((top - bottom) // res)
    transform = from_origin(left, top, res, res)
    out = np.zeros((len(BANDS), height, width), dtype=np.uint16)
    for i, band in enumerate(BANDS):
        href = planetary_computer.sign(item.assets[band].href)
        method = Resampling.nearest if band == "SCL" else Resampling.bilinear
        with rasterio.open(href) as src, WarpedVRT(src, crs=crs, transform=transform, width=width,
                                                   height=height, resampling=method) as vrt:
            out[i] = vrt.read(1)
        print(f"     {band} ok", flush=True)
    return out, transform


def main() -> None:
    raw = Path(load_config()["paths"]["raw"])
    catalog = Client.open(STAC_URL)
    for name, sc in SCENES.items():
        dest = raw / "demo" / name
        dest.mkdir(parents=True, exist_ok=True)
        bounds = transform_bounds("EPSG:4326", sc["crs"], *sc["bbox"])
        meta = {"name": name, "note": sc["note"], "bbox_lonlat": sc["bbox"], "crs": sc["crs"],
                "pixel_size_m": 20, "bands": BANDS, "values": "DN bruts L2A (réflectance = (DN + offset) / 10000)"}
        for when in ("pre", "post"):
            item = best_item(catalog, sc["bbox"], sc[when])
            p = item.properties
            print(f"-> {name}/{when} : {item.id}  nuages {p['eo:cloud_cover']:.1f} %", flush=True)
            path = dest / f"{when}.tif"
            if not path.exists():
                data, transform = read_on_grid(item, sc["crs"], bounds)
                profile = {"driver": "GTiff", "dtype": "uint16", "count": len(BANDS), "height": data.shape[1],
                           "width": data.shape[2], "crs": sc["crs"], "transform": transform, "nodata": 0,
                           "compress": "deflate", "tiled": True}
                with rasterio.open(path, "w", **profile) as dst:
                    dst.write(data)
                    dst.descriptions = tuple(BANDS)
            baseline = float(p.get("s2:processing_baseline", "0") or 0)
            meta[when] = {"item_id": item.id, "datetime": p["datetime"], "cloud_cover_pct": p["eo:cloud_cover"],
                          "processing_baseline": p.get("s2:processing_baseline"),
                          "boa_offset": -1000 if baseline >= 4.0 else 0, "file": path.name}
        (dest / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
        print(f"   écrit : {dest}", flush=True)


if __name__ == "__main__":
    main()
