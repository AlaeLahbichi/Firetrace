"""Modèle A : image Sentinel-2 AVANT le feu pour chaque image Wildfires-CEMS (indispensable au dNBR).

    python scripts/download_cems_pre.py            # toutes les images (reprend là où il s'est arrêté)
    python scripts/download_cems_pre.py --limit 3  # essai
    python scripts/download_cems_pre.py --redo     # refait aussi les images déjà traitées

Pour chaque image CEMS (emprise et date lues dans *_S2L2A.json et *_S2L2A.tif) :
  1. on cherche sur Planetary Computer les scènes Sentinel-2 L2A des 120 jours précédents (< 30 % de nuages) ;
  2. on les teste toutes (jusqu'à 12 dates), en basse résolution, et on mesure sur la zone brûlée (masque DEL)
     le gain de NBR par rapport à l'après feu. La date de début du feu n'est pas fournie : une scène prise
     PENDANT le feu a déjà une partie brûlée, donc un gain plus faible. On garde la plus récente des scènes
     claires (SCL) dont le gain atteint 90 % du meilleur gain et au moins 0,10 ;
  3. on la lit sur la grille exacte de l'image après feu (même emprise, même taille de pixel).
Sortie, à côté de l'image : <id>_PRE.tif (B02 B03 B04 B8A B11 B12 en réflectance x 10 000, uint16, + SCL)
et <id>_PRE.json (scène, date, nuages, gain de NBR). Les images sans scène valable sont listées dans
data/raw/wildfires_cems/pre_missing.csv.
"""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import planetary_computer
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from firetrace import load_config

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
BANDS = ["B02", "B03", "B04", "B8A", "B11", "B12", "SCL"]
ROOT = Path(load_config()["paths"]["raw"]) / "wildfires_cems"
DAYS_BACK = 120
MIN_NBR_GAIN = 0.10
MAX_CANDIDATES = 12
NEAR_BEST = 0.9  # part du meilleur gain exigée (préférer une scène récente sans prendre une scène pendant le feu)
SCL_BAD = [0, 1, 3, 8, 9, 10, 11]  # sans donnée, saturé, ombre, nuages, cirrus, neige


def offset(item) -> int:
    baseline = float(item.properties.get("s2:processing_baseline", "0") or 0)
    return -1000 if baseline >= 4.0 else 0


def read_bands(items: list, bands: list[str], crs, transform, width: int, height: int) -> np.ndarray:
    """Mosaïque des scènes d'une même date sur la grille demandée (la première scène qui a une valeur gagne)."""
    out = np.zeros((len(bands), height, width), np.float32)
    for item in items:
        for i, band in enumerate(bands):
            href = planetary_computer.sign(item.assets[band].href)
            method = Resampling.nearest if band == "SCL" else Resampling.bilinear
            with rasterio.open(href) as src, WarpedVRT(src, crs=crs, transform=transform, width=width,
                                                       height=height, resampling=method, nodata=0) as vrt:
                a = vrt.read(1).astype(np.float32)
            if band != "SCL":
                a = np.where(a > 0, np.clip(a + offset(item), 1, None), 0)
            out[i] = np.where(out[i] == 0, a, out[i])
    return out


def nbr(b8a: np.ndarray, b12: np.ndarray) -> np.ndarray:
    return (b8a - b12) / (b8a + b12 + 1e-6)


def process(img_path: Path, catalog: Client, redo: bool = False) -> dict:
    stem = img_path.name[: -len("_S2L2A.tif")]
    out_tif, out_json = img_path.with_name(f"{stem}_PRE.tif"), img_path.with_name(f"{stem}_PRE.json")
    if out_tif.exists() and not redo:
        return {"id": stem, "status": "déjà fait"}
    meta = json.loads(img_path.with_suffix(".json").read_text())
    post_date = datetime.strptime(meta["payload"]["acquisition_date"][0][:10], "%Y/%m/%d")
    with rasterio.open(img_path) as src:
        crs, transform, width, height, bounds = src.crs, src.transform, src.width, src.height, src.bounds
        post = src.read([9, 12]).astype(np.float32)  # B8A, B12 (réflectance 0-1)
    with rasterio.open(img_path.with_name(f"{stem}_DEL.tif")) as src:
        burned = src.read(1) > 0

    # Grille réduite (1/4) pour trier les candidates vite
    f = 4
    sw, sh = max(width // f, 8), max(height // f, 8)
    small_tr = transform * transform.scale(width / sw, height / sh)
    rows = (np.arange(sh) * height / sh).astype(int)
    cols = (np.arange(sw) * width / sw).astype(int)
    burned_s = burned[np.ix_(rows, cols)]
    post_nbr = nbr(post[0], post[1])[np.ix_(rows, cols)]

    dates = f"{(post_date - timedelta(days=DAYS_BACK)):%Y-%m-%d}/{(post_date - timedelta(days=1)):%Y-%m-%d}"
    items = catalog.search(collections=["sentinel-2-l2a"], bbox=list(bounds), datetime=dates,
                           query={"eo:cloud_cover": {"lt": 30}}).item_collection()
    by_day: dict[str, list] = {}
    for it in items:
        by_day.setdefault(it.properties["datetime"][:10], []).append(it)
    tried, scored = 0, []  # (jour, gain, part claire)
    for day in sorted(by_day, reverse=True)[:MAX_CANDIDATES]:
        tried += 1
        s = read_bands(by_day[day], ["B8A", "B12", "SCL"], crs, small_tr, sw, sh)
        ok = (s[0] > 0) & ~np.isin(s[2], SCL_BAD)
        zone = burned_s & ok if burned_s.any() else ok
        if ok.mean() < 0.9 or zone.sum() < 4:
            continue
        gain = float(nbr(s[0] / 1e4, s[1] / 1e4)[zone].mean() - post_nbr[zone].mean()) if burned_s.any() else 1.0
        scored.append((day, gain, float(ok.mean())))
    best = max((g for _, g, _ in scored), default=0.0)
    for day, gain, clear in scored:  # du plus récent au plus ancien
        if gain < MIN_NBR_GAIN or gain < NEAR_BEST * best:
            continue
        group = by_day[day]
        full = read_bands(group, BANDS, crs, transform, width, height)
        profile = {"driver": "GTiff", "dtype": "uint16", "count": len(BANDS), "height": height, "width": width,
                   "crs": crs, "transform": transform, "nodata": 0, "compress": "deflate", "tiled": True}
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(full.astype(np.uint16))
            dst.descriptions = tuple(BANDS)
        info = {"id": stem, "status": "ok", "pre_date": day, "post_date": f"{post_date:%Y-%m-%d}",
                "days_before": (post_date - datetime.strptime(day, "%Y-%m-%d")).days,
                "items": [it.id for it in group], "cloud_cover_pct": [it.properties["eo:cloud_cover"] for it in group],
                "boa_offset": [offset(it) for it in group], "nbr_gain_burned": round(gain, 3),
                "best_gain": round(best, 3), "clear_pct": round(100 * clear, 1),
                "values": "réflectance x 10000 (offset déjà appliqué), SCL en dernière bande"}
        out_json.write_text(json.dumps(info, indent=2, ensure_ascii=False))
        return info
    return {"id": stem, "status": "aucune scène valable", "candidates": len(by_day), "tried": tried}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--redo", action="store_true", help="recalcule aussi les images déjà traitées")
    args = parser.parse_args()
    imgs = sorted(ROOT.rglob("*_S2L2A.tif"))[: args.limit]
    catalog = Client.open(STAC_URL)
    missing = []
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(process, p, catalog, args.redo): p for p in imgs}
        for k, fut in enumerate(as_completed(futures), 1):
            p = futures[fut]
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001 - une image en échec ne bloque pas les autres
                r = {"id": p.name[:-10], "status": f"erreur : {exc!r}"[:200]}
            if r["status"] not in ("ok", "déjà fait"):
                missing.append(r)
            print(f"[{k}/{len(imgs)}] {r['id']} : {r['status']}"
                  + (f" ({r['pre_date']}, {r['days_before']} j avant, gain NBR {r['nbr_gain_burned']})"
                     if r["status"] == "ok" else ""), flush=True)
    with open(ROOT / "pre_missing.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "status", "candidates", "tried"], extrasaction="ignore")
        w.writeheader()
        w.writerows(missing)
    print(f"\nImages avant feu : {len(imgs) - len(missing)} / {len(imgs)} ; manquantes -> {ROOT / 'pre_missing.csv'}")


if __name__ == "__main__":
    main()
