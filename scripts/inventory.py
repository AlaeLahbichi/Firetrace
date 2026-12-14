"""Phase 1 / 2 : inventaire réel des données téléchargées.

    python scripts/inventory.py

Compte les images de chaque source, vérifie formes, types, bandes et masques,
puis écrit outputs/reports/inventory.json et docs/inventaire.md.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from firetrace import PROJECT_ROOT, load_config

CFG = load_config()
RAW = Path(CFG["paths"]["raw"])


def inventory_hls() -> dict | None:
    import rasterio
    from pyproj import CRS

    root = RAW / "hls_burn_scars"
    scenes = sorted(root.rglob("*_merged.tif"))
    if not scenes:
        return None
    masks = sorted(p for p in root.rglob("*.tif") if "mask" in p.name.lower())
    splits = Counter(p.parent.name for p in scenes)

    with rasterio.open(scenes[0]) as src:
        meta = {"bands": src.count, "shape": [src.height, src.width], "dtype": src.dtypes[0],
                "crs": f"EPSG:{src.crs.to_epsg()}" if src.crs.to_epsg() else CRS.from_wkt(src.crs.to_wkt()).name,
"pixel_size_m": round(abs(src.transform.a), 2), "nodata": src.nodata}
        img = src.read()

    values = Counter()
    burned_frac = []
    for m in masks:
        with rasterio.open(m) as src:
            a = src.read(1)
        u, c = np.unique(a, return_counts=True)
        values.update(dict(zip(u.tolist(), c.tolist())))
        valid = a >= 0
        burned_frac.append(float((a == 1).sum() / max(valid.sum(), 1)))
    total = sum(values.values())
    return {
        "scenes": len(scenes), "masks": len(masks), "splits": dict(splits), **meta,
        "sample_range": [float(np.nanmin(img)), float(np.nanmax(img))],
        "mask_values_pct": {str(k): round(100 * v / total, 2) for k, v in sorted(values.items())},
        "scenes_without_burn": int(sum(f == 0 for f in burned_frac)),
        "burned_frac_median_pct": round(100 * float(np.median(burned_frac)), 2),
    }


def inventory_cabuar() -> dict | None:
    import h5py
    import hdf5plugin  # noqa: F401 - indispensable : décompression BZip2

    out = {}
    for path in sorted((RAW / "cabuar").rglob("*.h*5")):
        with h5py.File(path, "r") as f:
            keys = list(f.keys())
            first = f[keys[0]]
            members = Counter()
            fires, folds, burned = set(), Counter(), []
            shapes = {}
            for k in keys:
                g = f[k]
                if not isinstance(g, h5py.Group):
                    continue
                members.update(g.keys())
                fires.add(k.rsplit("_", 1)[0])
                folds[str(g.attrs.get("fold", "?"))] += 1
                if "mask" in g:
                    m = g["mask"][...]
                    burned.append(float((m > 0).mean()))
                for name in g.keys():
                    shapes.setdefault(name, [list(g[name].shape), str(g[name].dtype)])
            sample = first["post_fire"][...] if "post_fire" in first else None
        out[path.name] = {
            "patches": len(keys), "fires": len(fires), "with_pre_fire": members.get("pre_fire", 0),
            "members": dict(members), "shapes_dtypes": shapes, "folds": dict(folds),
            "sample_post_fire_range": None if sample is None else [float(sample.min()), float(sample.max())],
            "burned_frac_median_pct": round(100 * float(np.median(burned)), 2) if burned else None,
        }
    return out or None


def inventory_kaggle() -> dict | None:
    from PIL import Image

    root = RAW / "kaggle_wildfire"
    imgs = [p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if not imgs:
        return None
    by = Counter((p.parent.parent.name, p.parent.name) for p in imgs)
    sizes = Counter(Image.open(p).size for p in imgs[:200])
    return {"images": len(imgs), "split_class": {f"{s}/{c}": n for (s, c), n in sorted(by.items())},
            "sizes_sample": {f"{w}x{h}": n for (w, h), n in sizes.items()}}


def to_markdown(inv: dict) -> str:
    lines = ["# Inventaire réel des données", "", "_Généré par `scripts/inventory.py`._", ""]
    for name, data in inv.items():
        lines += [f"## {name}", "", "```json", json.dumps(data, indent=2, ensure_ascii=False), "```", ""]
    return "\n".join(lines)


def main() -> None:
    inv = {}
    for name, fn in [("HLS Burn Scars", inventory_hls), ("CaBuAr", inventory_cabuar),
                     ("Kaggle Wildfire", inventory_kaggle)]:
        print(f"== {name}", flush=True)
        try:
            res = fn()
        except Exception as exc:  # noqa: BLE001 - on signale sans bloquer les autres sources
            res = {"erreur": repr(exc)}
        inv[name] = res if res is not None else "non téléchargé"
        print(json.dumps(inv[name], indent=2, ensure_ascii=False), flush=True)

    reports = Path(CFG["paths"]["outputs"]) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "inventory.json").write_text(json.dumps(inv, indent=2, ensure_ascii=False))
    (PROJECT_ROOT / "docs" / "inventaire.md").write_text(to_markdown(inv))
    print("\nÉcrit : outputs/reports/inventory.json, docs/inventaire.md")


if __name__ == "__main__":
    main()
