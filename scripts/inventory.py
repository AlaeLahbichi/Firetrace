"""Inventaire réel des deux sources téléchargées (modèle A : CEMS, modèle B : photos de feu).

    python scripts/inventory.py

Compte les images, vérifie formes, splits et masques,
puis écrit outputs/reports/inventory.json et docs/inventaire.md.
"""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from firetrace import PROJECT_ROOT, load_config

CFG = load_config()
RAW = Path(CFG["paths"]["raw"])


def _tiles(h: int, w: int, tile: int = 256) -> int:
    """Nombre de tuiles d'entraînement tile x tile sans recouvrement (bords complétés)."""
    return int(np.ceil(h / tile) * np.ceil(w / tile))


def inventory_cems() -> dict | None:
    import rasterio

    root = RAW / "wildfires_cems"
    imgs = sorted(root.rglob("*_S2L2A.tif"))
    if not imgs:
        return None
    splits, tiles, acts, burned = Counter(), 0, set(), []
    with_gra = 0
    for p in imgs:
        splits[p.relative_to(root).parts[0]] += 1
        acts.add(p.name.split("_")[0])
        with rasterio.open(p) as src:
            tiles += _tiles(src.height, src.width)
        with rasterio.open(p.with_name(p.name.replace("_S2L2A", "_DEL"))) as src:
            burned.append(float((src.read(1) > 0).mean()))
        gra = p.with_name(p.name.replace("_S2L2A", "_GRA"))
        if gra.exists():
            with rasterio.open(gra) as src:
                with_gra += int(0 < src.read(1).max() <= 4)
    with_pre = sum(1 for p in imgs if p.with_name(p.name.replace("_S2L2A", "_PRE")).exists())
    return {"images": len(imgs), "activations": len(acts), "splits": dict(splits), "with_severity": with_gra,
            "with_pre_fire": with_pre,
            "pixel_size_m": 10, "burned_frac_median_pct": round(100 * float(np.median(burned)), 2),
            "tiles_256": tiles}


def inventory_photos() -> dict | None:
    from PIL import Image

    root = RAW / "fire_photos"
    imgs = [p for p in (root / "images").rglob("*") if p.is_file()] if (root / "images").exists() else []
    if not imgs:
        return None
    splits = Counter(p.parent.name for p in imgs)
    labels = [root / "labels" / p.parent.name / f"{p.stem}.txt" for p in imgs]
    with_fire = sum(1 for lab in labels if lab.exists() and lab.read_text().strip())
    sizes = [Image.open(p).size for p in imgs]
    return {"photos": len(imgs), "splits": dict(splits), "with_fire": with_fire, "without_fire": len(imgs) - with_fire,
            "formats": dict(Counter(p.suffix.lower() for p in imgs)),
            "median_size": [int(np.median([w for w, _ in sizes])), int(np.median([h for _, h in sizes]))],
            "labels": "polygones YOLO-seg générés automatiquement (YOLOv8 + SAM 2.1 ; règle HSV pour 219 photos)"}


def to_markdown(inv: dict) -> str:
    lines = ["# Inventaire réel des données", "", "_Généré par `scripts/inventory.py`._", ""]
    for name, data in inv.items():
        lines += [f"## {name}", "", "```json", json.dumps(data, indent=2, ensure_ascii=False), "```", ""]
    return "\n".join(lines)


def main() -> None:
    inv = {}
    for name, fn in [("Modèle A - Wildfires-CEMS", inventory_cems), ("Modèle B - Fire Segmentation (photos)", inventory_photos)]:
        print(f"== {name}", flush=True)
        try:
            res = fn()
        except Exception as exc:  # noqa: BLE001 - on signale sans bloquer l'autre source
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
