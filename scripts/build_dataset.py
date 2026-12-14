"""Phases 3 et 4 : prétraitement des images CEMS et construction des jeux d'entraînement.

    python scripts/build_dataset.py              # tout (≈ 15 min), reprend les images déjà écrites
    python scripts/build_dataset.py --redo       # réécrit aussi les images déjà traitées
    python scripts/build_dataset.py --plate-only # seulement la planche de contrôle

Sorties dans data/processed/cems/ (hors Git) :
    <split>/<id>_img.tif  12 bandes uint16 (après feu B02..B12 puis avant feu, réflectance x 10 000), tuilé 256
    <split>/<id>_lbl.tif  4 bandes uint8 : masque (0/1, 255 = invalide), sévérité (0-3, 255 = absente),
                          validité (0/1), image avant feu claire (0/1)
    images.csv            une ligne par image (offset dNBR, centre, dates, exclusion)
    index.csv             une ligne par tuile 256x256 (fenêtre, % brûlé, % invalide, gardée ou non)       [4.1-4.3]
    split.csv             image -> train / val / test (découpage officiel CEMS, par activation)          [4.4]
    test_geo.csv          images du test situées loin de toute image d'entraînement                       [4.5]
    stats.json            écrêtage et normalisation, calculés sur le train seulement                      [3.9-3.10]
Planche de contrôle : outputs/figures/preprocess/planche_controle.png                                     [3.11]
Résumé : outputs/reports/dataset_summary.json
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from firetrace import load_config
from firetrace.data.readers import cems_paths, read_cems
from firetrace.preprocess import CHANNELS, Normalizer, compute_stats, denoise, nbr, preprocess

CFG = load_config()
OUT = Path(CFG["paths"]["processed"]) / "cems"
FIG = Path(CFG["paths"]["outputs"]) / "figures" / "preprocess"
REP = Path(CFG["paths"]["outputs"]) / "reports"
TILE = CFG["data"]["tile_size"]
STRIDE = TILE - CFG["data"]["tile_overlap"]
MAX_INVALID = CFG["data"]["max_invalid_fraction"]
PP = CFG["preprocess"]
NODATA = 255


def tile_starts(n: int) -> list[int]:
    """Positions de départ des tuiles sur un axe : pas de STRIDE, dernière tuile collée au bord."""
    if n <= TILE:
        return [0]
    starts = list(range(0, n - TILE + 1, STRIDE))
    if starts[-1] != n - TILE:
        starts.append(n - TILE)
    return starts


def process_image(img_path: Path, split: str, redo: bool) -> dict:
    s = read_cems(img_path, split)
    out_img, out_lbl = OUT / split / f"{s['id']}_img.tif", OUT / split / f"{s['id']}_lbl.tif"
    p = preprocess(s, denoise_method=PP["denoise"], fix_stripes=PP["fix_stripes"])
    valid, pre_valid = p["valid"], p["pre_valid"]
    mask = s["mask"]
    h, w = mask.shape

    if redo or not (out_img.exists() and out_lbl.exists()):
        out_img.parent.mkdir(parents=True, exist_ok=True)
        pre = s["pre"] if s["pre"] is not None else np.zeros_like(s["post"])
        bands = np.concatenate([s["post"], pre]) * 10000
        prof = {"driver": "GTiff", "height": h, "width": w, "crs": s["crs"], "transform": s["transform"],
                "tiled": True, "blockxsize": TILE, "blockysize": TILE, "compress": "deflate", "predictor": 2}
        with rasterio.open(out_img, "w", count=12, dtype="uint16", **prof) as dst:
            dst.write(np.clip(bands, 0, 65535).astype(np.uint16))
        sev = s["severity"] if s["severity"] is not None else np.full((h, w), NODATA, np.uint8)
        lbl = np.stack([np.where(valid, mask, NODATA), np.where(valid, sev, NODATA), valid, pre_valid]).astype(np.uint8)
        with rasterio.open(out_lbl, "w", count=4, dtype="uint8", **prof) as dst:
            dst.write(lbl)
            dst.descriptions = ("mask", "severity", "valid", "pre_valid")

    # Tuiles (fenêtres) et leurs statistiques
    burned = (mask == 1) & valid
    cloud = s["cloud"] if s["cloud"] is not None else np.zeros((h, w), np.int8)
    tiles = []
    for r in tile_starts(h):
        for c in tile_starts(w):
            sl = (slice(r, r + TILE), slice(c, c + TILE))
            area = TILE * TILE  # les tuiles qui dépassent (image < 256) sont complétées par des pixels invalides
            n_valid = int(valid[sl].sum())
            tiles.append({"id": s["id"], "row": r, "col": c, "burned_pct": 100 * burned[sl].sum() / area,
                          "invalid_pct": 100 * (1 - n_valid / area), "cloud_pct": 100 * (cloud[sl] > 0).sum() / area,
                          "pre_valid_pct": 100 * pre_valid[sl].sum() / area})

    # Offset estimé sans label (mode) contre l'offset « vrai » (médiane du dNBR hors zone brûlée)
    true_offset = None
    if s["pre"] is not None:
        sel = pre_valid & (mask == 0)
        if sel.sum() > 100:
            true_offset = float(np.median((nbr(s["pre"]) - nbr(s["post"]))[sel]))

    # Échantillon de pixels pour les statistiques de normalisation (train seulement)
    sample = None
    if split == "train":
        idx = np.flatnonzero(valid)
        rng = np.random.default_rng(int.from_bytes(s["id"].encode()[-8:], "little"))
        pick = rng.choice(idx, size=min(PP["stats_pixels_per_image"], idx.size), replace=False)
        sample = p["image"].reshape(len(CHANNELS), -1)[:, pick].astype(np.float32)

    info = {"id": s["id"], "group": s["group"], "split": split, "date": s["date"], "pre_date": s["pre_date"],
            "height": h, "width": w, "pixel_size_m": s["pixel_size_m"], "lon": s["lon"], "lat": s["lat"],
            "has_pre": s["pre"] is not None, "has_severity": s["severity"] is not None,
            "burned_pct": 100 * burned.sum() / max(valid.sum(), 1), "valid_pct": 100 * valid.mean(),
            "pre_valid_pct": 100 * pre_valid.mean(), "dnbr_offset": p["dnbr_offset"], "dnbr_offset_true": true_offset}
    return {"info": info, "tiles": tiles, "sample": sample}


def geo_test(images: pd.DataFrame, min_km: float) -> pd.DataFrame:
    """Images du test dont le centre est à plus de min_km de toute image train / val (région jamais vue)."""
    def xyz(df):
        lat, lon = np.radians(df.lat.values), np.radians(df.lon.values)
        return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], 1)

    test, seen = images[images.split == "test"], images[images.split != "test"]
    cos = np.clip(xyz(test) @ xyz(seen).T, -1, 1)
    dist_km = 6371 * np.arccos(cos.max(axis=1))
    out = test[["id", "group", "lon", "lat"]].assign(nearest_train_km=dist_km.round(1))
    return out[out.nearest_train_km > min_km]


def control_plate(images: pd.DataFrame, stats: dict) -> Path:
    """3.11 : brut, normalisé, dNBR avant / après correction, validité, et ce que le débruitage enlèverait."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    norm = Normalizer(stats)
    picks = images[images.has_pre].sort_values("dnbr_offset", key=abs, ascending=False)
    ids = list(picks.id.head(2)) + list(picks.iloc[2:].sample(2, random_state=CFG["seed"]).id)
    paths = {p.name[: -len("_S2L2A.tif")]: (p, sp) for p, sp in cems_paths()}
    cols = ["Brut (fausses couleurs)", "Normalisé (fausses couleurs)", "dNBR brut", "dNBR corrigé de l'offset",
            "Validité (blanc = valide)", "Débruitage médian : différence"]
    fig, axes = plt.subplots(len(ids), len(cols), figsize=(3.2 * len(cols), 3.2 * len(ids)))
    for row, img_id in zip(axes, ids):
        s = read_cems(*paths[img_id])
        raw = preprocess(s)
        x = norm(raw["image"].copy(), raw["valid"])
        fc = lambda a: np.clip(a.transpose(1, 2, 0), 0, 1)  # noqa: E731
        row[0].imshow(fc(s["post"][[5, 3, 2]] / 0.4))
        row[1].imshow(fc((x[[5, 3, 2]] + 2.5) / 5))
        d_cor = raw["image"][CHANNELS.index("dNBR")]
        for ax, d in [(row[2], d_cor + raw["dnbr_offset"]), (row[3], d_cor)]:
            ax.imshow(np.where(raw["pre_valid"], d, np.nan), cmap="RdYlGn_r", vmin=-0.3, vmax=0.8)
        row[3].set_xlabel(f"offset {raw['dnbr_offset']:+.2f}", fontsize=8)
        row[4].imshow(raw["valid"], cmap="gray", vmin=0, vmax=1)
        med = denoise(s["post"], "median")
        row[5].imshow(np.abs(med - s["post"]).max(axis=0), cmap="magma", vmin=0, vmax=0.05)
        row[0].set_ylabel(img_id, fontsize=8)
    for ax, t in zip(axes[0], cols):
        ax.set_title(t, fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Phase 3 : contrôle du prétraitement (2 images à fort offset dNBR, 2 au hasard)")
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / "planche_controle.png"
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--plate-only", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    if args.plate_only:
        images = pd.read_csv(OUT / "images.csv")
        print(control_plate(images, json.loads((OUT / "stats.json").read_text())))
        return

    jobs = cems_paths()
    infos, tiles, samples = [], [], []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(process_image, p, sp, args.redo): p for p, sp in jobs}
        for k, fut in enumerate(as_completed(futures), 1):
            r = fut.result()
            infos.append(r["info"])
            tiles += r["tiles"]
            if r["sample"] is not None:
                samples.append(r["sample"])
            if k % 25 == 0 or k == len(jobs):
                print(f"[{k}/{len(jobs)}] images prétraitées", flush=True)

    images = pd.DataFrame(infos).sort_values(["split", "id"]).reset_index(drop=True)
    excl_path = REP / "exclusions.csv"
    excluded = set(pd.read_csv(excl_path).id) if excl_path.exists() else set()
    images["excluded"] = images.id.isin(excluded) & (images.split != "test")  # le test n'est jamais filtré

    index = pd.DataFrame(tiles).merge(images[["id", "group", "split", "date", "excluded", "has_severity"]], on="id")
    too_invalid = index.invalid_pct > 100 * MAX_INVALID
    index["kept"] = ~index.excluded & ~too_invalid
    index["reason"] = np.select([index.excluded, too_invalid], ["image exclue (phase 2)", "trop de pixels invalides"], "")
    index["has_fire"] = index.burned_pct > 0

    # 4.4 découpage : officiel CEMS, une activation dans un seul split (vérifié)
    split = images[["id", "group", "split"]]
    per_group = split.groupby("group").split.nunique()
    assert (per_group == 1).all(), f"activations dans plusieurs splits : {list(per_group[per_group > 1].index)}"

    stats = compute_stats(np.concatenate(samples, axis=1))
    stats["source"] = "train uniquement, pixels valides"
    OUT.mkdir(parents=True, exist_ok=True)
    images.to_csv(OUT / "images.csv", index=False)
    index.to_csv(OUT / "index.csv", index=False)
    split.to_csv(OUT / "split.csv", index=False)
    geo = geo_test(images, CFG["dataset"]["geo_test_min_km"])
    geo.to_csv(OUT / "test_geo.csv", index=False)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))

    off = images.dropna(subset=["dnbr_offset_true"])
    kept = index[index.kept]
    summary = {
        "images": len(images), "images_exclues": int(images.excluded.sum()),
        "canaux": CHANNELS, "tuiles_total": len(index), "tuiles_gardees": int(index.kept.sum()),
        "tuiles_par_split": kept.groupby("split").size().to_dict(),
        "tuiles_avec_feu_pct": kept.groupby("split").has_fire.mean().mul(100).round(1).to_dict(),
        "tuiles_avec_severite": int(kept.has_severity.sum()),
        "activations_par_split": split.groupby("split").group.nunique().to_dict(),
        "test_geo_images": len(geo), "test_geo_tuiles": int(kept.id.isin(geo.id).sum()),
        "offset_dnbr_median": round(float(images.dnbr_offset.median()), 3),
        "offset_erreur_abs_mediane": round(float((off.dnbr_offset - off.dnbr_offset_true).abs().median()), 3),
        "offset_correlation": round(float(off.dnbr_offset.corr(off.dnbr_offset_true)), 3),
        "stats_pixels": stats["n_pixels"],
        "disque_go": round(sum(f.stat().st_size for f in OUT.rglob("*.tif")) / 1e9, 2),
    }
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "dataset_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(control_plate(images, stats))


if __name__ == "__main__":
    main()
