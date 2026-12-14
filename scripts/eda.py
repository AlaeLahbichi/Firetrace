"""Phase 2, modèle A : exploration et contrôle qualité de Wildfires-CEMS (aucune image n'est modifiée).

    python scripts/eda.py

Sorties :
    outputs/reports/eda_tiles.csv        une ligne par image (statistiques et indicateurs qualité)
    outputs/reports/eda_band_stats.csv   percentiles par bande, avant / après feu
    outputs/reports/eda_severity.json    sévérité Copernicus contre seuils dNBR
    outputs/reports/eda_suspects.csv     images les plus suspectes
    outputs/reports/exclusions.csv       images écartées et raison
    outputs/figures/eda/*.png            figures
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.signal import fftconvolve

from firetrace import load_config, seed_everything
from firetrace.data.readers import BANDS, iter_cems

CFG = load_config()
OUT_FIG = Path(CFG["paths"]["outputs"]) / "figures" / "eda"
OUT_REP = Path(CFG["paths"]["outputs"]) / "reports"
B = {b: i for i, b in enumerate(BANDS)}
SAMPLE_PER_TILE = 2000
MAX_SHIFT = 5
SEV_NAMES = ["non brûlé", "faible", "modérée", "forte"]
SEV_COLORS = np.array([[0, 0, 0], [1, 1, 0.3], [1, 0.55, 0], [0.8, 0, 0]])


# ----------------------------------------------------------------------------- indicateurs
def nbr(x: np.ndarray) -> np.ndarray:
    return (x[B["B8A"]] - x[B["B12"]]) / (x[B["B8A"]] + x[B["B12"]] + 1e-6)


def dnbr_class(dnbr: np.ndarray) -> np.ndarray:
    """Seuils Key & Benson de configs/base.yaml -> 0 non brûlé, 1 faible, 2 modérée, 3 forte."""
    sev = CFG["severity"]
    edges = [sev["faible"][0], sev["moderee"][0], sev["forte"][0]]
    return np.digitize(dnbr, edges).astype(np.int8)


def cloud_estimate(x: np.ndarray) -> np.ndarray:
    """Estimation simple des nuages : pixel blanc et brillant (comparée au masque CloudSen12)."""
    vis = x[[B["B02"], B["B03"], B["B04"]]].mean(0)
    return (x[B["B02"]] > 0.20) & (vis > 0.20) & (x[B["B11"]] > 0.15)


def snow_estimate(x: np.ndarray) -> np.ndarray:
    """Neige : NDSI = (B03 - B11) / (B03 + B11) > 0,4 et pixel clair dans le visible."""
    ndsi = (x[B["B03"]] - x[B["B11"]]) / (x[B["B03"]] + x[B["B11"]] + 1e-6)
    return (ndsi > 0.4) & (x[B["B03"]] > 0.15)


def impulse_fraction(x: np.ndarray, thr: float = 0.10) -> float:
    """Part de pixels isolés aberrants : écart > thr à la médiane 3x3 dans au moins une bande."""
    dev = np.zeros(x.shape[1:], bool)
    for band in x:
        dev |= np.abs(band - ndimage.median_filter(band, size=3)) > thr
    return float(dev.mean())


def stripe_score(x: np.ndarray) -> float:
    """Rayures : écart-type du profil moyen des colonnes / lignes après retrait de la tendance."""
    scores = []
    for band in (x[B["B02"]], x[B["B12"]]):
        for axis in (0, 1):
            prof = band.mean(axis=axis)
            resid = prof - ndimage.median_filter(prof, size=31, mode="nearest")
            scores.append(resid.std() / (band.std() + 1e-6))
    return float(max(scores))


def best_shift(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> tuple[int, int, float]:
    """Décalage (dy, dx) de b qui maximise la corrélation avec a, et gain obtenu par rapport à (0, 0)."""
    a = np.where(valid, a - a[valid].mean(), 0)
    b = np.where(valid, b - b[valid].mean(), 0).astype(np.float32)
    if b.std() == 0 or a.std() == 0:
        return 0, 0, 1.0
    corr = fftconvolve(a, b[::-1, ::-1], mode="same")
    cy, cx = np.array(corr.shape) // 2
    win = corr[cy - MAX_SHIFT: cy + MAX_SHIFT + 1, cx - MAX_SHIFT: cx + MAX_SHIFT + 1]
    dy, dx = np.unravel_index(np.argmax(win), win.shape)
    c0 = corr[cy, cx]
    return int(dy - MAX_SHIFT), int(dx - MAX_SHIFT), float(win.max() / c0) if c0 > 0 else float("inf")


def usable_tiles(mask: np.ndarray, tile: int = 256) -> int:
    """Tuiles tile x tile sans recouvrement (bords complétés) avec au plus max_invalid_pct de pixels vides."""
    h, w = mask.shape
    pad = np.pad(mask < 0, ((0, -h % tile), (0, -w % tile)), constant_values=True)
    inv = pad.reshape(pad.shape[0] // tile, tile, pad.shape[1] // tile, tile).mean(axis=(1, 3))
    return int((inv <= CFG["quality"]["max_invalid_pct"] / 100).sum())


def tile_stats(s: dict, rng: np.random.Generator, samples: dict, objects: list, sev_acc: dict) -> dict:
    x, mask, px = s["post"], s["mask"], s["pixel_size_m"]
    valid = mask >= 0
    burned = mask == 1
    ha = px * px / 1e4
    lab, n = ndimage.label(burned, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:] * ha if n else np.array([])
    objects.extend(float(v) for v in sizes)

    nb = nbr(x)
    pre = s["pre"]
    dnbr = nbr(pre) - nb if pre is not None else None
    dy, dx, gain = best_shift(dnbr if dnbr is not None else -nb, burned.astype(np.float32), valid)
    sep = (nb[valid & ~burned].mean() - nb[burned].mean()) / (nb[valid].std() + 1e-6) if burned.any() else np.nan

    idx = rng.choice(x.shape[1] * x.shape[2], SAMPLE_PER_TILE, replace=False)
    samples["après feu"].append(x.reshape(6, -1)[:, idx])
    row = {
        "id": s["id"], "group": s["group"], "split": s["split"], "date": s["date"], "pixel_size_m": px,
        "burned_pct": 100 * burned.sum() / max(valid.sum(), 1), "invalid_pct": 100 * (~valid).mean(),
        "n_objects": n, "max_object_ha": sizes.max() if n else 0.0,
        "n_objects_lt_4px": int((sizes < 4 * ha).sum()) if n else 0,
        "cloud_mask_pct": 100 * s["cloud"][valid].mean() if s["cloud"] is not None and valid.any() else np.nan,
        "cloud_pct": 100 * cloud_estimate(x)[valid].mean() if valid.any() else 0.0,
        "snow_pct": 100 * snow_estimate(x)[valid].mean() if valid.any() else 0.0,
        "saturated_pct": 100 * (x >= 1.0).any(0).mean(),
        "impulse_pct": 100 * impulse_fraction(x), "stripe_score": stripe_score(x),
        "nbr_separability": sep, "shift_dy": dy, "shift_dx": dx, "shift_gain": gain,
        "height": x.shape[1], "width": x.shape[2], "tiles_256": usable_tiles(mask),
        "has_pre": pre is not None, "has_severity": s["severity"] is not None,
    }

    # Image avant feu : date, part de pixels clairs, alignement avec l'image après feu, signal dNBR
    if pre is not None:
        samples["avant feu"].append(pre.reshape(6, -1)[:, idx])
        clear = s["pre_clear"].astype(bool) & valid
        pdy, pdx, _ = best_shift(nbr(pre), nb, valid)
        row.update({
            "pre_date": s["pre_date"],
            "days_before": (pd.Timestamp(s["date"]) - pd.Timestamp(s["pre_date"])).days,
            "pre_clear_pct": 100 * clear.sum() / max(valid.sum(), 1),
            "pre_post_dy": pdy, "pre_post_dx": pdx,
            "dnbr_burned": float(dnbr[burned & clear].mean()) if (burned & clear).any() else np.nan,
            "dnbr_unburned": float(dnbr[~burned & clear].mean()) if (~burned & clear).any() else np.nan,
        })

    # Sévérité Copernicus : répartition et accord avec les seuils dNBR (pixels brûlés, clairs avant feu)
    sev = s["severity"]
    if sev is not None:
        on = burned
        counts = np.bincount(sev[on], minlength=4)
        row.update({f"sev_{k}_pct": 100 * counts[k] / max(on.sum(), 1) for k in (1, 2, 3)})
        if dnbr is not None:
            on = burned & s["pre_clear"].astype(bool)
            pick = np.flatnonzero(on.ravel())
            if pick.size:
                pred = dnbr_class(dnbr.ravel()[pick])
                truth = sev.ravel()[pick]
                sev_acc["confusion"] += np.bincount(4 * truth + pred, minlength=16).reshape(4, 4)
                sub = rng.choice(pick.size, min(SAMPLE_PER_TILE, pick.size), replace=False)
                sev_acc["dnbr"].append((truth[sub], dnbr.ravel()[pick][sub]))
                row["sev_dnbr_agree_pct"] = 100 * float((pred == truth).mean())
    return row


# ----------------------------------------------------------------------------- figures
def false_color(x: np.ndarray) -> np.ndarray:
    fc = np.dstack([x[B["B12"]], x[B["B8A"]], x[B["B04"]]])
    return np.clip(fc / (np.percentile(fc, 99) + 1e-6), 0, 1)


def true_color(x: np.ndarray) -> np.ndarray:
    tc = np.dstack([x[B["B04"]], x[B["B03"]], x[B["B02"]]])
    return np.clip(tc / (np.percentile(tc, 99) + 1e-6), 0, 1)


def overlay(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    img = false_color(x).copy()
    burned = mask == 1
    edge = burned & ~ndimage.binary_erosion(burned, iterations=2)
    img[edge] = [1, 1, 0]
    img[mask == -1] = [1, 0, 1]
    return img


def plate(tiles: list[dict], df: pd.DataFrame, title: str, path: Path) -> None:
    n = len(tiles)
    titles = ["Avant feu (fausses couleurs)", "Après feu (fausses couleurs)", "Contour du masque (jaune)",
              "dNBR (rouge = brûlé)", "Sévérité Copernicus"]
    fig, axes = plt.subplots(n, 5, figsize=(15, 3 * n))
    axes = np.atleast_2d(axes)
    for row, s in zip(axes, tiles):
        r = df.loc[df.id == s["id"]].iloc[0]
        gray = np.full((*s["mask"].shape, 3), 0.5)
        row[0].imshow(false_color(s["pre"]) if s["pre"] is not None else gray)
        row[1].imshow(false_color(s["post"]))
        row[2].imshow(overlay(s["post"], s["mask"]))
        if s["pre"] is not None:
            row[3].imshow(nbr(s["pre"]) - nbr(s["post"]), cmap="RdYlGn_r", vmin=-0.3, vmax=0.9)
        else:
            row[3].imshow(gray)
        row[4].imshow(SEV_COLORS[s["severity"]] if s["severity"] is not None else gray)
        row[0].set_ylabel(f"{s['id']}\n{r.burned_pct:.1f} % brûlé", fontsize=7)
        for a in row:
            a.set_xticks([]), a.set_yticks([])
    for a, t in zip(axes[0], titles):
        a.set_title(t, fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / n))
    fig.savefig(path, dpi=70)
    plt.close(fig)


def fig_histograms(samples: dict) -> pd.DataFrame:
    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for i, (ax, band) in enumerate(zip(axes.ravel(), BANDS)):
        for src, arrs in samples.items():
            v = np.concatenate([a[i] for a in arrs])
            ax.hist(v, bins=120, range=(0, 0.8), histtype="step", density=True, label=src, lw=1.4)
            p = np.percentile(v, [0.1, 1, 50, 99, 99.9])
            rows.append({"image": src, "band": band, "p0.1": p[0], "p1": p[1], "median": p[2], "p99": p[3],
                         "p99.9": p[4], "max": v.max(), "mean": v.mean(), "std": v.std(),
                         "zero_pct": 100 * (v == 0).mean()})
        ax.set_title(band), ax.set_yscale("log"), ax.set_xlabel("réflectance")
    axes[0, 0].legend()
    fig.suptitle("Distribution des réflectances par bande (échantillon de pixels)")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "01_histogrammes_bandes.png", dpi=80)
    plt.close(fig)
    return pd.DataFrame(rows)


def fig_masks(df: pd.DataFrame, objects: list) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].hist(df.burned_pct, bins=40, color="C3")
    axes[0].set_title("Part de pixels brûlés par image (%)")
    axes[1].hist(np.log10(objects), bins=50, color="C3")
    axes[1].set_title("Taille des zones brûlées (log10 ha)")
    axes[2].hist(df.n_objects.clip(upper=60), bins=30, color="C3")
    axes[2].set_title("Nombre de zones brûlées par image (plafonné à 60)")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "02_masques_et_zones.png", dpi=80)
    plt.close(fig)


def fig_quality(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    jitter = np.random.default_rng(0)
    axes[0].scatter(df.cloud_pct, df.cloud_mask_pct, s=8)
    axes[0].set_xlabel("estimation simple (%)"), axes[0].set_ylabel("masque CloudSen12 (%)")
    axes[0].set_title("Nuages sur l'image après feu")
    p = df[df.has_pre]
    axes[1].hist(p.days_before, bins=30, color="C2")
    axes[1].set_title("Image avant feu : jours avant l'image après feu")
    axes[2].hist(p.pre_clear_pct, bins=30, color="C2")
    axes[2].set_title("Image avant feu : pixels clairs (%)")
    axes[3].scatter(df.shift_dx + jitter.uniform(-.2, .2, len(df)), df.shift_dy + jitter.uniform(-.2, .2, len(df)),
                    s=8, alpha=0.6, label="masque / image")
    axes[3].scatter(p.pre_post_dx + jitter.uniform(-.2, .2, len(p)), p.pre_post_dy + jitter.uniform(-.2, .2, len(p)),
                    s=8, alpha=0.6, label="avant / après")
    axes[3].set_title("Décalages détectés (pixels)"), axes[3].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "03_qualite.png", dpi=80)
    plt.close(fig)


def fig_severity(sev_acc: dict) -> dict:
    conf = sev_acc["confusion"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    norm = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    axes[0].imshow(norm[1:], cmap="Oranges", vmin=0, vmax=1)
    for i in range(1, 4):
        for j in range(4):
            axes[0].text(j, i - 1, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=9)
    axes[0].set_xticks(range(4), SEV_NAMES, fontsize=8), axes[0].set_yticks(range(3), SEV_NAMES[1:], fontsize=8)
    axes[0].set_xlabel("classe donnée par les seuils dNBR"), axes[0].set_ylabel("classe Copernicus")
    axes[0].set_title("Pixels brûlés : Copernicus contre seuils dNBR (% par ligne)")
    if sev_acc["dnbr"]:
        truth = np.concatenate([t for t, _ in sev_acc["dnbr"]])
        val = np.concatenate([v for _, v in sev_acc["dnbr"]])
        axes[1].boxplot([val[truth == c] for c in (1, 2, 3)], showfliers=False)
        axes[1].set_xticks([1, 2, 3], SEV_NAMES[1:])
        sev = CFG["severity"]
        for t in (sev["faible"][0], sev["moderee"][0], sev["forte"][0]):
            axes[1].axhline(t, color="gray", ls="--", lw=0.8)
    axes[1].set_title("dNBR par classe Copernicus (pointillés : seuils Key & Benson)")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "06_severite.png", dpi=80)
    plt.close(fig)
    burned = conf[1:]
    return {"confusion_copernicus_vs_dnbr": conf.tolist(),
            "accord_pixels_brules_pct": round(100 * np.trace(conf[1:, 1:]) / max(burned.sum(), 1), 1),
            "brules_classes_non_brule_par_dnbr_pct": round(100 * burned[:, 0].sum() / max(burned.sum(), 1), 1)}


# ----------------------------------------------------------------------------- recouvrements entre splits
def split_overlaps() -> pd.DataFrame:
    """Images de splits différents dont les emprises se recouvrent la même année (même feu vu deux fois ?)."""
    import rasterio

    rows = []
    root = Path(CFG["paths"]["raw"]) / "wildfires_cems"
    for p in sorted(root.rglob("*_S2L2A.tif")):
        with rasterio.open(p) as src:
            b = src.bounds
        meta = json.loads(p.with_suffix(".json").read_text())
        rows.append((p.relative_to(root).parts[0], p.name[:-10], meta["payload"]["acquisition_date"][0][:4], *b))
    fp = pd.DataFrame(rows, columns=["split", "id", "year", "lon0", "lat0", "lon1", "lat1"])
    out = []
    for r in fp.itertuples():
        hit = fp[(fp.split > r.split) & (fp.lon0 < r.lon1) & (fp.lon1 > r.lon0) & (fp.lat0 < r.lat1) & (fp.lat1 > r.lat0)]
        out += [(r.split, r.id, h.split, h.id, r.year == h.year) for h in hit.itertuples()]
    return pd.DataFrame(out, columns=["split_a", "id_a", "split_b", "id_b", "meme_annee"])


# ----------------------------------------------------------------------------- exclusions
def build_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    """Applique les règles de configs/base.yaml (section quality) et renvoie les images écartées."""
    q = CFG["quality"]
    shift_inside = (df.shift_dx.abs() < MAX_SHIFT) & (df.shift_dy.abs() < MAX_SHIFT)
    moved = (df.shift_dx != 0) | (df.shift_dy != 0)
    rules = {
        "nuages": df.cloud_mask_pct.fillna(df.cloud_pct) > q["max_cloud_pct"],
        "pixels sans donnée": df.invalid_pct > q["max_invalid_pct"],
        "masque décalé": shift_inside & moved & np.isfinite(df.shift_gain) & (df.shift_gain > q["shift_min_gain"]),
    }
    reasons = pd.Series("", index=df.index)
    for name, hit in rules.items():
        reasons[hit] = reasons[hit] + name + " ; "
    if not q["apply_to_test"]:
        reasons[df.split == "test"] = ""
    out = df.loc[reasons != "", ["id", "split", "cloud_mask_pct", "shift_dy", "shift_dx", "shift_gain"]].copy()
    out["raison"] = reasons[reasons != ""].str.rstrip(" ;")
    return out


def pre_unusable(df: pd.DataFrame) -> pd.Series:
    """Images dont l'image avant feu manque ou est trop nuageuse : dNBR impossible, mais image gardée."""
    return ~df.has_pre | (df.pre_clear_pct < CFG["quality"]["min_pre_clear_pct"])


# ----------------------------------------------------------------------------- principal
def main() -> None:
    seed_everything(CFG["seed"])
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_REP.mkdir(parents=True, exist_ok=True)
    for old in OUT_FIG.glob("*.png"):  # figures de l'ancienne version multi-sources
        old.unlink()
    rng = np.random.default_rng(CFG["seed"])
    samples, objects, rows = defaultdict(list), [], []
    sev_acc = {"confusion": np.zeros((4, 4), np.int64), "dnbr": []}

    for k, s in enumerate(iter_cems()):
        rows.append(tile_stats(s, rng, samples, objects, sev_acc))
        if k % 50 == 0:
            print(f"   {k} images", flush=True)
    df = pd.DataFrame(rows)
    df["pre_unusable"] = pre_unusable(df)
    df.to_csv(OUT_REP / "eda_tiles.csv", index=False)
    excl = build_exclusions(df)
    excl.to_csv(OUT_REP / "exclusions.csv", index=False)

    fig_histograms(samples).round(4).to_csv(OUT_REP / "eda_band_stats.csv", index=False)
    fig_masks(df, objects)
    fig_quality(df)
    sev_report = fig_severity(sev_acc)
    (OUT_REP / "eda_severity.json").write_text(json.dumps(sev_report, indent=2, ensure_ascii=False))
    overlaps = split_overlaps()
    overlaps.to_csv(OUT_REP / "eda_overlaps.csv", index=False)

    # Planches : 12 images au hasard + les plus suspectes
    pick = set(df[df.has_pre].sample(12, random_state=0).id)
    suspects = pd.concat([
        df.nlargest(4, "shift_gain").assign(raison="décalage du masque"),
        df.nsmallest(4, "nbr_separability").assign(raison="masque peu cohérent avec le NBR"),
        df.nlargest(3, "cloud_mask_pct").assign(raison="nuages"),
        df[df.has_pre].nsmallest(3, "pre_clear_pct").assign(raison="image avant feu nuageuse"),
    ]).drop_duplicates("id")
    suspects[["id", "split", "raison", "shift_dy", "shift_dx", "shift_gain", "nbr_separability",
              "cloud_mask_pct", "pre_clear_pct"]].to_csv(OUT_REP / "eda_suspects.csv", index=False)
    want = pick | set(suspects.id)
    keep = {s["id"]: s for s in iter_cems() if s["id"] in want}
    plate([keep[i] for i in sorted(pick)], df, "Wildfires-CEMS : 12 images au hasard", OUT_FIG / "04_planche_cems.png")
    plate([keep[i] for i in suspects.id], df, "Images suspectes (voir eda_suspects.csv)",
          OUT_FIG / "05_planche_suspects.png")

    # Résumé console
    kept = df[~df.id.isin(excl.id)]
    summary = {
        "images": len(df), "activations": int(df.group.nunique()), "splits": df.split.value_counts().to_dict(),
        "avec_image_avant_feu": int(df.has_pre.sum()), "image_avant_feu_utilisable": int((~df.pre_unusable).sum()),
        "jours_avant_median": float(df.days_before.median()) if "days_before" in df else None,
        "avec_severite": int(df.has_severity.sum()),
        "brule_median_pct": round(float(df.burned_pct.median()), 2), "sans_brule": int((df.burned_pct == 0).sum()),
        "zones_par_image_median": float(df.n_objects.median()), "zones_lt4px": int(df.n_objects_lt_4px.sum()),
        "nuages_moy_pct": round(float(df.cloud_mask_pct.mean()), 2), "neige_gt5": int((df.snow_pct > 5).sum()),
        "impulsions_moy_pct": round(float(df.impulse_pct.mean()), 3), "rayures_max": round(float(df.stripe_score.max()), 3),
        "decalage_avant_apres": int(((df.pre_post_dx.fillna(0) != 0) | (df.pre_post_dy.fillna(0) != 0)).sum()),
        "dnbr_brule_median": round(float(df.dnbr_burned.median()), 3),
        "dnbr_non_brule_median": round(float(df.dnbr_unburned.median()), 3),
        "exclues": len(excl), "tuiles_256": int(df.tiles_256.sum()), "tuiles_256_gardees": int(kept.tiles_256.sum()),
        "recouvrements_entre_splits": int(len(overlaps)),
        "recouvrements_entre_splits_meme_annee": int(overlaps.meme_annee.sum()) if len(overlaps) else 0,
        **sev_report,
    }
    (OUT_REP / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    print(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    print("\nExclusions :\n", excl.raison.value_counts().to_string())


if __name__ == "__main__":
    main()
