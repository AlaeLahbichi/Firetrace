"""Phase 2 : exploration et contrôle qualité des données (aucune image n'est modifiée).

    python scripts/eda.py

Sorties :
    outputs/reports/eda_tiles.csv        une ligne par tuile (statistiques et indicateurs qualité)
    outputs/reports/eda_band_stats.csv   percentiles par bande et par source
    outputs/reports/eda_kaggle.json      contrôle du jeu de classification
    outputs/figures/eda/*.png            figures
"""

import hashlib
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
from firetrace.data.readers import BANDS, CABUAR_COMMENTS, RAW, iter_cabuar, iter_hls

CFG = load_config()
OUT_FIG = Path(CFG["paths"]["outputs"]) / "figures" / "eda"
OUT_REP = Path(CFG["paths"]["outputs"]) / "reports"
B = {b: i for i, b in enumerate(BANDS)}
SAMPLE_PER_TILE = 2000
MAX_SHIFT = 5


# ----------------------------------------------------------------------------- indicateurs
def nbr(x: np.ndarray) -> np.ndarray:
    return (x[B["B8A"]] - x[B["B12"]]) / (x[B["B8A"]] + x[B["B12"]] + 1e-6)


def cloud_estimate(x: np.ndarray) -> np.ndarray:
    """Estimation simple des nuages (pas de couche SCL dans ces jeux) : pixel blanc et brillant."""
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


def alignment(index: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> tuple[int, int, float]:
    """Décalage (dy, dx) du masque qui maximise la corrélation avec l'indice de brûlure, et gain obtenu."""
    a = np.where(valid, index - index[valid].mean(), 0)
    m = np.where(valid, mask - mask[valid].mean(), 0).astype(np.float32)
    if m.std() == 0 or a.std() == 0:
        return 0, 0, 1.0
    corr = fftconvolve(a, m[::-1, ::-1], mode="same")
    cy, cx = np.array(corr.shape) // 2
    win = corr[cy - MAX_SHIFT: cy + MAX_SHIFT + 1, cx - MAX_SHIFT: cx + MAX_SHIFT + 1]
    dy, dx = np.unravel_index(np.argmax(win), win.shape)
    c0 = corr[cy, cx]
    return int(dy - MAX_SHIFT), int(dx - MAX_SHIFT), float(win.max() / c0) if c0 > 0 else float("inf")


def tile_stats(s: dict, rng: np.random.Generator, samples: dict, objects: list) -> dict:
    x, mask, px = s["post"], s["mask"], s["pixel_size_m"]
    valid = mask >= 0
    burned = mask == 1
    ha = px * px / 1e4
    lab, n = ndimage.label(burned, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())[1:] * ha if n else np.array([])
    objects += [(s["source"], float(v)) for v in sizes]

    index = (nbr(s["pre"]) - nbr(x)) if s["pre"] is not None else -nbr(x)
    dy, dx, gain = alignment(index, burned.astype(np.float32), valid)
    nb = nbr(x)
    sep = (nb[valid & ~burned].mean() - nb[burned].mean()) / (nb[valid].std() + 1e-6) if burned.any() else np.nan

    idx = rng.choice(x.shape[1] * x.shape[2], SAMPLE_PER_TILE, replace=False)
    samples[s["source"].replace("_test", "")].append(x.reshape(6, -1)[:, idx])

    return {
        "source": s["source"], "id": s["id"], "group": s["group"], "split": s["split"], "date": s["date"],
        "region": s["region"], "pixel_size_m": px, "has_pre": s["pre"] is not None,
        "comments": " ".join(map(str, s["comments"])),
        "burned_pct": 100 * burned.sum() / max(valid.sum(), 1), "invalid_pct": 100 * (~valid).mean(),
        "n_objects": n, "max_object_ha": sizes.max() if n else 0.0,
        "n_objects_lt_4px": int((sizes < 4 * ha).sum()) if n else 0,
        "cloud_pct": 100 * cloud_estimate(x)[valid].mean() if valid.any() else 0.0,
        "snow_pct": 100 * snow_estimate(x)[valid].mean() if valid.any() else 0.0,
        "saturated_pct": 100 * (x >= 1.0).any(0).mean(),
        "impulse_pct": 100 * impulse_fraction(x),
        "stripe_score": stripe_score(x),
        "nbr_separability": sep, "shift_dy": dy, "shift_dx": dx, "shift_gain": gain,
    }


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
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n))
    axes = np.atleast_2d(axes)
    for row, s in zip(axes, tiles):
        r = df.loc[df.id == s["id"]].iloc[0]
        row[0].imshow(true_color(s["post"]))
        row[1].imshow(false_color(s["post"]))
        row[2].imshow(overlay(s["post"], s["mask"]))
        row[0].set_ylabel(f"{s['id'][:22]}\n{r.burned_pct:.1f} % brûlé", fontsize=7)
        for a in row:
            a.set_xticks([]), a.set_yticks([])
    for a, t in zip(axes[0], ["Couleurs naturelles", "Fausses couleurs B12-B8A-B4", "Contour du masque (jaune)"]):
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
            rows.append({"source": src, "band": band, "p0.1": p[0], "p1": p[1], "median": p[2], "p99": p[3],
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
    obj = pd.DataFrame(objects, columns=["source", "ha"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for src, g in df.groupby(df.source.str.replace("_test", "")):
        axes[0].hist(g.burned_pct, bins=40, alpha=0.6, label=src)
    axes[0].set_title("Part de pixels brûlés par tuile (%)"), axes[0].legend()
    for src, g in obj.groupby(obj.source.str.replace("_test", "")):
        axes[1].hist(np.log10(g.ha), bins=50, alpha=0.6, label=src)
    axes[1].set_title("Taille des zones brûlées (log10 ha)"), axes[1].legend()
    per_group = df.groupby(["source", "group"]).size()
    for src in per_group.index.get_level_values(0).unique():
        axes[2].hist(per_group[src], bins=range(1, 12), alpha=0.6, label=src)
    axes[2].set_title("Nombre de tuiles par groupe (incendie)"), axes[2].legend()
    fig.tight_layout()
    fig.savefig(OUT_FIG / "02_masques_et_zones.png", dpi=80)
    plt.close(fig)


def fig_quality(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    jitter = np.random.default_rng(0)
    for src, g in df.groupby("source"):
        axes[0].hist(g.cloud_pct, bins=30, alpha=0.6, label=src)
        axes[1].hist(g.impulse_pct, bins=30, alpha=0.6, label=src)
        axes[2].hist(g.stripe_score, bins=30, alpha=0.6, label=src)
        axes[3].scatter(g.shift_dx + jitter.uniform(-.2, .2, len(g)),
                        g.shift_dy + jitter.uniform(-.2, .2, len(g)), s=6, alpha=0.5, label=src)
    axes[0].set_title("Nuages estimés (% de la tuile)")
    axes[1].set_title("Pixels isolés aberrants (%)")
    axes[2].set_title("Score de rayures")
    axes[3].set_title("Décalage masque / image (pixels)"), axes[3].set_xlabel("dx"), axes[3].set_ylabel("dy")
    for a in axes:
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "03_qualite.png", dpi=80)
    plt.close(fig)


# ----------------------------------------------------------------------------- Kaggle
def kaggle_check() -> dict:
    from PIL import Image

    root = RAW / "kaggle_wildfire"
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        return {"status": "non téléchargé"}
    hashes = defaultdict(list)
    corrupt, bright = [], defaultdict(list)
    rng = np.random.default_rng(0)
    sample = set(rng.choice(len(files), 1500, replace=False).tolist())
    for i, p in enumerate(files):
        hashes[hashlib.md5(p.read_bytes()).hexdigest()].append(p)
        if i in sample:
            try:
                im = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
                bright[p.parent.name].append(im.mean())
            except Exception:  # noqa: BLE001
                corrupt.append(str(p.relative_to(root)))
    dups = [v for v in hashes.values() if len(v) > 1]
    cross_split = [v for v in dups if len({p.parent.parent.name for p in v}) > 1]
    cross_class = [v for v in dups if len({p.parent.name for p in v}) > 1]
    names = defaultdict(set)
    for p in files:
        names[p.name].add(p.parent.parent.name)
    same_name_cross_split = sum(len(s) > 1 for s in names.values())
    return {
        "images": len(files), "duplicate_groups": len(dups), "duplicate_files": sum(len(v) for v in dups),
        "duplicates_across_splits": len(cross_split), "duplicates_across_classes": len(cross_class),
        "same_filename_across_splits": same_name_cross_split,
        "corrupt_in_sample": corrupt,
        "mean_brightness_by_class": {k: round(float(np.mean(v)), 1) for k, v in bright.items()},
    }


# ----------------------------------------------------------------------------- exclusions
def build_exclusions(df: pd.DataFrame) -> pd.DataFrame:
    """Applique les règles de configs/base.yaml (section quality) et renvoie les tuiles écartées."""
    q = CFG["quality"]
    codes = df.comments.fillna("").astype(str).str.split()
    shift_inside = (df.shift_dx.abs() < MAX_SHIFT) & (df.shift_dy.abs() < MAX_SHIFT)
    moved = (df.shift_dx != 0) | (df.shift_dy != 0)
    rules = {
        "code qualité CaBuAr": codes.apply(lambda c: any(int(v) in q["exclude_cabuar_codes"] for v in c)),
        "nuages": df.cloud_pct > q["max_cloud_pct"],
        "pixels sans donnée": df.invalid_pct > q["max_invalid_pct"],
        "masque décalé": shift_inside & moved & np.isfinite(df.shift_gain) & (df.shift_gain > q["shift_min_gain"]),
    }
    reasons = pd.Series("", index=df.index)
    for name, hit in rules.items():
        reasons[hit] = reasons[hit] + name + " ; "
    if not q["apply_to_test"]:
        reasons[df.source == "cabuar_test"] = ""
    out = df.loc[reasons != "", ["source", "id", "group", "comments", "cloud_pct", "shift_dy", "shift_dx"]].copy()
    out["raison"] = reasons[reasons != ""].str.rstrip(" ;")
    return out


# ----------------------------------------------------------------------------- principal
def main() -> None:
    seed_everything(CFG["seed"])
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(CFG["seed"])
    samples, objects, rows = defaultdict(list), [], []

    for name, it in [("HLS", iter_hls()), ("CaBuAr", iter_cabuar())]:
        print(f"== {name}", flush=True)
        for k, s in enumerate(it):
            rows.append(tile_stats(s, rng, samples, objects))
            if k % 200 == 0:
                print(f"   {k} tuiles", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_REP / "eda_tiles.csv", index=False)
    build_exclusions(df).to_csv(OUT_REP / "exclusions.csv", index=False)

    fig_histograms(samples).round(4).to_csv(OUT_REP / "eda_band_stats.csv", index=False)
    fig_masks(df, objects)
    fig_quality(df)

    # Planches : 15 tuiles au hasard par source + les tuiles les plus suspectes
    pick = {src: set(g.sample(min(15, len(g)), random_state=0).id) for src, g in df.groupby("source")
            if src != "cabuar_test"}
    suspects = pd.concat([
        df.nlargest(4, "shift_gain").assign(raison="décalage du masque"),
        df.nsmallest(4, "nbr_separability").assign(raison="masque peu cohérent avec le NBR"),
        df.nlargest(3, "cloud_pct").assign(raison="nuages"),
        df.nlargest(3, "stripe_score").assign(raison="rayures"),
    ]).drop_duplicates("id")
    suspects[["source", "id", "raison", "shift_dy", "shift_dx", "shift_gain", "nbr_separability",
              "cloud_pct", "stripe_score", "comments"]].to_csv(OUT_REP / "eda_suspects.csv", index=False)
    want = set().union(*pick.values(), set(suspects.id))
    keep = {s["id"]: s for it in (iter_hls(), iter_cabuar()) for s in it if s["id"] in want}
    plate([keep[i] for i in sorted(pick["hls"])], df, "HLS Burn Scars : 15 tuiles au hasard",
          OUT_FIG / "04_planche_hls.png")
    plate([keep[i] for i in sorted(pick["cabuar"])], df, "CaBuAr : 15 tuiles au hasard",
          OUT_FIG / "05_planche_cabuar.png")
    plate([keep[i] for i in suspects.id], df, "Tuiles suspectes (voir eda_suspects.csv)",
          OUT_FIG / "06_planche_suspects.png")

    kag = kaggle_check()
    (OUT_REP / "eda_kaggle.json").write_text(json.dumps(kag, indent=2, ensure_ascii=False))

    # Résumé console
    print("\n== Résumé par source")
    summary = df.groupby("source").agg(
        tuiles=("id", "size"), groupes=("group", "nunique"), avec_pre=("has_pre", "sum"),
        brule_median_pct=("burned_pct", "median"), sans_brule=("burned_pct", lambda v: int((v == 0).sum())),
        invalide_moy_pct=("invalid_pct", "mean"), nuages_moy_pct=("cloud_pct", "mean"),
        tuiles_nuages_gt20=("cloud_pct", lambda v: int((v > 20).sum())),
        tuiles_neige_gt5=("snow_pct", lambda v: int((v > 5).sum())),
        satures_moy_pct=("saturated_pct", "mean"), impulsions_moy_pct=("impulse_pct", "mean"),
        rayures_max=("stripe_score", "max"), decales=("shift_gain", lambda v: int((v > 1.05).sum())),
        zones_moy=("n_objects", "mean"), zones_lt4px=("n_objects_lt_4px", "sum"),
    )
    print(summary.round(2).T.to_string())
    codes = df.comments.str.split().explode().dropna()
    print("\n== Codes qualité CaBuAr")
    for code, n in codes.value_counts().items():
        print(f"   {code:>3} {CABUAR_COMMENTS[int(code)]:<45} {n}")
    print("\n== Kaggle\n", json.dumps(kag, indent=2, ensure_ascii=False))
    summary.round(3).to_csv(OUT_REP / "eda_summary.csv")


if __name__ == "__main__":
    main()
