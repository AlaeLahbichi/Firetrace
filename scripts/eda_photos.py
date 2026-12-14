"""Phase 2, modèle B : exploration et contrôle qualité des photos de feu (aucune image n'est modifiée).

    python scripts/eda_photos.py

Les masques de cette source sont générés automatiquement (détecteur YOLO + SAM 2.1, ou règle de couleur HSV
pour 219 images) : on mesure donc aussi leur cohérence avec la couleur des flammes.

Sorties :
    outputs/reports/photos_images.csv      une ligne par photo
    outputs/reports/photos_duplicates.csv  groupes de photos identiques ou quasi identiques
    outputs/reports/photos_summary.json    résumé
    outputs/reports/photos_exclusions.csv  photos écartées et raison
    outputs/figures/eda_photos/*.png       figures
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from firetrace import load_config, seed_everything
from firetrace.data.readers import iter_fire_photos

CFG = load_config()
OUT_FIG = Path(CFG["paths"]["outputs"]) / "figures" / "eda_photos"
OUT_REP = Path(CFG["paths"]["outputs"]) / "reports"
MAX_BITS = CFG["quality"]["photo_near_duplicate_bits"]


def dhash(image: np.ndarray, size: int = 8) -> int:
    """Empreinte de 64 bits : sens du gradient horizontal sur l'image réduite en gris 9 x 8."""
    g = cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def flame_colour(image: np.ndarray) -> np.ndarray:
    """Pixels couleur flamme (règle HSV classique) : teinte rouge-orange-jaune, saturés et lumineux."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h <= 35) | (h >= 170)) & (s >= 80) & (v >= 160)


def photo_stats(s: dict) -> dict:
    img, mask = s["image"], s["mask"].astype(bool)
    h, w = mask.shape
    flame = flame_colour(img)
    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA] if n_cc > 1 else np.array([])
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return {
        "id": s["id"], "split": s["split"], "height": h, "width": w, "aspect": w / h,
        "n_instances": s["n_instances"], "n_regions": len(areas), "has_fire": bool(mask.any()),
        "fire_pct": 100 * mask.mean(), "small_regions": int((areas < 0.001 * h * w).sum()),
        "brightness": float(gray.mean()), "contrast": float(gray.std()),
        "blur": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        # Cohérence masque / couleur : part du masque couleur flamme, part des flammes hors masque
        "mask_flame_pct": 100 * flame[mask].mean() if mask.any() else np.nan,
        "flame_outside_pct": 100 * (flame & ~mask).sum() / max(flame.sum(), 1),
        "flame_pixels_pct": 100 * flame.mean(),
        "md5": hashlib.md5(img.tobytes()).hexdigest(), "dhash": dhash(img),
    }


def near_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Regroupe les photos dont les empreintes diffèrent d'au plus MAX_BITS bits (union-find)."""
    hashes = df.dhash.to_numpy(dtype=np.uint64)
    parent = list(range(len(df)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(df)):
        x = np.bitwise_xor(hashes[i + 1:], hashes[i])
        dist = np.array([bin(int(v)).count("1") for v in x]) if x.size else np.array([])
        for j in np.flatnonzero(dist <= MAX_BITS) + i + 1:
            parent[find(j)] = find(i)
    groups = defaultdict(list)
    for i in range(len(df)):
        groups[find(i)].append(i)
    rows = []
    for g, members in groups.items():
        if len(members) > 1:
            sub = df.iloc[members]
            rows.append({"groupe": g, "taille": len(members), "splits": " ".join(sorted(set(sub.split))),
                         "identiques": int(sub.md5.duplicated().sum()), "ids": " ".join(sub.id)})
    return pd.DataFrame(rows, columns=["groupe", "taille", "splits", "identiques", "ids"])


def overlay(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = img.copy()
    m = mask.astype(bool)
    out[m] = (0.5 * out[m] + 0.5 * np.array([0, 255, 255])).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (255, 255, 0), max(1, img.shape[1] // 250))
    return out


def plate(samples: list[dict], df: pd.DataFrame, title: str, path: Path) -> None:
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3 * n))
    axes = np.atleast_2d(axes)
    for row, s in zip(axes, samples):
        r = df.loc[df.id == s["id"]].iloc[0]
        row[0].imshow(s["image"])
        row[1].imshow(overlay(s["image"], s["mask"]))
        row[2].imshow(flame_colour(s["image"]), cmap="gray")
        row[0].set_ylabel(f"{s['id'][:24]}\n{r.fire_pct:.1f} % feu", fontsize=7)
        for a in row:
            a.set_xticks([]), a.set_yticks([])
    for a, t in zip(axes[0], ["Photo", "Masque (cyan, contour jaune)", "Pixels couleur flamme (règle HSV)"]):
        a.set_title(t, fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / n))
    fig.savefig(path, dpi=70)
    plt.close(fig)


def figures(df: pd.DataFrame) -> None:
    fire = df[df.has_fire]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    axes[0, 0].scatter(df.width, df.height, s=6, alpha=0.5)
    axes[0, 0].set_title("Taille des photos (pixels)"), axes[0, 0].set_xlabel("largeur"), axes[0, 0].set_ylabel("hauteur")
    axes[0, 1].hist(fire.fire_pct, bins=40, color="C3")
    axes[0, 1].set_title("Part de la photo couverte par le feu (%)")
    axes[0, 2].hist(fire.n_regions.clip(upper=15), bins=15, color="C3")
    axes[0, 2].set_title("Zones de feu par photo (plafonné à 15)")
    for k, (lab, g) in enumerate(df.groupby("has_fire")):
        axes[1, 0].hist(g.brightness, bins=40, alpha=0.6, label="feu" if lab else "sans feu")
    axes[1, 0].set_title("Luminosité moyenne"), axes[1, 0].legend()
    axes[1, 1].hist(fire.mask_flame_pct, bins=40, color="C1")
    axes[1, 1].set_title("Part du masque de couleur flamme (%)")
    axes[1, 2].hist(fire.flame_outside_pct, bins=40, color="C1")
    axes[1, 2].set_title("Part des pixels couleur flamme hors masque (%)")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "01_photos_statistiques.png", dpi=80)
    plt.close(fig)


def main() -> None:
    seed_everything(CFG["seed"])
    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_REP.mkdir(parents=True, exist_ok=True)
    rows = [photo_stats(s) for s in iter_fire_photos()]
    df = pd.DataFrame(rows)
    dups = near_duplicates(df)
    df.drop(columns=["dhash"]).to_csv(OUT_REP / "photos_images.csv", index=False)
    dups.to_csv(OUT_REP / "photos_duplicates.csv", index=False)
    figures(df)

    # Exclusions : copies exactes seulement (on garde la première). La règle de couleur HSV n'est qu'un signal :
    # elle rate les cœurs de flamme blancs et les feux de nuit, elle ne sert pas à écarter des photos.
    fire = df[df.has_fire]
    excl = df.loc[df.md5.duplicated(), ["id", "split"]].assign(raison="copie exacte d'une autre photo")
    excl.to_csv(OUT_REP / "photos_exclusions.csv", index=False)

    # Planches : 12 photos au hasard + masques suspects
    rng = np.random.default_rng(CFG["seed"])
    pick = list(rng.choice(df.id, 12, replace=False))
    suspects = pd.concat([fire.nsmallest(4, "mask_flame_pct"), fire.nlargest(4, "flame_outside_pct"),
                          df[~df.has_fire].nlargest(4, "flame_pixels_pct")]).drop_duplicates("id")
    want = set(pick) | set(suspects.id)
    keep = {s["id"]: s for s in iter_fire_photos() if s["id"] in want}
    plate([keep[i] for i in pick], df, "Photos de feu : 12 au hasard", OUT_FIG / "02_planche_photos.png")
    plate([keep[i] for i in suspects.id], df,
          "Masques suspects : peu de flamme dans le masque / flammes hors masque / « sans feu » coloré",
          OUT_FIG / "03_planche_suspects.png")

    cross = dups[dups.splits.str.contains(" ")] if len(dups) else dups
    summary = {
        "photos": len(df), "splits": df.split.value_counts().to_dict(),
        "avec_feu": int(df.has_fire.sum()), "sans_feu": int((~df.has_fire).sum()),
        "taille_mediane": f"{int(df.width.median())}x{int(df.height.median())}",
        "plus_petite": f"{int(df.width.min())}x{int(df.height.min())}",
        "feu_pct_median": round(float(fire.fire_pct.median()), 1),
        "zones_par_photo_median": float(fire.n_regions.median()),
        "copies_exactes": int(df.md5.duplicated().sum()),
        "groupes_quasi_identiques": len(dups), "photos_dans_ces_groupes": int(dups.taille.sum()) if len(dups) else 0,
        "groupes_a_cheval_train_val": len(cross),
        "masque_couleur_flamme_pct_median": round(float(fire.mask_flame_pct.median()), 1),
        "masques_lt_20pct_flamme": int((fire.mask_flame_pct < 20).sum()),
        "flammes_hors_masque_pct_median": round(float(fire.flame_outside_pct.median()), 1),
        "sans_feu_mais_colorees_gt5pct": int((~df.has_fire & (df.flame_pixels_pct > 5)).sum()),
        "luminosite_feu": round(float(fire.brightness.mean()), 1),
        "luminosite_sans_feu": round(float(df[~df.has_fire].brightness.mean()), 1),
        "exclues": len(excl),
    }
    (OUT_REP / "photos_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
