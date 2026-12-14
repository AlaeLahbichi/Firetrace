# Fiches des jeux de données (phase 1)

Une seule source, satellite : **Wildfires-CEMS**, complétée par une image avant feu pour chaque image (décision du
14/12/2026). Un modèle sur photos prises au sol a été essayé puis abandonné (labels générés automatiquement, petites
images, doublons).

Les sources HLS Burn Scars, CaBuAr, Kaggle Wildfire et HLS Burn Intensity ont été supprimées. Elles étaient
hétérogènes ou leurs labels n'étaient pas fiables ; voir l'historique git, commit f3c2d36.

```bash
python scripts/download_data.py cems         # 17 Go
python scripts/download_cems_pre.py           # images avant feu (≈ 2 h, reprend si interrompu)
python scripts/download_demo.py               # scène de démonstration Gironde
```

## 1. Wildfires-CEMS

| | |
|---|---|
| Source | Hugging Face `links-ads/wildfires-cems` (CC-BY-4.0), article Arnaudo et al. 2023 |
| Contenu | **433 images** Sentinel-2 L2A de 171 activations Copernicus EMS en Europe (2017-2023). Découpage officiel : 281 train, 53 val, 99 test ; une même activation n'apparaît jamais dans deux splits. |
| Format | GeoTIFF EPSG:4326, environ 10 m, 12 bandes float32 en réflectance, 600 à 2 500 pixels de côté |
| Masques | `DEL` : délimitation brûlé / non brûlé, dessinée par des analystes. `GRA` : dégâts 0-4 sur 301 images, convertis en faible / modérée / forte. `CM` : nuages, CloudSen12. |
| Bandes gardées | B02, B03, B04, B8A, B11, B12 (`configs/base.yaml`) |
| Volume | **11 820 tuiles 256×256** utilisables (moins de 60 % de pixels invalides) |
| Lecteur | `iter_cems()` dans `src/firetrace/data/readers.py` |

### Images avant feu (ajoutées par nous)

CEMS ne fournit que l'image après le feu. Or le dNBR, qui sert à classer la sévérité, a besoin d'une image prise avant.
`scripts/download_cems_pre.py` la cherche sur Microsoft Planetary Computer (collection `sentinel-2-l2a`) :

- **Recherche** : scènes des 120 jours précédents avec moins de 30 % de nuages.
- **Choix de la scène** : sur la zone brûlée, on mesure le gain de NBR entre chaque scène et l'image après feu. On garde la plus récente des scènes claires dont le gain atteint 90 % du meilleur gain. Cette règle écarte les scènes prises pendant le feu.
- **Lecture** : sur la grille exacte de l'image après feu.
- **Fichiers produits** : `<id>_PRE.tif` (6 bandes en réflectance × 10 000, plus la bande SCL) et `<id>_PRE.json` (date, scènes, gain).
- **Couverture** : images sans scène valable listées dans `pre_missing.csv`.

## 2. Scène de démonstration : Gironde 2022

| | |
|---|---|
| Source | Microsoft Planetary Computer, `sentinel-2-l2a` (`python scripts/download_demo.py`) |
| Zone | lon −1,30 → −0,40, lat 44,25 → 44,70 (tuile T30TXQ), 3 644 × 2 593 pixels à 20 m (≈ 73 × 52 km) |
| Dates | avant : 02/07/2022 (0,2 % de nuages) ; après : 20/09/2022 (0 %) |
| Intérêt | **Plusieurs zones brûlées sur une même image** : Landiras (deux lobes) et La Teste-de-Buch. Pièges visibles en dNBR : berges de lacs, champs récoltés. |
| Aperçu | ![Gironde 2022](img/demo_gironde_2022.png) |

## Récapitulatif

| Source | Images | Tuiles utiles | Résolution | Disque |
|---|---|---|---|---|
| Wildfires-CEMS + images avant feu | 433 (171 activations) | 11 814 tuiles 256×256 | 10 m | 23 Go (dont ≈ 6 Go d'images avant feu) |
| Démo Gironde 2022 | 2 scènes | — | 20 m | 0,2 Go |

L'objectif de 20 000 images n'est plus atteint avec une seule source : on a 11 814 tuiles sans recouvrement.
Le choix assumé est un seul jeu homogène, annoté par des analystes, plutôt que plus de volume hétérogène.

Détail brut : [inventaire.md](inventaire.md), généré par `scripts/inventory.py`.
