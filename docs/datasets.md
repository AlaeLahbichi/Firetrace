# Fiches des jeux de données (phase 1)

Téléchargement : `python scripts/download_data.py hls cabuar kaggle` → `data/raw/<source>/`.

## 1. HLS Burn Scars — segmentation

| | |
|---|---|
| Source | Hugging Face `ibm-nasa-geospatial/hls_burn_scars` (NASA / IBM) |
| Licence | CC-BY-4.0 |
| Taille | 2,65 Go (archive `.tar.gz`) |
| Contenu | **804 scènes** 512×512, États-Unis, 2018–2021 ; découpage fourni : 2/3 entraînement, 1/3 validation |
| Capteur / résolution | HLS v1.4 (Landsat-8 + Sentinel-2 harmonisés), **30 m** |
| Bandes (ordre) | 1 B02 bleu · 2 B03 vert · 3 B04 rouge · 4 B8A PIR · 5 B11 SWIR1 · 6 B12 SWIR2 |
| Valeurs image | **déjà en réflectance** |
| Masque | `1` = brûlé · `0` = non brûlé · `-1` = donnée manquante → à exclure |
| Répartition | 11 % brûlé, 88 % non brûlé, 1 % sans donnée |
| Vérité terrain | périmètres MTBS (mtbs.gov) |
| À savoir | scènes **triées à la main** (peu de nuages) ; cicatrice **centrée** dans la tuile ; un seul feu par scène en général |
| Citation | Phillips et al., *HLS Foundation Burnscars Dataset*, 2023, doi:10.57967/hf/0956 |

## 2. CaBuAr (California Burned Areas) — segmentation

| | |
|---|---|
| Source | Hugging Face `DarthReca/california_burned_areas` |
| Licence | CDLA-Permissive-2.0 |
| Taille totale | 103,6 Go — **on ne prend que** `raw/patched/512x512.hdf5` (5,88 Go) et `raw/patched/chabud_test.h5` (0,67 Go) |
| Contenu | **534 tuiles** 512×512 issues de **298 incendies** (2018-12 → 2022-01) ; image après le feu pour toutes, **image avant le feu pour 356** ; + jeu de test ChaBuD : **68 tuiles / 20 incendies**, toutes avec image avant |
| Capteur / résolution | Sentinel-2 L2A, **20 m** (bandes ramenées à 20 m) |
| Bandes | 12 bandes L2A, format **(512, 512, 12) canaux en dernier**, `uint16` : B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11, B12 → indices utiles **1, 2, 3, 8, 10, 11** |
| Valeurs image | **DN bruts** (ex. 317 → 5 553) → réflectance en phase 3. Offset −1000 seulement si baseline ≥ N0400 (lisible dans `metadata.parquet`, colonne `name`) |
| Masque | binaire (`uint16` dans 512x512, `bool` dans chabud_test) ; **médiane 0,9 % de pixels brûlés par tuile** → fort déséquilibre |
| Structure HDF5 | `racine / <uid>_<n> / {post_fire, pre_fire, mask}` ; le fold (0–4) est un attribut |
| Vérité terrain | périmètres CAL FIRE (Californie) |
| À savoir | fichiers compressés BZip2 : **`import hdf5plugin` obligatoire** avant `h5py` ; seules les tuiles avec **au moins un pixel brûlé** sont fournies → les exemples négatifs viendront du découpage en 256×256 ; `uid` = identifiant de l'incendie → sert au découpage train/val/test |
| Citation | Cambrin, Colomba, Garza, *CaBuAr: California burned areas dataset for delineation*, IEEE GRSM, 2023 |

## 3. Wildfire Prediction — classification

| | |
|---|---|
| Source | Kaggle `abdelghaniaaba/wildfire-prediction-dataset` |
| Taille | 1,45 Go |
| Contenu | **42 850 images** 350×350 RVB : train 30 250 (15 750 feu / 14 500 non), valid 6 300, test 6 300 ; classes `wildfire` / `nowildfire` ; nom de fichier = coordonnées lon,lat (Canada) |
| Accès | clé API dans `.env` (`KAGGLE_USERNAME`, `KAGGLE_KEY`) |
| À savoir | images RVB sans géoréférencement ni masque → sert **uniquement** au classifieur feu / non-feu |

## Bandes retenues pour la segmentation

Les 6 bandes communes aux deux sources : **B02, B03, B04, B8A, B11, B12** (`configs/base.yaml`).

## 4. Scène de démonstration — Gironde 2022

| | |
|---|---|
| Source | Microsoft Planetary Computer, collection `sentinel-2-l2a` (`python scripts/download_demo.py`) |
| Zone | lon −1,30 → −0,40, lat 44,25 → 44,70 (tuile T30TXQ), 3 644 × 2 593 pixels à 20 m (≈ 73 × 52 km) |
| Avant | 02/07/2022, 0,2 % de nuages |
| Après | 20/09/2022, 0 % de nuages |
| Bandes | B02 B03 B04 B8A B11 B12 + SCL (classes nuages), DN bruts, baseline 04.00 → offset −1000 |
| Intérêt | **plusieurs zones brûlées sur une même image** (Landiras, deux lobes ; La Teste-de-Buch) ; pièges visibles en dNBR : berges de lacs, champs récoltés |
| Aperçu | ![Gironde 2022](img/demo_gironde_2022.png) |

## Récapitulatif

| Source | Images | Usage | Résolution | Disque |
|---|---|---|---|---|
| HLS Burn Scars | 804 (540 train / 264 val) | segmentation | 30 m | 7,6 Go (dont archive 2,65 Go supprimable) |
| CaBuAr | 534 + 68 test, 298 + 20 incendies | segmentation + sévérité (356 + 68 avec image avant) | 20 m | 6,1 Go |
| Kaggle Wildfire | 42 850 | classification | — | 1,5 Go |
| Démo Gironde | 2 scènes | application / démonstration | 20 m | 0,2 Go |

Détail brut : [inventaire.md](inventaire.md) (généré par `scripts/inventory.py`).
