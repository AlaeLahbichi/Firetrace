# Prétraitement et jeux d'entraînement (phases 3 et 4)

Commande : `python scripts/build_dataset.py` (≈ 15 min). Fichiers utilisés :

- code : `src/firetrace/preprocess.py` (phase 3), `src/firetrace/data/dataset.py` (phase 4), `scripts/build_dataset.py` ;
- résultats : `data/processed/cems/` (11,2 Go, hors Git) et `outputs/reports/dataset_summary.json`.

## Phase 3 : prétraitement

Une seule fonction, `preprocess(scene, stats)`, produit l'image d'entrée du modèle et son masque de validité.
L'entraînement et l'inférence (phase 8) utilisent la même.

| N° | Étape | Ce qui est fait | Pourquoi |
|---|---|---|---|
| 3.1 | Réflectance | CEMS est déjà en réflectance 0-1. L'image avant feu est stockée × 10 000 et l'offset −1000 est déjà appliqué. | — |
| 3.2 | Masque de validité | Invalide = pixel sans donnée ou nuageux (masque CloudSen12 de CEMS). Un second masque, `pre_valid`, marque les pixels où l'image avant feu est claire (classes SCL). | Pas d'information sous un nuage. Ces pixels sont ignorés par la perte et ne comptent pas dans la surface. |
| 3.3 | Alignement | Rien à faire : l'image avant feu a été lue sur la grille exacte de l'image après feu (décalage de 0 ou 1 pixel, phase 2). | — |
| 3.4-3.6 | Débruitage, rayures, lissage | Codés (filtre médian, bilatéral, égalisation par colonne) mais **désactivés** (`configs/base.yaml`, `preprocess.denoise: none`) | Aucun bruit mesuré en phase 2. La planche montre que le filtre médian n'enlèverait que des contours de parcelles et de petites zones. On le gardera pour les ablations. |
| 3.7 | Saturation | Canal `saturated` (réflectance ≥ 1) ; le pixel est gardé | Aucun pixel saturé dans le train, mais le canal protège l'inférence sur d'autres scènes. |
| 3.8 | Indices | NBR, **dNBR corrigé de l'offset**, NDVI, dNDVI, NDWI | Le dNBR est le signal du feu et de sa sévérité. Le NDWI repère l'eau, piège classique. |
| 3.9-3.10 | Écrêtage et normalisation | Écrêtage aux percentiles 1 et 99, puis z-score. Statistiques calculées sur 2,8 millions de pixels **du train seulement** (`stats.json`). Les canaux avant feu n'utilisent que les pixels où l'image avant feu est claire. | Éviter la fuite ; neutraliser les valeurs aberrantes |
| 3.11 | Contrôle visuel | Planche ci-dessous | — |

**Entrée du modèle : 19 canaux.**

- 6 bandes après feu : B02 B03 B04 B8A B11 B12 ;
- les 6 mêmes bandes avant feu ;
- NBR, dNBR, NDVI, dNDVI, NDWI ;
- `pre_valid` et `saturated`.

Sans image avant feu claire, les canaux qui en dépendent valent 0 (la moyenne) et `pre_valid` = 0. Le modèle sait
donc quand ces canaux manquent : c'est le cas des 6 images sans image avant feu.

### Correction de l'offset du dNBR

Le dNBR des zones non brûlées n'est pas toujours à 0 : la saison change entre les deux images et les champs sont moissonnés (phase 2).
On retire à chaque image son **offset**, calculé **sans label** pour pouvoir le faire aussi à l'inférence :

- **Calcul** : l'offset est le pic principal (mode) de la distribution du dNBR de l'image. Les pixels non brûlés sont majoritaires, donc ce pic leur correspond.
- **Eau exclue** : les pixels d'eau (NDWI > 0) ne comptent pas.
- **Plafond** : l'offset est limité à ±0,15 (`MAX_OFFSET`). Au-delà, c'est un changement agricole, pas un biais global. Au premier essai, sans plafond ni exclusion de l'eau, l'offset montait à +0,47 et la correction effaçait la brûlure sur EMSR647.

| Contrôle | Valeur |
|---|---|
| Offset médian | +0,015 (de −0,085 à +0,15) |
| Erreur médiane par rapport à l'offset réel (médiane du dNBR hors zone brûlée) | **0,007** |
| Images plafonnées à 0,15 | 20, dont EMSR253, EMSR647 et EMSR250 (côte) |

![Planche de contrôle](img/preprocess/planche_controle.jpg)

## Phase 4 : jeux d'entraînement

| N° | Étape | Ce qui est fait |
|---|---|---|
| 4.1 | Tuiles | 256×256 avec 32 px de recouvrement ; la dernière tuile est collée au bord. Les fenêtres sont conservées (`id`, `row`, `col`), il n'y a pas de copie des pixels. Images prétraitées en GeoTIFF découpés en blocs de 256, compressés. |
| 4.2 | Index | `index.csv` : image, activation, date, split, % brûlé, % invalide, % nuages, % avant feu clair, sévérité disponible |
| 4.3 | Filtrage | On retire 26 tuiles à plus de 60 % de pixels invalides et 9 tuiles de l'image EMSR394 (nuageuse, exclue en phase 2). Le test n'est jamais filtré sur la qualité. |
| 4.4 | Découpage | **Découpage officiel CEMS par activation** plutôt qu'un 70 / 15 / 15 refait. Il sépare déjà les incendies et reste comparable aux publications. Un test automatique vérifie qu'aucune activation n'est dans deux jeux. |
| 4.5 | Test géographique | `test_geo.csv` : 41 images du test, issues de 11 activations, à plus de 50 km de toute image d'entraînement (119 km en médiane). Elles servent à mesurer le score sur des régions jamais vues. |
| 4.6 | Dataset | `CemsTiles(split)`. Chaque élément contient : image (19 × 256 × 256) normalisée ; masque 0/1 avec 255 = ignoré ; sévérité 0-3 avec 255 = ignoré ; validité ; origine de la tuile. |
| 4.7 | Augmentations (train) | Rotations de 90°, symétrie, bruit gaussien léger (σ = 0,03), **nuages simulés** (1 à 3 carrés de 16 à 64 px, probabilité 0,3). Les zones de nuages simulés sont ignorées par la perte. |
| 4.8 | Échantillonnage | `make_sampler` (WeightedRandomSampler) donne environ 50 % de tuiles avec feu par batch. Vérifié par un test. |

| | train | val | test | dont test géographique |
|---|---|---|---|---|
| Activations | 129 | 15 | 27 | 11 |
| Tuiles gardées | 10 605 | 2 190 | 3 861 | 1 463 |
| Tuiles avec feu | 55,9 % | 39,9 % | 30,0 % | — |
| Pixels brûlés par tuile (moyenne) | 22,5 % | 13,5 % | 8,6 % | — |

Au total, **16 656 tuiles** (9 966 avec sévérité Copernicus). Le test contient nettement moins de feu que le train : le
seuil de décision sera choisi sur la validation (phase 7), et les scores seront donnés par split.

**Vitesse** : environ 1 s par batch de 16 tuiles avec 4 workers (lecture des GeoTIFF et calcul des indices). Si
l'entraînement sur MPS va plus vite, on mettra les tuiles en cache.

## Critères de fin de phase

- [x] Une fonction `preprocess(scene)` unique produit l'image et le masque de validité. Ses effets sont visibles sur la planche.
- [x] Aucun incendie n'apparaît dans deux jeux différents : `tests/test_dataset.py::test_no_fire_in_two_splits`.
- [x] Normalisation calculée sur le train uniquement.
- [x] Batches équilibrés : `test_dataset_item_and_sampler`.
