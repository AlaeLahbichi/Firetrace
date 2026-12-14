# Rapport qualité des données (phase 2)

Généré à partir de `python scripts/eda.py` (≈ 3 min). Détails : `outputs/reports/eda_tiles.csv` (une ligne par tuile),
`eda_band_stats.csv`, `eda_suspects.csv`, `exclusions.csv`, notebook `notebooks/01_exploration.ipynb`.

## 1. Vue d'ensemble

| | HLS Burn Scars | CaBuAr | CaBuAr test (ChaBuD) |
|---|---|---|---|
| Tuiles 512×512 | 804 | 534 | 68 |
| Groupes (incendies) | 608 (tuile MGRS + année) | 298 | 20 |
| Avec image avant le feu | 0 | 356 | 68 |
| Résolution | 30 m | 20 m | 20 m |
| Pixels brûlés par tuile (médiane) | 4,1 % | **0,9 %** | 2,9 % |
| Tuiles sans aucun pixel brûlé | 0 | 0 | 0 |
| Pixels sans donnée (moyenne) | 0,6 % | 0,2 % | 0 % |

**Bandes retenues** : B02, B03, B04, B8A, B11, B12 (communes aux deux sources).

## 2. Constats

### 2.1 Valeurs des bandes
![Histogrammes](img/eda/01_histogrammes_bandes.jpg)

- HLS est déjà en réflectance, plafonnée à 1,0. CaBuAr, après conversion, a une **queue de valeurs claires beaucoup plus longue**
  (p99,9 ≈ 0,95 dans le visible, maximum 1,8) : nuages, neige et sols nus très clairs, car CaBuAr n'a pas été trié à la main.
- Pixels saturés : négligeables (0,07 % CaBuAr, 0 % HLS).
- Les deux sources ont des distributions proches pour le gros des pixels (médianes quasi identiques) : la fusion est possible.
- Version de traitement Sentinel-2 : seulement **9 tuiles CaBuAr en baseline 04.00** (offset −1000 à appliquer), le reste en 02.xx / 03.xx.

### 2.2 Masques et zones brûlées
![Masques](img/eda/02_masques_et_zones.jpg)

- **Fort déséquilibre** : la moitié des tuiles CaBuAr ont moins de 1 % de pixels brûlés.
- **Aucune tuile négative** : toutes les tuiles contiennent du brûlé. Les exemples sans feu viendront du découpage en 256×256.
- **Tailles de zones très différentes** : HLS ne contient que de grands incendies (la plus grande zone de chaque tuile fait au moins
  100 ha, car MTBS ne cartographie que les grands feux), alors que CaBuAr contient beaucoup de petites zones (dès 0,04 ha).
  Les deux sources sont donc complémentaires. 78 zones font moins de 4 pixels.
- 1,2 à 1,9 zone par tuile en moyenne : le cas « plusieurs zones dans la même image » existe déjà dans les données.

### 2.3 Qualité des images
![Qualité](img/eda/03_qualite.jpg)

| Défaut | Constat | Conclusion |
|---|---|---|
| Bruit impulsionnel | 0,08 % (HLS), 0,57 % (CaBuAr) ; les valeurs fortes viennent de **montagnes enneigées** (fig. 7), pas du capteur | **pas de filtre médian systématique** |
| Rayures | scores élevés = parcelles agricoles et routes en quadrillage, pas de défaut capteur (fig. 6) | **pas de correction des rayures** |
| Nuages | HLS quasi sans nuages (tri manuel) ; CaBuAr : 8 tuiles > 20 % | masque de nuages + exclusion des tuiles > 20 % |
| Neige | 23 tuiles CaBuAr et **15 / 68 tuiles du test** > 5 % de neige, 1 tuile HLS | masque de neige ; le test est plus enneigé que l'entraînement |
| Saturation | négligeable | marquer, ne pas supprimer |

![Bruit](img/eda/07_bruit_impulsionnel.jpg)

### 2.4 Alignement et justesse des masques

- **Décalage masque / image** : recherche du décalage de ±5 pixels qui maximise la corrélation entre le masque et l'indice de brûlure
  (dNBR si image avant, sinon −NBR). Un vrai décalage de 1 à 4 pixels n'est détecté que sur **13 tuiles** (10 CaBuAr, 3 HLS).
  Les autres « décalages » au bord de la fenêtre correspondent à des tuiles où le masque et le NBR ne se ressemblent pas du tout.
- **Masques peu cohérents avec le NBR** : 57 tuiles, surtout des zones minuscules ou enneigées.
- **Codes de contrôle manuel CaBuAr** (article CaBuAr, tableau II) :

| Code | Signification | Tuiles |
|---|---|---|
| 11 | masque plus grand que la zone brûlée | **282** |
| 2 | petite zone brûlée | 140 |
| 5 | zone brûlée étendue | 124 |
| 0 | zone touchée dans la partie incomplète | 43 |
| 6 | nuages sur la zone brûlée | 32 |
| 9 | neige sur la zone brûlée | 19 |
| 10 | masque plus petit que la zone brûlée | 19 |
| 3 | masque légèrement décalé | 7 |
| 7 | trop de nuages sur l'image | 5 |
| 13 / 1 / 12 | masque hors zone / image incomplète / masque sans données | 4 / 4 / 1 |

> **Point clé pour la mesure de surface** : près de la moitié des tuiles CaBuAr ont un masque **plus grand** que la zone réellement
> brûlée (code 11). Les périmètres officiels englobent des îlots non brûlés. Comparer nos surfaces à ces masques mesure donc l'écart
> au périmètre officiel, pas à la surface réellement brûlée. On rapportera l'erreur de surface **avec et sans** les tuiles code 11.

![Suspects](img/eda/06_planche_suspects.jpg)

### 2.5 Groupes et fuite de données

- **HLS : le découpage officiel train / validation fuit.** 83 groupes (même tuile MGRS, même année, donc souvent le même incendie)
  ont des scènes des deux côtés. → On refait notre propre découpage **par groupe** en phase 4.
- CaBuAr : les 5 folds sont propres (aucun incendie dans deux folds).
- Dates : HLS 2018-02 → 2021-12, CaBuAr 2018-12 → 2022-01.

### 2.6 Kaggle (classification)

- 42 850 images 350×350, aucune image corrompue dans l'échantillon.
- **36 doublons exacts** en 2 groupes : 34 copies d'une image quasi noire (validation) et 2 copies d'une même image (train). → à dédoublonner.
- **Les images « feu » sont nettement plus sombres** (luminosité moyenne 59 contre 95) : risque que le classifieur apprenne
  « sombre = feu ». → augmentations de luminosité et contraste, et contrôle sur images en niveaux de gris.

## 3. Décisions pour la phase 3

| # | Décision | Raison |
|---|---|---|
| 1 | Garder les 6 bandes communes ; CaBuAr : réflectance = (DN + offset) / 10 000, offset −1000 si baseline ≥ 04.00 | harmonisation |
| 2 | Masque de validité = sans donnée + nuages + neige ; pixels exclus de la perte et de la surface | pas d'information sous les nuages |
| 3 | **Pas** de filtre médian ni de correction des rayures par défaut ; testés seulement en ablation | aucun bruit capteur mesuré ; risque d'effacer les petits feux |
| 4 | Écrêtage par bande aux percentiles 1 et 99 du jeu d'entraînement | longue queue claire de CaBuAr |
| 5 | Normalisation z-score, statistiques du train uniquement | éviter la fuite |
| 6 | Écarter **54 tuiles** (`outputs/reports/exclusions.csv`) : codes 3, 4, 7, 9, 12, 13, nuages > 20 %, décalage détecté ; test jamais filtré | labels peu fiables |
| 7 | Découpage train / val / test **par groupe**, pas le découpage HLS officiel | fuite constatée |
| 8 | Découpage en 256×256 pour créer des tuiles négatives ; perte Dice + Focal | déséquilibre, aucune tuile négative |
| 9 | Résultats rapportés par source, par taille de zone et avec / sans code 11 | sources et masques hétérogènes |
| 10 | Kaggle : dédoublonner, augmentations de luminosité | doublons, biais de luminosité |

Règles d'exclusion modifiables dans `configs/base.yaml` (section `quality`).
