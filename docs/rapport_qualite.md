# Rapport qualité des données (phase 2)

Source unique : Wildfires-CEMS et ses images avant feu (voir [datasets.md](datasets.md)), analysée par
`python scripts/eda.py` (≈ 10 min) et le notebook `notebooks/01_exploration.ipynb`. Fichiers détaillés dans
`outputs/reports/` : `eda_tiles.csv`, `eda_suspects.csv`, `exclusions.csv`, `eda_overlaps.csv`, `eda_severity.json`.

Un modèle sur photos prises au sol a aussi été analysé puis abandonné le 14/12/2026 : masques générés
automatiquement (la moitié des flammes hors du masque en médiane), 78 % des photos plus petites que 256×256,
doublons entre train et val, peu de feux de végétation. Analyse complète dans le commit 81dc4b0.

---

# Wildfires-CEMS (satellite)

## 1 Vue d'ensemble

| | train | val | test | total |
|---|---|---|---|---|
| Images | 281 | 53 | 99 | **433** (171 activations) |
| Tuiles 256×256 utilisables | 7 490 | 1 566 | 2 764 | **11 820** (11 814 après exclusions) |
| Pixels brûlés par image (médiane) | 18,2 % | 8,8 % | **4,1 %** | 13,4 % |

| Indicateur | Valeur |
|---|---|
| Avec sévérité Copernicus (GRA) | 301 images |
| Avec image avant feu | **427 / 433** ; les 6 manquantes n'ont aucune scène claire dans les 120 jours |
| Zones brûlées par image (médiane) | 5 ; la plus grande fait 1 210 ha en médiane |
| Images sans pixel brûlé | 18 : négatifs utiles, gardés |
| Zones de moins de 4 pixels | 1 848 (moins de 0,04 ha chacune) |

![Histogrammes des bandes](img/eda/01_histogrammes_bandes.jpg)
![Masques et zones](img/eda/02_masques_et_zones.jpg)

## 2 Qualité des images

- **Nuages** : 0,7 % en moyenne d'après le masque CloudSen12 fourni. Seule EMSR394 dépasse 20 % (24 %) ; elle est exclue.
- **Bruit** : aucun bruit capteur mesurable. Les pixels aberrants isolés font 0,18 % en moyenne, le score de rayures vaut au plus 0,14, et aucune image n'a de neige.
- **Décision** : pas de filtrage de bruit par défaut.
- **Recouvrements entre splits** : 38 paires d'images se recouvrent entre train / val / test, mais une seule fois la même année (3 paires : EMSR226 / EMSR247, EMSR592 / EMSR619). Ce sont des feux différents au même endroit, donc pas une fuite de labels. On garde le découpage officiel.

![Qualité](img/eda/03_qualite.jpg)

## 3 Images avant feu : un premier passage faux, corrigé

**Premier passage.** La règle était : « prendre la scène la plus récente où la zone brûlée est plus verte qu'après
d'au moins 0,10 de NBR ». Sur la planche, plusieurs de ces images montraient déjà la brûlure, voire des flammes et
de la fumée. Exemples :

- EMSR601, feu du Karst (juillet 2022) : image « avant » du 24/07, alors que le feu brûlait depuis plusieurs jours ;
- EMSR602.

Cause : l'image après feu de Copernicus est prise pendant ou juste après le feu. Une scène prise quelques jours avant
peut donc être postérieure au départ du feu. Copernicus ne publie pas la date de début de feu pour ces activations.

**Nouvelle règle.** On mesure le gain de NBR de toutes les scènes claires des 120 jours précédents, et on garde la
plus récente qui atteint 90 % du meilleur gain.

| | 1er passage | règle corrigée |
|---|---|---|
| Images avec image avant feu | 420 | **427** |
| Écart avant / après (médiane) | 12 jours | 22 jours |
| dNBR médian, zone brûlée | 0,37 | **0,47** |
| dNBR médian, hors zone brûlée | 0,01 | 0,02 |
| Images dont la zone brûlée a un dNBR < 0,20 | 104 | **17** |

Vérifications :

- **Alignement avant / après** : 328 images ont un décalage de 0 pixel et 91 un décalage de 1 pixel (10 m, la tolérance normale de Sentinel-2). 8 images ont 2 à 5 pixels, mais c'est une mesure peu fiable sur des scènes qui ont changé.
- **Recalage** : inutile.

**Limite restante.** Sur 32 images, le dNBR hors de la zone brûlée dépasse 0,20. L'image avant est plus ancienne
(55 à 100 jours), et la végétation a séché ou les champs ont été moissonnés entre-temps (EMSR213, EMSR253, EMSR647).
Le dNBR mélange donc feu et saison.

![Planche CEMS](img/eda/04_planche_cems.jpg)

## 4 Justesse des masques

- 6 images ont un masque qui ne colle pas bien au NBR : un décalage détecté ou une brûlure peu contrastée (EMSR207, EMSR214, EMSR250, EMSR647). EMSR214_AOI06_01 n'a pas d'image avant feu ; son décalage est mesuré contre le NBR seul, ce qui est moins fiable.
- Ces images sont toutes dans le **test**, sauf EMSR647. Le test n'est jamais filtré. Elles sont listées dans `eda_suspects.csv` pour lire les résultats.
- Le reste des masques suit bien les brûlures visibles.

![Images suspectes](img/eda/05_planche_suspects.jpg)

## 5 Sévérité : Copernicus contre les seuils dNBR

On compare les classes Copernicus (GRA) et les classes données par les seuils dNBR de Key & Benson. La comparaison porte sur les pixels brûlés clairs avant le feu.

| Copernicus \ dNBR | non brûlé | faible | modérée | forte |
|---|---|---|---|---|
| faible | 13 % | 26 % | 57 % | 4 % |
| modérée | 12 % | 25 % | 51 % | 13 % |
| forte | 3 % | 7 % | 51 % | 39 % |

- **Accord : 41 %** des pixels brûlés (30 % au premier passage). Les pixels brûlés que le dNBR classe « non brûlé » passent de 16 % à 6 %.
- Le dNBR monte bien avec la classe Copernicus (médianes croissantes, figure de droite), mais les deux échelles ne se recouvrent pas. Copernicus note les **dégâts visibles**, tandis que le dNBR mesure le **changement spectral**.

![Sévérité](img/eda/06_severite.jpg)

---

# Décisions pour la phase 3

| # | Décision | Raison |
|---|---|---|
| 1 | 6 bandes B02 B03 B04 B8A B11 B12, à 10 m (résolution native CEMS) | une seule source, plus besoin de rééchantillonner |
| 2 | Masque de validité = sans donnée + nuages CloudSen12 ; pixels exclus de la perte et de la surface | pas d'information sous les nuages |
| 3 | Pas de filtrage de bruit par défaut | aucun bruit mesuré, risque d'effacer les petites zones |
| 4 | Découpage officiel CEMS (par activation) ; normalisation z-score avec les statistiques du train | pas de fuite constatée |
| 5 | Exclure EMSR394 (24 % de nuages) ; ne jamais filtrer le test | `exclusions.csv` |
| 6 | Tuiles 256×256 avec un recouvrement de 32 px ; perte Dice + Focal | zones de tailles très variables |
| 7 | Le test a beaucoup moins de pixels brûlés (4 % contre 18 % en train) : seuil de décision choisi sur la val, pas sur le train | changement de distribution entre splits |
| 8 | dNBR **corrigé par l'offset** (médiane du dNBR des pixels non brûlés de l'image, recommandation Key & Benson) avant d'appliquer les seuils | 32 images à dNBR élevé hors zone (saison, moissons) |
| 9 | Sévérité : seuils dNBR à **recalibrer** sur la classe Copernicus (train), Key & Benson gardés comme référence | 41 % d'accord seulement avec les seuils fixes |
| 10 | Les 6 images sans image avant feu servent à la segmentation, pas à la sévérité | pas de dNBR possible |

Règles d'exclusion modifiables dans `configs/base.yaml` (section `quality`).
