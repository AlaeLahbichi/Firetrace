# Problématique et objectifs (étapes 0.1 et 0.2) — VALIDÉE

## Problématique

> **Comment détecter, séparer et classer automatiquement plusieurs zones de feu dans une même image
> satellite, puis mesurer la surface de chacune ?**

1. **Segmenter** : repérer pixel par pixel tout ce qui a brûlé.
2. **Séparer** : isoler chaque zone (zone 1, zone 2, …).
3. **Classer** : attribuer à chaque zone une sévérité (faible / modérée / forte), calculée avec le dNBR
   (seuils de Key & Benson).
4. **Mesurer** : calculer la surface de chaque zone en hectares, avec sa marge d'erreur.

**Volet B (ajouté le 14/12/2026)** : un second modèle, séparé, **segmente les flammes** sur une photo prise au sol
(téléphone, à proximité d'un feu en cours). Il produit un masque du feu sur la photo ; pas de surface en hectares
ni de sévérité, faute d'échelle connue sur une photo.

| | Modèle A (satellite) | Modèle B (photo au sol) |
|---|---|---|
| Ce qui est segmenté | zones **brûlées** (après le feu) | **flammes** (feu en cours) |
| Source unique | Wildfires-CEMS + image avant feu | Fire Segmentation (Hugging Face) |
| Sorties | zones séparées, sévérité, surface (ha) | masque des flammes, part de l'image en feu |

**Hors périmètre** : prédiction du risque d'incendie, détection par boîtes (on fait de la segmentation).

## Objectifs chiffrés du modèle A (jeu de test, incendies jamais vus)

Repris dans `configs/base.yaml`, section `targets`.

| Tâche | Métrique | Objectif |
|---|---|---|
| Segmentation | IoU classe « brûlé » | ≥ 0,75 |
| Séparation des zones | Zones réelles retrouvées comme zones distinctes | ≥ 85 % |
| Classification | Sévérité correcte par zone | ≥ 80 % |
| Mesure de surface | Erreur par zone vs référence | ≤ 10 % |
| Baseline | Seuil dNBR > 0,1 | à battre |

## Décisions

| Date | Décision |
|---|---|
| 13/12/2026 | Problématique multi-zones validée, classification par sévérité (dNBR) |
| 14/12/2026 | Une seule source par modèle, propre et homogène : Wildfires-CEMS (A) ; HLS, CaBuAr, Burn Intensity et Kaggle abandonnés |
| 14/12/2026 | Ajout du modèle B : segmentation des flammes sur photos prises au sol, modèle séparé |
