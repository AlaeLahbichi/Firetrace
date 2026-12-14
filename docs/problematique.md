# Problématique et objectifs (étapes 0.1 et 0.2) — VALIDÉE

## Problématique

> **Comment détecter, séparer et classer automatiquement plusieurs zones de feu dans une même image
> satellite, puis mesurer la surface de chacune ?**

1. **Segmenter** : repérer pixel par pixel tout ce qui a brûlé.
2. **Séparer** : isoler chaque zone (zone 1, zone 2, …).
3. **Classer** : attribuer à chaque zone une sévérité (faible / modérée / forte), calculée avec le dNBR
   (seuils de Key & Benson).
4. **Mesurer** : calculer la surface de chaque zone en hectares, avec sa marge d'erreur.

**Hors périmètre** : prédiction du risque d'incendie, détection par boîtes (on fait de la segmentation),
segmentation des flammes sur photos prises au sol (essayée puis abandonnée le 14/12/2026 : données de mauvaise qualité).

## Objectifs chiffrés (jeu de test, incendies jamais vus)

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
| 14/12/2026 | Une seule source, propre et homogène : Wildfires-CEMS + images avant feu ; HLS, CaBuAr, Burn Intensity et Kaggle abandonnés |
| 14/12/2026 | Modèle photos au sol (flammes) essayé puis abandonné : labels automatiques, petites images, doublons ; on garde le satellite seul |
