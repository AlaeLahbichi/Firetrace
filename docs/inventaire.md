# Inventaire réel des données

_Généré par `scripts/inventory.py`._

## Modèle A - Wildfires-CEMS

```json
{
  "images": 433,
  "activations": 171,
  "splits": {
    "test": 99,
    "train": 281,
    "val": 53
  },
  "with_severity": 301,
  "with_pre_fire": 420,
  "pixel_size_m": 10,
  "burned_frac_median_pct": 13.41,
  "tiles_256": 13946
}
```

## Modèle B - Fire Segmentation (photos)

```json
{
  "photos": 1348,
  "splits": {
    "train": 1146,
    "val": 202
  },
  "with_fire": 1098,
  "without_fire": 250,
  "formats": {
    ".jpg": 1342,
    ".jpeg": 1,
    ".png": 5
  },
  "median_size": [
    286,
    184
  ],
  "labels": "polygones YOLO-seg générés automatiquement (YOLOv8 + SAM 2.1 ; règle HSV pour 219 photos)"
}
```
