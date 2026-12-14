# Inventaire réel des données

_Généré par `scripts/inventory.py`._

## HLS Burn Scars

```json
{
  "scenes": 804,
  "masks": 804,
  "splits": {
    "training": 540,
    "validation": 264
  },
  "bands": 6,
  "shape": [
    512,
    512
  ],
  "dtype": "float32",
  "crs": "UTM Zone 10, Northern Hemisphere",
  "pixel_size_m": 30.0,
  "nodata": 0.0,
  "sample_range": [
    0.0,
    0.4514000117778778
  ],
  "mask_values_pct": {
    "-1": 0.63,
    "0": 88.36,
    "1": 11.01
  },
  "scenes_without_burn": 0,
  "burned_frac_median_pct": 4.08
}
```

## CaBuAr

```json
{
  "512x512.hdf5": {
    "patches": 534,
    "fires": 298,
    "with_pre_fire": 356,
    "members": {
      "mask": 534,
      "post_fire": 534,
      "pre_fire": 356
    },
    "shapes_dtypes": {
      "mask": [
        [
          512,
          512,
          1
        ],
        "uint16"
      ],
      "post_fire": [
        [
          512,
          512,
          12
        ],
        "uint16"
      ],
      "pre_fire": [
        [
          512,
          512,
          12
        ],
        "uint16"
      ]
    },
    "folds": {
      "1": 104,
      "4": 92,
      "3": 109,
      "0": 130,
      "2": 99
    },
    "sample_post_fire_range": [
      317.0,
      5553.0
    ],
    "burned_frac_median_pct": 0.89
  },
  "chabud_test.h5": {
    "patches": 68,
    "fires": 20,
    "with_pre_fire": 68,
    "members": {
      "mask": 68,
      "post_fire": 68,
      "pre_fire": 68
    },
    "shapes_dtypes": {
      "mask": [
        [
          512,
          512,
          1
        ],
        "bool"
      ],
      "post_fire": [
        [
          512,
          512,
          12
        ],
        "uint16"
      ],
      "pre_fire": [
        [
          512,
          512,
          12
        ],
        "uint16"
      ]
    },
    "folds": {
      "chabud": 68
    },
    "sample_post_fire_range": [
      838.0,
      4140.0
    ],
    "burned_frac_median_pct": 2.88
  }
}
```

## Kaggle Wildfire

```json
{
  "images": 42850,
  "split_class": {
    "test/nowildfire": 2820,
    "test/wildfire": 3480,
    "train/nowildfire": 14500,
    "train/wildfire": 15750,
    "valid/nowildfire": 2820,
    "valid/wildfire": 3480
  },
  "sizes_sample": {
    "350x350": 200
  }
}
```
