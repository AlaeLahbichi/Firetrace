"""Critère de fin de la phase 0 : chaque membre lance ce script sans erreur.

    python scripts/check_env.py
"""

import importlib
import sys

PACKAGES = [
    "numpy", "pandas", "scipy", "sklearn", "skimage", "cv2", "yaml",
    "rasterio", "geopandas", "shapely", "pyproj",
    "torch", "torchvision", "timm", "segmentation_models_pytorch", "albumentations",
    "huggingface_hub", "mlflow", "matplotlib", "umap", "streamlit",
]


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    missing = []
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"  OK  {name:<28} {getattr(mod, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001 - on veut tout signaler
            print(f"  ERR {name:<28} {exc}")
            missing.append(name)

    if missing:
        print(f"\nÉchec : {len(missing)} paquet(s) manquant(s) : {', '.join(missing)}")
        return 1

    import torch
    import segmentation_models_pytorch as smp

    from firetrace import get_device, load_config, seed_everything

    cfg = load_config()
    seed_everything(cfg["seed"])
    device = get_device(cfg["device"])
    n_bands = len(cfg["data"]["bands"])

    # Passe avant d'un U-Net sur une tuile factice : valide torch + smp + matériel
    model = smp.Unet("resnet34", encoder_weights=None, in_channels=n_bands, classes=1).to(device)
    x = torch.randn(2, n_bands, cfg["data"]["tile_size"], cfg["data"]["tile_size"], device=device)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 1, cfg["data"]["tile_size"], cfg["data"]["tile_size"]), y.shape
    print(f"\nU-Net ResNet-34 ({n_bands} bandes) sur {device} : sortie {tuple(y.shape)}")
    print("Environnement prêt.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
