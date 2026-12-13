"""Chargement de la configuration YAML et résolution des chemins du projet."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = "configs/base.yaml") -> dict[str, Any]:
    """Lit un fichier YAML et rend les chemins de `paths` absolus."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: str(PROJECT_ROOT / v) for k, v in cfg.get("paths", {}).items()}
    return cfg
