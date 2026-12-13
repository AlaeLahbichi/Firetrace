"""Outils communs : graine aléatoire et choix du matériel de calcul."""

import os
import random

import numpy as np


def seed_everything(seed: int = 42) -> None:
    """Fixe toutes les graines pour des résultats reproductibles."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device(preference: str = "auto") -> str:
    """Renvoie 'cuda', 'mps' (Mac Apple Silicon) ou 'cpu'."""
    import torch

    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
