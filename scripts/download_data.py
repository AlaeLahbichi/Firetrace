"""Phase 1 : téléchargement des jeux de données dans data/raw/.

    python scripts/download_data.py hls        # HLS Burn Scars   (2,65 Go)
    python scripts/download_data.py cabuar     # CaBuAr, tuiles brutes 512x512 + test (6,55 Go)
    python scripts/download_data.py kaggle     # Wildfire Prediction (~1,5 Go, clé Kaggle dans .env)
    python scripts/download_data.py all

Les téléchargements reprennent là où ils se sont arrêtés si on relance la commande.
"""

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from firetrace import load_config

RAW = Path(load_config()["paths"]["raw"])

HLS_REPO = "ibm-nasa-geospatial/hls_burn_scars"
CABUAR_REPO = "DarthReca/california_burned_areas"
# Seulement les tuiles brutes : les scènes complètes pèsent ~100 Go et ne sont pas utiles ici.
CABUAR_FILES = ["raw/patched/512x512.hdf5", "raw/patched/chabud_test.h5", "metadata.parquet", "README.md"]
KAGGLE_SLUG = "abdelghaniaaba/wildfire-prediction-dataset"


def _hf(repo: str, filename: str, dest: Path) -> Path:
    print(f"-> {repo}/{filename}", flush=True)
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", local_dir=dest))


def download_hls() -> None:
    dest = RAW / "hls_burn_scars"
    archive = _hf(HLS_REPO, "hls_burn_scars.tar.gz", dest)
    _hf(HLS_REPO, "README.md", dest)
    if not any(dest.glob("**/*.tif")):
        print("   décompression...", flush=True)
        with tarfile.open(archive) as tar:
            tar.extractall(dest, filter="data")
    n = len(list(dest.glob("**/*_merged.tif")))
    print(f"   HLS Burn Scars : {n} scènes", flush=True)


def download_cabuar() -> None:
    dest = RAW / "cabuar"
    for f in CABUAR_FILES:
        _hf(CABUAR_REPO, f, dest)
    print("   CaBuAr : fichiers HDF5 prêts (inventaire : scripts/inventory.py)", flush=True)


def download_kaggle() -> None:
    has_env = os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
    if not (has_env or (Path.home() / ".kaggle" / "kaggle.json").exists()):
        print("   Kaggle : clé absente. Remplissez KAGGLE_USERNAME et KAGGLE_KEY dans le fichier .env\n"
              "   (kaggle.com > Settings > API > Create New Token).")
        return
    key = os.environ.get("KAGGLE_KEY", "")
    if key.startswith("KGAT_"):  # nouveau format de jeton Kaggle : lu via KAGGLE_API_TOKEN
        os.environ.setdefault("KAGGLE_API_TOKEN", key)
    dest = RAW / "kaggle_wildfire"
    dest.mkdir(parents=True, exist_ok=True)
    kaggle = shutil.which("kaggle") or str(Path(sys.executable).with_name("kaggle"))
    subprocess.run([kaggle, "datasets", "download", "-d", KAGGLE_SLUG, "-p", str(dest), "--unzip"], check=True)
    n = sum(1 for p in dest.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    print(f"   Kaggle Wildfire : {n} images")


SOURCES = {"hls": download_hls, "cabuar": download_cabuar, "kaggle": download_kaggle}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", choices=[*SOURCES, "all"])
    args = parser.parse_args()
    for name in SOURCES if "all" in args.sources else args.sources:
        SOURCES[name]()


if __name__ == "__main__":
    main()
