"""Téléchargement des deux sources du projet dans data/raw/.

    python scripts/download_data.py cems      # modèle A : Wildfires-CEMS, Europe, Sentinel-2 (18,4 Go en flux)
    python scripts/download_data.py photos    # modèle B : Fire Segmentation, photos de feu + masques (0,1 Go)
    python scripts/download_data.py all

Puis, pour le modèle A : python scripts/download_cems_pre.py (image avant feu de chaque image CEMS).
Les téléchargements reprennent là où ils se sont arrêtés si on relance la commande.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

from firetrace import load_config

RAW = Path(load_config()["paths"]["raw"])

CEMS_REPO = "links-ads/wildfires-cems"
PHOTOS_REPO = "sreeharivp23/fire-segmentation-dataset"
# On ne garde que l'image, la délimitation, la sévérité, le masque nuages et les métadonnées.
CEMS_KEEP = ("_S2L2A.tif", "_S2L2A.json", "_DEL.tif", "_GRA.tif", "_CM.tif")


def _hf(repo: str, filename: str, dest: Path) -> Path:
    print(f"-> {repo}/{filename}", flush=True)
    return Path(hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", local_dir=dest))


def download_cems() -> None:
    """Archives découpées (tar > gzip > split) : on les lit en flux, sans les stocker sur le disque."""
    from huggingface_hub import HfApi, hf_hub_url

    dest = RAW / "wildfires_cems"
    dest.mkdir(parents=True, exist_ok=True)
    files = HfApi().list_repo_files(CEMS_REPO, repo_type="dataset")
    for split in ("train", "val", "test"):
        done = dest / f".{split}.done"
        if done.exists():
            print(f"   {split} : déjà extrait", flush=True)
            continue
        parts = sorted(f for f in files if f.startswith(f"data/{split}/") and ".part" in f)
        print(f"-> {CEMS_REPO} {split} ({len(parts)} morceaux)", flush=True)
        out = dest / split
        out.mkdir(exist_ok=True)
        tar = subprocess.Popen(["tar", "-xzf", "-", "-C", str(out), *[f"--include=*{k}" for k in CEMS_KEEP]],
                               stdin=subprocess.PIPE)
        for part in parts:
            print(f"   {part}", flush=True)
            subprocess.run(["curl", "-sSfL", "--retry", "5", hf_hub_url(CEMS_REPO, part, repo_type="dataset")],
                                  stdout=tar.stdin, check=True)
        tar.stdin.close()
        if tar.wait() != 0:
            sys.exit(f"   échec de l'extraction de {split}")
        done.touch()
    _hf(CEMS_REPO, "README.md", dest)
    n = len(list(dest.glob("**/*_S2L2A.tif")))
    print(f"   Wildfires-CEMS : {n} images Sentinel-2", flush=True)


def download_photos() -> None:
    dest = RAW / "fire_photos"
    print(f"-> {PHOTOS_REPO}", flush=True)
    snapshot_download(PHOTOS_REPO, repo_type="dataset", local_dir=dest, max_workers=16)
    n = sum(1 for p in (dest / "images").rglob("*") if p.is_file())
    print(f"   Fire Segmentation : {n} photos", flush=True)


SOURCES = {"cems": download_cems, "photos": download_photos}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sources", nargs="+", choices=[*SOURCES, "all"])
    args = parser.parse_args()
    for name in SOURCES if "all" in args.sources else args.sources:
        SOURCES[name]()


if __name__ == "__main__":
    main()
