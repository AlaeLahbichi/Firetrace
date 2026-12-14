# 🔥 Firetrace

**Détecter, séparer, classer et mesurer plusieurs zones de feu dans une même image satellite.**

Firetrace segmente les zones brûlées sur des images Sentinel-2, isole chaque zone, lui attribue une sévérité
(faible / modérée / forte, via le dNBR) et calcule sa surface en hectares avec un intervalle de confiance.

Un second modèle, séparé, segmente les **flammes** sur des photos prises au sol (téléphone, feu en cours).

*Sujet 18 : Image Segmentation & Object Area Measurement.*

**Auteurs :** Alae Lahbichi, Haythame Benladoul

- Problématique et objectifs chiffrés : [docs/problematique.md](docs/problematique.md)
- Pipeline détaillé : `Sujet18_Segmentation_Mesure_Surface_Pipeline_Complet.pdf`
- Phases et étapes : `Sujet18_Phases_et_Etapes_du_Projet.pdf`

## Installation

```bash
# 1. uv (gestionnaire d'environnement rapide) : https://docs.astral.sh/uv/
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Environnement Python 3.11 + dépendances + paquet du projet en mode éditable
uv venv --python 3.11 .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
uv pip install -r requirements.txt -e .

# 3. Vérification
python scripts/check_env.py
pytest
python scripts/smoke_mlflow.py
mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db   # http://127.0.0.1:5000
```

Versions exactes testées (macOS M3, 13/12/2026) : `uv pip install -r requirements.lock -e .`

Sans uv : `python3.11 -m venv .venv && pip install -r requirements.txt -e .`

## Données (phase 1) : une source par modèle

```bash
python scripts/download_data.py cems photos   # A : Wildfires-CEMS (18,4 Go en flux) ; B : photos de feu (0,1 Go)
python scripts/download_cems_pre.py           # A : image Sentinel-2 avant feu de chaque image CEMS (~1 h)
python scripts/download_demo.py               # scènes Sentinel-2 Gironde 2022 (démonstration)
python scripts/inventory.py                   # compte et vérifie les données
```

Fiches des sources : [docs/datasets.md](docs/datasets.md).

## Contrôle qualité (phase 2)

```bash
python scripts/eda.py                         # modèle A : statistiques, figures, images écartées (~10 min)
python scripts/eda_photos.py                  # modèle B : doublons, masques, figures (~10 s)
```

Résultats et décisions : [docs/rapport_qualite.md](docs/rapport_qualite.md) ; notebook : `notebooks/01_exploration.ipynb` (noyau « Python (firetrace) »).

## Arborescence

```
configs/          paramètres (base.yaml) : bandes, tuiles, objectifs chiffrés
data/raw/         données téléchargées, jamais modifiées        (hors Git)
data/interim/     données prétraitées intermédiaires            (hors Git)
data/processed/   tuiles prêtes pour l'entraînement             (hors Git)
data/reference/   périmètres officiels (EFFIS)                  (hors Git)
src/firetrace/    code du projet (importable : `from firetrace import ...`)
scripts/          scripts lancés en ligne de commande
notebooks/        exploration (01_exploration.ipynb, ...)
outputs/          figures, modèles, rapports                    (hors Git)
docs/             documentation du projet
tests/            tests pytest
```

## Règles de travail

1. Ni données ni poids de modèle dans Git (voir `.gitignore`).
2. Une branche par phase (`phase1-acquisition`, `phase3-pretraitement`...), fusionnée dans `main` quand la phase est terminée.
3. Tout paramètre va dans `configs/`, pas en dur dans le code.
4. Chaque entraînement est enregistré dans MLflow (paramètres, métriques, commit).
5. Graine fixe (`seed: 42`) ; le découpage train/val/test se fait **par incendie** (activation CEMS) et, pour les photos, par groupe de photos quasi identiques.
