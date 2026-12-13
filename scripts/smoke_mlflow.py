"""Étape 0.6 : enregistre un premier run MLflow de test.

    python scripts/smoke_mlflow.py
    mlflow ui --backend-store-uri sqlite:///outputs/mlflow.db   # puis http://127.0.0.1:5000
"""

import mlflow

from firetrace import load_config


def main() -> None:
    cfg = load_config()
    mlflow.set_tracking_uri(f"sqlite:///{cfg['paths']['mlflow_db']}")
    mlflow.set_experiment("phase0-smoke")
    with mlflow.start_run(run_name="test-environnement"):
        mlflow.log_params({"seed": cfg["seed"], "tile_size": cfg["data"]["tile_size"]})
        for step, loss in enumerate([1.0, 0.7, 0.5, 0.42]):
            mlflow.log_metric("loss_factice", loss, step=step)
        mlflow.set_tag("phase", "0")
    print(f"Run enregistré dans {cfg['paths']['mlflow_db']}")


if __name__ == "__main__":
    main()
