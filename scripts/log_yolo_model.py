"""Log the repository's existing Ultralytics YOLO checkpoint to MLflow."""

from __future__ import annotations

import argparse
import hashlib
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = PROJECT_ROOT / "yolo" / "yolo26n.pt"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enregistre les poids YOLO du dépôt comme artefact MLflow."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Chemin du checkpoint .pt (défaut : {DEFAULT_WEIGHTS}).",
    )
    parser.add_argument(
        "--experiment",
        default="vehicle-counting-yolo",
        help="Nom de l'expérience MLflow.",
    )
    parser.add_argument(
        "--run-name",
        default="yolo26n-pretrained",
        help="Nom du run MLflow.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv(
            "MLFLOW_TRACKING_URI",
            f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}",
        ),
        help="URI du serveur MLflow (par défaut : base SQLite locale mlflow.db).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        raise SystemExit(f"Checkpoint introuvable : {weights}")
    if weights.suffix.lower() != ".pt":
        raise SystemExit(f"Le checkpoint doit être un fichier .pt : {weights}")

    checksum = sha256_file(weights)
    ultralytics_version = package_version("ultralytics")
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.set_tags(
            {
                "model.family": "Ultralytics YOLO",
                "model.variant": weights.stem,
                "model.task": "object-detection",
                "model.pretrained": "true",
                "model.fine_tuned": "false",
                "model.source": "checkpoint already present in the project",
            }
        )
        mlflow.log_params(
            {
                "checkpoint_filename": weights.name,
                "checkpoint_format": "Ultralytics .pt",
                "checkpoint_sha256": checksum,
                "ultralytics_version": ultralytics_version,
            }
        )
        mlflow.log_artifact(str(weights), artifact_path="weights")
        mlflow.log_text(
            "\n".join(
                [
                    "# Modèle YOLO pré-entraîné",
                    "",
                    f"- Variante : `{weights.stem}`",
                    "- Tâche : détection d'objets",
                    "- Format : checkpoint Ultralytics `.pt`",
                    "- Fine-tuning : non",
                    f"- Fichier source : `{weights}`",
                    f"- SHA-256 : `{checksum}`",
                    f"- Version Ultralytics à l'enregistrement : `{ultralytics_version}`",
                    "",
                    "Ce run archive les poids existants comme artefact MLflow. "
                    "Il ne représente pas un entraînement ni une évaluation du modèle.",
                ]
            ),
            artifact_file="model_card.md",
        )

    artifact_uri = f"runs:/{run.info.run_id}/weights/{weights.name}"
    print(f"Run MLflow : {run.info.run_id}")
    print(f"URI des poids : {artifact_uri}")
    print(f"Tracking URI : {args.tracking_uri}")


if __name__ == "__main__":
    main()
