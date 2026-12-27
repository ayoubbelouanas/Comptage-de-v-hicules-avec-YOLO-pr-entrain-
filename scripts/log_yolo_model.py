"""Log the repository's existing Ultralytics YOLO checkpoint to MLflow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from monprojet.config import MODEL_PATH, PROJECT_ROOT, TrackerConfig

EXPERIMENT = "vehicle-counting-yolo"


def tracking_uri() -> str:
    return os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")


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
        default=MODEL_PATH,
        help=f"Chemin du checkpoint .pt (défaut : {MODEL_PATH}).",
    )
    parser.add_argument(
        "--experiment",
        default=EXPERIMENT,
        help="Nom de l'expérience MLflow.",
    )
    parser.add_argument(
        "--run-name",
        default="yolo26n-pretrained",
        help="Nom du run MLflow.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=tracking_uri(),
        help="URI du serveur MLflow (par défaut : base SQLite locale mlflow.db).",
    )
    return parser.parse_args()


def log_checkpoint(weights: Path) -> str:
    """Archive un checkpoint natif sans le désérialiser, dans le run actif."""
    params = {
        "checkpoint_filename": weights.name,
        "checkpoint_format": "Ultralytics .pt",
        "checkpoint_sha256": sha256_file(weights),
        "ultralytics_version": package_version("ultralytics"),
    }
    tags = {
        "model.family": "Ultralytics YOLO",
        "model.variant": weights.stem,
        "model.task": "object-detection",
        "model.pretrained": "true",
        "model.fine_tuned": "false",
    }
    mlflow.set_tags(tags)
    mlflow.log_params(params)
    model = mlflow.initialize_logged_model(
        name=weights.stem, model_type="ultralytics", params=params, tags=tags,
    )
    try:
        with TemporaryDirectory() as directory:
            bundle = Path(directory)
            shutil.copyfile(weights, bundle / weights.name)
            if sha256_file(bundle / weights.name) != params["checkpoint_sha256"]:
                raise ValueError("Le checkpoint a changé pendant la copie.")
            shutil.copyfile(PROJECT_ROOT / "requirements.txt", bundle / "requirements.txt")
            (bundle / "tracker.json").write_text(json.dumps(asdict(TrackerConfig()), indent=2))
            mlflow.MlflowClient().log_model_artifacts(model.model_id, directory)
    except Exception:
        mlflow.finalize_logged_model(model.model_id, "FAILED")
        raise
    mlflow.finalize_logged_model(model.model_id, "READY")
    mlflow.set_tag("checkpoint_model_id", model.model_id)
    return model.model_id


def main() -> None:
    args = parse_args()
    weights = args.weights.expanduser().resolve()
    if not weights.is_file():
        raise SystemExit(f"Checkpoint introuvable : {weights}")
    if weights.suffix.lower() != ".pt":
        raise SystemExit(f"Le checkpoint doit être un fichier .pt : {weights}")

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    with mlflow.start_run(run_name=args.run_name) as run:
        model_id = log_checkpoint(weights)
        # Conserver aussi l'ancienne URI runs:/.../weights du script d'archivage.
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
                    f"- Fichier source : `{weights.name}`",
                    f"- SHA-256 : `{sha256_file(weights)}`",
                    f"- Version Ultralytics à l'enregistrement : `{package_version('ultralytics')}`",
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
    print(f"Modèle MLflow : models:/{model_id}")


if __name__ == "__main__":
    main()
