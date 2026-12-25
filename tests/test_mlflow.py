"""Test SQLite local avec des octets factices, sans charger un modèle."""

import json
from pathlib import Path

import pytest


def test_checkpoint_and_evaluation(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from scripts import evaluate_counting as evaluation
    from scripts.log_yolo_model import EXPERIMENT, sha256_file

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    store = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", store)
    weights = tmp_path / "test.pt"
    weights.write_bytes(b"test checkpoint")
    monkeypatch.setattr(evaluation, "MODEL_PATH", weights)
    reports = tmp_path / "reports"
    reports.mkdir()
    (reports / "report.md").write_text("test")
    info = {
        "arguments": {"split": "dev"},
        "git_commit": "test",
        "clips_manifest_sha256": "test",
        "annotation_status": {"clip": "draft"},
    }
    mlflow.MlflowClient(tracking_uri=store).create_experiment(
        EXPERIMENT, artifact_location=(tmp_path / "artifacts").as_uri()
    )
    previous_uri = mlflow.get_tracking_uri()
    try:
        evaluation._log_evaluation(info, {"yolo": {"f1": 0.75}, "baseline": {"f1": 0.5}}, reports)
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name(EXPERIMENT)
        run, = client.search_runs([experiment.experiment_id])
        assert run.data.tags["annotations"] == "draft"
        assert run.data.params["checkpoint_sha256"] == sha256_file(weights)
        assert run.data.metrics["yolo_f1"] == 0.75
        assert run.data.metrics["baseline_f1"] == 0.5
        model = client.get_logged_model(run.data.tags["checkpoint_model_id"])
        assert model.source_run_id == run.info.run_id
        assert model.status.value == "READY"
        path = Path(mlflow.artifacts.download_artifacts(artifact_uri=model.artifact_location))
        assert (path / weights.name).read_bytes() == weights.read_bytes()
        assert json.loads((path / "tracker.json").read_text())["tracker_type"] == "bytetrack"
        assert (path / "requirements.txt").is_file()
    finally:
        mlflow.set_tracking_uri(previous_uri)
