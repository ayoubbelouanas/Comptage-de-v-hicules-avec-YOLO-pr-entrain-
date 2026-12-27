"""Évaluer le comptage YOLO + ByteTrack et la baseline OpenCV sur la vérité terrain.

Responsable : personne 2. Exemple, depuis la racine du projet :

    python -B -m scripts.evaluate_counting --split test
    python -B -m scripts.evaluate_counting --split dev --include-draft --systems baseline

Pour chaque annotation retenue dans ``data/annotations/`` :

1. le pipeline de la personne 1 est lancé avec ``tracking=True`` et le
   ``LineCounter`` est branché sur ``on_frame`` ;
2. la baseline OpenCV traite la même vidéo avec la même ligne ;
3. les événements sont appariés à la vérité terrain et les métriques calculées.

Sorties dans ``results/evaluation/<horodatage>/`` (non versionné) :
``run.json`` (paramètres, versions, commit), ``events_<système>_<vidéo>.json``,
``summary.json`` et ``report.md``. Avec ``--mlflow``, les paramètres, les métriques
et le checkpoint YOLO évalué sont aussi enregistrés dans MLflow.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from hashlib import file_digest
from pathlib import Path

from monprojet.config import CLIPS_DIR, MODEL_PATH, PROJECT_ROOT, RESULTS_DIR, AppConfig
from monprojet.counter import CounterConfig, LineCounter, save_events
from monprojet.evaluation import (
    AcceptanceCriteria,
    compare_systems,
    evaluate_video,
    format_markdown_report,
    load_annotations,
    summarize,
)

ANNOTATIONS_DIR = PROJECT_ROOT / "data" / "annotations"


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version(), "platform": platform.platform()}
    for name in ("cv2", "numpy", "ultralytics", "torch"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", None)
        except ImportError:
            versions[name] = None
    return versions


def run_yolo(annotation, counter_config: CounterConfig, args) -> tuple:
    from monprojet.pipeline import process_video  # import tardif : YOLO uniquement si demandé

    counter = LineCounter(counter_config)
    config = AppConfig(
        video_path=CLIPS_DIR / annotation.video,
        max_frames=annotation.annotated_frames or args.max_frames,
        confidence_threshold=args.confidence,
        device=args.device,
        annotate=False,
    )
    summary = process_video(config, tracking=True, on_frame=counter)
    return counter.events, {"processing_fps": summary.processing_fps, "processed_frames": summary.processed_frames}


def run_baseline(annotation, counter_config: CounterConfig, args) -> tuple:
    from monprojet.baseline import count_video_baseline

    result = count_video_baseline(
        CLIPS_DIR / annotation.video,
        counter_config,
        max_frames=annotation.annotated_frames or args.max_frames,
    )
    data = result.to_dict()
    return result.summary.events, {"processing_fps": data["processing_fps"], "processed_frames": result.processed_frames}


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _log_evaluation(run_info, metrics, output: Path) -> None:
    import mlflow

    from scripts.log_yolo_model import EXPERIMENT, log_checkpoint, tracking_uri

    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(EXPERIMENT)
    arguments = run_info["arguments"]
    with mlflow.start_run(run_name=f"counting-{arguments['split']}") as run:
        mlflow.log_params({k: v for k, v in arguments.items() if v is not None})
        mlflow.set_tags({
            "git_commit": str(run_info["git_commit"]),
            "annotations": "draft" if "draft" in run_info["annotation_status"].values() else "validated",
            "clips_manifest_sha256": run_info["clips_manifest_sha256"],
        })
        mlflow.log_artifact(str(PROJECT_ROOT / "data/clips.dvc"), artifact_path="data")
        mlflow.log_artifacts(str(output))
        for system, values in metrics.items():
            model_id = log_checkpoint(MODEL_PATH) if system == "yolo" else None
            mlflow.log_metrics({f"{system}_{key}": value for key, value in values.items()}, model_id=model_id)
        (output / "mlflow_run_id.txt").write_text(run.info.run_id + "\n", encoding="utf-8")
        print(f"Run MLflow · {run.info.run_id}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS_DIR)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    parser.add_argument("--include-draft", action="store_true", help="Inclure les annotations non validées.")
    parser.add_argument("--systems", nargs="+", choices=("yolo", "baseline"), default=["yolo", "baseline"])
    parser.add_argument("--tolerance-frames", type=int, default=15)
    parser.add_argument("--hysteresis", type=float, default=4.0)
    parser.add_argument(
        "--repeat-policy", choices=("once_per_track", "once_per_direction"), default="once_per_track",
        help="once_per_direction compte aussi le retour d'un véhicule qui fait demi-tour.",
    )
    parser.add_argument("--max-gap-frames", type=int, default=30)
    parser.add_argument("--confidence", type=float, default=AppConfig().confidence_threshold)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metrics-file", type=Path, help="Fichier JSON pour dvc metrics show.")
    parser.add_argument("--mlflow", action="store_true", help="Enregistrer le run dans MLflow.")
    args = parser.parse_args()
    if args.mlflow:
        try:
            import mlflow  # noqa: F401
        except ImportError:
            parser.error("Installer requirements-mlops.txt pour utiliser --mlflow.")
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")

    annotations = load_annotations(args.annotations, split=args.split, validated_only=not args.include_draft)
    if not annotations:
        print(f"Aucune annotation '{args.split}' retenue dans {args.annotations}.", file=sys.stderr)
        return 1

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output = args.output or RESULTS_DIR / "evaluation" / f"{args.split}-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    run_info = {
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "versions": _versions(),
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "videos": [a.video for a in annotations],
        "clips_manifest_sha256": _digest(PROJECT_ROOT / "data/clips.dvc"),
        "clip_sha256": {a.video: _digest(CLIPS_DIR / a.video) for a in annotations},
        "annotation_status": {a.video: a.status for a in annotations},
    }
    (output / "run.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")

    runners = {"yolo": run_yolo, "baseline": run_baseline}
    criteria = AcceptanceCriteria()
    summaries = []
    for system in args.systems:
        evaluations = []
        for annotation in annotations:
            counter_config = CounterConfig(
                line=annotation.line, hysteresis_px=args.hysteresis, max_gap_frames=args.max_gap_frames,
                repeat_policy=args.repeat_policy,
            )
            print(f"[{system}] {annotation.video} …", flush=True)
            events, extra = runners[system](annotation, counter_config, args)
            save_events(events, output / f"events_{system}_{Path(annotation.video).stem}.json")
            evaluation = evaluate_video(
                annotation, events, system=system, tolerance_frames=args.tolerance_frames,
                extra={**extra, "counter": counter_config.to_dict()},
            )
            evaluations.append(evaluation)
            t = evaluation.total
            print(f"    réel={t.actual} compté={t.predicted} erreur={t.relative_error}", flush=True)
        summaries.append(summarize(evaluations, system=system, criteria=criteria))

    comparison = None
    by_name = {s.system: s for s in summaries}
    if {"yolo", "baseline"} <= by_name.keys():
        comparison = compare_systems(by_name["yolo"], by_name["baseline"])
    payload = {"summaries": [s.to_dict() for s in summaries], "comparison": comparison}
    (output / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    report = format_markdown_report(summaries, comparison=comparison, title=f"Évaluation du comptage · {args.split}")
    (output / "report.md").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"Résultats : {output}")

    metrics = {
        item["system"]: {k: v for k, v in item.items() if type(v) in (int, float)}
        for item in payload["summaries"]
    }
    if args.metrics_file:
        args.metrics_file.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if args.mlflow:
        _log_evaluation(run_info, metrics, output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
