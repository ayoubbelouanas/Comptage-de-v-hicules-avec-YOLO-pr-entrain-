"""Démonstration locale de la détection sur les images successives d'un MP4."""

import argparse
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

from monprojet.config import VEHICLE_CLASSES, AppConfig
from monprojet.contracts import FrameResult, PipelineError, VideoMetadata
from monprojet.detector import VehicleDetector
from monprojet.pipeline import VideoProgress, process_video


def main() -> None:
    defaults = AppConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Vidéo MP4 locale.")
    parser.add_argument("--confidence", type=float, default=defaults.confidence_threshold)
    parser.add_argument("--max-frames", type=int, help="Nombre maximal d’images à traiter.")
    parser.add_argument("--output", type=Path, help="Nouveau MP4 sous results/ (facultatif).")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default=defaults.device)
    parser.add_argument("--image-size", type=int, default=defaults.image_size)
    parser.add_argument("--no-annotate", action="store_true", help="Conserver les images sans dessin.")
    args = parser.parse_args()
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    try:
        config = AppConfig(
            video_path=args.video, max_frames=args.max_frames, output_path=args.output,
            confidence_threshold=args.confidence, device=args.device,
            image_size=args.image_size, annotate=not args.no_annotate,
        )
    except ValueError as exc:
        parser.error(str(exc))

    detector = VehicleDetector(config)
    counts: Counter[str] = Counter()

    def show_metadata(meta: VideoMetadata) -> None:
        print(f"Vidéo : {config.video_path}")
        print(f"Source : {meta.width} x {meta.height} px, {meta.fps:.6f} images/s")
        print(f"Nombre estimé d’images : {meta.frame_count or 'inconnu'}")

    def collect(result: FrameResult) -> None:
        counts.update(item.class_name for item in result.detections)

    def report(progress: VideoProgress) -> None:
        if progress.stop_reason:
            reason = "limite atteinte" if progress.stop_reason == "max_frames" else "fin du flux"
            print(f"Progression : 100 % ({reason}), {progress.processed_frames} images traitées.")
            print(f"Chargement du modèle : {progress.load_seconds:.3f} s")
            print(f"Détection et conversion cumulées : {progress.detection_seconds:.3f} s")
            return
        if progress.frame_index == 0:
            print(f"Périphérique : {config.device}, mode end-to-end : {detector.end_to_end}")
        if progress.frame_index == 0 or progress.processed_frames % 5 == 0:
            label = f"{progress.processed_frames} images"
            if progress.percentage is not None:
                label = f"{progress.processed_frames}/{progress.total_frames} ({progress.percentage:.1f} %)"
            print(f"Progression : {label}, {progress.elapsed_seconds:.3f} s hors chargement")

    started = perf_counter()
    try:
        summary = process_video(
            config, detector=detector, on_start=show_metadata, on_frame=collect, on_progress=report,
        )
    except PipelineError as exc:
        position = "" if exc.frame_index is None else f", image {exc.frame_index}"
        parser.exit(1, f"Erreur ({exc.stage}{position}) : {exc.message}\n")
    total = perf_counter() - started
    print(f"Temps total : {total:.3f} s, traitement hors chargement : {summary.elapsed_seconds:.3f} s")
    if summary.processing_fps is not None:
        print(f"Cadence de traitement : {summary.processing_fps:.2f} images/s")
    print("Les détections cumulées ne représentent pas des véhicules uniques.")
    for name in VEHICLE_CLASSES.values():
        print(f"  {name} : {counts[name]}")
    print(f"Sortie : {summary.output_path or 'aucune vidéo générée'}")


if __name__ == "__main__":
    main()
