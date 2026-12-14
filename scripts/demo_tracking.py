"""Observer les pistes ByteTrack d'un extrait local, sans comptage de passages."""

import argparse
import os
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter

from monprojet.config import AppConfig
from monprojet.contracts import FrameResult, PipelineError, VideoMetadata
from monprojet.pipeline import VideoProgress, process_video


@dataclass
class TrackingStats:
    """Statistiques par session, sans conserver les images ni les trajectoires."""

    detections: int = 0
    lengths: Counter[int] = field(default_factory=Counter)
    last_seen: dict[int, tuple[int, int]] = field(default_factory=dict)
    gaps: int = 0
    missing_frames: int = 0
    class_changes: int = 0

    def observe(self, result: FrameResult) -> None:
        self.detections += len(result.detections)
        for vehicle in result.tracked_vehicles:
            key = vehicle.track_id
            if key in self.last_seen:
                previous, label = self.last_seen[key]
                missing = result.frame_index - previous - 1
                if missing > 0:
                    self.gaps += 1
                    self.missing_frames += missing
                if label != vehicle.class_id:
                    self.class_changes += 1
            self.last_seen[key] = (result.frame_index, vehicle.class_id)
            self.lengths[key] += 1


def main() -> None:
    defaults = AppConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Vidéo MP4 locale.")
    parser.add_argument("--confidence", type=float, default=defaults.confidence_threshold)
    parser.add_argument("--max-frames", type=int, default=60, help="Limite de l’extrait (défaut 60).")
    parser.add_argument("--output", type=Path, help="Nouveau MP4 sous results/ (facultatif).")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default=defaults.device)
    parser.add_argument("--image-size", type=int, default=defaults.image_size)
    parser.add_argument("--no-annotate", action="store_true", help="Conserver la vidéo sans dessin.")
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

    stats = TrackingStats()

    def show_source(meta: VideoMetadata) -> None:
        print(f"Vidéo : {config.video_path}")
        print(f"Source : {meta.width} x {meta.height}, {meta.fps:.6f} images/s")
        print(f"Nombre estimé d’images : {meta.frame_count or 'inconnu'}")
        print(f"YOLO26n : {config.device}, taille {config.image_size}, conf {config.confidence_threshold}, "
              f"IoU {config.iou_threshold}, classes {config.vehicle_classes}, max_det {config.max_detections}")
        print("ByteTrack :", asdict(config.tracker))

    def show_timing(progress: VideoProgress) -> None:
        if progress.stop_reason:
            print(f"Images traitées : {progress.processed_frames} ({progress.stop_reason})")
            print(f"Chargement YOLO : {progress.load_seconds:.3f} s")
            print(f"Détection : {progress.detection_seconds:.3f} s")
            print(f"Suivi : {progress.tracking_seconds:.4f} s")

    start = perf_counter()
    try:
        summary = process_video(
            config, tracking=True, on_start=show_source,
            on_frame=stats.observe, on_progress=show_timing,
        )
    except PipelineError as exc:
        position = "" if exc.frame_index is None else f", image {exc.frame_index}"
        parser.exit(1, f"Erreur ({exc.stage}{position}) : {exc.message}\n")
    print(f"Total : {perf_counter() - start:.3f} s, hors chargement : {summary.elapsed_seconds:.3f} s")
    if summary.processing_fps is not None:
        print(f"Cadence de traitement : {summary.processing_fps:.2f} images/s")
    print(f"Observations YOLO : {stats.detections}")
    print(f"Observations de pistes : {stats.lengths.total()}")
    print(f"Identifiants distincts : {len(stats.lengths)}")
    print("Images observées par ID :", dict(sorted(stats.lengths.items())))
    print(f"Interruptions suivies d’un retour : {stats.gaps} ({stats.missing_frames} images absentes)")
    print(f"Changements de catégorie sur un même ID : {stats.class_changes}")
    print("Les identifiants distincts ne constituent pas un comptage fiable des véhicules.")
    print(f"Sortie : {summary.output_path or 'aucune vidéo générée'}")


if __name__ == "__main__":
    main()
