"""Exemple de consommateurs synchrones sans compteur ni interface graphique."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

from monprojet.config import AppConfig
from monprojet.contracts import FrameResult, PipelineError, TrackedVehicle, VideoSummary
from monprojet.detector import Frame
from monprojet.pipeline import VideoProgress, process_video


def consume(vehicle: TrackedVehicle) -> None:
    # Inclut track_id, class_id, class_name, confidence, bbox, reference_point,
    # frame_index et timestamp_seconds.
    print(vehicle.to_dict())


def demonstrate(config: AppConfig) -> VideoSummary:
    def on_frame(result: FrameResult) -> None:
        if result.frame_index < 3:
            print(f"Image {result.frame_index}, observations brutes {len(result.detections)}")
            for vehicle in result.tracked_vehicles[:2]:
                consume(vehicle)

    def on_preview(index: int, bgr: Frame) -> None:
        if index == 0:
            print("Premier aperçu BGR", bgr.shape)

    def on_progress(progress: VideoProgress) -> None:
        if progress.stop_reason or progress.processed_frames % 25 == 0:
            print(progress.processed_frames, progress.percentage, progress.stop_reason)

    return process_video(config, tracking=True, on_frame=on_frame,
                         on_preview=on_preview, on_progress=on_progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/vision_cpu.toml"))
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--max-frames", type=int, default=30)
    parser.add_argument("--output", type=Path, help="Nouveau MP4 facultatif sous results/.")
    args = parser.parse_args()
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    try:
        settings = replace(AppConfig.from_toml(args.config), video_path=args.video,
                           max_frames=args.max_frames, output_path=args.output)
        print(demonstrate(settings).to_dict())
    except (ValueError, TypeError, OSError, PipelineError) as exc:
        parser.exit(1, f"{exc}\n")
