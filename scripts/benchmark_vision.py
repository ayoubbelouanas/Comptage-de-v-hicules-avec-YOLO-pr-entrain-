"""Comparer des passages CPU indépendants, sans enregistrer les images."""

import argparse
import csv
import json
import os
import platform
import sys
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import datetime
from importlib.metadata import version
from itertools import chain, islice, product
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import TextIO

import numpy as np
import psutil

from monprojet.config import RESULTS_DIR, AppConfig, TrackerConfig, validate_integer
from monprojet.contracts import FrameResult, PipelineError
from monprojet.detector import VehicleDetector, annotate_tracks
from monprojet.pipeline import open_video
from monprojet.tracker import VehicleTracker
from scripts.demo_tracking import TrackingStats


def buffer_frames(fps: float, seconds: float) -> int:
    """Convertir une durée nominale en images, avec un minimum d'une image."""
    if not all(isfinite(x) and x > 0 for x in (fps, seconds)):
        raise ValueError("Durée et cadence positives et finies requises.")
    return max(1, round(fps * seconds))


def track_metrics(stats: TrackingStats) -> dict:
    lengths = stats.lengths.values()
    return dict(yolo=stats.detections, tracked=stats.lengths.total(), ids=len(lengths),
                shortest=min(lengths, default=0), median=median(lengths) if lengths else 0,
                longest=max(lengths, default=0), short=sum(n <= 3 for n in lengths),
                gaps=stats.gaps, missing=stats.missing_frames, changes=stats.class_changes)


def trace_row(stream: TextIO, result: FrameResult, live: list[int]) -> None:
    # Les valeurs float restent réutilisables telles quelles pour une relecture exacte.
    row = dict(index=result.frame_index, live=live,
               detections=[[d.class_id, d.confidence, *d.bbox] for d in result.detections],
               tracks=[[t.track_id, t.class_id, t.confidence, *t.bbox]
                       for t in result.tracked_vehicles])
    stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def measure(config: AppConfig, detector: VehicleDetector, *, start: int = 0, warmup: int = 3,
            seconds: float | None = None, trace: TextIO | None = None,
            threads: int | None = None) -> dict:
    """Mesurer la boucle des composants de production avec des index locaux à l'extrait."""
    validate_integer("start", start, minimum=0)
    validate_integer("warmup", warmup)
    if not config.video_path or config.device != "cpu" or config.output_path is not None:
        raise ValueError("Une entrée vidéo CPU sans sortie MP4 est requise.")
    if replace(config, video_path=None, max_frames=None, annotate=False,
               tracker=TrackerConfig()) != detector.config:
        raise ValueError("Paramètres du détecteur incompatibles avec l'essai.")

    import torch

    stats = TrackingStats()
    classes = Counter()
    small = weak = 0
    latencies = []
    snapshots = []
    peaks = Counter()
    process = psutil.Process()
    shapes = Counter()
    preprocess = postprocess = detection = tracking = drawing = 0.0
    begin = perf_counter()
    detector.load()
    loaded = perf_counter()
    with open_video(config.video_path) as (meta, frames):
        first = next(islice(frames, start, None), None)
        if first is None:
            raise ValueError("Début d'extrait hors vidéo.")
        tracker_config = config.tracker
        if seconds is not None:
            tracker_config = replace(tracker_config, track_buffer=buffer_frames(meta.fps, seconds))
        # Une session jetable chauffe aussi les imports et les associations du tracker.
        scratch = VehicleTracker(tracker_config, meta.fps, width=meta.width, height=meta.height)
        ready = perf_counter()
        for i in range(warmup):
            scratch.update(detector.detect(first), i, i / meta.fps)
            if i == 0 and threads is not None:
                # select_device réinitialise le parallélisme au premier predict().
                torch.set_num_threads(threads)
        del scratch
        # Sonde locale à la version épinglée, retirée même si le traitement échoue.
        predictor = detector._model.predictor
        warmed = perf_counter()
        tracker = VehicleTracker(tracker_config, meta.fps, width=meta.width, height=meta.height)
        backend = tracker._backend

        def sample(n: int) -> None:
            snapshots.append(dict(frame=n, rss_mib=process.memory_info().rss / 2**20,
                                  active=len(backend.tracked_stracks),
                                  lost=len(backend.lost_stracks),
                                  removed=len(backend.removed_stracks)))

        sample(0)
        sequence = chain((first,), frames)
        del first

        def record_input(module, args) -> None:
            shapes[tuple(args[0].shape)] += 1

        hook = predictor.model.register_forward_pre_hook(record_input)
        try:
            clock = perf_counter()
            for index, frame in enumerate(islice(sequence, config.max_frames)):
                t = perf_counter()
                observations = detector.detect(frame)
                middle = perf_counter()
                if shapes.total() != index + 1:
                    raise ValueError(f"Nombre d'inférences incohérent à l'image {index}.")
                track_start = perf_counter()
                tracks = tracker.update(observations, index, index / meta.fps)
                end = perf_counter()
                result = FrameResult(index, index / meta.fps, observations, tracks)
                detection += middle - t
                tracking += end - track_start
                if config.annotate:
                    t = perf_counter()
                    annotate_tracks(frame, tracks)
                    drawing += perf_counter() - t
                speed = predictor.results[0].speed
                preprocess += speed["preprocess"]
                latencies.append(speed["inference"])
                postprocess += speed["postprocess"]
                stats.observe(result)
                classes.update(d.class_name for d in observations)
                small += sum((x2 - x1) * (y2 - y1) < 32**2
                             for x1, y1, x2, y2 in (d.bbox for d in observations))
                weak += sum(v.confidence < tracker_config.track_high_thresh for v in tracks)
                active, lost = backend.tracked_stracks, backend.lost_stracks
                for name, pool in (("active", active), ("lost", lost),
                                   ("removed", backend.removed_stracks)):
                    peaks[name] = max(peaks[name], len(pool))
                if trace is not None:
                    trace_row(trace, result, [s.track_id for s in active + lost])
                if (index + 1) % 50 == 0:
                    sample(index + 1)
                del frame, result, observations, tracks
        finally:
            hook.remove()
    elapsed = perf_counter() - clock
    n = len(latencies)
    if not n:
        raise ValueError("Aucune inférence mesurée.")
    if snapshots[-1]["frame"] != n:
        sample(n)
    reason = "max_frames" if n == config.max_frames else "end_of_stream"
    return dict(video=config.video_path.name, path=str(config.video_path), start=start, frames=n, stop=reason,
                forward_calls=shapes.total(),
                reported=meta.frame_count, fps=meta.fps, width=meta.width, height=meta.height,
                image_size=config.image_size, tensor_shapes=sorted(shapes), threads=torch.get_num_threads(),
                confidence=config.confidence_threshold, annotate=config.annotate,
                buffer_seconds=seconds, **asdict(tracker_config), warmup_frames=warmup,
                load_s=loaded - begin, setup_s=(ready - loaded) + (clock - warmed),
                warmup_s=warmed - ready, total_s=perf_counter() - begin,
                elapsed_s=elapsed, processing_fps=n / elapsed,
                detection_s=detection, inference_s=sum(latencies)/1000, tracking_s=tracking,
                annotation_s=drawing, preprocess_s=preprocess/1000, postprocess_s=postprocess/1000,
                mean_ms=float(np.mean(latencies)), p50_ms=float(np.median(latencies)),
                p95_ms=float(np.percentile(latencies, 95)), classes=dict(classes), small=small,
                weak=weak, **track_metrics(stats), peaks=dict(peaks), samples=snapshots)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--name", default=datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    parser.add_argument("--start", type=int, default=0)
    limit = parser.add_mutually_exclusive_group()
    limit.add_argument("--max-frames", type=int, default=150)
    limit.add_argument("--full", action="store_true")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument("--trace", action="store_true", help="Exporter les observations en JSONL.")
    parser.add_argument("--image-size", type=int, nargs="+", default=[640])
    parser.add_argument("--confidence", type=float, nargs="+", default=[0.25])
    parser.add_argument("--fuse-score", choices=["true", "false"], nargs="+", default=["true"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--track-buffer", type=int, default=30)
    group.add_argument("--buffer-seconds", type=float)
    for key in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh"):
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=getattr(TrackerConfig(), key))
    args = parser.parse_args(argv)
    if not args.name or not all(c.isalnum() or c in "_-" for c in args.name):
        parser.error("Nom de dossier simple requis.")
    return args


def run(args: argparse.Namespace) -> Path:
    """Exécuter la grille CPU et renvoyer le nouveau dossier de résultats."""
    for field in ("repeats", "warmup", "max_frames"):
        validate_integer(field, getattr(args, field))
    validate_integer("start", args.start, minimum=0)
    if args.buffer_seconds is not None:
        buffer_frames(1, args.buffer_seconds)
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    if args.threads is not None:
        validate_integer("threads", args.threads)
    folder = RESULTS_DIR / "benchmarks" / args.name
    if not folder.resolve().is_relative_to(RESULTS_DIR.resolve()):
        raise ValueError("Destination hors de results/.")
    folder.mkdir(parents=True, exist_ok=False)
    info = dict(python=sys.version, system=platform.platform(), cpu=platform.processor(),
                arguments=vars(args) | {"videos": [str(v) for v in args.videos]},
                requested_threads=args.threads, logical=os.cpu_count(),
                ram_gib=psutil.virtual_memory().total/2**30,
                packages={p: version(p) for p in ("ultralytics", "torch", "opencv-python",
                                                   "numpy", "lap", "psutil")})
    (folder / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    tracker = TrackerConfig(track_buffer=args.track_buffer, match_thresh=args.match_thresh,
                            track_high_thresh=args.track_high_thresh, track_low_thresh=args.track_low_thresh,
                            new_track_thresh=args.new_track_thresh)
    writer = None
    with (folder / "summary.csv").open("x", newline="", encoding="utf8") as csv_file:
        number = 0
        for size, confidence in product(args.image_size, args.confidence):
            base = AppConfig(image_size=size, confidence_threshold=confidence, annotate=False)
            detector = VehicleDetector(base)
            for video, fuse, repeat in product(args.videos, args.fuse_score, range(1, args.repeats + 1)):
                number += 1
                config = replace(base, video_path=video, annotate=args.annotate,
                                 max_frames=None if args.full else args.max_frames,
                                 tracker=replace(tracker, fuse_score=fuse == "true"))
                config.validate_resources()
                path = folder / f"trial-{number:03d}.json"
                stream = path.with_suffix(".jsonl").open("x", encoding="utf8") if args.trace else nullcontext()
                with stream as trace:
                    row = measure(config, detector, start=args.start, warmup=args.warmup,
                                  seconds=args.buffer_seconds, trace=trace, threads=args.threads)
                row.update(trial=number, repeat=repeat)
                path.write_text(json.dumps(row, indent=2), encoding="utf8")
                if writer is None:
                    writer = csv.DictWriter(csv_file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v
                                 for k, v in row.items()})
                csv_file.flush()
                print(path.stem, video.name, size, confidence, fuse, row["frames"],
                      round(row["processing_fps"], 2), "FPS", flush=True)
    return folder


if __name__ == "__main__":
    try:
        print(run(parse_args()))
    except (ValueError, OSError, PipelineError) as exc:
        sys.exit(str(exc))
