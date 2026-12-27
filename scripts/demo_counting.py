"""Compter les franchissements d'une vidéo locale (YOLO + ByteTrack ou baseline OpenCV).

Responsable : personne 2. Exemples, depuis la racine du projet :

    python -B -m scripts.demo_counting --video data/clips/13638303_1280_720_25fps.mp4 --line 0,500,1280,500
    python -B -m scripts.demo_counting --video data/clips/13638303_1280_720_25fps.mp4 --line 0,500,1280,500 --baseline

Affiche les totaux par catégorie et par sens. ``--json`` écrit le bilan complet
(événements compris) dans un fichier sous ``results/``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from monprojet.config import PROJECT_ROOT, RESULTS_DIR, AppConfig
from monprojet.counter import CounterConfig, CountingLine, LineCounter


def parse_line(text: str) -> CountingLine:
    try:
        x1, y1, x2, y2 = (float(v) for v in text.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("--line attend x1,y1,x2,y2 en pixels.") from error
    return CountingLine((x1, y1), (x2, y2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--line", type=parse_line, required=True, help="x1,y1,x2,y2 en pixels source.")
    parser.add_argument("--directions", default="in,out", help="Libellés des deux sens (défaut in,out).")
    parser.add_argument("--baseline", action="store_true", help="Utiliser la baseline OpenCV au lieu de YOLO.")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--hysteresis", type=float, default=4.0)
    parser.add_argument(
        "--repeat-policy", choices=("once_per_track", "once_per_direction"), default="once_per_track",
        help="once_per_direction compte aussi le retour d'un véhicule qui fait demi-tour.",
    )
    parser.add_argument("--json", type=Path, default=None, help="Fichier de sortie JSON sous results/.")
    args = parser.parse_args()
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")

    directions = tuple(args.directions.split(","))
    line = CountingLine(args.line.start, args.line.end, directions=directions)  # type: ignore[arg-type]
    counter_config = CounterConfig(
        line=line, hysteresis_px=args.hysteresis, repeat_policy=args.repeat_policy
    )
    video = args.video if args.video.is_absolute() else PROJECT_ROOT / args.video

    if args.baseline:
        from monprojet.baseline import count_video_baseline

        result = count_video_baseline(video, counter_config, max_frames=args.max_frames)
        summary, extra = result.summary, {"processing_fps": result.to_dict()["processing_fps"]}
    else:
        from monprojet.contracts import PipelineError
        from monprojet.pipeline import process_video

        counter = LineCounter(counter_config)
        try:
            bilan = process_video(
                AppConfig(video_path=video, max_frames=args.max_frames, annotate=False),
                tracking=True,
                on_frame=counter,
            )
        except PipelineError as error:
            print(f"Erreur à l'étape {error.stage} : {error.message}", file=sys.stderr)
            return 1
        summary, extra = counter.summary(), {"processing_fps": bilan.processing_fps}

    print(f"Total : {summary.total} passage(s)")
    print("Par sens :", summary.by_direction)
    print("Par catégorie :", summary.by_class)
    if args.json:
        target = args.json if args.json.is_absolute() else RESULTS_DIR / args.json
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {"video": video.name, "system": "baseline" if args.baseline else "yolo", **extra, **summary.to_dict()}
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Bilan écrit : {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
