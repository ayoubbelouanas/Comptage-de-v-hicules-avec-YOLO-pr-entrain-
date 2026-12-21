"""Démonstration locale sur une image, sans traitement vidéo."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from monprojet.config import PROJECT_ROOT, AppConfig
from monprojet.contracts import PipelineError
from monprojet.detector import VehicleDetector, annotate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=PROJECT_ROOT / "yolo/bus.jpg",
                        help="Image locale à analyser (par défaut yolo/bus.jpg).")
    parser.add_argument("--confidence", type=float, default=AppConfig().confidence_threshold,
                        help="Seuil de confiance entre 0 et 1.")
    parser.add_argument("--output", type=Path, help="Nouveau fichier JPEG ou PNG facultatif.")
    args = parser.parse_args()

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    try:
        config = AppConfig(confidence_threshold=args.confidence)
        if not args.image.is_file() or args.image.stat().st_size == 0:
            parser.error(f"Image absente ou vide : {args.image}")
        if args.output is not None:
            if args.output.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                parser.error("La sortie doit être une image JPEG ou PNG.")
            if args.output.exists() or args.output.is_symlink():
                parser.error(f"Refus de remplacer un fichier existant : {args.output}")
        frame = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            parser.error(f"Image illisible : {args.image}")

        detector = VehicleDetector(config)
        start = perf_counter()
        detector.load()
        loaded = perf_counter()
        detections = detector.detect(frame)
        finished = perf_counter()

        print(f"Image : {args.image} ({frame.shape[1]} x {frame.shape[0]} px)")
        print(f"Mode end-to-end : {detector.end_to_end} | Périphérique : {config.device}")
        print(f"Chargement : {loaded - start:.3f} s")
        print(f"Première inférence et conversion : {(finished - loaded) * 1000:.2f} ms")
        print(f"Véhicules détectés : {len(detections)}")
        for item in detections:
            box = tuple(round(value, 2) for value in item.bbox)
            print(f"{item.class_name} (id={item.class_id}) {item.confidence:.4%} xyxy={box}")

        if args.output is not None:
            image = annotate(frame, detections)
            ok, encoded = cv2.imencode(args.output.suffix.lower(), image)
            if not ok:
                parser.error("Échec de l’encodage de l’image.")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as destination:
                destination.write(encoded.tobytes())
            print(f"Image annotée : {args.output}")
    except PipelineError as exc:
        parser.exit(1, f"Erreur ({exc.stage}) : {exc.message}\n")
    except (OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
