"""Outil d'annotation manuelle des franchissements (vérité terrain).

Responsable : personne 2. Exemple, depuis la racine du projet :

    python -B -m scripts.annotate_crossings data/annotations/13638303_1280_720_25fps.json

La vidéo ``data/clips/<video>`` est affichée avec la ligne définie dans le fichier
JSON. À chaque passage observé, l'annotateur se place sur l'image où le centre
bas du véhicule touche la ligne, puis appuie sur la touche de la catégorie.

Touches :

* ``espace`` lecture / pause ; ``d`` / ``a`` image suivante / précédente ;
  ``D`` / ``A`` ±25 images ;
* ``c`` car, ``m`` motorcycle, ``b`` bus, ``t`` truck : ajoute un passage dans le
  sens courant ; ``tab`` change le sens courant ;
* ``u`` annule le dernier passage ; ``l`` puis deux clics : redéfinit la ligne ;
* ``s`` enregistre ; ``q`` ou ``Échap`` quitte (en enregistrant).

Le fichier reste en ``status: "draft"`` : le passer à ``"validated"`` après
relecture par une seconde personne (voir ``data/annotations/README.md``).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import date
from pathlib import Path

import cv2

from monprojet.config import CLIPS_DIR
from monprojet.counter import CountingLine
from monprojet.evaluation import GroundTruthEvent, VideoAnnotation

KEY_CLASSES = {ord("c"): "car", ord("m"): "motorcycle", ord("b"): "bus", ord("t"): "truck"}
WINDOW = "Annotation des franchissements"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("annotation", type=Path, help="Fichier JSON de data/annotations/.")
    parser.add_argument("--annotator", default="", help="Nom ou rôle de l'annotateur (ex. P2).")
    parser.add_argument("--scale", type=float, default=0.75, help="Échelle d'affichage.")
    args = parser.parse_args()

    annotation = VideoAnnotation.load(args.annotation)
    capture = cv2.VideoCapture(str(CLIPS_DIR / annotation.video))
    if not capture.isOpened():
        print(f"Vidéo introuvable : {CLIPS_DIR / annotation.video}")
        return 1
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    events = list(annotation.events)
    line = annotation.line
    direction_index = 0
    index, playing = 0, False
    clicks: list[tuple[float, float]] = []
    picking = False

    def on_mouse(event, x, y, *_):
        if picking and event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x / args.scale, y / args.scale))

    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, on_mouse)

    def save() -> None:
        nonlocal annotation
        annotation = replace(
            annotation,
            line=line,
            events=tuple(sorted(events, key=lambda e: e.frame_index)),
            annotator=args.annotator or annotation.annotator,
            annotated_on=date.today().isoformat(),
            frame_count=annotation.frame_count or (total or None),
        )
        annotation.save(args.annotation)
        print(f"Enregistré : {len(events)} passage(s) -> {args.annotation}")

    while True:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            index = max(index - 1, 0)
            playing = False
        else:
            (x1, y1), (x2, y2) = line.start, line.end
            cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            here = [e for e in events if abs(e.frame_index - index) <= 2]
            info = (
                f"image {index}/{total}  sens={line.directions[direction_index]}  "
                f"passages={len(events)}" + ("  [clic x2 : ligne]" if picking else "")
            )
            cv2.putText(frame, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            for k, e in enumerate(here):
                cv2.putText(
                    frame, f"+ {e.class_name} {e.direction}", (10, 65 + 30 * k),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                )
            shown = cv2.resize(frame, None, fx=args.scale, fy=args.scale)
            cv2.imshow(WINDOW, shown)

        key = cv2.waitKey(int(1000 / annotation.fps) if playing else 0) & 0xFF
        if picking and len(clicks) >= 2:
            line = replace(line, start=clicks[0], end=clicks[1])
            clicks.clear()
            picking = False
        if key in (ord("q"), 27):
            save()
            break
        if key == ord(" "):
            playing = not playing
        elif key == ord("d"):
            index += 1
        elif key == ord("a"):
            index = max(index - 1, 0)
        elif key == ord("D"):
            index += 25
        elif key == ord("A"):
            index = max(index - 25, 0)
        elif key == 9:  # tabulation
            direction_index = 1 - direction_index
        elif key in KEY_CLASSES:
            events.append(GroundTruthEvent(index, KEY_CLASSES[key], line.directions[direction_index]))
            print(f"+ image {index} {KEY_CLASSES[key]} {line.directions[direction_index]}")
        elif key == ord("u") and events:
            print(f"- annulé : {events.pop()}")
        elif key == ord("l"):
            picking, clicks[:] = True, []
        elif key == ord("s"):
            save()
        elif playing:
            index += 1
        if total:
            index = min(index, total - 1)

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
