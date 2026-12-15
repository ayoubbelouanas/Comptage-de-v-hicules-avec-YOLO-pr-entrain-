"""Outil d'annotation manuelle des franchissements (vérité terrain), piloté à la souris.

Responsable : personne 2. Exemple, depuis la racine du projet :

    python -B -m scripts.annotate_crossings data/annotations/19310840-hd_1280_720_25fps.json --annotator P2

La vidéo ``data/clips/<video>`` est affichée avec la ligne de comptage (jaune) et
une barre de boutons en dessous. La lecture démarre automatiquement au ralenti.

Pour chaque véhicule, deux clics :

1. cliquer **sur le véhicule** quand le bas de sa boîte touche la ligne : la
   vidéo se met en pause et un point rouge marque l'endroit ;
2. cliquer le bouton de sa **catégorie** dans la rangée de son **sens**
   (``in`` ou ``out``) : le passage est enregistré et la lecture reprend.

Autres boutons : lecture/pause, ±1 et ±25 images, vitesse, annuler le dernier
passage, placer la ligne (puis deux clics sur la vidéo), enregistrer, quitter.
La barre « image » permet de se déplacer dans la vidéo. Les raccourcis clavier
restent disponibles : ``espace``, ``a``/``d``, ``c``/``m``/``b``/``t`` (sens
courant, ``tab`` pour le changer), ``u``, ``s``, ``q``.

Le fichier reste en ``status: "draft"`` : le passer à ``"validated"`` après
relecture par une seconde personne (voir ``data/annotations/README.md``).
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import cv2
import numpy as np

from monprojet.config import CLIPS_DIR
from monprojet.evaluation import GroundTruthEvent, VideoAnnotation

WINDOW = "Annotation des franchissements"
SPEEDS = (0.25, 0.5, 1.0, 2.0)
CATEGORIES = (("Voiture", "car"), ("Moto", "motorcycle"), ("Bus", "bus"), ("Camion", "truck"))
KEY_CLASSES = {ord("c"): "car", ord("m"): "motorcycle", ord("b"): "bus", ord("t"): "truck"}
ROW_HEIGHT, MARGIN = 46, 6


@dataclass(frozen=True)
class Button:
    label: str
    action: str
    x1: int
    y1: int
    x2: int
    y2: int
    color: tuple[int, int, int] = (70, 70, 70)

    def contains(self, x: int, y: int) -> bool:
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


def _text(image, text, origin, color=(255, 255, 255), scale=0.6, thickness=2) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def _layout(width: int, top: int, directions: tuple[str, str]) -> list[Button]:
    """Trois rangées de boutons : navigation, sens 1, sens 2."""
    rows = [
        [("Lecture / Pause", "play"), ("<< 25", "back25"), ("< 1", "back1"), ("1 >", "fwd1"),
         ("25 >>", "fwd25"), ("Vitesse -", "slower"), ("Vitesse +", "faster")],
        [(f"{directions[0]} : {label}", f"add:{name}:0") for label, name in CATEGORIES]
        + [("Annuler dernier", "undo"), ("Placer ligne", "line")],
        [(f"{directions[1]} : {label}", f"add:{name}:1") for label, name in CATEGORIES]
        + [("Enregistrer", "save"), ("Quitter", "quit")],
    ]
    colors = {"0": (40, 110, 40), "1": (140, 80, 30)}
    buttons = []
    for r, row in enumerate(rows):
        w = (width - MARGIN * (len(row) + 1)) // len(row)
        y1 = top + MARGIN + r * ROW_HEIGHT
        for i, (label, action) in enumerate(row):
            x1 = MARGIN + i * (w + MARGIN)
            color = colors.get(action[-1], (70, 70, 70)) if action.startswith("add:") else (70, 70, 70)
            if action in ("quit",):
                color = (40, 40, 150)
            buttons.append(Button(label, action, x1, y1, x1 + w, y1 + ROW_HEIGHT - MARGIN, color))
    return buttons


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("annotation", type=Path, help="Fichier JSON de data/annotations/.")
    parser.add_argument("--annotator", default="", help="Nom ou rôle de l'annotateur (ex. P2).")
    parser.add_argument("--scale", type=float, default=0.75, help="Échelle d'affichage de la vidéo.")
    args = parser.parse_args()

    annotation = VideoAnnotation.load(args.annotation)
    capture = cv2.VideoCapture(str(CLIPS_DIR / annotation.video))
    if not capture.isOpened():
        print(f"Vidéo introuvable : {CLIPS_DIR / annotation.video}")
        return 1
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) * args.scale)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) * args.scale)
    line = annotation.line
    events = list(annotation.events)
    buttons = _layout(width, height, line.directions)
    panel_height = MARGIN + 3 * ROW_HEIGHT + 30

    state = {"index": 0, "position": -1, "speed": 1, "playing": True, "picking": False, "dirty": False}
    clicks: list[tuple[float, float]] = []
    marker: list[tuple[int, float, float]] = []  # (image, x, y) du véhicule cliqué
    actions: list[str] = []
    requested: list[int] = []
    message = ["Cliquer sur un vehicule quand il touche la ligne jaune, puis sur sa categorie."]
    base = None

    def on_mouse(event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if y >= height:
            for button in buttons:
                if button.contains(x, y):
                    actions.append(button.action)
                    return
            return
        point = (round(x / args.scale, 1), round(y / args.scale, 1))
        if state["picking"]:
            clicks.append(point)
        else:
            state["playing"] = False  # pause immédiate : l'image affichée est celle du clic
            actions.append("mark")
            marker[:] = [(state["index"], *point)]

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
        state["dirty"] = False
        message[0] = f"Enregistre : {len(events)} passage(s)."
        print(f"Enregistré : {len(events)} passage(s) -> {args.annotation}", flush=True)

    def add_event(class_name: str, direction_index: int) -> None:
        frame_index = state["index"]
        note = ""
        if marker:
            frame_index, x, y = marker[0]
            note = f"clic x={x:.0f} y={y:.0f}"
        direction = line.directions[direction_index]
        events.append(GroundTruthEvent(frame_index, class_name, direction, note))
        marker.clear()
        state["dirty"], state["playing"] = True, True
        message[0] = f"Ajoute : image {frame_index}, {class_name}, {direction}  (total {len(events)})"
        print(f"+ image {frame_index} {class_name} {direction}", flush=True)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, on_mouse)
    if total > 1:
        cv2.createTrackbar("image", WINDOW, 0, total - 1, requested.append)
    print(__doc__.split("Pour chaque véhicule")[1].split("Le fichier")[0], flush=True)

    while True:
        # --- actions demandées --------------------------------------------- #
        if requested:
            wanted = requested[-1]
            requested.clear()
            if wanted != state["index"]:
                state["index"], state["playing"] = wanted, False
                marker.clear()
        quit_requested = False
        while actions:
            action = actions.pop(0)
            if action == "play":
                state["playing"] = not state["playing"]
            elif action == "mark":
                state["playing"] = False
                message[0] = "Vehicule marque : cliquer sa categorie dans la rangee de son sens."
            elif action in ("back25", "back1", "fwd1", "fwd25"):
                step = {"back25": -25, "back1": -1, "fwd1": 1, "fwd25": 25}[action]
                state["index"], state["playing"] = max(state["index"] + step, 0), False
                marker.clear()
            elif action == "slower":
                state["speed"] = max(state["speed"] - 1, 0)
            elif action == "faster":
                state["speed"] = min(state["speed"] + 1, len(SPEEDS) - 1)
            elif action.startswith("add:"):
                _, class_name, direction_index = action.split(":")
                add_event(class_name, int(direction_index))
            elif action == "undo" and events:
                removed = events.pop()
                state["dirty"] = True
                message[0] = f"Annule : image {removed.frame_index}, {removed.class_name}, {removed.direction}"
                print(f"- annulé : {removed}", flush=True)
            elif action == "line":
                state["picking"], state["playing"] = True, False
                clicks.clear()
                message[0] = "Cliquer deux points sur la video pour placer la ligne."
            elif action == "save":
                save()
            elif action == "quit":
                quit_requested = True
        if quit_requested:
            save()
            break
        if state["picking"] and len(clicks) >= 2:
            line = replace(line, start=clicks[0], end=clicks[1])
            clicks.clear()
            state["picking"], state["dirty"] = False, True
            message[0] = f"Nouvelle ligne : {line.start} -> {line.end}"
            print(message[0], flush=True)
        if total:
            state["index"] = min(state["index"], total - 1)

        # --- lecture de l'image ------------------------------------------------ #
        index = state["index"]
        if index != state["position"]:
            if index != state["position"] + 1:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok:
                base, state["position"] = frame, index
            else:
                if base is None:
                    print("Aucune image lisible.")
                    return 1
                state["index"], state["playing"], state["position"] = max(state["position"], 0), False, -2
                continue

        # --- dessin ------------------------------------------------------------ #
        view = cv2.resize(base, (width, height))
        s = args.scale
        (x1, y1), (x2, y2) = line.start, line.end
        cv2.line(view, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), (0, 255, 255), 2)
        for point in clicks:
            cv2.circle(view, (int(point[0] * s), int(point[1] * s)), 6, (0, 0, 255), -1)
        if marker and marker[0][0] == index:
            cv2.circle(view, (int(marker[0][1] * s), int(marker[0][2] * s)), 9, (0, 0, 255), 3)
        counts = Counter(e.direction for e in events)
        _text(view, f"image {index}/{max(total - 1, 0)}   {'LECTURE' if state['playing'] else 'PAUSE'}"
              f"   vitesse x{SPEEDS[state['speed']]}", (10, 25))
        _text(view, f"total {len(events)}   " + "   ".join(f"{d} = {counts.get(d, 0)}" for d in line.directions)
              + ("   (non enregistre)" if state["dirty"] else ""), (10, 52), (0, 255, 255))
        recent = [e for e in events if abs(e.frame_index - index) <= 12]
        for k, e in enumerate(recent[-4:]):
            _text(view, f"+ {e.class_name} {e.direction} (image {e.frame_index})", (10, 82 + 26 * k), (0, 255, 0))

        panel = np.full((panel_height, width, 3), 30, dtype=np.uint8)
        canvas = np.vstack([view, panel])
        for b in buttons:
            cv2.rectangle(canvas, (b.x1, b.y1), (b.x2, b.y2), b.color, -1)
            cv2.rectangle(canvas, (b.x1, b.y1), (b.x2, b.y2), (200, 200, 200), 1)
            size = cv2.getTextSize(b.label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            cv2.putText(canvas, b.label, (b.x1 + (b.x2 - b.x1 - size[0]) // 2, (b.y1 + b.y2 + size[1]) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, message[0], (MARGIN, height + panel_height - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, canvas)
        if total > 1 and cv2.getTrackbarPos("image", WINDOW) != index:
            cv2.setTrackbarPos("image", WINDOW, index)
            requested.clear()  # ignorer l'écho de la mise à jour programmée

        # --- attente et clavier (facultatif) ---------------------------------- #
        delay = max(int(1000 / (annotation.fps * SPEEDS[state["speed"]])), 1) if state["playing"] else 30
        key = cv2.waitKey(delay) & 0xFF
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:  # fenêtre fermée par la croix
            save()
            break
        shortcuts = {ord(" "): "play", ord("a"): "back1", ord("d"): "fwd1", ord("A"): "back25",
                     ord("D"): "fwd25", ord("u"): "undo", ord("s"): "save", ord("q"): "quit", 27: "quit",
                     ord("-"): "slower", ord("+"): "faster"}
        if key in shortcuts:
            actions.append(shortcuts[key])
        elif key in KEY_CLASSES:
            actions.append(f"add:{KEY_CLASSES[key]}:{state.get('direction', 0)}")
        elif key == 9:
            state["direction"] = 1 - state.get("direction", 0)
            message[0] = f"Sens clavier : {line.directions[state['direction']]}"
        elif state["playing"] and key == 255:
            state["index"] += 1

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
