"""Détection locale des véhicules avec YOLO26n et annotation OpenCV."""

from __future__ import annotations

from hashlib import file_digest
from math import isfinite
from typing import TYPE_CHECKING

import cv2
import numpy as np
from numpy.typing import NDArray

from .config import MODEL_PATH, VEHICLE_CLASSES, AppConfig
from .contracts import Detection, PipelineError, TrackedVehicle

if TYPE_CHECKING:
    from ultralytics import YOLO
    from ultralytics.engine.results import Results

type Frame = NDArray[np.uint8]

# Empreinte des poids historiques documentée dans le README du projet.
_MODEL_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"
_COLORS = {2: (108, 222, 96), 3: (90, 171, 255), 5: (255, 212, 70), 7: (245, 145, 240)}


def _validate_frame(frame: Frame) -> None:
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        raise ValueError("Un tableau NumPy non vide est requis.")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Image BGR de forme H × W × 3 et de type uint8 requise.")


def _load_yolo(config: AppConfig) -> YOLO:
    """N'importer les bibliothèques d'inférence qu'après vérification du fichier."""
    config.validate_model()
    path = config.model_path.resolve(strict=True)
    if path != MODEL_PATH.resolve() or MODEL_PATH.is_symlink():
        raise ValueError("Seul le fichier local yolo/yolo26n.pt est accepté.")
    with path.open("rb") as weights:
        if file_digest(weights, "sha256").hexdigest() != _MODEL_SHA256:
            raise ValueError("Empreinte SHA-256 incompatible avec les poids YOLO26n du projet.")

    if config.device == "cuda:0":
        import torch

        if not torch.cuda.is_available():
            raise ValueError("Le périphérique cuda:0 est indisponible.")

    from ultralytics import YOLO

    return YOLO(str(path)).to(config.device)


class VehicleDetector:
    """Réutilise un modèle par instance pour des images BGR indépendantes."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._model: YOLO | None = None

    @property
    def end_to_end(self) -> bool | None:
        """Mode signalé par le modèle, inconnu avant chargement."""
        return None if self._model is None else self._model.model.end2end

    def load(self) -> None:
        """Charge une seule fois le modèle local et vérifie les quatre classes COCO."""
        if self._model is not None:
            return
        try:
            model = _load_yolo(self.config)
            if model.task != "detect":
                raise ValueError("Le modèle doit prendre en charge la tâche 'detect'.")
            names = model.names
            for class_id, name in VEHICLE_CLASSES.items():
                if names.get(class_id) != name:
                    raise ValueError(f"Classe COCO incompatible, {class_id} doit désigner {name}.")
        except Exception as exc:
            raise PipelineError("model", f"Chargement de YOLO26n impossible. {exc}") from exc
        self._model = model

    def detect(self, frame: Frame) -> tuple[Detection, ...]:
        """Détecte les véhicules sans modifier l'image ni écrire de prédictions."""
        try:
            _validate_frame(frame)
        except ValueError as exc:
            raise PipelineError("detect", str(exc)) from exc

        self.load()
        assert self._model is not None
        config = self.config
        try:
            results = self._model.predict(
                source=frame.copy(),
                conf=config.confidence_threshold,
                iou=config.iou_threshold,
                imgsz=config.image_size,
                device=config.device,
                classes=list(config.vehicle_classes),
                max_det=config.max_detections,
                save=False,
                verbose=False,
            )
        except Exception as exc:
            raise PipelineError("detect", "Échec de l’inférence YOLO26n.") from exc
        try:
            (result,) = results
            if result.orig_shape != frame.shape[:2]:
                raise ValueError("Dimensions source incohérentes.")
            return self._convert_results(result)
        except Exception as exc:
            raise PipelineError("detect", f"Résultat YOLO inattendu. {exc}") from exc

    def _convert_results(self, result: Results) -> tuple[Detection, ...]:
        """Écarte les observations invalides et borne les boîtes au repère source."""
        height, width = result.orig_shape
        if result.boxes is None:
            raise ValueError("Champ boxes absent pour une tâche de détection.")
        boxes = result.boxes.cpu()
        coords, scores, classes = boxes.xyxy, boxes.conf, boxes.cls
        if coords.shape != (len(scores), 4) or scores.shape != classes.shape or scores.ndim != 1:
            raise ValueError("Formes des boîtes, scores et classes incompatibles.")

        detections = []
        rows = zip(coords.tolist(), scores.tolist(), classes.tolist(), strict=True)
        for bbox, score, label in rows:
            if label not in self.config.vehicle_classes:
                continue
            if not self.config.confidence_threshold < score <= 1:
                continue
            if not all(isfinite(value) for value in bbox):
                continue
            class_id = int(label)
            name = VEHICLE_CLASSES[class_id]
            if result.names.get(class_id) != name:
                raise ValueError(f"Classe {class_id} incohérente avec le modèle.")
            x1, y1, x2, y2 = map(float, bbox)
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(width), x2), min(float(height), y2)
            if x1 >= x2 or y1 >= y2:
                continue
            detections.append(Detection(class_id, name, float(score), (x1, y1, x2, y2)))
            if len(detections) == self.config.max_detections:
                break
        return tuple(detections)


def annotate(frame: Frame, detections: tuple[Detection, ...]) -> Frame:
    """Dessine boîtes et libellés sur une copie BGR, sans dépendre du modèle."""
    return _draw(frame, detections, tracking=False, show_point=False)


def annotate_tracks(
    frame: Frame, vehicles: tuple[TrackedVehicle, ...], *, show_point: bool = True,
) -> Frame:
    """Dessine les pistes de l'image courante et leur centre inférieur facultatif."""
    return _draw(frame, vehicles, tracking=True, show_point=show_point)


type _Rect = tuple[int, int, int, int]


def _place_label(
    left: int, top: int, width: int, height: int, image_width: int,
    x1: int, x2: int, boxes: list[_Rect], labels: list[_Rect],
) -> tuple[int, int]:
    """Préserver les autres textes en priorité puis les boîtes et points voisins."""
    fallback = None
    for y in range(top, -1, -height - 2):
        if any(left + width >= a and left <= c and y + height >= b and y <= d
               for a, b, c, d in labels):
            continue
        if fallback is None:
            fallback = (left, y)
        for x in (left, x1 - width - 6, x2 + 6):
            if not 0 <= x <= image_width - width:
                continue
            if all(x + width < a - 5 or x > c + 5 or y + height <= b or y > d + 6
                   for a, b, c, d in boxes + labels):
                return x, y
    return fallback or (left, top)


def _draw(
    frame: Frame, detections: tuple[Detection, ...], *, tracking: bool, show_point: bool,
) -> Frame:
    try:
        _validate_frame(frame)
        image = frame.copy()
        height, width = image.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = min(1.0, max(0.4, min(height, width) / 1000))
        if tracking:
            scale *= 0.8
            if not all(isinstance(item, TrackedVehicle) for item in detections):
                raise ValueError("Une annotation de suivi requiert un TrackedVehicle.")
            detections = tuple(sorted(detections, key=lambda item: item.bbox[1], reverse=True))
        thickness = 2 if scale >= 0.65 else 1
        labels: list[tuple[int, int, int, int]] = []
        captions = []
        obstacles = [tuple(map(round, item.bbox)) for item in detections] if tracking else []
        for item in detections:
            if not isinstance(item, Detection):
                raise ValueError("Une annotation requiert des objets Detection.")
            x1, y1, x2, y2 = map(round, item.bbox)
            if x1 >= width or y1 >= height:
                continue
            color = _COLORS[item.class_id]
            bottom_right = min(width - 1, x2), min(height - 1, y2)
            cv2.rectangle(image, (x1, y1), bottom_right, color, thickness + 1)

            text = f"{item.class_name} {item.confidence:.1%}"
            if tracking and isinstance(item, TrackedVehicle):
                text = f"{item.class_name} ID {item.track_id} {item.confidence:.0%}"
                if show_point:
                    px, py = map(round, item.reference_point)
                    point = min(px, width - 1), min(py, height - 1)
                    cv2.circle(image, point, 5, (18, 24, 30), -1, cv2.LINE_AA)
                    cv2.circle(image, point, 3, color, -1, cv2.LINE_AA)
            (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
            label_height = th + baseline + 8
            left = max(0, min(x1, width - tw - 12))
            top = y1 - label_height if y1 >= label_height else y1
            top = max(0, min(top, height - label_height))
            if tracking:
                label_width = tw + 12
                left, top = _place_label(left, top, label_width, label_height, width,
                                         x1, x2, obstacles, labels)
                if top + label_height < y1 or left != x1:
                    target = x2 if left > x2 else x1
                    anchor = min(max(target, left), left + label_width)
                    cv2.line(image, (anchor, top + label_height), (target, y1), color, 1, cv2.LINE_AA)
                labels.append((left, top, left + label_width, top + label_height))
            captions.append((text, left, top, tw, th, label_height, color))

        # Aucune boîte ultérieure ne doit couper le texte d'un autre véhicule.
        for text, left, top, tw, th, label_height, color in captions:
            cv2.rectangle(image, (left, top), (left + tw + 12, top + label_height), color, -1)
            cv2.putText(image, text, (left + 6, top + th + 4), font, scale,
                        (18, 24, 30), thickness, cv2.LINE_AA)
        return image
    except (ValueError, TypeError, cv2.error) as exc:
        raise PipelineError("annotate", f"Annotation impossible. {exc}") from exc
