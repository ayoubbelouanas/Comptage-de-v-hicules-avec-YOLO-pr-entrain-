"""Adaptation des détections au ByteTrack fourni par Ultralytics 8.4.63."""

from __future__ import annotations

from math import isclose, isfinite
from typing import TYPE_CHECKING

import numpy as np

from .config import VEHICLE_CLASSES, TrackerConfig
from .contracts import Detection, PipelineError, TrackedVehicle, VideoMetadata

if TYPE_CHECKING:
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker


def _new_backend(config: TrackerConfig) -> BYTETracker:
    """Isoler le compteur sans modifier BaseTrack ni les autres instances en cours."""
    from ultralytics.trackers.byte_tracker import BYTETracker, STrack

    # Ces classes appartiennent à cette seule session. ByteTrack reste responsable
    # de l'activation, des associations et de l'attribution de chaque identifiant.
    class SessionTrack(STrack):
        @classmethod
        def next_id(cls) -> int:
            cls._count += 1
            return cls._count

    class SessionTracker(BYTETracker):
        track_class = SessionTrack

        @staticmethod
        def reset_id() -> None:
            SessionTrack._count = 0

    return SessionTracker(config)


def _boxes(detections: tuple[Detection, ...], metadata: VideoMetadata) -> Boxes:
    """Construire les lignes xyxy, score, classe. Boxes expose aussi xywh et les masques."""
    from ultralytics.engine.results import Boxes

    if not isinstance(detections, tuple):
        raise ValueError("detections doit être un tuple de Detection.")
    data = np.empty((len(detections), 6), dtype=np.float32)
    for index, item in enumerate(detections):
        if not isinstance(item, Detection) or isinstance(item, TrackedVehicle):
            raise ValueError("Le suivi attend des détections sans identifiant.")
        if item.bbox[2] > metadata.width or item.bbox[3] > metadata.height:
            raise ValueError("Détection hors de l’image source.")
        data[index] = (*item.bbox, item.confidence, item.class_id)
    if np.any(data[:, 2:4] <= data[:, :2]):
        raise ValueError("Boîte dégénérée après conversion en float32.")
    return Boxes(data, (metadata.height, metadata.width))


class VehicleTracker:
    """Une session ordonnée à cadence constante. Appeler reset avant réutilisation."""

    def __init__(self, config: TrackerConfig, fps: float, *, width: int, height: int) -> None:
        try:
            if not isinstance(config, TrackerConfig):
                raise ValueError("Une instance de TrackerConfig est requise.")
            self.metadata = VideoMetadata(width, height, fps)
            self.config = config
            self._backend = _new_backend(config)
            self._next_index = 0
            self._failed = False
        except Exception as exc:
            raise PipelineError("track", f"Initialisation de ByteTrack impossible. {exc}") from exc

    def reset(self) -> None:
        """Vider les pistes, le filtre et les identifiants de cette session uniquement."""
        try:
            self._backend.reset()
        except Exception as exc:
            self._failed = True
            raise PipelineError("track", "Réinitialisation de ByteTrack impossible.") from exc
        self._next_index = 0
        self._failed = False

    def update(
        self, detections: tuple[Detection, ...], frame_index: int, timestamp_seconds: float,
    ) -> tuple[TrackedVehicle, ...]:
        """Avancer d'une image, y compris sans observation. Ne publier que les pistes confirmées."""
        valid_index = type(frame_index) is int and frame_index >= 0
        try:
            if self._failed:
                raise ValueError("Réinitialiser le tracker après une erreur d’association.")
            if not valid_index or frame_index != self._next_index:
                raise ValueError(f"Index vidéo attendu : {self._next_index}.")
            if (
                type(timestamp_seconds) not in (int, float)
                or not isfinite(timestamp_seconds)
                or timestamp_seconds < 0
                or (frame_index == 0 and timestamp_seconds != 0)
                or not isclose(timestamp_seconds, frame_index / self.metadata.fps, abs_tol=1e-6)
            ):
                raise ValueError("Timestamp incompatible avec l’index et la cadence vidéo.")
            boxes = _boxes(detections, self.metadata)
            # Une exception après cette ligne peut laisser l'algorithme partiellement avancé.
            self._failed = True
            rows = self._backend.update(boxes)
            tracks = self._convert(rows, boxes, frame_index, timestamp_seconds)
        except Exception as exc:
            raise PipelineError(
                "track", f"Échec du suivi ByteTrack. {exc}", frame_index if valid_index else None,
            ) from exc
        self._failed = False
        self._next_index += 1
        return tracks

    def _convert(
        self, rows: np.ndarray, boxes: Boxes, index: int, timestamp: float,
    ) -> tuple[TrackedVehicle, ...]:
        if not isinstance(rows, np.ndarray):
            raise ValueError("Sortie ByteTrack non matricielle.")
        if rows.shape in ((0,), (0, 8)):
            return ()
        if rows.ndim != 2 or rows.shape[1] != 8 or not np.isfinite(rows).all():
            raise ValueError("ByteTrack doit fournir huit valeurs finies par piste.")

        # Dans cette version, parse_bboxes numérote séparément les deux groupes.
        scores = boxes.conf
        high = scores >= self.config.track_high_thresh
        groups = (boxes[high], boxes[(~high) & (scores > self.config.track_low_thresh)])
        seen_ids: set[int] = set()
        used: set[tuple[int, int]] = set()
        vehicles = []
        for x1, y1, x2, y2, identity, score, label, offset in rows.tolist():
            if identity <= 0 or identity != int(identity) or identity in seen_ids:
                raise ValueError("Identifiant de piste invalide ou dupliqué.")
            if label not in VEHICLE_CLASSES or not 0 <= score <= 1:
                raise ValueError("Classe ou score de piste invalide.")
            group = int(np.float32(score) < self.config.track_high_thresh)
            observations = groups[group]
            pos = int(offset)
            if (
                offset != pos or not 0 <= pos < len(observations) or (group, pos) in used
                or observations.cls[pos] != label or observations.conf[pos] != score
            ):
                raise ValueError("Piste sans observation courante cohérente.")
            used.add((group, pos))
            seen_ids.add(int(identity))
            bbox = (
                max(0.0, x1), max(0.0, y1),
                min(x2, float(self.metadata.width)), min(y2, float(self.metadata.height)),
            )
            vehicles.append(TrackedVehicle(
                class_id=int(label), class_name=VEHICLE_CLASSES[int(label)],
                confidence=float(score), bbox=bbox, track_id=int(identity),
                frame_index=index, timestamp_seconds=timestamp,
            ))
        return tuple(vehicles)
