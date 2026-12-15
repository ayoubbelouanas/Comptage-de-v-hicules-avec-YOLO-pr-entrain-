"""Baseline OpenCV : comptage par détection de mouvement, sans YOLO.

Responsable : personne 2 (comptage et évaluation).

Chaîne de traitement, image par image :

1. Soustraction de fond MOG2 (``cv2.createBackgroundSubtractorMOG2``) ; les
   pixels d'ombre (valeur 127) sont écartés par seuillage.
2. Ouverture puis fermeture morphologiques et dilatation pour fusionner les
   fragments d'un même véhicule.
3. Contours externes filtrés par surface (``min_area`` / ``max_area``).
4. Suivi par plus proche centroïde (:class:`CentroidTracker`), avec appariement
   glouton et suppression après ``max_missed_frames`` images manquées.
5. Comptage par le **même** :class:`~monprojet.counter.LineCounter` que le
   système YOLO, avec le centre inférieur du blob comme point de référence.

La baseline ne connaît pas les classes : ses événements portent la catégorie
``unknown``. Elle sert uniquement de point de comparaison automatique, exigé par
l'étude de conception (critère 6). La vérité terrain reste le comptage manuel.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import hypot
from pathlib import Path

import cv2
import numpy as np

from .counter import CounterConfig, CountSummary, CrossingEvent, LineCounter

type Point = tuple[float, float]
type BBox = tuple[int, int, int, int]


@dataclass(frozen=True, slots=True, kw_only=True)
class BaselineConfig:
    """Réglages de la baseline. Valeurs initiales non optimisées."""

    history: int = 500
    var_threshold: float = 16.0
    detect_shadows: bool = True
    blur_kernel: int = 5
    morph_kernel: int = 5
    dilate_iterations: int = 2
    min_area: int = 400
    max_area: int | None = None
    warmup_frames: int = 10
    max_match_distance: float = 80.0
    max_missed_frames: int = 10

    def __post_init__(self) -> None:
        for name in ("history", "blur_kernel", "morph_kernel", "min_area"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} doit être un entier strictement positif.")
        for name in ("dilate_iterations", "warmup_frames", "max_missed_frames"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} doit être un entier positif ou nul.")
        if self.blur_kernel % 2 == 0:
            raise ValueError("blur_kernel doit être impair.")
        if self.max_area is not None and (type(self.max_area) is not int or self.max_area <= self.min_area):
            raise ValueError("max_area doit être un entier supérieur à min_area.")
        if type(self.var_threshold) not in (int, float) or self.var_threshold <= 0:
            raise ValueError("var_threshold doit être strictement positif.")
        if type(self.max_match_distance) not in (int, float) or self.max_match_distance <= 0:
            raise ValueError("max_match_distance doit être strictement positif.")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MotionBlob:
    """Région en mouvement, boîte ``(x1, y1, x2, y2)`` en pixels."""

    bbox: BBox
    area: float

    @property
    def reference_point(self) -> Point:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2, float(y2))


class CentroidTracker:
    """Suivi minimal par plus proche voisin, sans modèle de mouvement."""

    def __init__(self, max_distance: float, max_missed: int) -> None:
        self.max_distance = max_distance
        self.max_missed = max_missed
        self.reset()

    def reset(self) -> None:
        self._next_id = 1
        self._tracks: dict[int, tuple[Point, int]] = {}  # id -> (point, images manquées)

    def update(self, points: list[Point]) -> list[tuple[int, Point]]:
        """Associe les points de l'image aux pistes et renvoie ``(id, point)``."""
        candidates = sorted(
            (hypot(p[0] - tp[0], p[1] - tp[1]), track_id, index)
            for track_id, (tp, _) in self._tracks.items()
            for index, p in enumerate(points)
        )
        used_tracks: set[int] = set()
        used_points: set[int] = set()
        assigned: list[tuple[int, Point]] = []
        for distance, track_id, index in candidates:
            if distance > self.max_distance:
                break
            if track_id in used_tracks or index in used_points:
                continue
            used_tracks.add(track_id)
            used_points.add(index)
            self._tracks[track_id] = (points[index], 0)
            assigned.append((track_id, points[index]))
        for track_id in list(self._tracks):
            if track_id not in used_tracks:
                point, missed = self._tracks[track_id]
                if missed + 1 > self.max_missed:
                    del self._tracks[track_id]
                else:
                    self._tracks[track_id] = (point, missed + 1)
        for index, point in enumerate(points):
            if index not in used_points:
                self._tracks[self._next_id] = (point, 0)
                assigned.append((self._next_id, point))
                self._next_id += 1
        return assigned


class MotionBaseline:
    """Compteur de référence : mouvement OpenCV + suivi par centroïde + même ligne."""

    def __init__(self, counter_config: CounterConfig, config: BaselineConfig | None = None) -> None:
        self.config = config or BaselineConfig()
        self.counter = LineCounter(counter_config)
        self.reset()

    def reset(self) -> None:
        c = self.config
        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=c.history, varThreshold=c.var_threshold, detectShadows=c.detect_shadows
        )
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (c.morph_kernel, c.morph_kernel))
        self.tracker = CentroidTracker(c.max_match_distance, c.max_missed_frames)
        self.counter.reset()
        self._frames_seen = 0

    def detect(self, frame: np.ndarray) -> tuple[MotionBlob, ...]:
        """Met à jour le modèle de fond et renvoie les blobs de l'image."""
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim not in (2, 3) or frame.size == 0:
            raise ValueError("frame doit être une image uint8 non vide (niveaux de gris ou BGR).")
        c = self.config
        blurred = cv2.GaussianBlur(frame, (c.blur_kernel, c.blur_kernel), 0)
        mask = self._subtractor.apply(blurred)
        self._frames_seen += 1
        if self._frames_seen <= c.warmup_frames:
            return ()
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)  # retire les ombres (127)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)
        if c.dilate_iterations:
            mask = cv2.dilate(mask, self._kernel, iterations=c.dilate_iterations)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < c.min_area or (c.max_area is not None and area > c.max_area):
                continue
            x, y, w, h = cv2.boundingRect(contour)
            blobs.append(MotionBlob((x, y, x + w, y + h), float(area)))
        return tuple(blobs)

    def process_frame(self, frame: np.ndarray, frame_index: int, timestamp_seconds: float) -> tuple[CrossingEvent, ...]:
        blobs = self.detect(frame)
        events = []
        for track_id, point in self.tracker.update([b.reference_point for b in blobs]):
            event = self.counter.observe(track_id, point, frame_index, timestamp_seconds)
            if event is not None:
                events.append(event)
        return tuple(events)

    def summary(self) -> CountSummary:
        return self.counter.summary()


@dataclass(frozen=True, slots=True)
class BaselineResult:
    summary: CountSummary
    processed_frames: int
    fps: float
    elapsed_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "summary": self.summary.to_dict(),
            "processed_frames": self.processed_frames,
            "fps": self.fps,
            "elapsed_seconds": self.elapsed_seconds,
            "processing_fps": self.processed_frames / self.elapsed_seconds if self.elapsed_seconds else None,
        }


def count_video_baseline(
    video_path: Path,
    counter_config: CounterConfig,
    config: BaselineConfig | None = None,
    *,
    max_frames: int | None = None,
    on_progress: Callable[[int], None] | None = None,
) -> BaselineResult:
    """Applique la baseline à un MP4 et renvoie le bilan de comptage."""
    if not Path(video_path).is_file():
        raise FileNotFoundError(f"Vidéo introuvable : {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Vidéo illisible : {video_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not fps > 0:
            raise ValueError("Cadence vidéo inconnue.")
        baseline = MotionBaseline(counter_config, config)
        start = time.perf_counter()
        index = 0
        while max_frames is None or index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            baseline.process_frame(frame, index, index / fps)
            index += 1
            if on_progress is not None:
                on_progress(index)
        elapsed = time.perf_counter() - start
    finally:
        capture.release()
    if index == 0:
        raise ValueError(f"Aucune image décodée : {video_path}")
    return BaselineResult(baseline.summary(), index, fps, elapsed)
