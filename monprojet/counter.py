"""Comptage orienté des franchissements d'une ligne virtuelle par des pistes suivies.

Responsable : personne 2 (comptage et évaluation).

Le module consomme les ``FrameResult`` produits par le pipeline de la personne 1
(``process_video(..., tracking=True, on_frame=counter)``) et transforme les
trajectoires en événements de passage (:class:`CrossingEvent`) puis en totaux par
catégorie et par sens (:class:`CountSummary`).

Règles de décision (voir ``docs/evaluation.md``) :

1. Le point de référence d'un véhicule est le centre inférieur de sa boîte
   (``TrackedVehicle.reference_point``), repère commun fixé avec la personne 1.
2. Le côté d'un point est le signe du produit vectoriel ``(B - A) x (P - A)`` où
   ``A -> B`` est la ligne. Les points situés à moins de ``hysteresis_px`` de la
   ligne sont dans une bande morte et ne changent pas le côté mémorisé.
3. Un franchissement est retenu lorsque le côté confirmé d'une piste change et
   que le trajet entre les deux positions confirmées coupe le *segment* ``A-B``.
4. Une piste ne produit qu'un seul événement (``once_per_track``) ou au plus un
   événement par sens (``once_per_direction``) : les oscillations et retours ne
   créent pas de doubles comptages.
5. La catégorie publiée est le vote majoritaire, pondéré par la confiance, des
   classes observées pour la piste jusqu'au franchissement.

Le module n'utilise que la bibliothèque standard et les contrats partagés : il se
teste sans modèle, sans vidéo et sans OpenCV.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import hypot, isfinite
from pathlib import Path
from typing import Literal

from .config import VEHICLE_CLASSES
from .contracts import FrameResult

type Point = tuple[float, float]
type Record = dict[str, object]

UNKNOWN_CLASS = "unknown"
"""Catégorie publiée lorsqu'aucune classe n'est connue (baseline OpenCV)."""

CATEGORY_NAMES: tuple[str, ...] = tuple(VEHICLE_CLASSES.values())
"""Les quatre catégories COCO suivies : car, motorcycle, bus, truck."""

DEFAULT_DIRECTIONS: tuple[str, str] = ("in", "out")
RepeatPolicy = Literal["once_per_track", "once_per_direction"]


def _finite_point(name: str, value: object) -> Point:
    if (
        not isinstance(value, (tuple, list))
        or len(value) != 2
        or not all(type(c) in (int, float) and isfinite(c) for c in value)
    ):
        raise ValueError(f"{name} doit être un couple (x, y) de nombres finis.")
    return (float(value[0]), float(value[1]))


def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


# --------------------------------------------------------------------------- #
# Ligne virtuelle
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class CountingLine:
    """Segment orienté ``start -> end`` exprimé en pixels de l'image source.

    ``directions[0]`` désigne le passage du côté négatif vers le côté positif,
    ``directions[1]`` le passage inverse. Dans le repère image (y vers le bas),
    pour une ligne tracée de gauche à droite, le côté positif est sous la ligne :
    ``directions[0]`` correspond donc à un déplacement vers le bas de l'image.
    """

    start: Point
    end: Point
    name: str = "ligne"
    directions: tuple[str, str] = DEFAULT_DIRECTIONS

    def __post_init__(self) -> None:
        object.__setattr__(self, "start", _finite_point("start", self.start))
        object.__setattr__(self, "end", _finite_point("end", self.end))
        if self.length == 0:
            raise ValueError("La ligne doit relier deux points distincts.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name doit être une chaîne non vide.")
        if (
            not isinstance(self.directions, tuple)
            or len(self.directions) != 2
            or not all(isinstance(d, str) and d.strip() for d in self.directions)
            or self.directions[0] == self.directions[1]
        ):
            raise ValueError("directions doit contenir deux libellés distincts et non vides.")

    @property
    def length(self) -> float:
        return hypot(self.end[0] - self.start[0], self.end[1] - self.start[1])

    def signed_distance(self, point: Point) -> float:
        """Distance signée du point à la droite porteuse, en pixels."""
        (ax, ay), (bx, by) = self.start, self.end
        return _cross(bx - ax, by - ay, point[0] - ax, point[1] - ay) / self.length

    def intersection(self, p0: Point, p1: Point) -> Point | None:
        """Point où le trajet ``p0 -> p1`` coupe le segment, sinon ``None``."""
        (ax, ay), (bx, by) = self.start, self.end
        rx, ry = bx - ax, by - ay
        sx, sy = p1[0] - p0[0], p1[1] - p0[1]
        denominator = _cross(rx, ry, sx, sy)
        if denominator == 0:
            return None
        qx, qy = p0[0] - ax, p0[1] - ay
        t = _cross(qx, qy, sx, sy) / denominator  # position le long de la ligne
        u = _cross(qx, qy, rx, ry) / denominator  # position le long du trajet
        if not (0.0 <= t <= 1.0 and 0.0 <= u <= 1.0):
            return None
        return (ax + t * rx, ay + t * ry)

    def direction_for(self, previous_side: int, new_side: int) -> str:
        return self.directions[0] if previous_side < new_side else self.directions[1]

    def to_dict(self) -> Record:
        return {
            "name": self.name,
            "start": list(self.start),
            "end": list(self.end),
            "directions": list(self.directions),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CountingLine:
        directions = data.get("directions", DEFAULT_DIRECTIONS)
        if not isinstance(directions, (list, tuple)):
            raise ValueError("directions doit être une liste de deux libellés.")
        return cls(
            start=_finite_point("start", data.get("start")),
            end=_finite_point("end", data.get("end")),
            name=str(data.get("name", "ligne")),
            directions=tuple(directions),  # type: ignore[arg-type]
        )


# --------------------------------------------------------------------------- #
# Configuration, événements et bilan
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True, kw_only=True)
class CounterConfig:
    """Paramètres du compteur. Les valeurs par défaut sont à figer avant le test final."""

    line: CountingLine
    hysteresis_px: float = 4.0
    max_gap_frames: int = 30
    min_observations: int = 2
    repeat_policy: RepeatPolicy = "once_per_track"
    allowed_classes: tuple[str, ...] | None = None
    allowed_directions: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.line, CountingLine):
            raise ValueError("line doit être une CountingLine.")
        if type(self.hysteresis_px) not in (int, float) or not isfinite(self.hysteresis_px) or self.hysteresis_px < 0:
            raise ValueError("hysteresis_px doit être un nombre fini positif ou nul.")
        for name, minimum in (("max_gap_frames", 0), ("min_observations", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} doit être un entier supérieur ou égal à {minimum}.")
        if self.repeat_policy not in ("once_per_track", "once_per_direction"):
            raise ValueError("repeat_policy doit valoir 'once_per_track' ou 'once_per_direction'.")
        if self.allowed_classes is not None:
            if not isinstance(self.allowed_classes, tuple) or not self.allowed_classes or any(
                c not in (*CATEGORY_NAMES, UNKNOWN_CLASS) for c in self.allowed_classes
            ):
                raise ValueError("allowed_classes contient une catégorie inconnue.")
        if self.allowed_directions is not None:
            if not isinstance(self.allowed_directions, tuple) or not self.allowed_directions or any(
                d not in self.line.directions for d in self.allowed_directions
            ):
                raise ValueError("allowed_directions doit reprendre les libellés de la ligne.")

    def to_dict(self) -> Record:
        return {
            "line": self.line.to_dict(),
            "hysteresis_px": self.hysteresis_px,
            "max_gap_frames": self.max_gap_frames,
            "min_observations": self.min_observations,
            "repeat_policy": self.repeat_policy,
            "allowed_classes": list(self.allowed_classes) if self.allowed_classes else None,
            "allowed_directions": list(self.allowed_directions) if self.allowed_directions else None,
        }


@dataclass(frozen=True, slots=True)
class CrossingEvent:
    """Passage orienté d'une piste. Contrat P2 -> P1/P3."""

    frame_index: int
    timestamp_seconds: float
    track_id: int
    class_name: str
    direction: str
    position: Point
    line_name: str
    class_id: int | None = None

    def to_dict(self) -> Record:
        return {
            "frame_index": self.frame_index,
            "timestamp_seconds": self.timestamp_seconds,
            "track_id": self.track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "direction": self.direction,
            "position": list(self.position),
            "line_name": self.line_name,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> CrossingEvent:
        class_id = data.get("class_id")
        return cls(
            frame_index=int(data["frame_index"]),  # type: ignore[arg-type]
            timestamp_seconds=float(data["timestamp_seconds"]),  # type: ignore[arg-type]
            track_id=int(data["track_id"]),  # type: ignore[arg-type]
            class_name=str(data["class_name"]),
            direction=str(data["direction"]),
            position=_finite_point("position", data.get("position", (0.0, 0.0))),
            line_name=str(data.get("line_name", "ligne")),
            class_id=None if class_id is None else int(class_id),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class CountSummary:
    """Totaux calculés à partir des événements. Contrat P2 -> P3 (affichage, CSV)."""

    line_name: str
    directions: tuple[str, str]
    events: tuple[CrossingEvent, ...] = ()

    @property
    def total(self) -> int:
        return len(self.events)

    @property
    def categories(self) -> tuple[str, ...]:
        extra = sorted({e.class_name for e in self.events} - set(CATEGORY_NAMES))
        return (*CATEGORY_NAMES, *extra)

    @property
    def by_direction(self) -> dict[str, int]:
        counts = Counter(e.direction for e in self.events)
        return {d: counts.get(d, 0) for d in self.directions}

    @property
    def by_class(self) -> dict[str, int]:
        counts = Counter(e.class_name for e in self.events)
        return {c: counts.get(c, 0) for c in self.categories}

    @property
    def by_class_and_direction(self) -> dict[str, dict[str, int]]:
        counts = Counter((e.class_name, e.direction) for e in self.events)
        return {c: {d: counts.get((c, d), 0) for d in self.directions} for c in self.categories}

    def to_rows(self) -> list[Record]:
        """Lignes plates ``catégorie, sens, nombre`` prêtes pour un export CSV."""
        return [
            {"line_name": self.line_name, "class_name": c, "direction": d, "count": n}
            for c, per_direction in self.by_class_and_direction.items()
            for d, n in per_direction.items()
        ]

    def to_dict(self) -> Record:
        return {
            "line_name": self.line_name,
            "directions": list(self.directions),
            "total": self.total,
            "by_direction": self.by_direction,
            "by_class": self.by_class,
            "by_class_and_direction": self.by_class_and_direction,
            "events": [e.to_dict() for e in self.events],
        }


# --------------------------------------------------------------------------- #
# Compteur
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class _TrackState:
    side: int = 0
    point: Point | None = None
    last_frame: int = -1
    observations: int = 0
    class_votes: Counter[int] = field(default_factory=Counter)


class LineCounter:
    """Compteur à état d'une vidéo. Utilisable directement comme rappel ``on_frame``.

    >>> counter = LineCounter(CounterConfig(line=CountingLine((0, 100), (200, 100))))
    >>> # process_video(config, tracking=True, on_frame=counter)
    >>> # counter.summary().to_dict()
    """

    def __init__(self, config: CounterConfig) -> None:
        if not isinstance(config, CounterConfig):
            raise ValueError("config doit être une instance de CounterConfig.")
        self.config = config
        self.reset()

    # -- cycle de vie ------------------------------------------------------- #

    def reset(self) -> None:
        """Efface tout l'état : à appeler avant chaque nouvelle vidéo."""
        self._states: dict[int, _TrackState] = {}
        self._counted: dict[int, set[str]] = defaultdict(set)
        self._events: list[CrossingEvent] = []
        self._last_frame_index = -1
        self.ignored_crossings = 0

    @property
    def events(self) -> tuple[CrossingEvent, ...]:
        return tuple(self._events)

    def summary(self) -> CountSummary:
        return CountSummary(self.config.line.name, self.config.line.directions, self.events)

    # -- API pipeline -------------------------------------------------------- #

    def __call__(self, result: FrameResult) -> None:
        """Rappel ``on_frame`` : retourne ``None`` pour ne jamais interrompre le flux."""
        self.update(result)

    def update(self, result: FrameResult) -> tuple[CrossingEvent, ...]:
        """Traite une image et renvoie les événements nouveaux de cette image."""
        if not isinstance(result, FrameResult):
            raise ValueError("update attend un FrameResult.")
        if result.frame_index <= self._last_frame_index:
            raise ValueError("Les images doivent arriver dans l'ordre croissant ; appeler reset().")
        self._last_frame_index = result.frame_index
        new_events = []
        for vehicle in result.tracked_vehicles:
            event = self.observe(
                vehicle.track_id,
                vehicle.reference_point,
                result.frame_index,
                result.timestamp_seconds,
                class_id=vehicle.class_id,
                confidence=vehicle.confidence,
            )
            if event is not None:
                new_events.append(event)
        self._purge(result.frame_index)
        return tuple(new_events)

    # -- API bas niveau (utilisée aussi par la baseline) ---------------------- #

    def observe(
        self,
        track_id: int,
        point: Point,
        frame_index: int,
        timestamp_seconds: float,
        *,
        class_id: int | None = None,
        confidence: float = 1.0,
    ) -> CrossingEvent | None:
        """Enregistre une position de piste et renvoie l'événement éventuel."""
        point = _finite_point("point", point)
        config, line = self.config, self.config.line
        state = self._states.setdefault(track_id, _TrackState())
        if frame_index <= state.last_frame:
            raise ValueError(f"Position déjà reçue pour la piste {track_id} à l'image {frame_index}.")
        if state.last_frame >= 0 and frame_index - state.last_frame > config.max_gap_frames + 1:
            # Piste réapparue après une longue absence : l'ancienne position n'est plus fiable.
            state.side, state.point = 0, None
        state.last_frame = frame_index
        state.observations += 1
        if class_id is not None:
            state.class_votes[class_id] += max(float(confidence), 1e-6)

        distance = line.signed_distance(point)
        if abs(distance) <= config.hysteresis_px:
            return None  # bande morte : aucune décision
        side = 1 if distance > 0 else -1
        previous_side, previous_point = state.side, state.point
        state.side, state.point = side, point
        if previous_side == 0 or previous_side == side or previous_point is None:
            return None

        crossing = line.intersection(previous_point, point)
        if crossing is None:
            return None  # changement de côté en dehors du segment tracé
        direction = line.direction_for(previous_side, side)
        return self._emit(track_id, state, direction, crossing, frame_index, timestamp_seconds)

    # -- interne ------------------------------------------------------------ #

    def _emit(
        self,
        track_id: int,
        state: _TrackState,
        direction: str,
        position: Point,
        frame_index: int,
        timestamp_seconds: float,
    ) -> CrossingEvent | None:
        config = self.config
        already = self._counted[track_id]
        duplicate = bool(already) if config.repeat_policy == "once_per_track" else direction in already
        class_id = state.class_votes.most_common(1)[0][0] if state.class_votes else None
        class_name = VEHICLE_CLASSES.get(class_id, UNKNOWN_CLASS) if class_id is not None else UNKNOWN_CLASS
        if (
            duplicate
            or state.observations < config.min_observations
            or (config.allowed_directions is not None and direction not in config.allowed_directions)
            or (config.allowed_classes is not None and class_name not in config.allowed_classes)
        ):
            self.ignored_crossings += 1
            return None
        already.add(direction)
        event = CrossingEvent(
            frame_index=frame_index,
            timestamp_seconds=float(timestamp_seconds),
            track_id=track_id,
            class_name=class_name,
            direction=direction,
            position=(round(position[0], 2), round(position[1], 2)),
            line_name=config.line.name,
            class_id=class_id,
        )
        self._events.append(event)
        return event

    def _purge(self, frame_index: int) -> None:
        """Libère les positions des pistes perdues ; la mémoire des comptages est conservée."""
        limit = frame_index - self.config.max_gap_frames - 1
        for track_id in [t for t, s in self._states.items() if s.last_frame < limit]:
            state = self._states[track_id]
            state.side, state.point = 0, None


def count_frames(frames: Iterable[FrameResult], config: CounterConfig) -> CountSummary:
    """Compte une séquence complète de ``FrameResult`` (par ex. relue depuis un fichier)."""
    counter = LineCounter(config)
    for result in frames:
        counter.update(result)
    return counter.summary()


def save_events(events: Iterable[CrossingEvent], path: Path) -> None:
    """Écrit les événements au format JSON (UTF-8, indenté)."""
    payload = [e.to_dict() for e in events]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_events(path: Path) -> tuple[CrossingEvent, ...]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Le fichier d'événements doit contenir une liste JSON.")
    return tuple(CrossingEvent.from_dict(item) for item in data)
