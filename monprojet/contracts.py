"""Données de vision indépendantes du moteur de détection et de l'interface."""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Literal, get_args

from .config import VEHICLE_CLASSES, validate_integer, validate_threshold

type BBox = tuple[float, float, float, float]
type Point = tuple[float, float]
type Record = dict[str, object]
PipelineStage = Literal[
    "config", "model", "read", "detect", "track", "annotate", "write", "callback"
]


def _validate_nonnegative(name: str, value: float) -> None:
    if type(value) not in (float, int) or not isfinite(value) or value < 0:
        raise ValueError(f"{name} doit être un nombre fini positif ou nul.")


def _validate_frame(frame_index: int, timestamp_seconds: float) -> None:
    validate_integer("frame_index", frame_index, minimum=0)
    _validate_nonnegative("timestamp_seconds", timestamp_seconds)
    if frame_index == 0 and timestamp_seconds != 0:
        raise ValueError("timestamp_seconds doit être nul pour la première image.")


@dataclass(frozen=True, slots=True)
class Detection:
    """Observation en pixels xyxy dans l'image source, sans identifiant de suivi."""

    class_id: int
    class_name: str
    confidence: float
    bbox: BBox

    def __post_init__(self) -> None:
        if type(self.class_id) is not int or self.class_id not in VEHICLE_CLASSES:
            raise ValueError("class_id doit être un identifiant de véhicule autorisé.")
        if not isinstance(self.class_name, str) or VEHICLE_CLASSES[self.class_id] != self.class_name:
            raise ValueError("class_name ne correspond pas à class_id.")
        validate_threshold("confidence", self.confidence)
        if not isinstance(self.bbox, tuple) or len(self.bbox) != 4:
            raise ValueError("bbox doit être un tuple (x1, y1, x2, y2).")
        for coordinate in self.bbox:
            _validate_nonnegative("bbox", coordinate)
        x1, y1, x2, y2 = self.bbox
        if x1 >= x2 or y1 >= y2:
            raise ValueError("bbox doit respecter x1 < x2 et y1 < y2.")

    def to_dict(self) -> Record:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class TrackedVehicle(Detection):
    """Observation associée à une piste locale à la session vidéo."""

    track_id: int
    frame_index: int
    timestamp_seconds: float

    def __post_init__(self) -> None:
        Detection.__post_init__(self)
        validate_integer("track_id", self.track_id)
        _validate_frame(self.frame_index, self.timestamp_seconds)

    @property
    def reference_point(self) -> Point:
        x1, _, x2, y2 = self.bbox
        return ((x1 + x2) / 2, y2)

    def to_dict(self) -> Record:
        return {**asdict(self), "reference_point": self.reference_point}


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    """Dimensions en pixels et cadence source en images par seconde."""

    width: int
    height: int
    fps: float
    frame_count: int | None = None

    def __post_init__(self) -> None:
        validate_integer("width", self.width)
        validate_integer("height", self.height)
        _validate_nonnegative("fps", self.fps)
        if self.fps == 0:
            raise ValueError("fps doit être strictement positif.")
        if self.frame_count is not None:
            validate_integer("frame_count", self.frame_count)

    @property
    def duration_seconds(self) -> float | None:
        return None if self.frame_count is None else self.frame_count / self.fps

    def to_dict(self) -> Record:
        return {**asdict(self), "duration_seconds": self.duration_seconds}


@dataclass(frozen=True, slots=True)
class FrameResult:
    """Résultat d'une image décodée. L'aperçu BGR est transmis séparément."""

    frame_index: int
    timestamp_seconds: float
    detections: tuple[Detection, ...] = ()
    tracked_vehicles: tuple[TrackedVehicle, ...] = ()

    def __post_init__(self) -> None:
        _validate_frame(self.frame_index, self.timestamp_seconds)
        if not isinstance(self.detections, tuple) or not all(
            isinstance(item, Detection) for item in self.detections
        ):
            raise ValueError("detections doit être un tuple de Detection.")
        if not isinstance(self.tracked_vehicles, tuple):
            raise ValueError("tracked_vehicles doit être un tuple de TrackedVehicle.")
        seen: set[int] = set()
        for vehicle in self.tracked_vehicles:
            if not isinstance(vehicle, TrackedVehicle):
                raise ValueError("tracked_vehicles doit contenir des TrackedVehicle.")
            if vehicle.frame_index != self.frame_index:
                raise ValueError("L'index de la piste diffère de celui de l'image.")
            if vehicle.timestamp_seconds != self.timestamp_seconds:
                raise ValueError("Le temps de la piste diffère de celui de l'image.")
            if vehicle.track_id in seen:
                raise ValueError("track_id doit être unique dans une image.")
            seen.add(vehicle.track_id)

    def to_dict(self) -> Record:
        return {
            "frame_index": self.frame_index,
            "timestamp_seconds": self.timestamp_seconds,
            "detections": [item.to_dict() for item in self.detections],
            "tracked_vehicles": [item.to_dict() for item in self.tracked_vehicles],
        }


@dataclass(frozen=True, slots=True)
class VideoSummary:
    """Bilan technique après traitement réussi, indépendant du comptage."""

    metadata: VideoMetadata
    processed_frames: int
    elapsed_seconds: float
    output_path: Path | None = None
    iou_applied: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, VideoMetadata):
            raise ValueError("metadata doit être une instance de VideoMetadata.")
        validate_integer("processed_frames", self.processed_frames)
        _validate_nonnegative("elapsed_seconds", self.elapsed_seconds)
        if self.output_path is not None and not isinstance(self.output_path, Path):
            raise ValueError("output_path doit être un Path ou None.")
        if self.iou_applied is not None and type(self.iou_applied) is not bool:
            raise ValueError("iou_applied doit être un booléen ou None.")

    @property
    def duration_seconds(self) -> float:
        return self.processed_frames / self.metadata.fps

    @property
    def processing_fps(self) -> float | None:
        return self.processed_frames / self.elapsed_seconds if self.elapsed_seconds else None

    def to_dict(self) -> Record:
        return {
            "metadata": self.metadata.to_dict(),
            "processed_frames": self.processed_frames,
            "elapsed_seconds": self.elapsed_seconds,
            "duration_seconds": self.duration_seconds,
            "processing_fps": self.processing_fps,
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "iou_applied": self.iou_applied,
        }


class PipelineError(Exception):
    """Interrompt le traitement tout en fournissant un contexte affichable."""

    def __init__(self, stage: PipelineStage, message: str, frame_index: int | None = None) -> None:
        if stage not in get_args(PipelineStage):
            raise ValueError(f"Étape du pipeline inconnue : {stage}")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message doit être une chaîne non vide.")
        if frame_index is not None:
            validate_integer("frame_index", frame_index, minimum=0)
        self.stage = stage
        self.message = message
        self.frame_index = frame_index
        super().__init__(message)

    def to_dict(self) -> Record:
        return {"stage": self.stage, "frame_index": self.frame_index, "message": self.message}
