"""Paramètres de vision et vérification explicite des ressources locales."""

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "yolo" / "yolo26n.pt"
CLIPS_DIR = PROJECT_ROOT / "data" / "clips"
RESULTS_DIR = PROJECT_ROOT / "results"
VEHICLE_CLASSES = MappingProxyType({2: "car", 3: "motorcycle", 5: "bus", 7: "truck"})


def validate_integer(name: str, value: int, *, minimum: int = 1) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} doit être un entier supérieur ou égal à {minimum}.")


def validate_threshold(name: str, value: float) -> None:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} doit être un nombre fini entre 0 et 1 inclus.")


@dataclass(frozen=True, slots=True, kw_only=True)
class TrackerConfig:
    """Paramètres du profil ByteTrack livré avec Ultralytics 8.4.63."""

    config_name: ClassVar[str] = "bytetrack.yaml"
    tracker_type: Literal["bytetrack"] = "bytetrack"
    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.10
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.80
    fuse_score: bool = True

    def __post_init__(self) -> None:
        if self.tracker_type != "bytetrack":
            raise ValueError("tracker_type doit être 'bytetrack'.")
        for name in ("track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh"):
            validate_threshold(name, getattr(self, name))
        if self.track_low_thresh >= self.track_high_thresh:
            raise ValueError("track_low_thresh doit être inférieur à track_high_thresh.")
        validate_integer("track_buffer", self.track_buffer, minimum=0)
        if type(self.fuse_score) is not bool:
            raise ValueError("fuse_score doit être un booléen.")


def _project_path(path: Path) -> Path:
    """Ancre les chemins relatifs sans consulter les fichiers cibles."""
    if not isinstance(path, Path) or (path.anchor and not path.is_absolute()):
        raise ValueError("Un chemin Path absolu ou relatif au projet est attendu.")
    return PROJECT_ROOT / path


def _check_input(name: str, path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{name} doit désigner un fichier existant : {path}")
    if not os.access(path, os.R_OK):
        raise PermissionError(f"{name} est illisible : {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"{name} désigne un fichier vide : {path}")


@dataclass(frozen=True, slots=True, kw_only=True)
class AppConfig:
    """Configuration d'une exécution. La vidéo reste facultative pour une image seule."""

    model_path: Path = MODEL_PATH
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    image_size: int = 640
    device: Literal["cpu", "cuda:0"] = "cpu"
    vehicle_classes: tuple[int, ...] = tuple(VEHICLE_CLASSES)
    max_detections: int = 300
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    video_path: Path | None = None
    output_path: Path | None = None
    annotate: bool = True
    max_frames: int | None = None
    fourcc: str = "mp4v"

    def __post_init__(self) -> None:
        validate_threshold("confidence_threshold", self.confidence_threshold)
        validate_threshold("iou_threshold", self.iou_threshold)
        validate_integer("image_size", self.image_size)
        validate_integer("max_detections", self.max_detections)
        if self.max_frames is not None:
            validate_integer("max_frames", self.max_frames)
        if self.device not in ("cpu", "cuda:0"):
            raise ValueError("device doit être 'cpu' ou 'cuda:0'.")
        if not isinstance(self.vehicle_classes, tuple) or not self.vehicle_classes:
            raise ValueError("vehicle_classes doit être un tuple non vide.")
        if any(type(c) is not int or c not in VEHICLE_CLASSES for c in self.vehicle_classes):
            raise ValueError("vehicle_classes accepte uniquement les identifiants 2, 3, 5 et 7.")
        if len(set(self.vehicle_classes)) != len(self.vehicle_classes):
            raise ValueError("vehicle_classes contient des doublons.")
        if not isinstance(self.tracker, TrackerConfig):
            raise ValueError("tracker doit être une instance de TrackerConfig.")
        if type(self.annotate) is not bool:
            raise ValueError("annotate doit être un booléen.")
        if not isinstance(self.fourcc, str) or len(self.fourcc) != 4 or not (
            self.fourcc.isascii() and self.fourcc.isalnum()
        ):
            raise ValueError("fourcc doit contenir quatre caractères alphanumériques ASCII.")

        extensions = {"model_path": ".pt", "video_path": ".mp4", "output_path": ".mp4"}
        for name, suffix in extensions.items():
            path = getattr(self, name)
            if path is None and name != "model_path":
                continue
            if not isinstance(path, Path) or path.suffix.lower() != suffix:
                raise ValueError(f"{name} doit être un chemin Path vers un fichier {suffix}.")
            object.__setattr__(self, name, _project_path(path))
        if self.output_path is not None:
            if self.video_path is None or self.output_path == self.video_path:
                raise ValueError("output_path nécessite un video_path distinct.")
            if not self.output_path.is_relative_to(RESULTS_DIR) or ".." in self.output_path.parts:
                raise ValueError("output_path doit rester sous results/.")

    @classmethod
    def from_toml(cls, path: Path) -> "AppConfig":
        """Lit les paramètres uniquement sur demande, sans dépendance externe."""
        with _project_path(path).open("rb") as source:
            values = tomllib.load(source)
        for name in ("model_path", "video_path", "output_path"):
            if name in values:
                if not isinstance(values[name], str):
                    raise ValueError(f"{name} doit être une chaîne dans le fichier TOML.")
                values[name] = Path(values[name])
        if "vehicle_classes" in values:
            if not isinstance(values["vehicle_classes"], list):
                raise ValueError("vehicle_classes doit être un tableau TOML.")
            values["vehicle_classes"] = tuple(values["vehicle_classes"])
        if "tracker" in values:
            if not isinstance(values["tracker"], dict):
                raise ValueError("tracker doit être une table TOML.")
            values["tracker"] = TrackerConfig(**values["tracker"])
        return cls(**values)

    def validate_model(self) -> None:
        """Vérifie les poids locaux sans les charger."""
        _check_input("model_path", self.model_path)

    def validate_resources(self) -> None:
        """Vérifie les entrées et la destination d'un traitement vidéo sans écriture."""
        if self.video_path is None:
            raise ValueError("video_path est obligatoire pour traiter une vidéo.")
        self.validate_model()
        _check_input("video_path", self.video_path)
        output = self.output_path
        if output is None:
            return
        if output.is_symlink() or output.exists():
            raise FileExistsError(f"output_path existe déjà : {output}")
        if not output.resolve().is_relative_to(RESULTS_DIR.resolve()):
            raise ValueError("output_path sort de results/ après résolution des liens.")
        if not output.parent.is_dir():
            raise FileNotFoundError(f"Dossier parent de output_path absent : {output.parent}")
        if not os.access(output.parent, os.W_OK):
            raise PermissionError(f"Écriture impossible pour output_path dans {output.parent}")
