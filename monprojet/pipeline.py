"""Lecture séquentielle, détection, suivi ByteTrack et sortie MP4 facultatifs."""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain, islice
from math import isclose, isfinite
from pathlib import Path
from shutil import disk_usage
from tempfile import NamedTemporaryFile
from time import perf_counter
from typing import Literal, Protocol

import cv2
import numpy as np

from .config import RESULTS_DIR, AppConfig
from .contracts import (
    Detection, FrameResult, PipelineError, PipelineStage, VideoMetadata, VideoSummary,
)
from .detector import Frame, VehicleDetector, annotate, annotate_tracks
from .tracker import VehicleTracker

type StopReason = Literal["end_of_stream", "max_frames", "consumer"]


class Detector(Protocol):
    """Interface minimale pour réutiliser YOLO ou injecter un double de test."""

    def load(self) -> None: ...
    def detect(self, frame: Frame) -> tuple[Detection, ...]: ...


@dataclass(frozen=True, slots=True)
class VideoProgress:
    """Instantané après une image, puis une dernière fois à la fermeture du flux."""

    processed_frames: int
    total_frames: int | None
    elapsed_seconds: float
    load_seconds: float
    detection_seconds: float
    stop_reason: StopReason | None = None
    tracking_seconds: float = 0.0

    @property
    def frame_index(self) -> int:
        return self.processed_frames - 1

    @property
    def percentage(self) -> float | None:
        if self.stop_reason is not None:
            return 100.0 if self.stop_reason != "consumer" else None
        if self.total_frames is None:
            return None
        return min(99.0, self.processed_frames * 100 / self.total_frames)


@contextmanager
def _stage(stage: PipelineStage, index: int | None = None) -> Iterator[None]:
    """Conserve la cause initiale et ajoute l'index aux erreurs du détecteur."""
    try:
        yield
    except PipelineError as exc:
        if stage == "callback":
            raise PipelineError(stage, exc.message, index) from exc
        if exc.frame_index is None and index is not None:
            raise PipelineError(exc.stage, exc.message, index) from exc
        raise
    except Exception as exc:
        raise PipelineError(stage, f"Échec de l’étape {stage}. {exc}", index) from exc


def _metadata(capture: cv2.VideoCapture) -> VideoMetadata:
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    if not all(isfinite(v) and v > 0 and int(v) == v for v in (width, height)):
        raise ValueError("Dimensions vidéo invalides.")
    known = count is not None and isfinite(count) and count > 0 and int(count) == count
    frame_count = int(count) if known else None
    return VideoMetadata(int(width), int(height), fps, frame_count)


def _check_frame(frame: Frame, metadata: VideoMetadata) -> None:
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        raise ValueError("Image absente ou de type différent de uint8.")
    if frame.shape != (metadata.height, metadata.width, 3):
        raise ValueError("Dimensions ou canaux incompatibles avec le flux BGR.")


def _frames(capture: cv2.VideoCapture, metadata: VideoMetadata) -> Iterator[Frame]:
    index = 0
    while True:
        with _stage("read", index):
            ok, frame = capture.read()
            if not ok:
                if index == 0:
                    raise ValueError("Première image illisible.")
                return  # OpenCV ne distingue pas toujours fin de flux et erreur de décodage.
            _check_frame(frame, metadata)
        yield frame
        del frame
        index += 1


@contextmanager
def open_video(video_path: Path) -> Iterator[tuple[VideoMetadata, Iterator[Frame]]]:
    """Ouvre et valide la première image. Toujours utiliser avec un bloc with."""
    with _stage("read"):
        if not video_path.is_file() or not video_path.stat().st_size:
            raise ValueError(f"Vidéo absente ou vide : {video_path}")
        capture = cv2.VideoCapture(str(video_path))
    try:
        with _stage("read"):
            if not capture.isOpened():
                raise ValueError(f"Ouverture vidéo impossible : {video_path}")
            metadata = _metadata(capture)
            frames = _frames(capture, metadata)
            # Restituer la première image déjà décodée, sans lecture ni recherche supplémentaire.
            sequence = chain((next(frames),), frames)
        yield metadata, sequence
    finally:
        with _stage("read"):
            capture.release()


def _check_space(parent: Path, metadata: VideoMetadata) -> None:
    # Marge pour la finalisation du conteneur et une image BGR non compressée.
    if disk_usage(parent).free < 64 * 1024**2 + metadata.width * metadata.height * 3:
        raise OSError("Espace disque insuffisant pour écrire la vidéo.")


def _verify_output(path: Path, source: VideoMetadata, written: int) -> None:
    """VideoWriter.write ne signale pas tous les échecs d'encodage."""
    check = cv2.VideoCapture(str(path))
    try:
        if not check.isOpened():
            raise OSError("Sortie MP4 illisible après fermeture.")
        actual = _metadata(check)
        if (actual.width, actual.height) != (source.width, source.height):
            raise OSError("Dimensions de sortie incorrectes.")
        if not isclose(actual.fps, source.fps, abs_tol=0.01):
            raise OSError("Cadence de sortie incorrecte.")
        if actual.frame_count != written:
            raise OSError("Nombre d’images encodées incohérent.")
        ok, first = check.read()
        if not ok:
            raise OSError("Première image de sortie illisible.")
        _check_frame(first, source)
    finally:
        check.release()


@contextmanager
def _temporary_mp4(parent: Path) -> Iterator[Path]:
    """Réserve un fichier exclusif dans le dossier cible, sans créer de sous-dossier."""
    with _stage("write"):
        with NamedTemporaryFile(dir=parent, prefix=".video-", suffix=".mp4", delete=False) as tmp:
            partial = Path(tmp.name)
    try:
        yield partial
    finally:
        with _stage("write"):
            partial.unlink(missing_ok=True)


@contextmanager
def _output(
    config: AppConfig, metadata: VideoMetadata,
) -> Iterator[Callable[[Frame, int], None] | None]:
    output = config.output_path
    if output is None:
        yield None
        return

    with _stage("write"):
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Destination déjà présente : {output}")
        if not output.resolve().is_relative_to(RESULTS_DIR.resolve()) or not output.parent.is_dir():
            raise ValueError("Dossier de sortie absent ou hors de results/.")
        if metadata.width % 2 or metadata.height % 2:
            raise ValueError("L’encodage MP4 exige ici des dimensions paires pour éviter un rognage.")
        _check_space(output.parent, metadata)

    with _temporary_mp4(output.parent) as partial:
        with _stage("write"):
            writer = cv2.VideoWriter(
                str(partial), cv2.VideoWriter_fourcc(*config.fourcc), metadata.fps,
                (metadata.width, metadata.height),
            )
        written = 0

        def write(frame: Frame, index: int) -> None:
            nonlocal written
            with _stage("write", index):
                _check_frame(frame, metadata)
                _check_space(output.parent, metadata)
                if writer.write(frame) is False:
                    raise OSError("Échec de l’écriture d’une image.")
                written += 1

        try:
            with _stage("write"):
                if not writer.isOpened():
                    raise OSError(f"Encodeur indisponible pour {config.fourcc}.")
            yield write
        finally:
            with _stage("write"):
                writer.release()

        with _stage("write"):
            _verify_output(partial, metadata, written)
            # Publication sans écrasement, même si la destination vient d'apparaître.
            if os.name == "nt":
                partial.rename(output)
            else:
                os.link(partial, output)


def process_video(
    config: AppConfig, *,
    detector: Detector | None = None,
    tracking: bool = False,
    on_start: Callable[[VideoMetadata], None] | None = None,
    on_frame: Callable[[FrameResult], bool | None] | None = None,
    on_preview: Callable[[int, Frame], None] | None = None,
    on_progress: Callable[[VideoProgress], None] | None = None,
) -> VideoSummary:
    """Traite le flux en ordre. Retourner False depuis on_frame termine après l'image courante."""
    if config.video_path is None:
        raise PipelineError("config", "video_path est obligatoire pour traiter une vidéo.")
    if type(tracking) is not bool:
        raise PipelineError("config", "tracking doit être un booléen.")
    engine = VehicleDetector(config) if detector is None else detector
    start = perf_counter()
    processed = 0
    detection_seconds = 0.0
    tracking_seconds = 0.0
    reason: StopReason = "end_of_stream"
    with open_video(config.video_path) as (metadata, frames):
        limits = [n for n in (metadata.frame_count, config.max_frames) if n is not None]
        target = min(limits, default=None)
        with _stage("callback"):
            if on_start is not None:
                on_start(metadata)
        with _output(config, metadata) as write:
            load_start = perf_counter()
            with _stage("model"):
                engine.load()
            load_seconds = perf_counter() - load_start
            tracker = None
            if tracking:
                with _stage("track"):
                    tracker = VehicleTracker(
                        config.tracker, metadata.fps, width=metadata.width, height=metadata.height,
                    )
            for index, frame in enumerate(islice(frames, config.max_frames)):
                timestamp = index / metadata.fps
                with _stage("detect", index):
                    before = perf_counter()
                    detections = engine.detect(frame)
                    detection_seconds += perf_counter() - before
                tracks = ()
                if tracker is not None:
                    with _stage("track", index):
                        before = perf_counter()
                        tracks = tracker.update(detections, index, timestamp)
                        tracking_seconds += perf_counter() - before
                with _stage("track" if tracking else "detect", index):
                    result = FrameResult(index, timestamp, detections, tracks)

                if write is not None or on_preview is not None:
                    with _stage("annotate", index):
                        if not config.annotate:
                            view = frame.copy()
                        elif tracking:
                            view = annotate_tracks(frame, tracks)
                        else:
                            view = annotate(frame, detections)
                    if write is not None:
                        write(view, index)
                    with _stage("callback", index):
                        if on_preview is not None:
                            on_preview(index, view)
                    del view

                processed += 1
                with _stage("callback", index):
                    stop = on_frame is not None and on_frame(result) is False
                    if on_progress is not None:
                        on_progress(VideoProgress(
                            processed, target, perf_counter() - start - load_seconds,
                            load_seconds, detection_seconds, tracking_seconds=tracking_seconds,
                        ))
                del frame, detections, tracks, result
                if stop:
                    reason = "consumer"
                    break
                if processed == config.max_frames:
                    reason = "max_frames"

    elapsed = perf_counter() - start - load_seconds
    if on_progress is not None:
        with _stage("callback", processed - 1):
            on_progress(VideoProgress(
                processed, target, elapsed, load_seconds, detection_seconds, reason, tracking_seconds,
            ))
    return VideoSummary(
        metadata, processed, elapsed, config.output_path,
        iou_applied=False if getattr(engine, "end_to_end", None) is True else None,
    )
