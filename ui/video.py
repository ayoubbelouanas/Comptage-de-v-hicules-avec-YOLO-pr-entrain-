"""Lecture des aperçus et préparation des vidéos pour le navigateur."""
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np


@contextmanager
def video_source(upload, local_path: Path | None) -> Iterator[Path]:
    """Donne un chemin stable pendant l'exécution courante de Streamlit."""
    if upload is None:
        if local_path is None:
            raise ValueError("Aucune vidéo sélectionnée.")
        yield local_path
        return
    with TemporaryDirectory(prefix="vehicle-input-") as directory:
        path = Path(directory) / "input.mp4"
        path.write_bytes(upload.getbuffer())
        yield path


def read_preview(path: Path):
    """Retourne les métadonnées et la première image BGR décodable."""
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Impossible d'ouvrir cette vidéo.")
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError("La première image de la vidéo est illisible.")
        height, width = frame.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = frames / fps if fps > 0 and frames > 0 else None
        return {"width": width, "height": height, "fps": fps, "duration": duration}, frame
    finally:
        capture.release()


def preferred_video_codec(directory: Path, width: int, height: int, fps: float) -> str:
    """Vérifie si OpenCV peut produire du H.264 sur ce poste."""
    probe = directory / "codec-probe.mp4"
    writer = None
    capture = None
    try:
        writer = cv2.VideoWriter(
            str(probe), cv2.VideoWriter_fourcc(*"avc1"), fps, (width, height)
        )
        if not writer.isOpened():
            return "mp4v"
        writer.write(np.zeros((height, width, 3), dtype=np.uint8))
        writer.release()
        capture = cv2.VideoCapture(str(probe))
        ok, _ = capture.read()
        return "avc1" if ok else "mp4v"
    except (cv2.error, ValueError):
        return "mp4v"
    finally:
        if writer is not None:
            writer.release()
        if capture is not None:
            capture.release()
        probe.unlink(missing_ok=True)


def browser_video(path: Path, web_encoded: bool = False) -> tuple[bytes, bool]:
    """Essaie H.264 pour la lecture web et conserve le MP4 original en repli."""
    if web_encoded:
        return path.read_bytes(), True
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            ffmpeg = None
    if ffmpeg:
        target = path.with_name("web.mp4")
        try:
            subprocess.run(
                [ffmpeg, "-v", "error", "-y", "-i", str(path), "-an",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(target)],
                check=True, capture_output=True, timeout=600,
            )
            return target.read_bytes(), True
        except (OSError, subprocess.SubprocessError):
            pass
    return path.read_bytes(), False
