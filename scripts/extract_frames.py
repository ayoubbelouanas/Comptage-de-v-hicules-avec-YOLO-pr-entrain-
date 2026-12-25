"""Extraire des images espacées pour préparer un jeu de données annoté."""
import argparse
import hashlib
import json
from math import ceil, isfinite
from pathlib import Path
from urllib.parse import urlparse

import cv2

from monprojet import __version__
from monprojet.config import RESULTS_DIR


def sample_indices(fps: float, interval: float = 3.0):
    """Indices croissants, au premier instant disponible après chaque intervalle."""
    if not isfinite(fps) or fps <= 0 or not isfinite(interval) or interval <= 0:
        raise ValueError("La cadence et l’intervalle doivent être positifs et finis.")
    previous = -1
    step = 0
    while True:
        index = max(previous + 1, ceil(step * interval * fps - 1e-9))
        yield index
        previous = index
        step += 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_frames(
    video: Path, output: Path, *, interval: float = 3.0,
    source_url: str | None = None, license_note: str | None = None,
    citation_key: str | None = None,
) -> dict:
    """Extrait des candidats sans modifier la vidéo ni le pipeline de comptage."""
    if not video.is_file():
        raise FileNotFoundError(video)
    if source_url and urlparse(source_url).scheme not in {"http", "https"}:
        raise ValueError("La source doit être une URL HTTP ou HTTPS.")
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError("Vidéo illisible.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        indices = sample_indices(fps, interval)
        next_index = next(indices)
        digest = sha256_file(video)
        output.mkdir(parents=True, exist_ok=False)
        frames = []
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index == next_index:
                filename = f"frame_{index:08d}.jpg"
                if not cv2.imwrite(str(output / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    raise OSError(f"Écriture impossible : {filename}")
                frames.append({"file": filename, "frame_index": index, "seconds": index / fps})
                next_index = next(indices)
            index += 1
        if not frames:
            raise ValueError("Aucune image décodable dans la vidéo.")
        manifest = {
            "project_version": __version__, "video": video.name, "video_sha256": digest,
            "fps": fps, "interval_seconds": interval, "source_url": source_url,
            "license": license_note or "À confirmer", "citation_key": citation_key,
            "frames": frames,
        }
        (output / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return manifest
    finally:
        capture.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--interval", type=float, default=3.0, help="Intervalle en secondes")
    parser.add_argument("--source-url", help="Lien original vérifié de la vidéo")
    parser.add_argument("--license", dest="license_note", help="Licence vérifiée de la vidéo")
    parser.add_argument("--citation-key", help="Clé bibliographique du document source")
    args = parser.parse_args()
    output = args.output or RESULTS_DIR / "frame_samples" / f"{args.video.stem}-{args.interval:g}s"
    try:
        result = extract_frames(
            args.video, output, interval=args.interval, source_url=args.source_url,
            license_note=args.license_note, citation_key=args.citation_key,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Extraction impossible : {exc}\n")
    print(f"{len(result['frames'])} images extraites dans {output}")


if __name__ == "__main__":
    main()
