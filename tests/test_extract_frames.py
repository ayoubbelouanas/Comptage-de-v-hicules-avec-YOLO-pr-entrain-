"""Validation de l'échantillonnage temporel et de sa traçabilité."""
from itertools import islice
import json

import cv2
import numpy as np
import pytest

from monprojet import __version__
from scripts.extract_frames import extract_frames, sample_indices


def test_indices_at_integer_and_fractional_fps():
    assert list(islice(sample_indices(25), 4)) == [0, 75, 150, 225]
    assert list(islice(sample_indices(59.94), 4)) == [0, 180, 360, 540]


@pytest.mark.parametrize(("fps", "interval"), [(0, 3), (25, 0), (float("nan"), 3)])
def test_invalid_sampling(fps, interval):
    with pytest.raises(ValueError):
        next(sample_indices(fps, interval))


def test_extract_manifest(tmp_path):
    video = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (200, 120))
    if not writer.isOpened():
        pytest.skip("Encodeur MP4 indisponible.")
    for _ in range(65):
        writer.write(np.zeros((120, 200, 3), dtype=np.uint8))
    writer.release()
    target = tmp_path / "frames"
    result = extract_frames(video, target, source_url="https://example.org/video")
    assert [f["frame_index"] for f in result["frames"]] == [0, 30, 60]
    assert [f["seconds"] for f in result["frames"]] == [0, 3, 6]
    assert result["project_version"] == __version__
    assert len(result["video_sha256"]) == 64
    assert json.loads((target / "manifest.json").read_text(encoding="utf-8")) == result
    assert all((target / f["file"]).is_file() for f in result["frames"])
    with pytest.raises(FileExistsError):
        extract_frames(video, target)
