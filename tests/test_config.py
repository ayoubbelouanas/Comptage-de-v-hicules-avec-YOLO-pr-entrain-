"""Contrôles de la configuration sans poids réels ni décodage vidéo."""

import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from monprojet import config
from monprojet.config import AppConfig, TrackerConfig


def test_defaults():
    settings = AppConfig()
    root = Path(__file__).resolve().parents[1]
    assert config.PROJECT_ROOT == root
    assert config.CLIPS_DIR == root / "data" / "clips"
    assert config.RESULTS_DIR == root / "results"
    assert settings.model_path == root / "yolo" / "yolo26n.pt"
    assert settings.confidence_threshold == 0.25
    assert settings.iou_threshold == 0.45
    assert settings.image_size == 640
    assert settings.device == "cpu"
    assert settings.max_detections == 300
    assert settings.vehicle_classes == (2, 3, 5, 7)
    assert settings.video_path is settings.output_path is settings.max_frames is None
    assert settings.annotate and settings.fourcc == "mp4v"
    assert settings.tracker.config_name == "bytetrack.yaml"
    assert asdict(settings.tracker) == {
        "tracker_type": "bytetrack",
        "track_high_thresh": 0.25,
        "track_low_thresh": 0.10,
        "new_track_thresh": 0.25,
        "track_buffer": 30,
        "match_thresh": 0.8,
        "fuse_score": True,
    }


def test_cpu_imports_without_third_party_packages(tmp_path):
    # -I -S isole le processus des paquets installés, y compris torch et ultralytics.
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from monprojet.config import AppConfig
from monprojet.contracts import FrameResult
assert AppConfig().device == "cpu"
assert not FrameResult(0, 0.0).detections
assert not {"torch", "cv2", "ultralytics", "numpy"}.intersection(sys.modules)
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", code, str(config.PROJECT_ROOT)],
        cwd=tmp_path,
        check=True,
    )
    assert not list(tmp_path.iterdir())


def test_relative_paths_do_not_depend_on_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = AppConfig(
        video_path=Path("data/clips/test.mp4"), output_path=Path("results/out.mp4")
    )
    assert settings.video_path == config.CLIPS_DIR / "test.mp4"
    assert settings.output_path == config.RESULTS_DIR / "out.mp4"
    assert settings.model_path == config.MODEL_PATH
    assert not list(tmp_path.iterdir())


def test_custom_settings_from_toml(tmp_path):
    source = tmp_path / "settings.toml"
    source.write_text(
        """
model_path = "weights/test.pt"
video_path = "input.mp4"
confidence_threshold = 0.1
iou_threshold = 0.6
device = "cuda:0"
image_size = 320
vehicle_classes = [3, 7]
max_detections = 15
annotate = false
max_frames = 5
fourcc = "avc1"
[tracker]
track_buffer = 8
fuse_score = false
""",
        encoding="utf-8",
    )
    assert AppConfig.from_toml(source) == AppConfig(
        model_path=config.PROJECT_ROOT / "weights/test.pt",
        video_path=config.PROJECT_ROOT / "input.mp4",
        confidence_threshold=0.1,
        iou_threshold=0.6,
        device="cuda:0",
        image_size=320,
        vehicle_classes=(3, 7),
        max_detections=15,
        annotate=False,
        max_frames=5,
        fourcc="avc1",
        tracker=TrackerConfig(track_buffer=8, fuse_score=False),
    )


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_inclusive_thresholds(value):
    AppConfig(confidence_threshold=value, iou_threshold=value)


@pytest.mark.parametrize("name", ["confidence_threshold", "iou_threshold"])
@pytest.mark.parametrize("value", [-0.1, 1.01, float("nan"), float("inf"), True, "0.5"])
def test_invalid_threshold(name, value):
    with pytest.raises(ValueError, match=name):
        AppConfig(**{name: value})


@pytest.mark.parametrize("name", ["image_size", "max_detections", "max_frames"])
@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_positive_integers(name, value):
    with pytest.raises(ValueError, match=name):
        AppConfig(**{name: value})


@pytest.mark.parametrize("value", [(), (2, 2), (0, 3), (2.0,), [2, 3]])
def test_invalid_classes(value):
    with pytest.raises(ValueError, match="vehicle_classes"):
        AppConfig(vehicle_classes=value)


@pytest.mark.parametrize(("name", "value"), [
    ("device", "gpu"), ("annotate", 1), ("fourcc", "x"), ("tracker", {}),
    ("video_path", Path("clip.avi")), ("model_path", Path("model.txt")),
    ("output_path", Path("out.mp4")), ("output_path", Path("results/../out.mp4")),
    ("output_path", Path("results/input.mp4")),
])
def test_inconsistent_settings(name, value):
    values = {"video_path": Path("results/input.mp4"), name: value}
    with pytest.raises(ValueError, match=name):
        AppConfig(**values)


@pytest.mark.parametrize(("name", "value"), [
    ("tracker_type", "other"), ("track_low_thresh", 0.25), ("track_high_thresh", 2),
    ("new_track_thresh", -1), ("match_thresh", float("nan")),
    ("track_buffer", -1), ("fuse_score", 1),
])
def test_invalid_tracker(name, value):
    with pytest.raises(ValueError, match=name):
        TrackerConfig(**{name: value})


@pytest.fixture
def resources(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    return AppConfig(
        model_path=tmp_path / "model.pt",
        video_path=tmp_path / "video.mp4",
        output_path=config.RESULTS_DIR / "out.mp4",
    )


def test_explicit_resource_checks(resources):
    with pytest.raises(FileNotFoundError, match="model_path"):
        resources.validate_resources()
    resources.model_path.touch()
    with pytest.raises(ValueError, match="model_path"):
        resources.validate_model()
    resources.model_path.write_bytes(b"weights")
    resources.validate_model()
    with pytest.raises(FileNotFoundError, match="video_path"):
        resources.validate_resources()
    resources.video_path.touch()
    with pytest.raises(ValueError, match="video_path"):
        resources.validate_resources()
    resources.video_path.write_bytes(b"video")
    replace(resources, output_path=None).validate_resources()
    with pytest.raises(FileNotFoundError, match="output_path"):
        resources.validate_resources()
    resources.output_path.parent.mkdir()
    resources.validate_resources()
    assert not resources.output_path.exists()
    resources.output_path.write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="output_path"):
        resources.validate_resources()
    assert resources.output_path.read_bytes() == b"existing"


def test_video_required_only_for_video_processing():
    with pytest.raises(ValueError, match="video_path"):
        AppConfig().validate_resources()
