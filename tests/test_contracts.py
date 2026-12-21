"""Exemples synthétiques des échanges entre vision, comptage et interface."""

import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from monprojet.contracts import (
    Detection,
    FrameResult,
    PipelineError,
    TrackedVehicle,
    VideoMetadata,
    VideoSummary,
)


@pytest.fixture
def detection():
    return Detection(2, "car", 0.91, (300.0, 210.0, 460.0, 350.0))


@pytest.fixture
def vehicle():
    return TrackedVehicle(
        class_id=2,
        class_name="car",
        confidence=0.91,
        bbox=(302.0, 210.0, 460.0, 349.0),
        track_id=17,
        frame_index=50,
        timestamp_seconds=2.0,
    )


@pytest.mark.parametrize(
    ("class_id", "name"), [(2, "car"), (3, "motorcycle"), (5, "bus"), (7, "truck")]
)
def test_detection_classes(detection, class_id, name):
    item = replace(detection, class_id=class_id, class_name=name)
    assert item.to_dict() == {
        "class_id": class_id, "class_name": name,
        "confidence": 0.91, "bbox": (300.0, 210.0, 460.0, 350.0),
    }


@pytest.mark.parametrize(("class_id", "name"), [(0, "person"), (2, "bus"), (2.0, "car")])
def test_invalid_class(detection, class_id, name):
    with pytest.raises(ValueError, match="class_"):
        replace(detection, class_id=class_id, class_name=name)


@pytest.mark.parametrize("score", [-0.1, 1.1, float("nan"), float("inf"), False])
def test_invalid_score(detection, score):
    with pytest.raises(ValueError, match="confidence"):
        replace(detection, confidence=score)


@pytest.mark.parametrize("bbox", [
    (0, 0, 0, 10), (3, 0, 2, 1), (0, 0, 1, 0), (0, 10, 1, 9),
    (-1, 1, 2, 3), (0, float("nan"), 2, 3), (0, 1, float("inf"), 3),
    (0, 1, 2), [0, 1, 2, 3], (0, 1, "2", 3),
])
def test_invalid_bbox(detection, bbox):
    with pytest.raises(ValueError, match="bbox"):
        replace(detection, bbox=bbox)


def test_reference_point_is_derived_and_immutable(vehicle):
    assert isinstance(vehicle, Detection)
    assert vehicle.reference_point == (381.0, 349.0)
    moved = replace(vehicle, bbox=(1.0, 0.0, 4.0, 12.0))
    assert moved.reference_point == (2.5, 12.0)
    assert moved.to_dict()["reference_point"] == (2.5, 12.0)
    with pytest.raises(FrozenInstanceError):
        vehicle.track_id = 4
    with pytest.raises(TypeError):
        replace(vehicle, reference_point=(0.0, 0.0))


@pytest.mark.parametrize("track_id", [0, -1, True, 1.5])
def test_invalid_track_id(vehicle, track_id):
    with pytest.raises(ValueError, match="track_id"):
        replace(vehicle, track_id=track_id)


@pytest.mark.parametrize(("index", "time"), [
    (-1, 0.0), (0, 1.0), (1, -1.0), (1, float("nan")), (1.5, 0.5),
])
def test_invalid_frame_position(vehicle, index, time):
    with pytest.raises(ValueError):
        FrameResult(index, time)
    with pytest.raises(ValueError):
        replace(vehicle, frame_index=index, timestamp_seconds=time)


def test_empty_frames_and_independent_exports():
    first = FrameResult(0, 0.0)
    second = FrameResult(1, 0.04)
    assert first.detections == second.detections == ()
    assert first.tracked_vehicles == second.tracked_vehicles == ()
    exported = first.to_dict()
    exported["detections"].append("changed")
    assert first.to_dict()["detections"] == second.to_dict()["detections"] == []


def test_unconfirmed_detection(detection):
    result = FrameResult(0, 0.0, detections=(detection,))
    assert result.detections == (detection,)
    assert result.tracked_vehicles == ()


def test_frame_serialization(detection, vehicle):
    result = FrameResult(50, 2.0, (detection,), (vehicle,))
    data = json.loads(json.dumps(result.to_dict(), allow_nan=False))
    assert data["tracked_vehicles"][0]["reference_point"] == [381.0, 349.0]
    assert data["detections"][0]["bbox"] == [300.0, 210.0, 460.0, 350.0]
    assert set(data) == {"frame_index", "timestamp_seconds", "detections", "tracked_vehicles"}


def test_frame_rejects_duplicate_or_misaligned_tracks(vehicle):
    with pytest.raises(ValueError, match="track_id"):
        FrameResult(50, 2.0, tracked_vehicles=(vehicle, vehicle))
    with pytest.raises(ValueError, match="index"):
        FrameResult(51, 2.0, tracked_vehicles=(vehicle,))
    with pytest.raises(ValueError, match="temps"):
        FrameResult(50, 2.1, tracked_vehicles=(vehicle,))


@pytest.mark.parametrize("name", ["detections", "tracked_vehicles"])
def test_no_mutable_collections(name):
    with pytest.raises(ValueError, match=name):
        FrameResult(0, 0.0, **{name: []})


def test_unknown_frame_count():
    metadata = VideoMetadata(1280, 720, 59.94)
    assert metadata.frame_count is None
    assert metadata.duration_seconds is None
    assert metadata.to_dict()["duration_seconds"] is None


@pytest.mark.parametrize(("name", "value"), [
    ("width", 0), ("height", -1), ("fps", 0), ("fps", float("inf")), ("frame_count", 0),
])
def test_invalid_metadata(name, value):
    with pytest.raises(ValueError, match=name):
        replace(VideoMetadata(1280, 720, 25.0), **{name: value})


def test_summary_distinguishes_source_duration_processed_duration_and_elapsed_time():
    metadata = VideoMetadata(1280, 720, 25.0, 500)
    output = Path("results/test.mp4")
    summary = VideoSummary(metadata, 75, 12.0, output, iou_applied=False)
    data = json.loads(json.dumps(summary.to_dict(), allow_nan=False))
    assert data["metadata"]["duration_seconds"] == 20.0
    assert data["duration_seconds"] == 3.0
    assert data["elapsed_seconds"] == 12.0
    assert data["processing_fps"] == 6.25
    assert data["output_path"] == str(output)
    assert data["iou_applied"] is False
    assert replace(summary, elapsed_seconds=0.0).processing_fps is None


@pytest.mark.parametrize(("frames", "elapsed"), [(0, 1.0), (1, -1.0), (1, float("nan"))])
def test_invalid_summary(frames, elapsed):
    with pytest.raises(ValueError):
        VideoSummary(VideoMetadata(1280, 720, 25.0), frames, elapsed)


def test_pipeline_error_is_distinct_from_empty_frame():
    with pytest.raises(PipelineError, match="Image illisible") as caught:
        raise PipelineError("read", "Image illisible", frame_index=0)
    assert caught.value.to_dict() == {
        "stage": "read", "frame_index": 0, "message": "Image illisible",
    }
    assert PipelineError("model", "Poids absents").frame_index is None


@pytest.mark.parametrize(("stage", "message", "index"), [
    ("unknown", "Erreur", None), ("read", " ", 0), ("track", "Erreur", -1),
])
def test_invalid_error(stage, message, index):
    with pytest.raises(ValueError):
        PipelineError(stage, message, index)
