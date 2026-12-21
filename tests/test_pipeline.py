"""Flux synthétiques et quatre extraits réels de cinq images au maximum."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from monprojet import config, pipeline
from monprojet.config import CLIPS_DIR, MODEL_PATH, VEHICLE_CLASSES, AppConfig
from monprojet.contracts import Detection, FrameResult, PipelineError, VideoMetadata
from monprojet.detector import VehicleDetector
from monprojet.pipeline import open_video, process_video


@pytest.fixture
def source(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"synthetic")
    directory = tmp_path / "results"
    directory.mkdir()
    monkeypatch.setattr(config, "RESULTS_DIR", directory)
    monkeypatch.setattr(pipeline, "RESULTS_DIR", directory)
    return AppConfig(video_path=path)


@pytest.fixture
def output(source):
    return replace(source, output_path=config.RESULTS_DIR / "demo.mp4")


@pytest.fixture
def frames():
    return [np.full((48, 64, 3), n, dtype=np.uint8) for n in range(4)]


@pytest.fixture
def capture(frames, monkeypatch):
    reader = Mock()
    reader.isOpened.return_value = True
    reader.properties = {
        cv2.CAP_PROP_FRAME_WIDTH: 64.0, cv2.CAP_PROP_FRAME_HEIGHT: 48.0,
        cv2.CAP_PROP_FPS: 25.0, cv2.CAP_PROP_FRAME_COUNT: 4.0,
    }
    reader.get.side_effect = reader.properties.__getitem__
    reader.read.side_effect = [(True, frame) for frame in frames] + [(False, None)]
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=reader))
    return reader


@pytest.fixture
def engine():
    fake = Mock(spec=["load", "detect"])
    fake.detect.return_value = ()
    return fake


@pytest.mark.parametrize(("limit", "count", "reads", "reason"), [
    (1, 1, 1, "max_frames"), (2, 2, 2, "max_frames"), (4, 4, 4, "max_frames"),
    (7, 4, 5, "end_of_stream"), (None, 4, 5, "end_of_stream"),
])
def test_sequential_processing(source, capture, frames, engine, limit, count, reads, reason):
    results, progress, opened = [], [], []

    def consume(result):
        assert capture.read.call_count == result.frame_index + 1
        results.append(result)

    with patch.object(cv2, "VideoWriter") as writer:
        summary = process_video(
            replace(source, max_frames=limit), detector=engine, on_start=opened.append,
            on_frame=consume, on_progress=progress.append,
        )
        writer.assert_not_called()
    assert opened == [VideoMetadata(64, 48, 25.0, 4)]
    assert summary.metadata == opened[0] and summary.metadata.duration_seconds == 4 / 25
    assert summary.processed_frames == count and summary.duration_seconds == count / 25
    assert summary.output_path is None and summary.iou_applied is None
    assert summary.processing_fps == pytest.approx(count / summary.elapsed_seconds)
    assert results == [FrameResult(i, i / 25) for i in range(count)]
    assert all(not item.tracked_vehicles for item in results)
    engine.load.assert_called_once_with()
    assert engine.detect.call_count == count
    assert all(call.args[0] is frames[i] for i, call in enumerate(engine.detect.call_args_list))
    assert capture.read.call_count == reads
    capture.release.assert_called_once()
    assert [p.frame_index for p in progress[:-1]] == list(range(count))
    assert [p.percentage for p in progress[:-1]] == [min(99, 100 * (i+1) / count) for i in range(count)]
    assert progress[-1].stop_reason == reason and progress[-1].percentage == 100
    assert progress[-1].elapsed_seconds == summary.elapsed_seconds
    assert 0 <= progress[-1].detection_seconds <= summary.elapsed_seconds


def test_default_detector_constructed_once(source, capture, engine):
    with patch.object(pipeline, "VehicleDetector", return_value=engine) as factory:
        process_video(source)
    factory.assert_called_once_with(source)
    engine.load.assert_called_once()
    assert engine.detect.call_count == 4


def test_timing_excludes_load_but_includes_callbacks(source, capture, engine, monkeypatch):
    clock = [0.0]

    def advance(seconds):
        clock[0] += seconds

    monkeypatch.setattr(pipeline, "perf_counter", lambda: clock[0])
    engine.load.side_effect = lambda: advance(10)
    engine.detect.side_effect = lambda frame: advance(0.25) or ()
    progress = []
    result = process_video(source, detector=engine, on_frame=lambda _: advance(0.75),
                           on_progress=progress.append)
    assert result.elapsed_seconds == 4 and result.processing_fps == 1
    assert progress[-1].load_seconds == 10 and progress[-1].detection_seconds == 1


@pytest.mark.parametrize("count", [None, 0.0, -1.0, float("nan"), float("inf"), 1.5])
def test_unknown_count(source, capture, engine, count):
    capture.properties[cv2.CAP_PROP_FRAME_COUNT] = count
    progress = []
    summary = process_video(source, detector=engine, on_progress=progress.append)
    assert summary.metadata.frame_count is summary.metadata.duration_seconds is None
    assert all(p.total_frames is None and p.percentage is None for p in progress[:-1])
    assert summary.processed_frames == 4


@pytest.mark.parametrize("declared", [0, 1, 100])
def test_declared_count_never_stops_reading(source, capture, engine, declared):
    capture.properties[cv2.CAP_PROP_FRAME_COUNT] = declared
    progress = []
    summary = process_video(replace(source, max_frames=3), detector=engine, on_progress=progress.append)
    assert progress[0].total_frames == (1 if declared == 1 else 3)
    assert summary.processed_frames == 3


@pytest.mark.parametrize("enabled", [True, False])
def test_multiple_detections_and_preview(source, capture, engine, frames, enabled):
    items = (Detection(2, "car", 0.8, (1, 1, 30, 20)), Detection(5, "bus", 0.6, (5, 8, 34, 35)))
    engine.detect.return_value = items
    results, previews = [], []
    with patch.object(pipeline, "annotate", wraps=pipeline.annotate) as annotate:
        process_video(
            replace(source, max_frames=1, annotate=enabled), detector=engine,
            on_frame=results.append, on_preview=lambda i, image: previews.append((i, image)),
        )
    assert results == [FrameResult(0, 0.0, items, ())]
    assert previews[0][0] == 0 and not np.shares_memory(previews[0][1], frames[0])
    assert bool(previews[0][1].any()) == enabled
    assert not frames[0].any() and annotate.call_count == int(enabled)


def test_no_drawing_without_consumer(source, capture, engine):
    with patch.object(pipeline, "annotate") as annotate:
        process_video(source, detector=engine)
    annotate.assert_not_called()


def test_early_reader_exit(source, capture):
    with open_video(source.video_path) as (meta, frames):
        assert meta.width == 64
        assert next(frames).shape == (48, 64, 3)
    capture.release.assert_called_once()
    assert capture.read.call_count == 1


def test_consumer_requests_stop(source, capture, engine):
    progress = []
    summary = process_video(source, detector=engine, on_frame=lambda r: r.frame_index < 1,
                            on_progress=progress.append)
    assert summary.processed_frames == capture.read.call_count == 2
    assert progress[-1].stop_reason == "consumer" and progress[-1].percentage is None
    capture.release.assert_called_once()


@pytest.mark.parametrize("kind", ["unset", "missing", "empty"])
def test_missing_input(source, engine, kind):
    if kind == "unset":
        source = AppConfig()
    elif kind == "empty":
        source.video_path.write_bytes(b"")
    else:
        source = replace(source, video_path=source.video_path.with_name("absent.mp4"))
    with pytest.raises(PipelineError) as error:
        process_video(source, detector=engine)
    assert error.value.stage == ("config" if kind == "unset" else "read")
    engine.load.assert_not_called()


def test_corrupt_file(source, engine):
    with pytest.raises(PipelineError) as error:
        process_video(source, detector=engine)
    assert error.value.stage == "read"
    engine.load.assert_not_called()


@pytest.mark.parametrize(("key", "value"), [
    (cv2.CAP_PROP_FRAME_WIDTH, 0), (cv2.CAP_PROP_FRAME_HEIGHT, -1),
    (cv2.CAP_PROP_FRAME_WIDTH, float("nan")), (cv2.CAP_PROP_FRAME_HEIGHT, 3.2),
    (cv2.CAP_PROP_FPS, 0), (cv2.CAP_PROP_FPS, -1), (cv2.CAP_PROP_FPS, float("inf")),
    (cv2.CAP_PROP_FPS, float("nan")),
])
def test_invalid_metadata(source, capture, engine, key, value):
    capture.properties[key] = value
    with pytest.raises(PipelineError) as error:
        process_video(source, detector=engine)
    assert error.value.stage == "read"
    capture.release.assert_called_once()
    engine.load.assert_not_called()


@pytest.mark.parametrize("issue", ["open", "first", "none", "channels", "dtype", "dimensions", "read"])
def test_bad_video(source, capture, engine, frames, issue):
    if issue == "open":
        capture.isOpened.return_value = False
    elif issue == "first":
        capture.read.side_effect = [(False, None)]
    else:
        bad = {
            "none": (True, None), "channels": (True, frames[0][:, :, 0]),
            "dtype": (True, frames[0].astype(float)), "dimensions": (True, frames[0][:2]),
            "read": cv2.error("Erreur de lecture"),
        }
        capture.read.side_effect = [(True, frames[0]), bad[issue]]
    with pytest.raises(PipelineError) as error:
        process_video(source, detector=engine)
    assert error.value.stage == "read"
    assert error.value.frame_index == {"open": None, "first": 0}.get(issue, 1)
    capture.release.assert_called_once()


@pytest.fixture
def writer(monkeypatch):
    sink = Mock()
    sink.isOpened.return_value = True
    sink.write.return_value = None

    def create(path, fourcc, fps, size):
        assert fourcc == cv2.VideoWriter_fourcc(*"mp4v")
        assert fps == 25 and size == (64, 48)
        Path(path).write_bytes(b"partial")
        return sink

    monkeypatch.setattr(cv2, "VideoWriter", create)
    return sink


@pytest.mark.parametrize("stage", ["model", "detect", "annotate", "write", "on_start",
                                   "on_frame", "on_preview", "on_progress"])
def test_failure_releases_resources(output, capture, engine, writer, monkeypatch, stage):
    bad = Mock(side_effect=RuntimeError("erreur simulée"))
    callbacks = {}
    if stage.startswith("on_"):
        callbacks[stage] = bad
    elif stage == "model":
        engine.load = bad
    elif stage == "detect":
        engine.detect.side_effect = [(), PipelineError("detect", "erreur simulée")]
    elif stage == "annotate":
        monkeypatch.setattr(pipeline, "annotate", bad)
    else:
        writer.write = bad
    with pytest.raises(PipelineError, match="simulée") as error:
        process_video(output, detector=engine, **callbacks)
    assert error.value.stage == ("callback" if callbacks else stage)
    assert error.value.frame_index == {"model": None, "on_start": None, "detect": 1}.get(stage, 0)
    assert error.value.__cause__ is not None
    capture.release.assert_called_once()
    if stage != "on_start":
        writer.release.assert_called_once()
    assert not list(output.output_path.parent.iterdir())


@pytest.mark.parametrize("issue", ["open", "write", "verify", "space", "midway"])
def test_writer_failure_cleanup(output, capture, engine, writer, monkeypatch, issue):
    if issue == "open":
        writer.isOpened.return_value = False
    elif issue == "write":
        writer.write.return_value = False
    elif issue == "verify":
        monkeypatch.setattr(pipeline, "_verify_output", Mock(side_effect=OSError("MP4 invalide")))
    else:
        low = SimpleNamespace(free=0)
        high = SimpleNamespace(free=2**30)
        monkeypatch.setattr(pipeline, "disk_usage", Mock(side_effect=[low] if issue == "space"
                                                       else [high, high, low]))
    with pytest.raises(PipelineError) as error:
        process_video(output, detector=engine)
    assert error.value.stage == "write"
    assert not list(output.output_path.parent.iterdir())
    capture.release.assert_called_once()
    if issue != "space":
        writer.release.assert_called_once()


@pytest.mark.parametrize("late", [False, True])
def test_no_overwrite_even_at_publication(output, capture, engine, writer, monkeypatch, late):
    def create_user_file(*_):
        output.output_path.write_bytes(b"user file")

    if late:
        monkeypatch.setattr(pipeline, "_verify_output", create_user_file)
    else:
        create_user_file()
    with pytest.raises(PipelineError) as error:
        process_video(output, detector=engine)
    assert error.value.stage == "write"
    assert output.output_path.read_bytes() == b"user file"
    assert list(output.output_path.parent.iterdir()) == [output.output_path]
    capture.release.assert_called_once()


def test_real_synthetic_round_trip(output, engine, frames):
    """Quatre petites images synthétiques pour exercer le codec MP4 réel."""
    writer = cv2.VideoWriter(str(output.video_path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    try:
        assert writer.isOpened()
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    original = output.video_path.read_bytes()
    engine.detect.return_value = (Detection(2, "car", 0.8, (5, 10, 40, 36)),)
    summary = process_video(replace(output, max_frames=2), detector=engine)
    assert output.video_path.read_bytes() == original
    assert summary.output_path == output.output_path and summary.processed_frames == 2
    with open_video(summary.output_path) as (meta, stream):
        assert meta == VideoMetadata(64, 48, 25.0, 2)
        assert sum(int(frame.max() > 100) for frame in stream) == 2


@pytest.mark.parametrize("issue", ["dimensions", "fps", "frame_count", "unreadable"])
def test_output_checked_before_publication(output, capture, engine, writer, issue):
    check = Mock()
    check.isOpened.return_value = True
    values = capture.properties.copy()
    if issue == "dimensions":
        values[cv2.CAP_PROP_FRAME_WIDTH] = 62
    elif issue == "fps":
        values[cv2.CAP_PROP_FPS] = 15
    elif issue == "frame_count":
        values[cv2.CAP_PROP_FRAME_COUNT] = 3
    check.get.side_effect = values.__getitem__
    check.read.return_value = (False, None)
    cv2.VideoCapture.side_effect = [capture, check]
    with pytest.raises(PipelineError) as error:
        process_video(output, detector=engine)
    assert error.value.stage == "write"
    check.release.assert_called_once()
    capture.release.assert_called_once()
    writer.release.assert_called_once()
    assert not list(output.output_path.parent.iterdir())


def test_early_stop_finalizes_unannotated_output(output, capture, engine, frames, writer):
    with patch.object(pipeline, "_verify_output") as verify, patch.object(pipeline, "annotate") as draw:
        summary = process_video(
            replace(output, annotate=False), detector=engine, on_frame=lambda _: False,
        )
    assert summary.processed_frames == 1 and output.output_path.is_file()
    assert verify.call_args.args[-1] == 1
    assert np.array_equal(writer.write.call_args.args[0], frames[0])
    draw.assert_not_called()
    capture.release.assert_called_once()
    writer.release.assert_called_once()


class TestIntegration:
    """Les quatre clips locaux partagent le même modèle. Aucune sortie vidéo."""

    @pytest.fixture(scope="class")
    def real_engine(self):
        if not MODEL_PATH.is_file():
            pytest.skip("Poids YOLO26n locaux absents.")
        with pytest.MonkeyPatch.context() as env:
            env.setenv("YOLO_OFFLINE", "true")
            env.setenv("YOLO_AUTOINSTALL", "false")
            yield VehicleDetector(AppConfig())

    @pytest.mark.parametrize("clip", [
        "12133151-hd_1280_720_60fps.mp4", "13638303_1280_720_25fps.mp4",
        "19310840-hd_1280_720_25fps.mp4", "3779621-hd_1280_720_60fps.mp4",
    ])
    def test_five_frames(self, clip, real_engine):
        path = CLIPS_DIR / clip
        if not path.is_file():
            pytest.skip(f"Clip local absent : {clip}")
        observations, progress = [], []
        counts = Counter()
        detect = real_engine.detect

        def checked_detect(frame):
            original = frame.copy()
            items = detect(frame)
            assert np.array_equal(frame, original)
            return items

        with patch.object(real_engine, "detect", side_effect=checked_detect) as calls:
            summary = process_video(
                AppConfig(video_path=path, max_frames=5), detector=real_engine,
                on_frame=observations.append, on_progress=progress.append,
            )
            assert calls.call_count == 5
        meta = summary.metadata
        assert (meta.width, meta.height) == (1280, 720)
        assert meta.fps > 0 and meta.frame_count >= 5 and meta.duration_seconds > 0
        assert summary.processed_frames == len(observations) == 5
        assert summary.output_path is None and summary.iou_applied is False
        assert summary.processing_fps == pytest.approx(5 / summary.elapsed_seconds)
        final = progress[-1]
        assert final.stop_reason == "max_frames" and 0 < final.detection_seconds <= summary.elapsed_seconds
        for index, result in enumerate(observations):
            assert isinstance(result, FrameResult) and result.frame_index == index
            assert result.timestamp_seconds == pytest.approx(index / meta.fps)
            assert not result.tracked_vehicles
            for item in result.detections:
                assert item.class_name == VEHICLE_CLASSES[item.class_id]
                assert 0.25 < item.confidence <= 1
                x1, y1, x2, y2 = item.bbox
                assert 0 <= x1 < x2 <= meta.width and 0 <= y1 < y2 <= meta.height
                counts[item.class_name] += 1
        print(clip, meta, dict(counts), final, f"processing_fps={summary.processing_fps:.3f}")


def test_tracking_disabled_by_default(source, capture, engine):
    results, progress = [], []
    with patch.object(pipeline, "VehicleTracker") as factory:
        process_video(source, detector=engine, on_frame=results.append, on_progress=progress.append)
    factory.assert_not_called()
    assert all(result.tracked_vehicles == () for result in results)
    assert progress[-1].tracking_seconds == 0


def test_tracking_receives_exact_detections_once(source, capture, engine):
    items = (Detection(2, "car", 0.9, (5, 10, 40, 36)),)
    engine.detect.side_effect = [items, (), items]
    results, progress, previews = [], [], []
    with patch.object(pipeline, "VehicleTracker") as factory:
        update = factory.return_value.update
        update.return_value = ()
        process_video(
            replace(source, max_frames=3), detector=engine, tracking=True,
            on_frame=results.append, on_progress=progress.append,
            on_preview=lambda index, image: previews.append(index),
        )
        factory.assert_called_once_with(source.tracker, 25.0, width=64, height=48)
    assert capture.read.call_count == engine.detect.call_count == update.call_count == 3
    assert previews == [0, 1, 2] and progress[-1].stop_reason == "max_frames"
    for i, call in enumerate(update.call_args_list):
        assert call.args[0] is results[i].detections
        assert call.args[1:] == (i, i / 25)
    assert results[1].detections == ()
    capture.release.assert_called_once()


def test_tracking_error_cleans_output(output, capture, engine, writer):
    with patch.object(pipeline, "VehicleTracker") as factory:
        factory.return_value.update.side_effect = [(), RuntimeError("association")]
        with pytest.raises(PipelineError) as error:
            process_video(output, detector=engine, tracking=True)
    assert error.value.stage == "track" and error.value.frame_index == 1
    capture.release.assert_called_once()
    writer.release.assert_called_once()
    assert not list(output.output_path.parent.iterdir())


@pytest.mark.parametrize("drawing", [True, False])
def test_real_tracking_preview_and_early_stop(source, capture, engine, frames, drawing, monkeypatch):
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    engine.detect.return_value = (Detection(2, "car", 0.9, (5, 10, 40, 36)),)
    results, previews, progress = [], [], []
    with patch.object(pipeline, "annotate_tracks", wraps=pipeline.annotate_tracks) as draw:
        summary = process_video(
            replace(source, annotate=drawing), detector=engine, tracking=True,
            on_frame=lambda r: results.append(r) or r.frame_index < 1,
            on_preview=lambda i, image: previews.append(image),
            on_progress=progress.append,
        )
    assert summary.processed_frames == engine.detect.call_count == 2
    assert progress[-1].stop_reason == "consumer" and progress[-1].tracking_seconds > 0
    assert draw.call_count == (2 if drawing else 0)
    assert [r.tracked_vehicles[0].track_id for r in results] == [1, 1]
    assert np.array_equal(frames[0], previews[0]) != drawing
    assert not frames[0].any()
    capture.release.assert_called_once()


def test_tracking_sessions_do_not_share_state(source, capture, engine, frames, monkeypatch):
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")
    engine.detect.side_effect = [
        (Detection(2, "car", .9, (1, 1, 15, 15)),),
        (Detection(5, "bus", .9, (30, 18, 50, 40)),),
    ]
    sessions = []
    for _ in range(2):
        capture.read.side_effect = [(True, frames[0])]
        process_video(replace(source, max_frames=1), detector=engine, tracking=True,
                      on_frame=sessions.append)
    assert [(v.class_name, v.track_id) for result in sessions
            for v in result.tracked_vehicles] == [("car", 1), ("bus", 1)]
    assert capture.release.call_count == 2


class TestVideoTracking:
    """Intégration YOLO + ByteTrack sur trente images de chacun des quatre clips."""

    @pytest.fixture(scope="class")
    def engine(self):
        if not MODEL_PATH.is_file():
            pytest.skip("Poids YOLO26n locaux absents.")
        with pytest.MonkeyPatch.context() as env:
            env.setenv("YOLO_OFFLINE", "true")
            env.setenv("YOLO_AUTOINSTALL", "false")
            yield VehicleDetector(AppConfig())

    @pytest.mark.parametrize("clip", [
        "12133151-hd_1280_720_60fps.mp4", "13638303_1280_720_25fps.mp4",
        "19310840-hd_1280_720_25fps.mp4", "3779621-hd_1280_720_60fps.mp4",
    ])
    def test_first_thirty(self, clip, engine):
        from scripts.demo_tracking import TrackingStats

        path = CLIPS_DIR / clip
        if not path.is_file():
            pytest.skip(f"Clip local absent : {clip}")
        results, progress = [], []
        stats = TrackingStats()
        calls = 0
        detect = engine.detect

        def detect_once(frame):
            nonlocal calls
            calls += 1
            return detect(frame)

        with patch.object(engine, "detect", new=detect_once):
            summary = process_video(
                AppConfig(video_path=path, max_frames=30), detector=engine, tracking=True,
                on_frame=results.append, on_progress=progress.append,
            )
            assert calls == summary.processed_frames == len(results) == 30
        meta = summary.metadata
        assert summary.output_path is None and progress[-1].stop_reason == "max_frames"
        for index, result in enumerate(results):
            stats.observe(result)
            assert result.frame_index == index and result.timestamp_seconds == index / meta.fps
            assert len(result.tracked_vehicles) <= len(result.detections)
            for vehicle in result.tracked_vehicles:
                assert vehicle.track_id > 0 and vehicle.frame_index == index
                assert vehicle.timestamp_seconds == result.timestamp_seconds
                assert vehicle.class_name == VEHICLE_CLASSES[vehicle.class_id]
                assert 0.25 < vehicle.confidence <= 1
                x1, y1, x2, y2 = vehicle.bbox
                assert 0 <= x1 < x2 <= meta.width and 0 <= y1 < y2 <= meta.height
                assert vehicle.reference_point == ((x1 + x2) / 2, y2)
        assert stats.lengths and max(stats.lengths.values()) > 1
        assert min(stats.lengths) == 1
        final = progress[-1]
        assert 0 < final.tracking_seconds < final.elapsed_seconds
        print(clip, stats.detections, stats.lengths.total(), dict(stats.lengths),
              stats.gaps, stats.missing_frames, stats.class_changes, final, summary.processing_fps)
