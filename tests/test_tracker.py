"""Suivi sur trajectoires synthétiques connues, sans poids ni prédiction YOLO."""

from dataclasses import replace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from monprojet import tracker
from monprojet.config import VEHICLE_CLASSES, TrackerConfig
from monprojet.contracts import Detection, PipelineError, TrackedVehicle
from monprojet.detector import annotate_tracks
from monprojet.tracker import VehicleTracker


@pytest.fixture(scope="module", autouse=True)
def offline():
    with pytest.MonkeyPatch.context() as env:
        env.setenv("YOLO_OFFLINE", "true")
        env.setenv("YOLO_AUTOINSTALL", "false")
        yield


def vehicle(x=10.0, label=2, confidence=0.9):
    return Detection(label, VEHICLE_CLASSES[label], confidence, (x, 25.0, x + 40, 60.0))


def session(**options):
    return VehicleTracker(TrackerConfig(**options), 25.0, width=320, height=180)


def step(engine, index, *items):
    return engine.update(items, index, index / 25)


@pytest.mark.parametrize("invalid", [
    {"config": {}}, {"fps": 0}, {"fps": float("nan")}, {"fps": -1.0},
    {"height": -1}, {"width": 0}, {"width": True},
])
def test_invalid_initialization(invalid):
    kwargs = dict(config=TrackerConfig(), fps=25.0, width=320, height=180)
    with pytest.raises(PipelineError) as error:
        VehicleTracker(**(kwargs | invalid))
    assert error.value.stage == "track" and error.value.__cause__ is not None


class TestByteTrack:
    """Véritable association Ultralytics sur observations simulées."""

    def test_profile_and_conversion(self):
        engine = session()
        assert engine._backend.args == TrackerConfig()
        assert engine._backend.max_frames_lost == 30
        assert VehicleTracker(TrackerConfig(), 60, width=320, height=180)._backend.max_frames_lost == 30
        boxes = tracker._boxes((vehicle(), vehicle(90, 5, 0.85)), engine.metadata)
        assert boxes.data.dtype == np.float32 and boxes.data.shape == (2, 6)
        np.testing.assert_allclose(boxes.xywh, [[30, 42.5, 40, 35], [110, 42.5, 40, 35]])
        np.testing.assert_allclose(boxes.conf, [0.9, 0.85])
        assert boxes.cls.tolist() == [2, 5]
        assert tracker._boxes((), engine.metadata).data.shape == (0, 6)

    def test_smooth_motion_and_reference(self):
        engine = session()
        positions = []
        for index in range(12):
            (track,) = step(engine, index, vehicle(10 + index * 2))
            assert isinstance(track, TrackedVehicle) and track.track_id == 1
            assert track.frame_index == index and track.timestamp_seconds == index / 25
            assert track.class_name == "car" and track.confidence == pytest.approx(0.9)
            x1, _, x2, y2 = track.bbox
            assert track.reference_point == ((x1 + x2) / 2, y2)
            positions.append(track.reference_point[0])
        assert all(a < b for a, b in zip(positions, positions[1:], strict=False))

    def test_multiple_vehicles_and_newcomer(self):
        engine = session()
        a, b, c = vehicle(), vehicle(110, 5), vehicle(220, 3)
        first = step(engine, 0, a, b)
        assert {v.track_id for v in first} == {1, 2}
        assert len(step(engine, 1, b, a, c)) == 2
        third = step(engine, 2, c, b, a)
        assert {v.class_name: v.track_id for v in third} == {"car": 1, "bus": 2, "motorcycle": 3}

    def test_empty_first_frame_requires_later_confirmation(self):
        engine = session()
        assert step(engine, 0) == ()
        assert step(engine, 1, vehicle()) == ()
        assert len(step(engine, 2, vehicle())) == 1
        assert engine._backend.frame_id == 3

    def test_short_occlusion_never_emits_predictions(self):
        engine = session()
        (first,) = step(engine, 0, vehicle())
        for index in (1, 2, 3):
            assert step(engine, index) == ()
            assert engine._backend.frame_id == index + 1
        (again,) = step(engine, 4, vehicle(12))
        assert again.track_id == first.track_id

    def test_prolonged_absence(self):
        engine = session(track_buffer=2)
        (first,) = step(engine, 0, vehicle())
        for index in range(1, 6):
            assert step(engine, index) == ()
        assert engine._backend.removed_stracks
        assert step(engine, 6, vehicle()) == ()
        (again,) = step(engine, 7, vehicle())
        assert again.track_id != first.track_id

    def test_category_can_change(self):
        engine = session()
        (first,) = step(engine, 0, vehicle())
        (next_item,) = step(engine, 1, vehicle(label=7))
        assert next_item.track_id == first.track_id
        assert (next_item.class_id, next_item.class_name) == (7, "truck")

    @pytest.mark.parametrize(("fusion", "score", "expected"), [
        (True, 0.20, 0), (False, 0.20, 1), (False, 0.10, 0), (True, 0.25, 1),
    ])
    def test_low_score_association(self, fusion, score, expected):
        engine = session(fuse_score=fusion)
        step(engine, 0, vehicle())
        tracks = step(engine, 1, vehicle(confidence=score))
        assert len(tracks) == expected
        if tracks:
            assert tracks[0].track_id == 1 and tracks[0].confidence == pytest.approx(score)

    def test_subgroup_indices_and_weak_detection_cannot_start_track(self):
        engine = session(fuse_score=False)
        a, b = vehicle(), vehicle(110, 5)
        step(engine, 0, a, b)
        items = step(engine, 1, replace(b, confidence=0.2), a, vehicle(220, 7, 0.2))
        assert {i.track_id: i.class_id for i in items} == {1: 2, 2: 5}

    def test_reset_and_interleaved_sessions(self):
        from ultralytics.trackers.basetrack import BaseTrack

        before = BaseTrack._count
        a = session()
        assert step(a, 0, vehicle())[0].track_id == 1
        b = session()
        assert step(b, 0, vehicle())[0].track_id == 1
        step(a, 1)
        a.reset()
        assert not a._backend.tracked_stracks and not a._backend.lost_stracks
        assert not a._backend.removed_stracks and a._backend.frame_id == 0
        step(b, 1, vehicle(), vehicle(110))
        assert {t.track_id for t in step(b, 2, vehicle(), vehicle(110))} == {1, 2}
        assert step(a, 0, vehicle(180))[0].track_id == 1
        assert BaseTrack._count == before


class TestAdapter:
    """Contrôle des frontières avec un moteur simulé, sans association réelle."""

    @pytest.fixture
    def backend(self, monkeypatch):
        mock = Mock()
        mock.update.return_value = np.array([], dtype=np.float32)
        monkeypatch.setattr(tracker, "_new_backend", lambda config: mock)
        return mock

    @pytest.mark.parametrize(("index", "time"), [
        (-1, 0), (1, 0.04), (True, 0), (0, -1), (0, np.nan), (0, 1), (0, True),
    ])
    def test_invalid_position_before_association(self, backend, index, time):
        with pytest.raises(PipelineError) as error:
            session().update((), index, time)
        assert error.value.stage == "track"
        backend.update.assert_not_called()

    def test_repeated_frame_or_bad_timestamp_can_be_corrected(self, backend):
        engine = session()
        step(engine, 0)
        with pytest.raises(PipelineError):
            step(engine, 0)
        with pytest.raises(PipelineError):
            engine.update((), 1, 0.1)
        assert step(engine, 1) == () and backend.update.call_count == 2

    @pytest.mark.parametrize("items", [[], (None,), (vehicle(300),), ("car",)])
    def test_reject_invalid_detection_format(self, backend, items):
        with pytest.raises(PipelineError):
            session().update(items, 0, 0.0)
        backend.update.assert_not_called()

    def test_failure_requires_reset(self, backend):
        engine = session()
        error = RuntimeError("Association impossible")
        backend.update.side_effect = [error, np.empty((0, 8))]
        with pytest.raises(PipelineError) as caught:
            step(engine, 0, vehicle())
        assert caught.value.__cause__ is error and caught.value.frame_index == 0
        with pytest.raises(PipelineError, match="Réinitialiser"):
            step(engine, 0)
        engine.reset()
        assert step(engine, 0) == ()
        backend.reset.assert_called_once()

    @pytest.mark.parametrize("output", [
        None, np.ones((1, 7)), np.array([[0, 0, 20, 30, 0, .9, 2, 0]]),
        np.array([[0, 0, 20, 30, 1.5, .9, 2, 0]]), np.array([[0, 0, 20, 30, 1, .9, 2, 1]]),
        np.array([[0, 0, 20, 30, 1, .9, 0, 0]]), np.array([[0, 0, 20, 30, 1, 1.1, 2, 0]]),
        np.array([[0, 0, np.nan, 30, 1, .9, 2, 0]]), np.array([[0, 0, 0, 30, 1, .9, 2, 0]]),
        np.array([[0, 0, 20, 30, 1, .9, 2, 0]] * 2),
    ])
    def test_invalid_output(self, backend, output):
        backend.update.return_value = output
        with pytest.raises(PipelineError) as error:
            step(session(), 0, vehicle())
        assert error.value.stage == "track" and error.value.frame_index == 0

    def test_clip_and_annotate(self, backend):
        backend.update.return_value = np.array([[-1, 2, 340, 200, 17, .9, 2, 0]], np.float32)
        tracks = step(session(), 0, vehicle())
        assert tracks[0].bbox == (0.0, 2.0, 320.0, 180.0)
        assert tracks[0].reference_point == (160.0, 180.0)
        frame = np.zeros((180, 320, 3), np.uint8)
        with patch.object(cv2, "putText", wraps=cv2.putText) as text:
            with_point = annotate_tracks(frame, tracks)
        assert "car ID 17 90%" == text.call_args.args[1]
        assert not np.array_equal(with_point, annotate_tracks(frame, tracks, show_point=False))
        assert not frame.any() and not np.shares_memory(frame, with_point)
        assert not annotate_tracks(frame, ()).any()

    def test_no_track_without_current_observation(self, backend):
        backend.update.return_value = np.array([[1, 2, 34, 20, 1, .9, 2, 0]], np.float32)
        with pytest.raises(PipelineError, match="observation"):
            step(session(), 0)

    def test_nearby_labels_are_separated(self):
        first = TrackedVehicle(2, "car", .8, (10, 110, 35, 145), 1, 0, 0.0)
        second = replace(first, bbox=(50, 115, 75, 155), track_id=2)
        with patch.object(cv2, "putText", wraps=cv2.putText) as text:
            annotate_tracks(np.zeros((180, 320, 3), np.uint8), (first, second))
        assert text.call_count == 2
        y1, y2 = (call.args[2][1] for call in text.call_args_list)
        assert abs(y1 - y2) >= 15
