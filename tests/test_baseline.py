"""Tests de la baseline OpenCV sur des images synthétiques (personne 2)."""

import cv2
import numpy as np
import pytest

from monprojet.baseline import BaselineConfig, CentroidTracker, MotionBaseline, count_video_baseline
from monprojet.counter import CounterConfig, CountingLine

LINE = CountingLine((0.0, 120.0), (320.0, 120.0), directions=("in", "out"))
FAST = BaselineConfig(history=50, warmup_frames=5, min_area=200, dilate_iterations=1, max_match_distance=60.0)


def synthetic_frames(n=60, height=240, width=320, start_y=10, speed=5, x=140, size=40, gray=False):
    """Fond gris bruité fixe et carré blanc qui descend verticalement."""
    rng = np.random.default_rng(0)
    background = rng.integers(40, 60, size=(height, width, 3), dtype=np.uint8)
    for i in range(n):
        frame = background.copy()
        y = start_y + speed * i
        if 0 <= y < height - size and i >= 8:  # objet absent pendant l'apprentissage du fond
            frame[y : y + size, x : x + size] = 255
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if gray else frame


class TestCentroidTracker:
    def test_ids_are_kept_and_new_objects_created(self):
        tracker = CentroidTracker(max_distance=20, max_missed=1)
        first = dict(tracker.update([(10, 10), (100, 100)]))
        second = dict(tracker.update([(12, 12), (300, 300)]))
        assert second[1] == (12, 12) and 3 in second
        assert first.keys() == {1, 2}

    def test_lost_tracks_are_removed(self):
        tracker = CentroidTracker(max_distance=20, max_missed=0)
        tracker.update([(10, 10)])
        tracker.update([])
        assert dict(tracker.update([(10, 10)])) == {2: (10, 10)}


class TestMotionBaseline:
    def test_moving_square_is_counted_once(self):
        baseline = MotionBaseline(CounterConfig(line=LINE), FAST)
        for index, frame in enumerate(synthetic_frames()):
            baseline.process_frame(frame, index, index / 25)
        summary = baseline.summary()
        assert summary.total == 1
        assert summary.events[0].direction == "in"
        assert summary.events[0].class_name == "unknown"

    def test_grayscale_frames_are_supported(self):
        baseline = MotionBaseline(CounterConfig(line=LINE), FAST)
        for index, frame in enumerate(synthetic_frames(gray=True)):
            baseline.process_frame(frame, index, index / 25)
        assert baseline.summary().total == 1

    def test_static_scene_counts_nothing(self):
        baseline = MotionBaseline(CounterConfig(line=LINE), FAST)
        frame = np.full((240, 320, 3), 50, dtype=np.uint8)
        for index in range(30):
            assert baseline.process_frame(frame, index, index / 25) == ()
        assert baseline.summary().total == 0

    def test_small_noise_is_filtered_by_area(self):
        baseline = MotionBaseline(CounterConfig(line=LINE), FAST)
        frame = np.full((240, 320, 3), 50, dtype=np.uint8)
        for _ in range(10):
            baseline.detect(frame)
        noisy = frame.copy()
        noisy[100:104, 100:104] = 255
        assert baseline.detect(noisy) == ()

    def test_reset(self):
        baseline = MotionBaseline(CounterConfig(line=LINE), FAST)
        for index, frame in enumerate(synthetic_frames()):
            baseline.process_frame(frame, index, index / 25)
        baseline.reset()
        assert baseline.summary().total == 0

    def test_invalid_frame(self):
        baseline = MotionBaseline(CounterConfig(line=LINE), FAST)
        with pytest.raises(ValueError):
            baseline.detect(np.zeros((10, 10), dtype=np.float32))

    @pytest.mark.parametrize(
        "kwargs",
        [{"blur_kernel": 4}, {"min_area": 0}, {"max_area": 10, "min_area": 20}, {"var_threshold": 0}],
    )
    def test_invalid_config(self, kwargs):
        with pytest.raises(ValueError):
            BaselineConfig(**kwargs)


class TestBaselineOnVideo:
    def test_count_synthetic_video(self, tmp_path):
        path = tmp_path / "synthetic.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (320, 240))
        if not writer.isOpened():
            pytest.skip("Encodeur mp4v indisponible.")
        for frame in synthetic_frames():
            writer.write(frame)
        writer.release()
        result = count_video_baseline(path, CounterConfig(line=LINE), FAST)
        assert result.processed_frames == 60
        assert result.summary.total == 1
        assert result.to_dict()["fps"] == pytest.approx(25.0)

    def test_missing_video(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            count_video_baseline(tmp_path / "absent.mp4", CounterConfig(line=LINE))
