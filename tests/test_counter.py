"""Tests du compteur de franchissements (personne 2), sans modèle ni vidéo."""

import json

import pytest

from monprojet.contracts import FrameResult, TrackedVehicle
from monprojet.counter import (
    UNKNOWN_CLASS,
    CounterConfig,
    CountingLine,
    CrossingEvent,
    LineCounter,
    count_frames,
    load_events,
    save_events,
)

FPS = 25.0
# Ligne horizontale y = 300, de x = 100 à x = 900. Sens "in" = vers le bas de l'image.
LINE = CountingLine((100.0, 300.0), (900.0, 300.0), name="L1", directions=("in", "out"))


def vehicle(track_id, x, y, frame, class_id=2, confidence=0.9, half_width=40.0, height=60.0):
    """Véhicule dont le centre inférieur (point de référence) est en (x, y)."""
    names = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
    return TrackedVehicle(
        class_id=class_id,
        class_name=names[class_id],
        confidence=confidence,
        bbox=(x - half_width, max(y - height, 0.0), x + half_width, y),
        track_id=track_id,
        frame_index=frame,
        timestamp_seconds=frame / FPS,
    )


def frames_from(trajectories):
    """trajectories : {track_id: [(frame, x, y, class_id), ...]} -> liste de FrameResult."""
    by_frame = {}
    for track_id, points in trajectories.items():
        for frame, x, y, class_id in points:
            by_frame.setdefault(frame, []).append(vehicle(track_id, x, y, frame, class_id))
    last = max(by_frame) if by_frame else 0
    return [
        FrameResult(f, f / FPS, tracked_vehicles=tuple(by_frame.get(f, ())))
        for f in range(last + 1)
    ]


def straight(start_frame, x, y0, y1, steps, class_id=2):
    return [
        (start_frame + i, x, y0 + (y1 - y0) * i / (steps - 1), class_id)
        for i in range(steps)
    ]


def run(trajectories, **config):
    return count_frames(frames_from(trajectories), CounterConfig(line=LINE, **config))


# --------------------------------------------------------------------------- #
# Géométrie de la ligne
# --------------------------------------------------------------------------- #


class TestCountingLine:
    def test_signed_distance_sign_follows_image_axes(self):
        assert LINE.signed_distance((500, 350)) == pytest.approx(50.0)
        assert LINE.signed_distance((500, 250)) == pytest.approx(-50.0)

    def test_intersection_inside_and_outside_segment(self):
        assert LINE.intersection((500, 250), (500, 350)) == pytest.approx((500.0, 300.0))
        assert LINE.intersection((50, 250), (50, 350)) is None  # à gauche du segment
        assert LINE.intersection((500, 250), (500, 290)) is None  # n'atteint pas la ligne

    def test_parallel_path_has_no_intersection(self):
        assert LINE.intersection((200, 300), (400, 300)) is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"start": (0, 0), "end": (0, 0)},
            {"start": (0, 0), "end": (1, float("nan"))},
            {"start": (0, 0), "end": (1, 1), "directions": ("a", "a")},
            {"start": (0, 0), "end": (1, 1), "name": " "},
            {"start": (0, 0, 0), "end": (1, 1)},
        ],
    )
    def test_invalid_lines_are_rejected(self, kwargs):
        with pytest.raises(ValueError):
            CountingLine(**kwargs)

    def test_round_trip_dict(self):
        assert CountingLine.from_dict(LINE.to_dict()) == LINE


class TestCounterConfig:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"hysteresis_px": -1},
            {"max_gap_frames": -1},
            {"min_observations": 0},
            {"repeat_policy": "always"},
            {"allowed_classes": ("plane",)},
            {"allowed_directions": ("north",)},
        ],
    )
    def test_invalid_values(self, kwargs):
        with pytest.raises(ValueError):
            CounterConfig(line=LINE, **kwargs)

    def test_line_is_required(self):
        with pytest.raises(ValueError):
            CounterConfig(line=None)


# --------------------------------------------------------------------------- #
# Règles de comptage
# --------------------------------------------------------------------------- #


class TestCrossingRules:
    def test_downward_crossing_counts_in(self):
        summary = run({1: straight(0, 500, 200, 400, 11)})
        assert summary.total == 1
        event = summary.events[0]
        assert (event.direction, event.class_name, event.track_id) == ("in", "car", 1)
        assert event.position == pytest.approx((500.0, 300.0))
        assert event.frame_index == 6  # première image confirmée sous la ligne (y = 320)

    def test_upward_crossing_counts_out(self):
        summary = run({1: straight(0, 500, 400, 200, 11)})
        assert summary.by_direction == {"in": 0, "out": 1}

    def test_no_crossing_when_staying_on_one_side(self):
        assert run({1: straight(0, 500, 100, 290, 20)}).total == 0

    def test_no_crossing_outside_segment(self):
        assert run({1: straight(0, 50, 200, 400, 11)}).total == 0

    def test_oscillation_inside_dead_band_is_ignored(self):
        wobble = [(i, 500, 300 + (3 if i % 2 else -3), 2) for i in range(30)]
        assert run({1: wobble}, hysteresis_px=4.0).total == 0

    def test_back_and_forth_is_counted_once_per_track(self):
        path = straight(0, 500, 200, 400, 11) + straight(11, 500, 400, 200, 11)
        path += straight(22, 500, 200, 400, 11)
        summary = run({1: path})
        assert summary.total == 1

    def test_once_per_direction_allows_return_trip(self):
        path = straight(0, 500, 200, 400, 11) + straight(11, 500, 400, 200, 11)
        path += straight(22, 500, 200, 400, 11)
        summary = run({1: path}, repeat_policy="once_per_direction")
        assert summary.by_direction == {"in": 1, "out": 1}

    def test_several_vehicles_and_directions(self):
        summary = run(
            {
                1: straight(0, 300, 200, 400, 11, class_id=2),
                2: straight(3, 600, 400, 200, 11, class_id=7),
                3: straight(5, 800, 220, 380, 9, class_id=3),
            }
        )
        assert summary.total == 3
        assert summary.by_class == {"car": 1, "motorcycle": 1, "bus": 0, "truck": 1}
        assert summary.by_class_and_direction["truck"] == {"in": 0, "out": 1}

    def test_single_observation_after_appearance_does_not_count(self):
        # La piste apparaît directement sous la ligne : aucun côté initial connu.
        assert run({1: [(0, 500, 350, 2), (1, 500, 380, 2)]}).total == 0

    def test_track_gap_longer_than_limit_resets_side(self):
        path = [(0, 500, 250, 2), (50, 500, 350, 2), (51, 500, 360, 2)]
        assert run({1: path}, max_gap_frames=30).total == 0

    def test_short_gap_keeps_side(self):
        path = [(0, 500, 250, 2), (1, 500, 260, 2), (10, 500, 350, 2)]
        assert run({1: path}, max_gap_frames=30).total == 1

    def test_counted_track_is_not_recounted_after_purge(self):
        path = straight(0, 500, 200, 400, 11)
        path += [(60, 500, 200, 2), (61, 500, 250, 2), (62, 500, 350, 2)]
        assert run({1: path}, max_gap_frames=5).total == 1

    def test_min_observations_filters_short_tracks(self):
        path = [(0, 500, 290, 2), (1, 500, 310, 2)]
        assert run({1: path}, hysteresis_px=0, min_observations=2).total == 1
        assert run({1: path}, hysteresis_px=0, min_observations=3).total == 0


class TestCategoriesAndFilters:
    def test_majority_vote_weighted_by_confidence(self):
        counter = LineCounter(CounterConfig(line=LINE))
        points = [(0, 220, 7, 0.9), (1, 250, 2, 0.3), (2, 280, 7, 0.8), (3, 330, 2, 0.4)]
        for frame, y, class_id, conf in points:
            v = vehicle(1, 500, y, frame, class_id, conf)
            counter.update(FrameResult(frame, frame / FPS, tracked_vehicles=(v,)))
        assert counter.events[0].class_name == "truck"

    def test_allowed_classes_filter(self):
        trajectories = {
            1: straight(0, 300, 200, 400, 11, class_id=2),
            2: straight(0, 600, 200, 400, 11, class_id=5),
        }
        summary = run(trajectories, allowed_classes=("bus",))
        assert [e.class_name for e in summary.events] == ["bus"]

    def test_allowed_directions_filter(self):
        trajectories = {1: straight(0, 300, 200, 400, 11), 2: straight(0, 600, 400, 200, 11)}
        assert run(trajectories, allowed_directions=("out",)).by_direction == {"in": 0, "out": 1}

    def test_observe_without_class_gives_unknown(self):
        counter = LineCounter(CounterConfig(line=LINE))
        counter.observe(1, (500, 250), 0, 0.0)
        event = counter.observe(1, (500, 350), 1, 0.04)
        assert event is not None and event.class_name == UNKNOWN_CLASS and event.class_id is None


class TestCounterLifecycle:
    def test_frames_must_be_increasing(self):
        counter = LineCounter(CounterConfig(line=LINE))
        counter.update(FrameResult(0, 0.0))
        with pytest.raises(ValueError):
            counter.update(FrameResult(0, 0.0))

    def test_update_requires_frame_result(self):
        with pytest.raises(ValueError):
            LineCounter(CounterConfig(line=LINE)).update({"frame_index": 0})

    def test_reset_clears_events_and_tracks(self):
        counter = LineCounter(CounterConfig(line=LINE))
        for result in frames_from({1: straight(0, 500, 200, 400, 11)}):
            counter.update(result)
        assert counter.summary().total == 1
        counter.reset()
        assert counter.summary().total == 0
        for result in frames_from({1: straight(0, 500, 200, 400, 11)}):
            counter.update(result)
        assert counter.summary().total == 1  # même track_id recompté dans une nouvelle vidéo

    def test_callable_as_on_frame_returns_none(self):
        counter = LineCounter(CounterConfig(line=LINE))
        assert counter(FrameResult(0, 0.0)) is None

    def test_empty_frames_are_accepted(self):
        assert count_frames([FrameResult(i, i / FPS) for i in range(5)], CounterConfig(line=LINE)).total == 0


class TestSummaryAndSerialization:
    def test_summary_contains_all_categories_and_rows(self):
        summary = run({1: straight(0, 500, 200, 400, 11)})
        data = summary.to_dict()
        assert data["total"] == 1
        assert set(data["by_class"]) == {"car", "motorcycle", "bus", "truck"}
        rows = summary.to_rows()
        assert len(rows) == 8
        assert {"line_name": "L1", "class_name": "car", "direction": "in", "count": 1} in rows
        json.dumps(data)  # sérialisable

    def test_events_round_trip(self, tmp_path):
        events = run({1: straight(0, 500, 200, 400, 11)}).events
        path = tmp_path / "events.json"
        save_events(events, path)
        assert load_events(path) == events
        assert isinstance(events[0], CrossingEvent)
