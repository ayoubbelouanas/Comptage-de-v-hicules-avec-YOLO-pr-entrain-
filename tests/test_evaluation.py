"""Tests des métriques d'évaluation et des fichiers de vérité terrain (personne 2)."""

import json
from pathlib import Path

import pytest

from monprojet.counter import CountingLine, CrossingEvent
from monprojet.evaluation import (
    AcceptanceCriteria,
    CountError,
    GroundTruthEvent,
    VideoAnnotation,
    compare_systems,
    evaluate_video,
    format_markdown_report,
    load_annotations,
    match_events,
    summarize,
)

ANNOTATIONS_DIR = Path(__file__).resolve().parents[1] / "data" / "annotations"
LINE = CountingLine((0, 100), (200, 100), name="L1", directions=("in", "out"))


def pred(frame, direction="in", track_id=None, class_name="car"):
    return CrossingEvent(
        frame_index=frame,
        timestamp_seconds=frame / 25,
        track_id=track_id if track_id is not None else frame,
        class_name=class_name,
        direction=direction,
        position=(100.0, 100.0),
        line_name="L1",
    )


def truth(frame, direction="in", class_name="car"):
    return GroundTruthEvent(frame, class_name, direction)


def annotation(events, video="v.mp4", **kwargs):
    return VideoAnnotation(video=video, split="test", fps=25.0, line=LINE, events=tuple(events), **kwargs)


class TestCountError:
    def test_values(self):
        e = CountError(predicted=9, actual=10)
        assert (e.signed_error, e.absolute_error, e.relative_error) == (-1, 1, 10.0)

    def test_relative_error_undefined_without_real_passage(self):
        assert CountError(3, 0).relative_error is None


class TestMatching:
    def test_perfect_match(self):
        m = match_events([pred(10), pred(50)], [truth(12), truth(48)], tolerance_frames=5)
        assert len(m.matches) == 2 and not m.false_positives and not m.missed

    def test_direction_must_match(self):
        m = match_events([pred(10, "out")], [truth(10, "in")], tolerance_frames=5)
        assert not m.matches and len(m.spurious) == 1 and len(m.missed) == 1

    def test_outside_tolerance_is_not_matched(self):
        m = match_events([pred(10)], [truth(30)], tolerance_frames=5)
        assert not m.matches

    def test_duplicate_detection_same_track(self):
        m = match_events([pred(10, track_id=1), pred(60, track_id=1)], [truth(10)], tolerance_frames=5)
        assert len(m.duplicates) == 1 and not m.spurious

    def test_duplicate_detection_near_taken_truth(self):
        m = match_events([pred(10, track_id=1), pred(12, track_id=2)], [truth(11)], tolerance_frames=5)
        assert len(m.matches) == 1 and len(m.duplicates) == 1

    def test_closest_pairs_first(self):
        m = match_events([pred(10), pred(14)], [truth(14)], tolerance_frames=5)
        assert m.matches[0][0].frame_index == 14

    def test_negative_tolerance_rejected(self):
        with pytest.raises(ValueError):
            match_events([], [], tolerance_frames=-1)


class TestVideoEvaluation:
    def test_metrics(self):
        ann = annotation([truth(10), truth(40, "out", "truck"), truth(80)])
        predicted = [pred(11), pred(41, "out", class_name="car"), pred(42, "out"), pred(200)]
        ev = evaluate_video(ann, predicted, tolerance_frames=5)
        assert ev.total.to_dict()["relative_error_pct"] == pytest.approx(33.33)
        assert (ev.true_positives, ev.duplicates, ev.spurious, ev.missed) == (2, 1, 1, 1)
        assert ev.precision == pytest.approx(0.5)
        assert ev.recall == pytest.approx(2 / 3)
        assert ev.class_accuracy == pytest.approx(0.5)
        assert ev.by_direction["out"].predicted == 2
        assert ev.by_class["truck"].actual == 1
        json.dumps(ev.to_dict())

    def test_predictions_beyond_annotated_range_are_ignored(self):
        ann = annotation([truth(10)], annotated_frames=100)
        ev = evaluate_video(ann, [pred(10), pred(150)], tolerance_frames=5)
        assert ev.total.predicted == 1

    def test_unknown_class_appears_for_baseline(self):
        ev = evaluate_video(annotation([truth(10)]), [pred(10, class_name="unknown")], system="baseline")
        assert "unknown" in ev.by_class and ev.class_accuracy == 0.0

    def test_empty_video(self):
        ev = evaluate_video(annotation([]), [])
        assert ev.precision is None and ev.recall is None and ev.total.relative_error is None


class TestSummary:
    def evaluations(self, system, counts):
        result = []
        for index, (predicted, actual) in enumerate(counts):
            ann = annotation([truth(100 * k) for k in range(actual)], video=f"v{index}.mp4")
            preds = [pred(100 * k) for k in range(predicted)]
            result.append(evaluate_video(ann, preds, system=system))
        return result

    def test_criteria(self):
        s = summarize(self.evaluations("yolo", [(10, 10), (9, 10), (0, 0)]))
        assert s.mean_relative_error == pytest.approx(5.0)  # vidéo sans passage exclue
        assert s.passes_mean_criterion and s.passes_per_video_criterion
        s = summarize(self.evaluations("yolo", [(10, 10), (7, 10)]))
        assert s.failing_videos == ("v1.mp4",)
        assert s.passes_per_video_criterion is False

    def test_custom_criteria(self):
        s = summarize(self.evaluations("yolo", [(9, 10)]), criteria=AcceptanceCriteria(5.0, 5.0))
        assert s.passes_mean_criterion is False

    def test_no_scored_video(self):
        s = summarize(self.evaluations("yolo", [(0, 0)]))
        assert s.mean_relative_error is None and s.passes_mean_criterion is None

    def test_mixed_systems_rejected(self):
        with pytest.raises(ValueError):
            summarize(self.evaluations("a", [(1, 1)]) + self.evaluations("b", [(1, 1)]))

    def test_compare_with_baseline_and_report(self):
        yolo = summarize(self.evaluations("yolo", [(10, 10), (9, 10)]))
        base = summarize(self.evaluations("baseline", [(14, 10), (5, 10)]))
        comparison = compare_systems(yolo, base)
        assert comparison["beats_baseline"] is True
        report = format_markdown_report([yolo, base], comparison=comparison)
        assert "Comparaison avec la baseline" in report and "v1.mp4" in report
        json.dumps(yolo.to_dict())

    def test_compare_requires_same_videos(self):
        yolo = summarize(self.evaluations("yolo", [(1, 1)]))
        base = summarize(self.evaluations("baseline", [(1, 1), (1, 1)]))
        with pytest.raises(ValueError):
            compare_systems(yolo, base)


class TestAnnotations:
    def test_round_trip(self, tmp_path):
        ann = annotation([truth(5), truth(9, "out", "bus")], annotator="P2", status="validated")
        path = tmp_path / "v.json"
        ann.save(path)
        assert VideoAnnotation.load(path) == ann

    @pytest.mark.parametrize(
        "change",
        [
            {"video": "v.avi"},
            {"split": "train"},
            {"status": "ok"},
            {"fps": 0},
        ],
    )
    def test_invalid_annotation(self, change):
        kwargs = {"video": "v.mp4", "split": "test", "fps": 25.0, "line": LINE, **change}
        with pytest.raises(ValueError):
            VideoAnnotation(**kwargs)

    def test_unknown_direction_or_class(self):
        with pytest.raises(ValueError):
            annotation([truth(1, "north")])
        with pytest.raises(ValueError):
            truth(1, "in", "bicycle")

    def test_event_beyond_annotated_frames(self):
        with pytest.raises(ValueError):
            annotation([truth(200)], annotated_frames=100)

    def test_load_filters(self, tmp_path):
        annotation([], video="a.mp4", status="validated").save(tmp_path / "a.json")
        VideoAnnotation("b.mp4", "dev", 25.0, LINE).save(tmp_path / "b.json")
        (tmp_path / "_template.json").write_text("{}", encoding="utf-8")
        assert len(load_annotations(tmp_path)) == 2
        assert [a.video for a in load_annotations(tmp_path, split="test")] == ["a.mp4"]
        assert [a.video for a in load_annotations(tmp_path, validated_only=True)] == ["a.mp4"]

    def test_repository_annotation_files_are_valid(self):
        """Chaque fichier livré dans data/annotations/ respecte le format."""
        for path in sorted(ANNOTATIONS_DIR.glob("*.json")):
            if path.name.startswith("_"):
                continue
            VideoAnnotation.load(path)
