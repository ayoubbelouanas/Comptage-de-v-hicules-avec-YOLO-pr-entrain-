"""Non-régression du protocole, suivi réel sur boîtes contrôlées et petit MP4 réel."""

import csv
import json
from contextlib import contextmanager
from dataclasses import replace
from functools import partial
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from monprojet.config import CLIPS_DIR, AppConfig, TrackerConfig
from monprojet.contracts import Detection, TrackedVehicle, VideoMetadata
from monprojet.detector import VehicleDetector, annotate_tracks
from monprojet.tracker import VehicleTracker
from scripts import analyze_vision as analysis
from scripts import benchmark_vision as bench
from scripts import demo_vision_integration as demo


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("YOLO_OFFLINE", "true")
    monkeypatch.setenv("YOLO_AUTOINSTALL", "false")


def test_profiles_preserve_defaults():
    reference = AppConfig.from_toml(Path("configs/vision_cpu.toml"))
    assert reference == AppConfig()
    assert AppConfig.from_toml(Path("configs/vision_cpu_fast.toml")) == replace(reference, image_size=480)


def test_caption_avoids_neighbour_reference_point():
    first = TrackedVehicle(2, "car", .8, (512, 475, 555, 513), 1, 0, 0.0)
    second = replace(first, bbox=(515, 520, 580, 610), track_id=2)
    with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
        annotated = annotate_tracks(np.zeros((720, 1280, 3), np.uint8), (first, second))
    for call in draw.call_args_list:
        _, text, (x, y), font, scale, _, thickness, _ = call.args
        (w, h), baseline = cv2.getTextSize(text, font, scale, thickness)
        assert not (x - 6 <= 534 <= x + w + 6 and y - h - 4 <= 513 <= y + baseline + 4)
    assert annotated[513, 534].any()


def test_buffer_conversion():
    assert [bench.buffer_frames(25, s) for s in (.5, 1, 1.5)] == [12, 25, 38]
    assert [bench.buffer_frames(60000 / 1001, s) for s in (.5, 1, 1.5)] == [30, 60, 90]
    assert bench.buffer_frames(1, .1) == 1
    for invalid in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            bench.buffer_frames(25, invalid)


CAR = Detection(2, "car", .9, (10, 10, 30, 30))


@pytest.mark.parametrize("fps", [25, 60000 / 1001])
def test_occlusions_at_nominal_boundaries(fps):
    for buffer in {30, *(bench.buffer_frames(fps, s) for s in (.5, 1, 1.5))}:
        engine = VehicleTracker(TrackerConfig(track_buffer=buffer), fps, width=64, height=48)
        for missing in (buffer, buffer + 1, buffer + 2):
            engine.reset()
            assert engine.update((CAR,), 0, 0)[0].track_id == 1
            for i in range(1, missing + 1):
                assert not engine.update((), i, i / fps)
            recovered = engine.update((CAR,), missing + 1, (missing + 1) / fps)
            confirmed = engine.update((CAR,), missing + 2, (missing + 2) / fps)
            # Le retrait effectif de la liste des candidates est décalé en 8.4.63.
            if missing <= buffer + 1:
                assert recovered[0].track_id == confirmed[0].track_id == 1
            else:
                assert not recovered and confirmed[0].track_id == 2


def test_weak_detection_requires_existing_track_and_fusion_off():
    weak = replace(CAR, confidence=.2)
    a, b = (VehicleTracker(TrackerConfig(fuse_score=f), 25, width=64, height=48)
            for f in (True, False))
    for session in (a, b):
        assert session.update((CAR,), 0, 0)[0].track_id == 1
    assert not a.update((weak,), 1, .04)
    assert b.update((weak,), 1, .04)[0].track_id == 1
    a.reset()
    assert not a.update((weak,), 0, 0)
    assert b.update((CAR,), 2, .08)[0].track_id == 1


def test_removed_pool_is_bounded():
    session = VehicleTracker(TrackerConfig(), 25, width=64, height=48)
    # Une naissance isolée après une image vide ne reçoit jamais de confirmation.
    for index in range(2041):
        assert session.update((CAR,) if index % 2 else (), index, index / 25) == ()
    assert len(session._backend.removed_stracks) == 1000
    session.reset()
    assert not session._backend.removed_stracks


def test_vote_preserves_raw_class_and_score():
    weighted = analysis.ClassVote(5, True)
    majority = analysis.ClassVote(5, False)
    raw = replace(CAR, class_id=7, class_name="truck", confidence=.2)
    for vote in (weighted, majority):
        vote.update(1, CAR.class_id, CAR.confidence)
        vote.update(1, raw.class_id, raw.confidence)
    assert majority.update(1, 7, .2).class_id == 7
    decision = weighted.update(1, 7, .2)
    assert (decision.class_id, decision.class_name) == (2, "car")
    assert decision.support == pytest.approx(.9 / 1.3)
    assert (raw.class_id, raw.class_name, raw.confidence) == (7, "truck", .2)


def test_tie_retirement_and_delay():
    for weighted in (True, False):
        vote = analysis.ClassVote(10, weighted)
        for _ in range(100):
            vote.update(1, 2, .75)
        for _ in range(4):
            assert vote.update(1, 7, .75).class_id == 2
        assert vote.update(1, 7, .75).class_id == 7
        assert len(vote.history[1]) == 10
        vote.update(2, 5, .8)
        vote.retain({1})
        assert set(vote.history) == {1}
        vote.retain(set())
        assert not vote.history
        assert vote.update(1, 3, .4).class_name == "motorcycle"


@pytest.fixture
def simulated(monkeypatch):
    @contextmanager
    def stream(path):
        try:
            yield VideoMetadata(64, 48, 25, 1200), (
                np.full((48, 64, 3), i % 256, dtype=np.uint8) for i in range(1200)
            )
        finally:
            closed()

    closed = Mock()
    monkeypatch.setattr(bench, "open_video", stream)
    model = Mock()
    detector = Mock(config=AppConfig(annotate=False))
    detector._model.predictor = SimpleNamespace(
        model=model, results=[SimpleNamespace(speed=dict(inference=3, preprocess=2, postprocess=1))])
    calls = []

    def predict(frame):
        calls.append(int(frame[0, 0, 0]))
        hook = model.register_forward_pre_hook
        if hook.called:
            hook.call_args.args[0](model, [np.empty((1, 3, 48, 64))])
        return (CAR,)

    detector.detect.side_effect = predict
    return detector, calls, closed, model.register_forward_pre_hook.return_value


def test_long_stream_one_forward_per_frame(simulated):
    detector, calls, closed, hook = simulated
    cfg = AppConfig(video_path=Path("input.mp4"))
    data = bench.measure(cfg, detector, start=12, warmup=2, seconds=.5)
    assert calls == [12, 12] + [i % 256 for i in range(12, 1200)]
    assert data["stop"] == "end_of_stream" and data["track_buffer"] == 12
    assert data["forward_calls"] == data["frames"] == data["longest"] == 1188
    assert data["p95_ms"] == 3 and data["ids"] == 1
    assert data["samples"][-1]["frame"] == 1188
    closed.assert_called_once()
    hook.remove.assert_called_once()


def test_reject_duplicate_forward(simulated):
    detector, _, closed, hook = simulated
    once = detector.detect.side_effect

    def twice(frame):
        once(frame)
        return once(frame)

    detector.detect.side_effect = twice
    with pytest.raises(ValueError, match="inférences"):
        bench.measure(AppConfig(video_path=Path("input.mp4")), detector)
    closed.assert_called_once()
    hook.remove.assert_called_once()


def test_error_releases_hook_and_video(simulated, monkeypatch):
    detector, _, closed, hook = simulated
    monkeypatch.setattr(bench, "annotate_tracks", Mock(side_effect=RuntimeError("annotation")))
    with pytest.raises(RuntimeError, match="annotation"):
        bench.measure(AppConfig(video_path=Path("input.mp4")), detector)
    closed.assert_called_once()
    hook.remove.assert_called_once()


def test_invalid_start_or_detector(simulated):
    detector, _, closed, _ = simulated
    config = AppConfig(video_path=Path("input.mp4"))
    with pytest.raises(ValueError, match="hors vidéo"):
        bench.measure(config, detector, start=1200)
    closed.assert_called_once()
    with pytest.raises(ValueError, match="incompatibles"):
        bench.measure(replace(config, image_size=320), detector)


def test_cli_and_exclusive_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(bench, "RESULTS_DIR", tmp_path)
    # Le test des exports simule measure et ne charge aucun poids du projet.
    weights = tmp_path / "synthetic.pt"
    weights.write_bytes(b"synthetic")
    monkeypatch.setattr(bench, "AppConfig", partial(AppConfig, model_path=weights))
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"synthetic")
    measure = Mock(side_effect=lambda *a, **kw: {"frames": 1, "processing_fps": 10})
    monkeypatch.setattr(bench, "measure", measure)
    args = bench.parse_args([str(path), "--confidence", "0.25", "0.10", "--fuse-score",
                             "true", "false", "--repeats", "2", "--name", "sample"])
    folder = bench.run(args)
    assert all(c.args[0].model_path == weights for c in measure.call_args_list)
    assert len({id(c.args[1]) for c in measure.call_args_list}) == 2
    assert {(c.args[0].confidence_threshold, c.args[0].tracker.fuse_score)
            for c in measure.call_args_list} == {(.25, True), (.25, False), (.10, True), (.10, False)}
    with (folder / "summary.csv").open(encoding="utf8") as csv_file:
        assert len(list(csv.DictReader(csv_file))) == 8
    assert json.loads((folder / "trial-008.json").read_text())["repeat"] == 2
    with pytest.raises(FileExistsError):
        bench.run(args)
    with pytest.raises(SystemExit):
        bench.parse_args([str(path), "--name", "../outside"])


def test_vote_delay_with_sustained_change(tmp_path):
    path = tmp_path / "trial.jsonl"
    with path.open("w", encoding="utf8") as file:
        for label in [2] * 10 + [7] * 10:
            print(json.dumps(dict(live=[1], tracks=[[1, label, .75]])), file=file)
    assert analysis.votes(path, 1, False)["delays"] == {0: 1}
    assert analysis.votes(path, 5, False)["delays"] == {2: 1}
    assert analysis.votes(path, 10, True)["delays"] == {4: 1}


def test_real_trace_replay_and_callbacks(tmp_path, monkeypatch):
    video = CLIPS_DIR / "19310840-hd_1280_720_25fps.mp4"
    cfg = AppConfig(video_path=video, max_frames=4)
    if not cfg.model_path.is_file() or not video.is_file():
        pytest.skip("Poids YOLO26n ou clip 19310840 absents du poste.")
    detector = VehicleDetector(AppConfig(annotate=False))
    trace = StringIO()
    data = bench.measure(cfg, detector, trace=trace, warmup=1)
    assert data["frames"] == data["forward_calls"] == 4 and data["tracked"] > 0
    assert data["tensor_shapes"] == [(1, 3, 384, 640)]
    trial = tmp_path / "trial.json"
    trial.write_text(json.dumps(data))
    trial.with_suffix(".jsonl").write_text(trace.getvalue())
    assert analysis.replay(trial, data, 30)["different_frames"] == 0
    assert analysis.votes(trial, 1, False)["changes"] == data["changes"]
    assert analysis.compare(trial, trial)["tracks"] == 0
    consumer = Mock()
    monkeypatch.setattr(demo, "consume", consumer)
    assert demo.demonstrate(cfg).processed_frames == 4
    assert 0 < consumer.call_count <= 6
    assert set(consumer.call_args.args[0].to_dict()) == {
        "track_id", "class_id", "class_name", "confidence", "bbox", "reference_point",
        "frame_index", "timestamp_seconds",
    }
    trial.with_suffix(".jsonl").write_text("")
    with pytest.raises(ValueError, match="incomplètes"):
        analysis.compare(trial, trial)
    with pytest.raises(ValueError, match="incomplète"):
        analysis.replay(trial, data, 30)
