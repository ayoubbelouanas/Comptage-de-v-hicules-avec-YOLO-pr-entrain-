"""Tests synthétiques et tests locaux sélectionnables avec -k TestIntegration."""

import json
import sys
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from monprojet import detector
from monprojet.config import MODEL_PATH, PROJECT_ROOT, VEHICLE_CLASSES, AppConfig
from monprojet.contracts import Detection, PipelineError
from monprojet.detector import VehicleDetector, annotate


@pytest.fixture
def frame():
    return np.zeros((120, 180, 3), dtype=np.uint8)


def make_result(*rows):
    """Chaque ligne contient x1, y1, x2, y2, score et classe."""
    data = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    boxes = SimpleNamespace(xyxy=data[:, :4], conf=data[:, 4], cls=data[:, 5])
    boxes.cpu = Mock(return_value=boxes)
    return SimpleNamespace(orig_shape=(120, 180), boxes=boxes, names=dict(VEHICLE_CLASSES))


@pytest.fixture
def loader():
    with patch.object(detector, "_load_yolo") as load:
        model = load.return_value
        model.task = "detect"
        model.names = dict(VEHICLE_CLASSES)
        model.model.end2end = True
        model.predict.return_value = [make_result()]
        yield load


def test_lazy_single_load(loader, frame):
    config = AppConfig()
    engine = VehicleDetector(config)
    assert engine.end_to_end is None
    loader.assert_not_called()
    assert engine.detect(frame) == ()
    engine.load()
    engine.detect(frame)
    loader.assert_called_once_with(config)
    assert engine.end_to_end is True
    assert loader.return_value.predict.call_count == 2


def test_missing_weights_never_reach_yolo(tmp_path):
    engine = VehicleDetector(AppConfig(model_path=tmp_path / "yolo26n.pt"))
    fake = Mock()
    with patch.dict(sys.modules, {"ultralytics": fake}), pytest.raises(PipelineError) as error:
        engine.load()
    fake.YOLO.assert_not_called()
    assert error.value.stage == "model"
    assert isinstance(error.value.__cause__, FileNotFoundError)


def test_rejects_other_or_altered_weights(tmp_path, monkeypatch):
    path = tmp_path / "other.pt"
    path.write_bytes(b"invalid")
    engine = VehicleDetector(AppConfig(model_path=path))
    with pytest.raises(PipelineError, match="Seul le fichier"):
        engine.load()
    monkeypatch.setattr(detector, "MODEL_PATH", path)
    with pytest.raises(PipelineError, match="SHA-256"):
        engine.load()
    assert engine.end_to_end is None


def test_unavailable_device(tmp_path, monkeypatch):
    path = tmp_path / "yolo26n.pt"
    path.write_bytes(b"fake")
    monkeypatch.setattr(detector, "MODEL_PATH", path)
    monkeypatch.setattr(detector, "_MODEL_SHA256", sha256(b"fake").hexdigest())
    torch = Mock()
    torch.cuda.is_available.return_value = False
    with patch.dict(sys.modules, {"torch": torch}), pytest.raises(PipelineError, match="cuda:0"):
        VehicleDetector(AppConfig(model_path=path, device="cuda:0")).load()


@pytest.mark.parametrize("incompatibility", ["task", "missing", "wrong"])
def test_incompatible_model_is_not_cached(loader, incompatibility):
    model = loader.return_value
    if incompatibility == "task":
        model.task = "classify"
    elif incompatibility == "missing":
        del model.names[7]
    else:
        model.names[5] = "person"
    engine = VehicleDetector(AppConfig(vehicle_classes=(2,)))
    with pytest.raises(PipelineError) as error:
        engine.load()
    assert error.value.stage == "model"
    assert engine.end_to_end is None


def test_predict_arguments_and_input_preservation(loader, frame):
    def predict(**kwargs):
        kwargs["source"][:] = 128
        return [make_result()]

    loader.return_value.predict.side_effect = predict
    config = AppConfig(
        confidence_threshold=0.10, iou_threshold=0.6, image_size=320,
        vehicle_classes=(3, 7), max_detections=10,
    )
    VehicleDetector(config).detect(frame)
    kwargs = loader.return_value.predict.call_args.kwargs.copy()
    assert not np.shares_memory(kwargs.pop("source"), frame)
    assert not frame.any()
    assert kwargs == {
        "conf": 0.1, "iou": 0.6, "imgsz": 320, "device": "cpu",
        "classes": [3, 7], "max_det": 10, "save": False, "verbose": False,
    }


def test_multiple_vehicles_and_excluded_objects(loader, frame):
    loader.return_value.predict.return_value = [
        make_result(*[(1, 2, 11, 22, 0.9, label) for label in (0, 2, 3, 5, 6, 7, 8)])
    ]
    items = VehicleDetector(AppConfig()).detect(frame)
    assert isinstance(items, tuple)
    assert [(x.class_id, x.class_name) for x in items] == list(VEHICLE_CLASSES.items())
    assert all(type(x) is Detection for x in items)


def test_tensor_conversion_and_clipping(frame, loader):
    import torch

    result = make_result((-10, 0.5, 220, 140, 0.75, 2))
    for name in ("xyxy", "cls", "conf"):
        setattr(result.boxes, name, torch.from_numpy(getattr(result.boxes, name)))
    loader.return_value.predict.return_value = [result]
    (item,) = VehicleDetector(AppConfig()).detect(frame)
    result.boxes.cpu.assert_called_once_with()
    assert item == Detection(2, "car", 0.75, (0.0, 0.5, 180.0, 120.0))
    assert all(type(x) is float for x in item.bbox)
    assert json.loads(json.dumps(item.to_dict()))["class_name"] == "car"


def test_subset_threshold_and_limit(loader, frame):
    loader.return_value.predict.return_value = [make_result(
        (0, 0, 20, 10, 0.9, 2), (0, 0, 20, 10, 0.25, 5),
        (0, 0, 20, 10, 0.20, 5), (0, 0, 20, 10, 0.75, 5), (1, 1, 10, 15, 0.5, 5),
    )]
    engine = VehicleDetector(AppConfig(vehicle_classes=(5,), max_detections=1))
    assert engine.detect(frame) == (Detection(5, "bus", 0.75, (0.0, 0.0, 20.0, 10.0)),)


@pytest.mark.parametrize("row", [
    (0, 0, 10, 20, -1, 2), (0, 0, 10, 20, 1.2, 2), (0, 0, 10, 20, np.nan, 2),
    (0, 0, 10, 20, 0.8, 2.5), (0, 0, 10, 20, 0.8, np.nan),
    (10, 0, 10, 20, 0.8, 2), (1, 20, 10, 5, 0.8, 2),
    (0, np.nan, 10, 20, 0.8, 2), (0, 0, np.inf, 20, 0.8, 2),
    (-20, 0, -1, 20, 0.8, 2), (181, 0, 250, 20, 0.8, 2),
])
def test_invalid_observation_is_dropped(loader, frame, row):
    loader.return_value.predict.return_value = [make_result(row)]
    assert VehicleDetector(AppConfig()).detect(frame) == ()


@pytest.mark.parametrize("bad_frame", [
    None, [], np.empty((0, 5, 3), np.uint8), np.zeros((5, 5), np.uint8),
    np.zeros((5, 5, 4), np.uint8), np.zeros((5, 5, 3), np.float32),
    np.zeros((1, 5, 5, 3), np.uint8),
])
def test_invalid_image_before_loading(loader, bad_frame):
    with pytest.raises(PipelineError) as error:
        VehicleDetector(AppConfig()).detect(bad_frame)
    assert error.value.stage == "detect"
    loader.assert_not_called()
    with pytest.raises(PipelineError) as error:
        annotate(bad_frame, ())
    assert error.value.stage == "annotate"


def test_inference_error_keeps_cause(loader, frame):
    cause = RuntimeError("Erreur simulée")
    loader.return_value.predict.side_effect = cause
    with pytest.raises(PipelineError) as error:
        VehicleDetector(AppConfig()).detect(frame)
    assert error.value.stage == "detect" and error.value.__cause__ is cause


@pytest.mark.parametrize("issue", ["none", "empty", "multiple", "boxes", "shape", "scores", "name"])
def test_unexpected_prediction_structure(loader, frame, issue):
    result = make_result((2, 4, 40, 50, 0.9, 5))
    results = [result]
    if issue == "none":
        results = None
    elif issue == "empty":
        results = []
    elif issue == "multiple":
        results = [result, result]
    elif issue == "boxes":
        result.boxes = None
    elif issue == "shape":
        result.orig_shape = (1, 1)
    elif issue == "scores":
        result.boxes.conf = np.zeros(2)
    else:
        result.names[5] = "car"
    loader.return_value.predict.return_value = results
    with pytest.raises(PipelineError, match="inattendu") as error:
        VehicleDetector(AppConfig()).detect(frame)
    assert error.value.stage == "detect"


def test_annotations_are_independent_and_colored(frame, loader):
    blank = annotate(frame, ())
    assert np.array_equal(blank, frame) and not np.shares_memory(frame, blank)
    colors = set()
    for label, name in VEHICLE_CLASSES.items():
        item = Detection(label, name, 0.85, (0.0, 0.0, 180.0, 120.0))
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            image = annotate(frame, (item,))
        assert draw.call_args.args[1] == f"{name} 85.0%"
        assert image.shape == frame.shape and image.dtype == np.uint8
        colors.add(tuple(image[-1, -1]))
        assert image.any() and not frame.any()
    assert len(colors) == 4
    loader.assert_not_called()


class TestIntegration:
    """Requiert les poids historiques et l'image du bus, sans téléchargement."""

    @pytest.fixture(scope="class")
    def real_case(self):
        image_path = PROJECT_ROOT / "yolo/bus.jpg"
        if not MODEL_PATH.is_file() or not image_path.is_file():
            pytest.skip("Poids YOLO26n ou image bus.jpg absents du poste.")
        with pytest.MonkeyPatch.context() as env:
            env.setenv("YOLO_OFFLINE", "true")
            env.setenv("YOLO_AUTOINSTALL", "false")
            frame = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
            assert frame is not None
            original = frame.copy()
            engine = VehicleDetector(AppConfig(device="cpu"))
            engine.load()
            items = engine.detect(frame)
            assert np.array_equal(original, frame)
            yield engine, frame, items

    def test_cpu_model_and_classes(self, real_case):
        engine, _, _ = real_case
        assert engine._model.device.type == "cpu"
        assert engine.end_to_end is True
        assert all(engine._model.names[i] == name for i, name in VEHICLE_CLASSES.items())

    def test_bus_and_valid_boxes(self, real_case):
        _, frame, items = real_case
        height, width = frame.shape[:2]
        assert any(item.class_name == "bus" for item in items)
        for item in items:
            assert item.class_id in VEHICLE_CLASSES and item.class_name != "person"
            assert 0.25 < item.confidence <= 1
            x1, y1, x2, y2 = item.bbox
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height

    def test_real_annotation(self, real_case):
        _, frame, items = real_case
        annotated = annotate(frame, items)
        assert annotated.shape == frame.shape
        assert not np.array_equal(annotated, frame)
        assert not np.shares_memory(annotated, frame)
