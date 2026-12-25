"""Vérifier le contenu exporté et la séparation entre démonstration et analyse."""

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from prometheus_client import generate_latest

from monprojet.contracts import PipelineError
from ui import monitoring


@pytest.fixture
def spans(monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(monitoring, "tracer", provider.get_tracer("test"))
    yield exporter
    provider.shutdown()


def test_success(spans):
    before = monitoring.registry.get_sample_value("vehicle_frames_total")
    with monitoring.analysis("yolo") as result:
        with monitoring.stage("yolo.bytetrack"):
            result.processed_frames = 18
    child, root = spans.get_finished_spans()
    assert child.parent.span_id == root.context.span_id
    assert result.trace_id == format(root.context.trace_id, "032x")
    assert root.attributes["vehicle.frames"] == 18
    assert monitoring.registry.get_sample_value("vehicle_frames_total") == before + 18


def test_failure_keeps_original_error_private(spans):
    labels = {"mode": "yolo", "status": "error"}
    before = monitoring.registry.get_sample_value("vehicle_analyses_total", labels) or 0
    with pytest.raises(PipelineError, match="secret.mp4"), monitoring.analysis("yolo"):
        with monitoring.stage("yolo.bytetrack"):
            raise PipelineError("read", "secret.mp4")
    child, root = spans.get_finished_spans()
    assert root.status.status_code == StatusCode.ERROR
    assert root.attributes["error.stage"] == "read"
    assert "secret.mp4" not in root.to_json() + child.to_json()
    assert b"secret.mp4" not in generate_latest(monitoring.registry)
    assert monitoring.registry.get_sample_value("vehicle_analyses_total", labels) == before + 1
