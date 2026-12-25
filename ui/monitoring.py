"""Télémétrie par analyse, sans fichier, identifiant de piste ni exception brute."""

import os
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import CollectorRegistry, Counter as Metric, Histogram, start_http_server

from monprojet.contracts import PipelineError
from monprojet.counter import CrossingEvent

registry = CollectorRegistry()
jobs = Metric("vehicle_analyses", "Finished analyses", ["mode", "status"], registry=registry)
frames = Metric("vehicle_frames", "Frames in completed videos", registry=registry)
crossings = Metric(
    "vehicle_crossings", "Crossings in completed analyses",
    ["mode", "category", "direction"], registry=registry,
)
duration = Histogram(
    "vehicle_analysis_seconds", "Analysis duration", ["mode"],
    buckets=(0.1, 1, 5, 15, 30, 60, 120, 300, 600, 1800, 3600), registry=registry,
)
tracer = trace.NoOpTracer()
enabled = False


def start_monitoring(port: int) -> None:
    global tracer, enabled
    if endpoint := os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
        provider = TracerProvider(resource=Resource.create({"service.name": "vehicle-counting"}))
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        tracer = provider.get_tracer(__name__)
    start_http_server(port, registry=registry)
    enabled = True


@dataclass
class Analysis:
    trace_id: str | None
    events: tuple[CrossingEvent, ...] = ()
    processed_frames: int = 0


def stage(name: str):
    # Une erreur de lecture peut contenir le chemin privé de la vidéo.
    return tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False)


@contextmanager
def analysis(mode: Literal["demo", "yolo"]):
    start = perf_counter()
    with stage("vehicle.analysis") as span:
        span.set_attribute("vehicle.mode", mode)
        context = span.get_span_context()
        result = Analysis(format(context.trace_id, "032x") if context.is_valid else None)
        try:
            yield result
        except Exception as error:
            jobs.labels(mode, "error").inc()
            span.set_status(trace.StatusCode.ERROR)
            if isinstance(error, PipelineError):
                span.set_attribute("error.stage", error.stage)
            raise
        else:
            jobs.labels(mode, "success").inc()
            frames.inc(result.processed_frames)
            counts = Counter((event.class_name, event.direction) for event in result.events)
            for (category, direction), count in counts.items():
                crossings.labels(mode, category, direction).inc(count)
            span.set_attribute("vehicle.frames", result.processed_frames)
            span.set_attribute("vehicle.crossings", len(result.events))
        finally:
            duration.labels(mode).observe(perf_counter() - start)
