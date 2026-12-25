"""Tests de l'export CSV, sans modèle ni vidéo."""
import csv
from io import StringIO

from monprojet.contracts import FrameResult, TrackedVehicle
from monprojet.counter import CounterConfig, CountingLine, LineCounter
from monprojet.export import summary_to_csv


def test_empty_summary_csv():
    counter = LineCounter(CounterConfig(line=CountingLine((0, 100), (200, 100))))
    data = summary_to_csv(counter.summary())
    assert data.startswith(b"\xef\xbb\xbf")
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig")))
    rows = list(reader)
    assert reader.fieldnames == ["line_name", "class_name", "direction", "count"]
    assert len(rows) == 8
    assert all(row["count"] == "0" for row in rows)


def test_crossing_is_exported():
    counter = LineCounter(CounterConfig(line=CountingLine((0, 100), (200, 100))))
    for index, y in enumerate((90, 92, 108, 110)):
        vehicle = TrackedVehicle(
            class_id=2, class_name="car", confidence=0.9,
            bbox=(40, y - 30, 60, y), track_id=1,
            frame_index=index, timestamp_seconds=index / 25,
        )
        counter(FrameResult(index, index / 25, tracked_vehicles=(vehicle,)))
    rows = list(csv.DictReader(StringIO(summary_to_csv(counter.summary()).decode("utf-8-sig"))))
    assert sum(int(row["count"]) for row in rows) == 1
    assert next(row for row in rows if row["class_name"] == "car" and row["direction"] == "in")["count"] == "1"
