"""Vérifie que les explications respectent les événements du compteur."""
import json

import numpy as np
from streamlit.testing.v1 import AppTest

from monprojet.contracts import FrameResult, TrackedVehicle
from monprojet.counter import CounterConfig, CountingLine, LineCounter
from monprojet.explainability import ExplainedCounter
from ui.xai import VisualExplainer


def frame(index, y, track=1):
    vehicle = TrackedVehicle(
        class_id=2, class_name="car", confidence=0.9,
        bbox=(40, y - 30, 60, y), track_id=track,
        frame_index=index, timestamp_seconds=index / 25,
    )
    return FrameResult(index, index / 25, tracked_vehicles=(vehicle,))


def test_explanation_matches_counter_and_records_sides():
    config = CounterConfig(line=CountingLine((0, 100), (200, 100)))
    reference = LineCounter(config)
    explained = ExplainedCounter(LineCounter(config))
    for index, y in enumerate((90, 92, 99, 101, 108, 110, 90)):
        current = frame(index, y)
        reference(current)
        explained(current)
    assert explained.counter.events == reference.events
    assert len(explained.explanations) == 1
    item = explained.explanations[0]
    assert item.before.frame_index == 1
    assert item.before.signed_distance == -8
    assert item.after.signed_distance == 8
    assert item.observed_confidence == 0.9
    json.dumps(item.to_dict())


def test_long_gap_does_not_invent_crossing():
    config = CounterConfig(line=CountingLine((0, 100), (200, 100)), max_gap_frames=1)
    explained = ExplainedCounter(LineCounter(config))
    for index, y in ((0, 90), (1, 92), (5, 110), (6, 112)):
        explained(frame(index, y))
    assert not explained.explanations
    assert not explained.counter.events


def test_visual_evidence_is_limited():
    counter = LineCounter(CounterConfig(line=CountingLine((0, 100), (200, 100))))
    xai = VisualExplainer(counter, image_limit=1)
    for index, y in enumerate((90, 92, 108, 110)):
        xai.preview(index, np.zeros((160, 200, 3), dtype=np.uint8))
        xai(frame(index, y))
    result = xai.result()
    assert len(result["events"]) == 1
    assert (2, 1) in result["images"]
    assert result["images"][(2, 1)].startswith(b"\xff\xd8")
    app = AppTest.from_string(
        "import streamlit as st\n"
        "from ui.components.explanations import render_explanations\n"
        "render_explanations(st.session_state['evidence'])\n"
    )
    app.session_state["evidence"] = result
    app.run(timeout=30)
    assert not app.exception
    assert app.selectbox[0].label == "Passage à examiner"
