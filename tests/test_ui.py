"""Test du parcours Streamlit avec un moteur de vision simulé."""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import monprojet.config as config
import monprojet.pipeline as pipeline
import ui.device as device
from ui import monitoring
from ui.auth import key_fingerprint


@pytest.mark.parametrize(("gpu", "expected"), [(None, "cpu"), ("RTX 3080", "cuda:0")])
def test_local_clip_to_dashboard(tmp_path, monkeypatch, gpu, expected):
    clip = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 25, (200, 120))
    if not writer.isOpened():
        pytest.skip("Encodeur MP4 indisponible.")
    for _ in range(3):
        writer.write(np.zeros((120, 200, 3), dtype=np.uint8))
    writer.release()
    monkeypatch.setattr(config, "CLIPS_DIR", tmp_path)
    model = tmp_path / "yolo26n.pt"
    model.touch()
    monkeypatch.setattr(config, "MODEL_PATH", model)
    monkeypatch.setattr(device, "cuda_name", lambda: gpu)
    monkeypatch.setenv("PLATFORM_API_KEY", "test-key-" + "a" * 32)
    calls = []

    def fake_process(settings, *, tracking, on_frame, on_progress, on_preview):
        calls.append(settings)
        assert tracking
        on_progress(SimpleNamespace(percentage=100, processed_frames=3, stop_reason="end_of_stream"))
        return SimpleNamespace(output_path=None, processing_fps=10.0, processed_frames=3)

    monkeypatch.setattr(pipeline, "process_video", fake_process)
    app = AppTest.from_file("ui/app.py")
    app.session_state["access_fingerprint"] = key_fingerprint("test-key-" + "a" * 32)
    app.run(timeout=300)
    assert not app.exception
    app.checkbox[0].uncheck().run(timeout=300)
    app.button[0].click().run(timeout=300)
    assert not app.exception
    assert len(calls) == 1
    assert calls[0].device == expected
    assert app.metric[3].value == "0"
    assert app.session_state["vehicle_result"]["csv"]
    app.slider[0].set_value(0.5).run(timeout=300)
    assert not app.exception
    assert "vehicle_result" not in app.session_state
    if gpu:
        next(box for box in app.selectbox if box.label == "Périphérique").select("CPU").run(timeout=300)
        app.button[0].click().run(timeout=300)
        assert not app.exception
        assert calls[-1].device == "cpu"


def test_demo_without_private_resources(tmp_path, monkeypatch):
    monkeypatch.setattr(monitoring, "enabled", True)
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "missing.pt")
    monkeypatch.setattr(config, "CLIPS_DIR", tmp_path / "missing-clips")
    key = "test-key-" + "a" * 32
    monkeypatch.setenv("PLATFORM_API_KEY", key)
    app = AppTest.from_file("ui/app.py")
    app.session_state["access_fingerprint"] = key_fingerprint(key)
    app.run(timeout=300)
    assert not app.exception
    assert app.metric[0].value == "6"
    assert any("données simulées" in item.value for item in app.info)

    def total(mode):
        return sum(
            sample.value
            for metric in monitoring.registry.collect()
            for sample in metric.samples
            if sample.name == "vehicle_crossings_total" and sample.labels["mode"] == mode
        )

    demo, real = total("demo"), total("yolo")
    app.button[0].click().run()
    app.run()
    assert not app.exception
    assert total("demo") == demo + 6
    assert total("yolo") == real
