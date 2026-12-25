"""Tests de sélection CPU/CUDA sans matériel NVIDIA."""
import sys
from types import SimpleNamespace

import pytest

from ui.device import cuda_name, resolve_device


@pytest.mark.parametrize(
    ("mode", "gpu", "expected"),
    [
        ("auto", None, "cpu"),
        ("auto", "RTX 3080", "cuda:0"),
        ("cpu", "RTX 3080", "cpu"),
        ("cuda:0", "RTX 3080", "cuda:0"),
    ],
)
def test_resolve_device(mode, gpu, expected):
    assert resolve_device(mode, gpu) == expected


def test_unavailable_cuda_is_rejected():
    with pytest.raises(ValueError, match="indisponible"):
        resolve_device("cuda:0", None)


def test_cuda_detection(monkeypatch):
    fake_cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda _: "RTX 3080")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=fake_cuda))
    cuda_name.cache_clear()
    try:
        assert cuda_name() == "RTX 3080"
    finally:
        cuda_name.cache_clear()


def test_cuda_detection_failure(monkeypatch):
    def unavailable():
        raise RuntimeError("CUDA unavailable")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=unavailable)))
    cuda_name.cache_clear()
    try:
        assert cuda_name() is None
    finally:
        cuda_name.cache_clear()
