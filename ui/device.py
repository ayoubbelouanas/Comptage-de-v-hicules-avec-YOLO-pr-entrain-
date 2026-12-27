"""Sélection du périphérique pour l'inférence."""
from functools import lru_cache
from typing import Literal

Device = Literal["cpu", "cuda:0"]


@lru_cache(maxsize=1)
def cuda_name() -> str | None:
    """Retourne le nom du premier GPU utilisable par PyTorch, le cas échéant."""
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError, AssertionError, OSError):
        return None
    return None


def resolve_device(mode: str, gpu_name: str | None) -> Device:
    """Résout un choix explicite ou automatique sans initialiser CUDA."""
    if mode == "auto":
        return "cuda:0" if gpu_name else "cpu"
    if mode == "cpu":
        return "cpu"
    if mode == "cuda:0" and gpu_name:
        return "cuda:0"
    raise ValueError("Périphérique demandé indisponible.")
