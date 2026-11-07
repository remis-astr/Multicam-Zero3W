"""Équivalents minimaux des objets `request` et `MappedArray` de picamera2,
pour les fonctions de rappel par image (présélection Lucky Stack de
routes_raw_stream.py).

Avec la capture V4L2, chaque image est déjà copiée hors des tampons du
driver (voir v4l2cam.py) : acquire()/release() n'ont rien à retenir.
"""
from __future__ import annotations

from typing import Any

import numpy as np


class FrameRequest:
    def __init__(self, array: np.ndarray, size: tuple[int, int], metadata: dict[str, Any]) -> None:
        self.array = array
        self.config = {"raw": {"size": size}}
        self._metadata = metadata

    def acquire(self) -> None:
        pass

    def release(self) -> None:
        pass

    def get_metadata(self) -> dict[str, Any]:
        return dict(self._metadata)


class MappedArray:
    def __init__(self, request: FrameRequest, stream: str) -> None:
        if stream != "raw":
            raise ValueError(f"flux {stream!r} non disponible (seul 'raw' existe)")
        self.array = request.array

    def __enter__(self) -> "MappedArray":
        return self

    def __exit__(self, *exc: Any) -> None:
        pass
