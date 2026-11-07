"""Correction des bandes de lignes (IMX678 / module SE678MBD) sur l'image.

Les bandes sont un décalage par ligne, uniforme sur toute la largeur et
différent à chaque pose (≈ 10 ADU à gain 60 HCG, NOTES 31/10–01/11). Estimation
pose par pose, sans référence temporelle :
  1. médiane de chaque ligne brute, par couleur de Bayer ;
  2. décalage = cette suite − sa médiane glissante verticale sur WIN lignes de
     même couleur (garde dégradés, horizon, arbres) ;
  3. moyenne des deux couleurs de la ligne, soustraite de toute la ligne.
Mesuré (séance 4K 20261030_210112, paires de poses) : 10,2 → 2,7 ADU,
plancher ≈ 2,3 ; prototype et mesures : tools/starvis2/rowfix.py.
"""
from __future__ import annotations

import numpy as np

WIN = 61
# capteurs (INSTRUME des FITS) dont les poses sont corrigées au montage
BANDED_SENSORS = ("IMX678",)


def _vmedian(m: np.ndarray, win: int) -> np.ndarray:
    h = win // 2
    p = np.pad(m, h, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(p, win), axis=-1)


def row_offsets(raw: np.ndarray, win: int = WIN) -> np.ndarray:
    """Décalage de chaque ligne de la mosaïque de Bayer (float32, une valeur
    par ligne)."""
    off = np.empty(raw.shape[0], np.float32)
    for par in (0, 1):
        rows = raw[par::2]
        acc = 0.0
        for col in (0, 1):
            m = np.median(rows[:, col::2], axis=1).astype(np.float32)
            acc = acc + (m - _vmedian(m, win))
        off[par::2] = 0.5 * acc
    return off


def correct(raw: np.ndarray, win: int = WIN) -> np.ndarray:
    """Pose corrigée (float32)."""
    r = raw.astype(np.float32)
    return r - row_offsets(r, win)[:, None]


def correct_u16(raw: np.ndarray, win: int = WIN) -> np.ndarray:
    """Pose corrigée, ramenée en uint16 (pour un développement par tables :
    JPEG des timelapses)."""
    out = correct(raw, win)
    np.rint(out, out=out)
    np.clip(out, 0, 65535, out=out)
    return out.astype(np.uint16)


def wanted(instrument: str | None) -> bool:
    return bool(instrument) and any(s in instrument.upper() for s in BANDED_SENSORS)
