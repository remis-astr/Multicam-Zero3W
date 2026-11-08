"""Rendu des vidéos de nuit en Halide (native/librender.so).

Remplace `_FrameRenderer.render` + `_quantize` d'AllskyStudio (allsky_app.py)
dans `process_video` : mêmes opérations float32, fusionnées en un passage sur
tous les cœurs (render_gen.cpp). Les coefficients sont calculés ici exactement
comme dans le code numpy ; le flou de la réduction du bruit de couleur et
celui du masque des étoiles saturées restent en OpenCV, comme avant.

Réglages couverts : étirement automatique (arcsinh) ou courbe GHS, balance
des blancs, réduction du bruit de couleur, convergence, saturation, contraste
et luminosité. Contraste local, HDR, débruitage/détail par ondelettes,
réduction d'étoiles, retrait du vert ou pas d'étirement : `render` renvoie
None et le montage garde le rendu numpy.
"""
from __future__ import annotations

import ctypes
import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

_LIB_PATH = Path(__file__).resolve().parents[3] / "native" / "librender.so"
_lib = None
_LARGE = ("lce", "hdr", "denoise", "detail", "stars")
_ELLIPSE5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_lut_cache: dict = {}


def _load():
    global _lib
    if _lib is None:
        try:
            lib = ctypes.CDLL(str(_LIB_PATH))
            P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
            lib.render_mask_run.argtypes = [P, I, I, P, I, F, P]
            lib.render_chroma_run.argtypes = [P, I, I, P, I, P, I, I, I, P, P]
            lib.render_final_run.argtypes = [P, I, I, P, P, I, I, P, P, I, I, P, I, P, P, P]
            lib.bgr_to_nv12_run.argtypes = [P, I, I, P]
            _lib = lib
        except OSError:
            _lib = False
    return _lib or None


def available() -> bool:
    return _load() is not None


def supported(renderer, frame: np.ndarray, p) -> bool:
    r = renderer.r
    return (p is not None and renderer.stretch in ("auto", "ghs")
            and not any(float(r.get(k, 0.0) or 0.0) > 0 for k in _LARGE)
            and not r.get("rm_green")
            and frame.dtype == np.float32 and frame.ndim == 3 and frame.shape[2] == 3
            and frame.shape[0] % 2 == 0 and frame.shape[1] % 2 == 0)


def _ptr(a: np.ndarray) -> int:
    assert a.flags.c_contiguous
    return a.ctypes.data


def _check(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"Halide {what} : statut {status}")


def _coef(p: dict, gains=None) -> tuple[np.ndarray, np.ndarray]:
    """a, b de _stretch_input (BGR, float32, mêmes opérations)."""
    med = p["med"][::-1].astype(np.float32)
    g = (p["gains"] if gains is None else gains)[::-1].astype(np.float32)
    c0 = p["c0"][::-1].astype(np.float32)
    inv = np.float32(1.0 / p["white"])
    return g * inv, (med - c0 - med * g) * inv


def _tone_lut(beta: float, n: int) -> np.ndarray:
    key = (beta, n)
    lut = _lut_cache.get(key)
    if lut is None:
        ab = float(np.arcsinh(beta))
        lut = (np.arcsinh(beta * np.linspace(0.0, 1.0, n)) / ab).astype(np.float32)
        if len(_lut_cache) > 8:
            _lut_cache.clear()
        _lut_cache[key] = lut
    return lut


def render(app, renderer, frame: np.ndarray, p, bits: int) -> "np.ndarray | None":
    """Image rendue et quantifiée (uint8 ou uint16, BGR), ou None si le
    réglage n'est pas couvert (le montage repasse alors par numpy)."""
    lib = _load()
    if lib is None or not supported(renderer, frame, p):
        return None
    r = renderer.r
    frame = np.ascontiguousarray(frame)
    h, w = frame.shape[:2]
    srgb = 1 if renderer.srgb else 0
    srgb_lut = np.ascontiguousarray(app._SRGB_LIN_F, dtype=np.float32)

    # étoiles saturées : masque (Halide), dilatation et flou (OpenCV, comme numpy)
    tmap, use_clip = np.zeros((1, 1), np.float32), 0
    if renderer.sat_level:
        mask = np.empty((h, w), np.uint8)
        _check(lib.render_mask_run(_ptr(frame), w, h, _ptr(srgb_lut), srgb,
                                   float(np.float32(0.95 * renderer.sat_level)), _ptr(mask)), "masque")
        if mask.any():
            tmap = cv2.GaussianBlur(cv2.dilate(mask, _ELLIPSE5).astype(np.float32), (0, 0), 1.0)
            use_clip = 1

    a, b = _coef(p)
    g_n = float(p["gains"][::-1].astype(np.float32).mean())
    an, bn = _coef(p, np.full(3, g_n))
    coef = np.ascontiguousarray(np.concatenate([a, b, an, bn]).astype(np.float32))

    # bruit de couleur : chrominance à demi-résolution (Halide), flou (OpenCV)
    chroma_nr = float(r.get("chroma_nr", 0.0) or 0.0)
    white = max(float(p["white"]), 1e-12)
    sig_v = max(float(p["sigma"]) / white, 1e-7)
    bg_v = float(p["bg"]) / white
    if chroma_nr > 0:
        cbh = np.empty((h // 2, w // 2, 3), np.float32)
        _check(lib.render_chroma_run(_ptr(frame), w, h, _ptr(srgb_lut), srgb, _ptr(tmap),
                                     tmap.shape[1], tmap.shape[0], use_clip, _ptr(coef), _ptr(cbh)),
               "chrominance")
        cbh = np.ascontiguousarray(cv2.GaussianBlur(cbh, (0, 0), max(0.3, chroma_nr / 2.0)))
    else:
        cbh = np.zeros((1, 1, 3), np.float32)

    # courbe
    n = app._AS_LUT_N
    beta = float(p["beta"])
    ab = float(np.arcsinh(beta))
    if renderer.curve is None:
        lut, over_mode = _tone_lut(beta, n), 0
        slope0, end_val, end_slope = beta / ab, 0.0, 0.0
    else:
        lut, over_mode = np.ascontiguousarray(renderer.curve, dtype=np.float32), 1
        slope0 = float(lut[1]) * (len(lut) - 1)
        end_val = float(lut[-1])
        end_slope = max(0.0, float(lut[-1] - lut[-2]) * (len(lut) - 1))

    converge = 3.5 if r.get("converge", True) else 0.0
    sat = float(r.get("saturation", 1.0))
    c, bri = float(r.get("contrast", 1.0)), float(r.get("brightness", 0.0))
    use_cb = 1 if (abs(c - 1.0) > 1e-3 or abs(bri) > 1e-3) else 0
    fp = np.array([bg_v, 1.0 / (12.0 * sig_v), beta, ab, slope0, end_val, end_slope, converge,
                   sat if abs(sat - 1.0) > 1e-3 else 0.0, c, 0.5 + bri / 255.0], np.float32)
    ip = np.array([srgb, use_clip, 1 if chroma_nr > 0 else 0, over_mode, use_cb,
                   1 if bits == 16 else 0], np.int32)
    out = np.empty((h, w, 3), np.uint16 if bits == 16 else np.uint8)
    _check(lib.render_final_run(_ptr(frame), w, h, _ptr(srgb_lut), _ptr(tmap), tmap.shape[1],
                                tmap.shape[0], _ptr(coef), _ptr(cbh), cbh.shape[1], cbh.shape[0],
                                _ptr(lut), len(lut), _ptr(fp), _ptr(ip), _ptr(out)), "rendu")
    return out


# --- encodeur H.264 matériel (native/rk_venc, même interface que l'aw_venc de
# l'A7S) : rkvenc du RK3566 par Rockchip MPP --------------------------------
_HW_VENC = _LIB_PATH.parent / "rk_venc"


def hw_h264_available() -> bool:
    """rk_venc construit (MPP installé : zero3w/build-mpp.sh) et accès aux
    périphériques (règle udev zero3w/99-minicam-mpp.rules, groupe video)."""
    import os
    return (_load() is not None and _HW_VENC.is_file() and os.access(_HW_VENC, os.X_OK)
            and all(os.access(d, os.R_OK | os.W_OK)
                    for d in ("/dev/mpp_service", "/dev/dma_heap/system")))


def nv12(frame: np.ndarray) -> np.ndarray:
    """BGR uint8 (h, w, 3), dimensions paires -> NV12 BT.709 limité (w*h*3/2 octets)."""
    lib = _load()
    frame = np.ascontiguousarray(frame)
    h, w = frame.shape[:2]
    out = np.empty(w * h * 3 // 2, np.uint8)
    _check(lib.bgr_to_nv12_run(_ptr(frame), w, h, _ptr(out)), "NV12")
    return out


def hw_h264_cmd(size: tuple, fps: float, crf: int) -> list:
    """Commande de l'encodeur : QP fixe = CRF + 4 (CRF 18 de x264 ≈ QP 22 à
    l'œil sur un ciel de nuit 4K, 02/11), une image clé par seconde."""
    w, h = size
    fps_i = max(1, int(round(fps)))
    return [str(_HW_VENC), "--width", str(w), "--height", str(h), "--fps", str(fps_i),
            "--qp", str(max(10, min(51, int(crf) + 4))), "--gop", str(fps_i)]
