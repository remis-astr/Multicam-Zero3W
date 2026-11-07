#!/usr/bin/env python3
"""
AllskyStudio (AllSky Video Processor)
Ubuntu desktop app — compile AllSky timelapse MP4 from .jpg/.png/.fit/.fits images.

Dependencies:
    pip install customtkinter opencv-python numpy scipy astropy
"""

import os
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from tkinter import filedialog, messagebox

import base64
import io
import json
import tkinter as _tk

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image as _PILImage

try:
    from PIL import ImageTk as _PILImageTk
    _HAS_PIL_TK = True
except ImportError:
    _HAS_PIL_TK = False

_SETTINGS_FILE  = os.path.expanduser("~/.config/allsky_app/settings.json")

_N_IO_WORKERS   = min(os.cpu_count() or 4, 8)          # parallel image readers
_PREFETCH       = _N_IO_WORKERS * 2                    # sliding-window buffer size
_N_DET_WORKERS  = max(1, (os.cpu_count() or 4) // 2)  # CPU workers for Dg (median)
# GPU morpho runs in a single dedicated thread — no contention, continuous GPU load

# OpenCV names Bayer conversions after the 2×2 block starting at pixel (1, 1),
# not (0, 0): a FITS BAYERPAT "BGGR" sensor needs COLOR_BAYER_RG2BGR (checked
# against a Siril debayer of an IMX477 frame — the same-named constants swap
# red and blue).
_BAYER_MAP = {
    "RGGB": cv2.COLOR_BAYER_BG2BGR,
    "BGGR": cv2.COLOR_BAYER_RG2BGR,
    "GRBG": cv2.COLOR_BAYER_GB2BGR,
    "GBRG": cv2.COLOR_BAYER_GR2BGR,
}

_IMG_EXTS = (".jpg", ".jpeg", ".png", ".fit", ".fits")
# Images this app writes into the source folder: never inputs of a later run
_OWN_OUTPUTS = ("_startrail.png", "_stackalign.png", "_stackvideo_final.png",
                "_stackalign_linear.fits", "_stackvideo_linear.fits")


def _list_images(src_dir: str) -> list:
    """
    Sorted image paths of a folder (any extension case, hidden files and the
    app's own result images skipped).
    """
    try:
        with os.scandir(src_dir) as it:
            return sorted(e.path for e in it
                          if not e.name.startswith(".")
                          and os.path.splitext(e.name)[1].lower() in _IMG_EXTS
                          and not e.name.lower().endswith(_OWN_OUTPUTS)
                          and e.is_file())
    except OSError:
        return []


def _percentiles(data: np.ndarray, qs) -> list:
    """
    np.percentile(data, qs) (linear interpolation), exact. Integer data
    (uint16 FITS) goes through a histogram: ~5× faster than the partition
    np.percentile does on a 4K frame.
    """
    data = np.asarray(data)
    if np.issubdtype(data.dtype, np.integer) and data.size:
        flat = data.ravel()
        lo, hi = int(flat.min()), int(flat.max())
        if hi - lo < (1 << 22):
            idx = (flat - lo) if lo else flat
            cum = np.cumsum(np.bincount(idx.astype(np.intp, copy=False)))
            n = flat.size
            out = []
            for q in qs:
                pos = q / 100.0 * (n - 1)
                k = int(pos)
                v0 = int(np.searchsorted(cum, k, side="right"))
                v1 = int(np.searchsorted(cum, min(k + 1, n - 1), side="right"))
                out.append(lo + v0 + (pos - k) * (v1 - v0))
            return out
    return [float(v) for v in np.percentile(data, qs)]


# Output orientation: UI label → key (applied to every saved image / video)
_ORIENTS = {
    "Normale": "none",
    "Rotation 180°": "rot180",
    "Miroir horizontal": "flipH",
    "Miroir vertical": "flipV",
    "Rotation 90° horaire": "cw",
    "Rotation 90° anti-horaire": "ccw",
}


def _orient(img: "np.ndarray | None", o: str) -> "np.ndarray | None":
    """Rotate / mirror an image (any dtype, 1 or 3 channels)."""
    if img is None or o in (None, "", "none"):
        return img
    if o == "rot180":
        out = cv2.rotate(img, cv2.ROTATE_180)
    elif o == "flipH":
        out = cv2.flip(img, 1)
    elif o == "flipV":
        out = cv2.flip(img, 0)
    elif o == "cw":
        out = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif o == "ccw":
        out = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        return img
    return np.ascontiguousarray(out)


def _orient_size(w: int, h: int, o: str) -> tuple:
    return (h, w) if o in ("cw", "ccw") else (w, h)


_FFMPEG = shutil.which("ffmpeg")

# Video codecs: UI label → key. "mp4v" (OpenCV) is the fallback without ffmpeg.
_CODECS = {
    "H.264 (compatible partout)": "h264",
    "H.265 10 bits (meilleure qualité)": "h265",
    "H.264 GPU (rapide, peu de RAM)": "h264_gpu",
    "MPEG-4 (OpenCV, sans ffmpeg)": "mp4v",
}


def _find_vaapi_device() -> "str | None":
    """
    VAAPI render node able to encode H.264 (AMD / Intel GPU through Mesa or
    the Intel driver), checked once with a tiny test encode — the encoder
    list alone says nothing about the hardware present.
    """
    try:
        nodes = sorted(n for n in os.listdir("/dev/dri") if n.startswith("renderD"))
    except OSError:
        return None
    for node in nodes if _FFMPEG else []:
        dev = os.path.join("/dev/dri", node)
        try:
            r = subprocess.run(
                [_FFMPEG, "-v", "error", "-vaapi_device", dev,
                 "-f", "lavfi", "-i", "color=c=gray:s=256x144:d=0.1",
                 "-vf", "format=nv12,hwupload", "-c:v", "h264_vaapi", "-f", "null", "-"],
                capture_output=True, timeout=15)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0:
            return dev
    return None


_VAAPI_DEV = _find_vaapi_device()
if not _VAAPI_DEV:
    del _CODECS["H.264 GPU (rapide, peu de RAM)"]


def _frame_number(path: str) -> "int | None":
    """Numéro d'une pose d'après son nom (00000123.fits -> 123), sinon None."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return int(stem) if stem.isdigit() else None


class _AsyncWriter:
    """
    Video writer whose encoding runs on its own thread, overlapped with the
    processing. With ffmpeg: H.264 (8 bits) or H.265 10 bits (fed 16-bit
    frames: no banding in the sky gradients), BT.709 tagged, CRF quality.
    Without ffmpeg, or for "mp4v": OpenCV's MPEG-4 Part 2.
    write() takes uint8 or uint16 BGR frames (converted to `bits` as needed);
    they must not be modified afterwards. Odd sizes are cropped to even.
    """

    def __init__(self, path: str, fps: float, size: tuple,
                 codec: str = "h264", crf: int = 18, max_pending: int = 4,
                 orient: str = "none"):
        self.orient = orient
        self.labels: "list | None" = None   # texte incrusté par image (date/heure), dans l'ordre
        self.repeats: "list | None" = None  # nombre d'écritures de chaque image (ralenti), dans l'ordre
        self._n_written = 0
        w, h = _orient_size(int(size[0]), int(size[1]), orient)
        self.size = (w - w % 2, h - h % 2)
        self.path = path
        self.error = ""
        self._proc = None
        self._w = None
        self._log = None
        if codec == "h264_gpu" and not _VAAPI_DEV:
            codec = "h264"
        if codec not in ("h264", "h265", "h264_gpu") or not _FFMPEG:
            codec = "mp4v"
        self.codec = codec
        # Big frames: the default encoder threading/lookahead costs ~2 GB at
        # 7 MP (x264 1.8, x265 2.3 — measured); trimmed: x264 0.7, x265 1.5.
        big = w * h > _ENC_BIG_PX
        self.bits = 16 if codec == "h265" else 8
        self._venc = None
        self._venc_log = None
        if codec == "h264" and _HW_H264 is not None:
            # hardware encoder -> H.264 Annex-B -> ffmpeg stream copy into MP4
            # (BT.709 limited range tagged in the bitstream)
            codec = self.codec = "h264_hw"
            self._venc_log = tempfile.TemporaryFile()
            self._venc = subprocess.Popen(_HW_H264.cmd(self.size, fps, crf), stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=self._venc_log)
            cmd = [_FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                   # -r on the input: the encoder's SPS timing (time_scale
                   # 1200000) otherwise gives a wrong duration (0.3 s for 2 s)
                   "-r", str(fps), "-f", "h264", "-i", "-", "-c:v", "copy",
                   "-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1"
                             ":matrix_coefficients=1:video_full_range_flag=0",
                   "-movflags", "+faststart", path]
            self._log = tempfile.TemporaryFile()
            self._proc = subprocess.Popen(cmd, stdin=self._venc.stdout,
                                          stdout=subprocess.DEVNULL, stderr=self._log)
            self._venc.stdout.close()
        elif codec == "mp4v":
            self._w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
        else:
            gpu = codec == "h264_gpu"
            # GPU (VAAPI, constant QP): QP = CRF − 6 matches x264's quality
            # (SSIM measured on M31: CRF 18 ≈ QP 12, files ~2.5× larger)
            enc = (["-c:v", "h264_vaapi", "-rc_mode", "CQP",
                    "-qp", str(max(1, min(51, int(crf) - 6))), "-profile:v", "high"]
                   if gpu else
                   ["-c:v", "libx265", "-preset", "medium", "-crf", str(int(crf)),
                    "-pix_fmt", "yuv420p10le", "-tag:v", "hvc1",
                    "-x265-params", "log-level=error"
                    + (":frame-threads=1:rc-lookahead=5:bframes=2:ctu=32:pools=4" if big else "")]
                   if codec == "h265" else
                   # big frames: preset veryfast — 4K on the A7S 0.56 s per frame
                   # instead of 2.9 s (medium + sliced threads), file no larger
                   # on night skies at the same CRF (measured 02/11)
                   ["-c:v", "libx264", "-preset", "veryfast" if big else "medium",
                    "-crf", str(int(crf)), "-pix_fmt", "yuv420p", "-profile:v", "high"])
            cmd = [_FFMPEG, "-y", "-hide_banner", "-loglevel", "error",
                   *(["-vaapi_device", _VAAPI_DEV] if gpu else []),
                   "-f", "rawvideo", "-pix_fmt", "bgr48le" if self.bits == 16 else "bgr24",
                   "-s", f"{self.size[0]}x{self.size[1]}", "-r", str(fps), "-i", "-",
                   "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv"
                                 ":flags=accurate_rnd+full_chroma_int"
                                 + (",format=nv12,hwupload" if gpu else ""),
                   *enc,
                   "-colorspace", "bt709", "-color_primaries", "bt709",
                   "-color_trc", "bt709", "-color_range", "tv",
                   "-movflags", "+faststart", path]
            self._log = tempfile.TemporaryFile()
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                          stdout=subprocess.DEVNULL, stderr=self._log)
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._pending: deque = deque()
        self._max = max_pending

    def isOpened(self) -> bool:
        if self._venc is not None and self._venc.poll() is not None:
            return False
        if self._proc is not None:
            return self._proc.poll() is None
        return self._w.isOpened()

    def _ffmpeg_log(self) -> str:
        out = ""
        for f in (self._venc_log, self._log):
            if f is None:
                continue
            try:
                f.seek(0)
                out += f.read().decode("utf-8", "replace").strip()[-1500:] + "\n"
            except Exception:
                pass
        return out.strip()

    def _write(self, frame: np.ndarray) -> None:
        frame = _orient(frame, self.orient)
        w, h = self.size
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = frame[:h, :w]
        if self.bits == 16 and frame.dtype == np.uint8:
            frame = frame.astype(np.uint16) * np.uint16(257)
        elif self.bits == 8 and frame.dtype == np.uint16:
            frame = (frame >> 8).astype(np.uint8)
        if self.labels is not None:
            k = self._n_written
            if k < len(self.labels) and self.labels[k]:
                frame = np.array(frame, copy=True)
                _draw_stamp(frame, self.labels[k])
        k = self._n_written
        count = self.repeats[k] if self.repeats is not None and k < len(self.repeats) else 1
        self._n_written += 1
        if self._proc is None:
            data = np.ascontiguousarray(frame)
            for _ in range(count):
                self._w.write(data)
            return
        if self._venc is not None:
            try:
                data = memoryview(_HW_H264.nv12(frame))
                for _ in range(count):
                    self._venc.stdin.write(data)
            except (BrokenPipeError, OSError):
                self._venc.wait()
                raise RuntimeError("L'encodeur matériel s'est arrêté :\n" + self._ffmpeg_log())
            return
        try:
            data = memoryview(np.ascontiguousarray(frame))
            for _ in range(count):
                self._proc.stdin.write(data)
        except (BrokenPipeError, OSError):
            self._proc.wait()
            raise RuntimeError("L'encodeur ffmpeg s'est arrêté :\n" + self._ffmpeg_log())

    def write(self, frame: np.ndarray) -> None:
        while len(self._pending) >= self._max:
            self._pending.popleft().result()
        self._pending.append(self._pool.submit(self._write, frame))

    def release(self) -> None:
        """Flush and close; never raises (see check()) — safe in error paths."""
        if self._pool is None:
            return
        try:
            while self._pending:
                try:
                    self._pending.popleft().result()
                except Exception as exc:
                    self.error = self.error or str(exc)
        finally:
            self._pool.shutdown(wait=True)
            self._pool = None
            if self._venc is not None:
                try:
                    self._venc.stdin.close()
                except OSError:
                    pass
                if self._venc.wait() != 0 and not self.error:
                    self.error = "Échec de l'encodeur matériel :\n" + self._ffmpeg_log()
                if self._proc.wait() != 0 and not self.error:
                    self.error = "Échec de l'empaquetage ffmpeg :\n" + self._ffmpeg_log()
                self._venc_log.close()
                self._log.close()
            elif self._proc is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
                if self._proc.wait() != 0 and not self.error:
                    self.error = "Échec de l'encodage ffmpeg :\n" + self._ffmpeg_log()
                self._log.close()
            else:
                self._w.release()

    def check(self) -> None:
        if self.error:
            raise RuntimeError(self.error)


_ENC_BIG_PX = 3_000_000      # frames above this get the low-memory encoder settings


def _encoder_mem_gb(codec: str, w: int, h: int) -> float:
    """RAM of the ffmpeg encoder (measured, see _AsyncWriter)."""
    px = w * h
    if codec == "h264_gpu" and _VAAPI_DEV:
        return 0.2
    if codec not in ("h264", "h265") or not _FFMPEG:
        return 0.05
    per_px = ((220 if codec == "h265" else 105) if px > _ENC_BIG_PX
              else (400 if codec == "h265" else 300))
    return 0.1 + per_px * px / 1e9


def _make_writer(path: str, params: dict, size: tuple,
                 orient: "str | None" = None) -> "_AsyncWriter":
    """size: frames as handed to write(); the video is oriented by the writer."""
    return _AsyncWriter(path, params["fps"], size,
                        codec=params.get("video_codec", "h264"),
                        crf=int(params.get("video_crf", 18)),
                        orient=params.get("orient", "none") if orient is None else orient)


class _RenderQueue:
    """
    Renders frames on a small thread pool (NumPy / OpenCV release the GIL)
    and hands them to the writer in order. render_fn(*args) → uint8/16 frame.
    Leaving the `with` block on an exception drops the frames in flight.
    """

    def __init__(self, render_fn, writer: "_AsyncWriter", workers: int = 3):
        self._fn, self._writer = render_fn, writer
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._pending: deque = deque()
        self._max = workers * 2

    def submit(self, *args) -> None:
        self._pending.append(self._pool.submit(self._fn, *args))
        while len(self._pending) > self._max:
            self._writer.write(self._pending.popleft().result())

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            while self._pending:
                self._writer.write(self._pending.popleft().result())
        self._pool.shutdown(wait=True, cancel_futures=True)
        return False


# Edge-aware variants (sharper stars, less colour fringing; 8/16-bit)
_BAYER_EA = {
    cv2.COLOR_BAYER_BG2BGR: cv2.COLOR_BAYER_BG2BGR_EA,
    cv2.COLOR_BAYER_RG2BGR: cv2.COLOR_BAYER_RG2BGR_EA,
    cv2.COLOR_BAYER_GB2BGR: cv2.COLOR_BAYER_GB2BGR_EA,
    cv2.COLOR_BAYER_GR2BGR: cv2.COLOR_BAYER_GR2BGR_EA,
}

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# Night-sky palette (the app is dark-only)
_C = {
    "bg":           "#0D111C",
    "surface":      "#151B2B",
    "surface2":     "#1D2438",
    "border":       "#2A3350",
    "canvas":       "#080B12",
    "text":         "#E2E6F3",
    "muted":        "#8A93B2",
    "dim":          "#4F5878",
    "accent":       "#6E7BFF",
    "accent_hover": "#5664E8",
    "accent_dark":  "#4552C9",
    "accent_soft":  "#9AA4FF",
    "ok":           "#4CD4A0",
    "ok_bg":        "#14302A",
    "warn":         "#F2B84B",
    "danger":       "#D9534F",
    "danger_hover": "#B94441",
}


def _apply_theme() -> None:
    """Recolour the built-in CTk theme (must run before any widget exists)."""
    t = ctk.ThemeManager.theme

    def put(widget: str, **kv):
        for k, v in kv.items():
            t[widget][k] = [v, v]

    put("CTk", fg_color=_C["bg"])
    put("CTkToplevel", fg_color=_C["bg"])
    put("CTkFrame", fg_color=_C["surface"], top_fg_color=_C["surface2"],
        border_color=_C["border"])
    put("CTkButton", fg_color=_C["accent"], hover_color=_C["accent_hover"],
        text_color="#FFFFFF", text_color_disabled=_C["muted"])
    put("CTkLabel", text_color=_C["text"])
    t["CTkLabel"]["text_color_disabled"] = [_C["dim"], _C["dim"]]
    put("CTkEntry", fg_color=_C["canvas"], border_color=_C["border"],
        text_color=_C["text"], placeholder_text_color=_C["dim"])
    put("CTkCheckBox", fg_color=_C["accent"], hover_color=_C["accent_hover"],
        border_color=_C["muted"], text_color=_C["text"], text_color_disabled=_C["dim"])
    put("CTkSwitch", fg_color=_C["border"], progress_color=_C["accent"],
        button_color="#E2E6F3", button_hover_color="#FFFFFF",
        text_color=_C["text"], text_color_disabled=_C["dim"])
    put("CTkProgressBar", fg_color=_C["surface2"], progress_color=_C["accent"])
    put("CTkSlider", fg_color=_C["border"], progress_color=_C["accent_dark"],
        button_color=_C["accent"], button_hover_color=_C["accent_soft"])
    put("CTkOptionMenu", fg_color=_C["surface2"], button_color=_C["border"],
        button_hover_color=_C["accent_dark"], text_color=_C["text"],
        text_color_disabled=_C["dim"])
    put("CTkSegmentedButton", fg_color=_C["surface2"], selected_color=_C["accent"],
        selected_hover_color=_C["accent_hover"], unselected_color=_C["surface2"],
        unselected_hover_color=_C["border"], text_color=_C["text"],
        text_color_disabled=_C["muted"])
    put("CTkScrollbar", button_color=_C["border"], button_hover_color=_C["dim"])
    put("CTkScrollableFrame", label_fg_color=_C["surface2"])
    put("DropdownMenu", fg_color=_C["surface2"], hover_color=_C["border"],
        text_color=_C["text"])
    put("CTkTextbox", fg_color=_C["canvas"], text_color=_C["text"],
        scrollbar_button_color=_C["border"])


_apply_theme()


# ─── GHS — Generalized Hyperbolic Stretch ─────────────────────────────────────

def _ghs_on_array(x: np.ndarray, SP: float, D: float, b: float,
                  LP: float, HP: float) -> np.ndarray:
    """
    GHS on a 1-D float64 array in [0, 1].  Used to build the LUT (256 pts).

    Formulas (continuous at SP, T(0)=0, T(1)=1):
      v > SP  : T(v) = SP + (1-SP) * arcsinh(D*(v-SP)/(1-SP)) / arcsinh(D)
      v <= SP : T(v) = SP - SP     * arcsinh(D*(SP-v)/SP)      / arcsinh(D)

    arcsinh is concave → T(v) ≥ v above SP (brightening stretch).
    Lowering SP widens the stretched zone → brighter result, as expected.
    D=0 → identity.  b compresses highlights after the stretch.
    LP/HP: linear extensions to protect shadows / highlights.
    """
    eps = 1e-12
    x = np.clip(x, 0.0, 1.0)

    if D < eps:
        return x.copy()

    asinh_D   = float(np.arcsinh(D))
    range_hi  = max(1.0 - SP, eps)
    range_lo  = max(SP, eps)

    def _core(v):
        out = np.empty_like(v)
        hi = v > SP
        lo = ~hi
        if hi.any():
            t = np.clip((v[hi] - SP) / range_hi, 0.0, 1.0)
            out[hi] = SP + (1.0 - SP) * np.arcsinh(D * t) / asinh_D
        if lo.any():
            t = np.clip((SP - v[lo]) / range_lo, 0.0, 1.0)
            out[lo] = SP - SP * np.arcsinh(D * t) / asinh_D
        if b > 0.0:
            above = out > SP
            exc = out[above] - SP
            out[above] = SP + exc / (1.0 + b * exc)
        return out

    m_shadow = x <= LP
    m_high   = x >= HP
    m_core   = (~m_shadow) & (~m_high)
    result   = np.empty_like(x)

    if m_core.any():
        result[m_core] = _core(x[m_core])

    if m_shadow.any():
        if LP > eps:
            t_LP = float(_core(np.array([LP]))[0])
            result[m_shadow] = x[m_shadow] * (t_LP / LP)
        else:
            result[m_shadow] = x[m_shadow]

    if m_high.any():
        if HP < 1.0 - eps:
            t_HP = float(_core(np.array([HP]))[0])
            result[m_high] = t_HP + (x[m_high] - HP) / (1.0 - HP) * (1.0 - t_HP)
        else:
            result[m_high] = x[m_high]

    return result


def build_ghs_lut(SP: float, D: float, b: float,
                  LP: float, HP: float,
                  gamma: float = 1.0) -> np.ndarray:
    """
    Precompute a 256-entry uint8 LUT for GHS (called once per video).
    cv2.LUT() then applies it in SIMD to every frame: ~0.5 ms vs ~40 ms
    for per-frame sinh() over millions of pixels.

    gamma > 1  (typiquement 2.2 pour JPEG ISP sRGB) :
      1. Délinéarise l'entrée  x_lin = x ^ gamma     (ISP gamma → espace linéaire)
      2. Applique le GHS sur données linéaires
      3. Ré-encode la sortie   y_enc = y ^ (1/gamma)  (retour espace affichage)
    gamma = 1.0 → aucune correction (données déjà linéaires ou RAW).
    """
    x = np.arange(256, dtype=np.float64) / 255.0
    if gamma > 1.01:
        np.power(x, gamma, out=x)
    y = _ghs_on_array(x, SP, D, b, LP, HP)
    if gamma > 1.01:
        np.power(np.clip(y, 0.0, 1.0), 1.0 / gamma, out=y)
    return (np.clip(y, 0.0, 1.0) * 255.0).astype(np.uint8)


# ─── FITS loader ──────────────────────────────────────────────────────────────

def _load_fits(path: str, bayer_code=None) -> np.ndarray | None:
    """
    Load a FITS file → float32 BGR array normalised to [0, 255].
    bayer_code: cv2.COLOR_BAYER_* for raw Bayer FITS, or None (grayscale → 3ch).
    Supports uint16 (ZWO/ASI standard), uint8, int16/int32, float32/float64.
    """
    try:
        from astropy.io import fits as _fits
        with _fits.open(path, memmap=False) as hdul:
            data = hdul[0].data
            if data is None:
                for hdu in hdul[1:]:
                    if hdu.data is not None and hdu.data.ndim >= 2:
                        data = hdu.data
                        break
            if data is None:
                return None

            # Percentile stretch: map p0.5–p99.5 to [0,255].
            # More robust than dtype-range normalization for AllSky FITS where
            # the actual sky signal typically uses only a small fraction of the
            # ADU range (e.g. 300–8000 out of 65535 for a cooled ASI camera).
            p_lo, p_hi = _percentiles(data, (0.5, 99.5))
            arr = np.asarray(data, dtype=np.float32)
            if p_hi > p_lo:
                arr = (arr - np.float32(p_lo)) * np.float32(255.0 / (p_hi - p_lo))
            arr = np.clip(arr, 0.0, 255.0)

            if arr.ndim == 2:
                # Grayscale or raw Bayer
                if bayer_code is not None:
                    bgr = cv2.cvtColor(arr.astype(np.uint8), bayer_code).astype(np.float32)
                else:
                    bgr = np.stack([arr, arr, arr], axis=2)
            elif arr.ndim == 3:
                # Detect (C, H, W) vs (H, W, C)
                if arr.shape[0] in (1, 3) and arr.shape[0] < arr.shape[1] // 2:
                    arr = arr.transpose(1, 2, 0)
                if arr.shape[2] == 1:
                    g = arr[:, :, 0]
                    bgr = np.stack([g, g, g], axis=2)
                elif arr.shape[2] == 3:
                    bgr = arr[:, :, ::-1].copy()   # RGB → BGR
                else:
                    g = arr[:, :, 0]
                    bgr = np.stack([g, g, g], axis=2)
            else:
                return None

            return bgr

    except ImportError:
        return None
    except Exception:
        return None


# ─── Linear loading (shared by every pipeline) ────────────────────────────────
#
# Frames are float32 BGR in "sky units": FITS are mapped with ONE scale for the
# whole night (p_lo → 0, p_hi → 255, the median of the sampled frames' p0.5 /
# p99.5) and are NOT clipped, so stars and bright cores keep their real
# values (up to ~40× the sky level on a 12-bit sensor). JPEG/PNG stay 0–255.
# The sky therefore sits where it always did (thresholds in « niveaux » keep
# their meaning) and the renderer, not the loader, decides how to fit the
# highlights.

def _load_cfg(params: dict, paths: list, max_width: int = 0,
              hot: "bool | None" = None, scale: "tuple | None" = None) -> dict:
    """Loading settings for a sequence (night scale computed once, or given)."""
    bayer_code = params.get("bayer_code", None)
    p_lo, p_hi = scale or compute_global_scale(paths, bayer_code=bayer_code)
    first = paths[0] if paths else ""
    is_fits = os.path.splitext(first)[1].lower() in ('.fit', '.fits')
    return dict(
        bayer_code=bayer_code, p_lo=p_lo, p_hi=p_hi,
        hot=bool(params.get("hot_pixels", True)) if hot is None else hot,
        max_width=int(max_width or 0),
        # sensor clipping level in sky units (white-balance fade on star cores)
        sat_level=_sensor_saturation_level(first, p_lo, p_hi, False) if first else None,
        srgb=not is_fits,
    )


def _resize_to_width(img: np.ndarray, max_width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if not max_width or w <= max_width:
        return img
    nw = max_width - max_width % 2
    nh = max(2, int(round(h * nw / w)) // 2 * 2)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def _load_linear(path: str, cfg: dict) -> "np.ndarray | None":
    """One image → float32 BGR sky units (hot pixels fixed, then downscaled)."""
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.fit', '.fits'):
        frame = _load_fits_float(path, cfg["bayer_code"], cfg["p_lo"], cfg["p_hi"])
    else:
        img = cv2.imread(path)
        frame = None if img is None else img.astype(np.float32)
    if frame is None:
        return None
    if cfg.get("hot"):
        frame = _remove_hot_pixels(frame)
    if cfg.get("clip"):
        # detection on the sky range only (as before the linear rework): the
        # shot noise of bright cores (galaxy, Moon, city glow) is large in
        # absolute terms and would pass any satellite threshold
        np.minimum(frame, 255.0, out=frame)
    return _resize_to_width(frame, cfg.get("max_width", 0))


def _load_linear_group(args: tuple) -> np.ndarray:
    """
    ThreadPoolExecutor worker: mean of a group of images (1 = no stacking,
    N = rolling stack). Unreadable files are replaced by the previous image
    of the group, or by `fallback`; other sizes are resized to the fallback's.
    args = (paths_group, fallback, cfg)
    """
    paths_group, fallback, cfg = args
    imgs = []
    last = fallback
    for p in paths_group:
        img = _load_linear(p, cfg)
        if img is None:
            img = last
        elif img.shape != fallback.shape:
            img = cv2.resize(img, (fallback.shape[1], fallback.shape[0]),
                             interpolation=cv2.INTER_AREA)
        imgs.append(img)
        last = img
    if len(imgs) == 1:
        return imgs[0].copy() if imgs[0] is fallback else imgs[0]
    acc = np.zeros_like(fallback)
    for img in imgs:
        acc += img
    acc *= np.float32(1.0 / len(imgs))
    return acc


def _first_frame(paths: list, cfg: dict) -> "np.ndarray | None":
    for p in paths:
        img = _load_linear(p, cfg)
        if img is not None:
            return img
    return None


def _to_u8(disp: np.ndarray) -> np.ndarray:
    """Display float [0, 1] → uint8 (rounded)."""
    out = disp * np.float32(255.0)
    out += 0.5
    np.clip(out, 0, 255, out=out)
    return out.astype(np.uint8)


def _to_u16(disp: np.ndarray) -> np.ndarray:
    out = disp * np.float32(65535.0)
    out += 0.5
    np.clip(out, 0, 65535, out=out)
    return out.astype(np.uint16)


def _quantize(disp: np.ndarray, bits: int) -> np.ndarray:
    return _to_u16(disp) if bits == 16 else _to_u8(disp)


# ─── Satellite enhancement helpers ───────────────────────────────────────────

def compute_global_scale(paths: list, sample: int = 30,
                          bayer_code=None) -> tuple:
    """
    Sample up to `sample` FITS images to estimate a single (p_lo, p_hi)
    pair for radiometrically consistent linear loading across a sequence.
    For JPEG/PNG sequences returns (0.0, 255.0) — no-op.
    """
    try:
        from astropy.io import fits as _fits
        has_astropy = True
    except ImportError:
        has_astropy = False

    fits_paths = [p for p in paths
                  if os.path.splitext(p)[1].lower() in ('.fit', '.fits')]
    if not fits_paths or not has_astropy:
        return 0.0, 255.0

    step = max(1, len(fits_paths) // sample)
    sampled = fits_paths[::step][:sample]
    lows, highs = [], []
    for p in sampled:
        try:
            from astropy.io import fits as _fits
            with _fits.open(p, memmap=False) as hdul:
                data = hdul[0].data
                if data is None:
                    continue
                lo, hi = _percentiles(data, (0.5, 99.5))
                lows.append(lo)
                highs.append(hi)
        except Exception:
            continue

    if not lows:
        return 0.0, 255.0
    p_lo = float(np.median(lows))
    p_hi = float(np.median(highs))
    return p_lo, max(p_hi, p_lo + 1.0)


# ─── Video processing (background thread) ────────────────────────────────────

# Large frames are rendered in horizontal strips on several threads (the
# numpy/OpenCV steps release the GIL): 4K timelapse render 4.1 s on one core.
# Only when every enabled step is local — the large-scale ones (local
# contrast, HDR, wavelet denoise/detail, star reduction) see the whole frame.
_STRIP_MIN_PX = 4_000_000
# Optional native renderer (set by the embedding app, e.g. Multicam's Halide
# build): fn(renderer, frame, p, bits) -> quantised frame, or None when the
# settings are not covered (then the numpy render below is used)
_FAST_RENDER = None
# Optional hardware H.264 encoder (set by the embedding app): object with
# cmd(size, fps, crf) -> argv of an encoder reading NV12 on stdin and writing
# Annex-B H.264 on stdout, and nv12(bgr_u8) -> NV12 bytes. Used for "h264".
_HW_H264 = None
_STRIP_MARGIN = 32           # > the widest local filter (chroma blur at half res)
_STRIP_POOL: "ThreadPoolExecutor | None" = None


def _strips_ok(r: dict) -> bool:
    return not any(float(r.get(k, 0.0) or 0.0) > 0 for k in ("lce", "hdr", "denoise", "detail", "stars"))


def _render_strips(renderer: "_FrameRenderer", frame: np.ndarray, p, bits: int) -> np.ndarray:
    """renderer.render + _quantize, strip by strip in parallel; same pixels
    as the whole-frame render (each strip carries _STRIP_MARGIN rows of
    context, even offsets keep the half-resolution chroma grid)."""
    global _STRIP_POOL
    h = frame.shape[0]
    n = max(2, min(8, os.cpu_count() or 4))
    if _STRIP_POOL is None:
        _STRIP_POOL = ThreadPoolExecutor(max_workers=n, thread_name_prefix="strip")
    step = -(-h // n) + 1 & ~1
    bounds = [(y, min(h, y + step)) for y in range(0, h, step)]
    out = np.empty(frame.shape[:2] + (3,), np.uint16 if bits == 16 else np.uint8)

    def one(b):
        y0, y1 = b
        a0, a1 = max(0, y0 - _STRIP_MARGIN), min(h, y1 + _STRIP_MARGIN)
        q = _quantize(renderer.render(frame[a0:a1].copy(), p), bits)
        out[y0:y1] = q[y0 - a0:y0 - a0 + (y1 - y0)]

    for f in [_STRIP_POOL.submit(one, b) for b in bounds]:
        f.result()
    return out


def _render_workers(w: int = 0, h: int = 0) -> int:
    """Parallel renders of w×h video frames: ~1 GB budget (a 4K render
    needs ~1 GB, see _RENDER_BYTES_PX; 3 of them OOM-killed the service on
    the 4 GB A7S), at most 3 and half the cores."""
    n = max(1, min(3, (os.cpu_count() or 4) // 2))
    if w and h:
        n = max(1, min(n, int(1e9 // (_RENDER_BYTES_PX * w * h))))
    return n


def process_video(params: dict,
                  progress_cb,   # (done: int, total: int) -> None
                  done_cb,        # (out_path: str) -> None
                  error_cb):      # (message: str) -> None
    """
    Full pipeline: linear load (night scale, hot pixels, downscale) → rolling
    stack → boost satellites → EMA → _FrameRenderer → encode.
    Loading runs ahead on an I/O pool, rendering on a small pool, encoding on
    the writer's thread: the main loop only does the sequential filters.
    """
    writer = None
    try:
        src_dir    = params["src_dir"]
        out_path   = params["out_path"]
        use_stack        = params["use_stack"]
        stack_n          = params["stack_n"]
        use_ema          = params["use_ema"]
        alpha_ema        = params["alpha_ema"]
        sat_boost        = params.get("sat_boost", 1.0)
        sat_thresh       = params.get("sat_thresh", 0.0)

        # ── Collect images ─────────────────────────────────────────────────
        paths = _list_images(src_dir)

        if not paths:
            error_cb("Aucune image (.jpg/.jpeg/.png/.fit/.fits) trouvée dans le dossier sélectionné.")
            return

        n = len(paths)
        if use_stack and n < stack_n:
            error_cb(f"Pas assez d'images pour le stacking "
                     f"(N={stack_n} demandé, {n} trouvé{'s' if n > 1 else ''}).")
            return

        total_frames = (n - stack_n + 1) if use_stack else n

        cfg = _load_cfg(params, paths, max_width=params.get("video_max_width", 0))
        first_img = _first_frame(paths, cfg)
        if first_img is None:
            error_cb("Impossible de lire la première image. Vérifiez le format.")
            return
        h, w = first_img.shape[:2]

        writer = _make_writer(out_path, params, (w, h))
        if not writer.isOpened():
            error_cb(f"Impossible d'ouvrir le fichier de sortie :\n{out_path}")
            return
        renderer = _FrameRenderer(params["render"], cfg["sat_level"], cfg["srgb"])

        if use_stack:
            load_args = [([paths[i + j] for j in range(stack_n)], first_img, cfg)
                         for i in range(total_frames)]
        else:
            load_args = [([paths[i]], first_img, cfg) for i in range(total_frames)]
        if params.get("timestamp"):
            writer.labels = [_frame_time_label(a[0][-1]) for a in load_args]
        if params.get("slow_repeats"):
            # ralenti : {numéro de fichier : nombre d'écritures}
            writer.repeats = [params["slow_repeats"].get(_frame_number(a[0][-1]), 1) for a in load_args]

        strips = w * h >= _STRIP_MIN_PX and _strips_ok(params["render"])

        def render(frame, p):
            if _FAST_RENDER is not None:
                out = _FAST_RENDER(renderer, frame, p, writer.bits)
                if out is not None:
                    return out
            if strips:
                return _render_strips(renderer, frame, p, writer.bits)
            return _quantize(renderer.render(frame, p), writer.bits)

        ema_state: np.ndarray | None = None
        ema_bg:    np.ndarray | None = None

        # 4K: ~100 MB per float frame plus the loaders' temporaries — the
        # default 8 threads / 16-frame window got the service OOM-killed
        n_io, prefetch = _stack_workers(h, w)

        with ThreadPoolExecutor(max_workers=n_io) as io_pool, \
             _RenderQueue(render, writer, _render_workers(w, h)) as rq:
            pending: dict[int, object] = {}
            next_submit = 0

            def _fill_prefetch(up_to: int) -> None:
                nonlocal next_submit
                while next_submit < min(up_to, total_frames):
                    pending[next_submit] = io_pool.submit(
                        _load_linear_group, load_args[next_submit])
                    next_submit += 1

            _fill_prefetch(prefetch)

            for i in range(total_frames):
                frame_f: np.ndarray = pending.pop(i).result()
                _fill_prefetch(i + 1 + prefetch)

                # ── Boost satellites ──────────────────────────────────────
                if sat_boost > 1.01:
                    if ema_bg is None:
                        ema_bg = frame_f.copy()
                    else:
                        cv2.addWeighted(frame_f, 0.02, ema_bg, 0.98, 0.0, dst=ema_bg)
                        excess = np.maximum(frame_f - ema_bg - sat_thresh, 0.0)
                        frame_f = frame_f + (sat_boost - 1.0) * excess

                # ── EMA ───────────────────────────────────────────────────
                if use_ema:
                    if ema_state is None:
                        ema_state = frame_f.copy()
                    else:
                        cv2.addWeighted(frame_f, alpha_ema,
                                        ema_state, 1.0 - alpha_ema,
                                        0.0, dst=ema_state)
                    frame_f = ema_state.copy()

                # ── Render (stats in order here, pixels on the pool) ──────
                rq.submit(frame_f, renderer.measure(frame_f))

                progress_cb(i + 1, total_frames)   # every frame: the UI throttles, cancel reacts at once

        writer.release()
        writer.check()
        done_cb(out_path)

    except Exception as exc:
        if writer is not None:
            writer.release()
        error_cb(f"{exc}\n\n{traceback.format_exc()}")


# ─── Star Trail processing ────────────────────────────────────────────────────

def process_star_trail(params: dict, progress_cb, done_cb, error_cb):
    """
    Star Trail : accumulation pixel-par-pixel par maximum (lighten blend),
    sur les données linéaires non écrêtées (les étoiles gardent leur couleur).

    Progressive → MP4 animé où les traînées se construisent image par image.
    Finale      → PNG 16 bits = max de toutes les images.

    Le paramètre decay (0.90–1.00) applique une atténuation à chaque étape :
      1.00 = traînées permanentes  |  < 1.00 = effet comète (les vieilles traînées
      s'effacent progressivement).
    """
    writer = None
    try:
        src_dir    = params["src_dir"]
        out_path   = params["out_path"]
        star_mode  = params["star_mode"]    # "progressive" | "final"
        decay      = params["star_decay"]
        sat_boost   = params["star_boost"]
        sat_thresh  = params["star_thresh"]

        paths = _list_images(src_dir)
        if not paths:
            error_cb("Aucune image trouvée dans le répertoire sélectionné.")
            return

        # Accumulated at full resolution (a downscaled max would thin the
        # trails); the video frames are downscaled at render time.
        cfg = _load_cfg(params, paths)
        first_img = _first_frame(paths, cfg)
        if first_img is None:
            error_cb("Impossible de lire la première image.")
            return
        h, w = first_img.shape[:2]
        max_w = int(params.get("video_max_width", 0) or 0)
        vid = _resize_to_width(np.zeros((h, w, 1), np.uint8), max_w)
        vh, vw = vid.shape[:2]

        total = len(paths)
        load_args = [([p], first_img, cfg) for p in paths]
        renderer = _FrameRenderer(params["render"], cfg["sat_level"], cfg["srgb"])

        if star_mode == "progressive":
            writer = _make_writer(out_path, params, (vw, vh))
            if not writer.isOpened():
                error_cb(f"Impossible d'ouvrir le fichier de sortie :\n{out_path}")
                return

        def render(frame, p):
            return _quantize(renderer.render(frame, p), writer.bits)

        acc:    np.ndarray | None = None
        ema_bg: np.ndarray | None = None

        with ThreadPoolExecutor(max_workers=_N_IO_WORKERS) as pool, \
             _RenderQueue(render, writer, _render_workers(vw, vh)) as rq:
            pending: dict[int, object] = {}
            next_submit = 0

            def fill(up_to: int) -> None:
                nonlocal next_submit
                while next_submit < min(up_to, total):
                    pending[next_submit] = pool.submit(
                        _load_linear_group, load_args[next_submit])
                    next_submit += 1

            fill(_PREFETCH)

            for i in range(total):
                frame_f = pending.pop(i).result()
                fill(i + 1 + _PREFETCH)

                if ema_bg is None:
                    ema_bg = frame_f.copy()
                    frame_proc = frame_f
                else:
                    cv2.addWeighted(frame_f, 0.02, ema_bg, 0.98, 0.0, dst=ema_bg)
                    if sat_boost > 1.01:
                        excess = np.maximum(frame_f - ema_bg - sat_thresh, 0.0)
                        frame_proc = frame_f + (sat_boost - 1.0) * excess
                    else:
                        frame_proc = frame_f

                if acc is None:
                    acc = frame_proc.copy()
                else:
                    if decay < 1.0:
                        acc *= decay
                    np.maximum(acc, frame_proc, out=acc)

                if writer is not None:
                    # acc keeps changing in place: hand the pool a copy
                    snap = (_resize_to_width(acc, max_w) if (vw, vh) != (w, h)
                            else acc.copy())
                    rq.submit(snap, renderer.measure(snap))

                progress_cb(i + 1, total)   # every frame: the UI throttles, cancel reacts at once

        if writer is not None:
            writer.release()
            writer.check()

        # ── Mode final : PNG 16 bits pleine résolution ─────────────────────
        if star_mode == "final":
            final = _FrameRenderer(params["render"], cfg["sat_level"], cfg["srgb"])
            disp = final.render(acc, final.measure(acc))
            png_path = os.path.splitext(out_path)[0] + "_startrail.png"
            cv2.imwrite(png_path, _orient(_to_u16(disp), params.get("orient")))
            done_cb(png_path)
        else:
            done_cb(out_path)

    except Exception as exc:
        if writer is not None:
            writer.release()
        error_cb(f"{exc}\n\n{traceback.format_exc()}")


# ─── Satellite / aircraft trail enhancement ──────────────────────────────────

def _compute_Dg(args: tuple) -> np.ndarray:
    """
    CPU worker — loads detection-window frames, computes half-resolution median
    background, returns the raw difference map Dg (float32, full resolution).

    Runs in parallel across _N_DET_WORKERS threads; each worker is fully
    independent (no shared mutable state).  Median is computed at ÷2 linear
    resolution (÷4 data volume) because the background is smooth — no visible
    loss on the difference map.

    args = (paths_window, center_idx, cfg, sat_thresh, mask_f32)
    """
    paths_window, center_idx, cfg, sat_thresh, mask_f32 = args

    fallback: "np.ndarray | None" = None
    frames: list = []
    for p in paths_window:
        img = _load_linear(p, cfg)
        if img is not None:
            if fallback is None:
                fallback = img
        else:
            img = fallback
        frames.append(img)

    frames = [f for f in frames if f is not None]
    if not frames:
        return np.zeros((1, 1), np.float32)

    det_stack = np.stack(frames, axis=0)              # (N, H, W, 3) float32
    ci = min(center_idx, len(det_stack) - 1)

    # Grayscale luminance — 3× less data than RGB
    gray = (0.114 * det_stack[:, :, :, 0]
          + 0.587 * det_stack[:, :, :, 1]
          + 0.299 * det_stack[:, :, :, 2])            # (N, H, W)

    # Median at half resolution — background is spatially smooth
    h_full, w_full = gray.shape[1], gray.shape[2]
    gray_half = np.stack([
        cv2.resize(gray[i], (w_full // 2, h_full // 2), interpolation=cv2.INTER_AREA)
        for i in range(len(gray))
    ])
    fond_half = np.median(gray_half, axis=0)
    fond = cv2.resize(fond_half, (w_full, h_full), interpolation=cv2.INTER_LINEAR)

    Dg = np.maximum(gray[ci] - fond - sat_thresh, 0.0)
    if mask_f32 is not None:
        Dg *= mask_f32

    return Dg


def _hough_E(dg_futures_list: list, current_idx: int,
             hough_thresh: int, min_line_len: int,
             max_line_gap: int, tunnel_px: int) -> np.ndarray:
    """
    Worker — waits for one or more CPU Dg futures, then isolates linear
    streaks via cv2.HoughLinesP.

    When dg_futures_list contains multiple futures, their Dg maps are
    combined with a per-pixel maximum before binarising and running
    HoughLinesP.  Faint trails that fall below the detection threshold on
    any single frame accumulate enough combined signal to form a detectable
    line.  The tunnel mask is then applied only to the current frame's Dg
    (dg_futures_list[current_idx]) so rendered pixel values keep their
    natural per-frame texture (intensity flicker, motion blur).
    """
    dg_maps = [f.result() for f in dg_futures_list]
    Dg_current = dg_maps[current_idx]

    Dg_detect = (np.max(np.stack(dg_maps), axis=0)
                 if len(dg_maps) > 1 else dg_maps[0])

    binary = (Dg_detect > 0).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(binary, rho=1, theta=np.pi / 180,
                            threshold=hough_thresh,
                            minLineLength=min_line_len,
                            maxLineGap=max_line_gap)

    if lines is None:
        return np.zeros_like(Dg_current)

    tunnel = np.zeros_like(binary)
    for x1, y1, x2, y2 in lines.reshape(-1, 4):   # (N,1,4) or (N,4) (OpenCV 5)
        cv2.line(tunnel, (x1, y1), (x2, y2), 255, thickness=tunnel_px)

    return Dg_current * (tunnel > 0)


def process_satellites(params: dict, progress_cb, done_cb, error_cb):
    """
    Two-track satellite / aircraft trail enhancement pipeline.

    Track A (detection, short window):
      global-scale load → centered temporal median → subtract → threshold →
      Hough line isolation (tunnel mask on raw pixels) → persistence accumulator

    Track B (background, long EMA):
      EMA smoothed sky background → contrast/GHS stretch

    Output = stretch_doux(B) + β · stretch_dur(A)
    """
    writer = None
    try:
        src_dir    = params["src_dir"]
        out_path   = params["out_path"]
        fps        = params["fps"]
        bayer_code = params.get("bayer_code", None)

        win_det    = params["sat_win_det"] | 1          # force odd
        sat_thresh = float(params["sat_thresh2"])
        hough_thresh    = int(params.get("sat_hough_thresh", 15))
        hough_min_len   = int(params.get("sat_hough_min_len", 12))
        hough_max_gap   = int(params.get("sat_hough_max_gap", 4))
        hough_tunnel_px = int(params.get("sat_hough_tunnel", 5))
        sat_temporal_win = max(1, int(params.get("sat_temporal_win", 3)))
        sat_hough_dg_win = max(1, int(params.get("sat_hough_dg_win", 3)))
        sat_decay  = float(params["sat_decay"])
        win_bg     = int(params["sat_win_bg"])
        bg_src     = params["sat_bg_src"]               # "mean" | "current"
        beta       = float(params["sat_beta"])
        color_mode = params["sat_color"]                # "white" | "tinted"
        use_mask   = bool(params["sat_use_mask"])
        mask_rad   = float(params.get("sat_mask_radius", 0.45))

        sat_sp = float(params.get("sat_stretch_SP", 0.02))
        sat_d  = float(params.get("sat_stretch_D",  12.0))

        # ── Collect images ──────────────────────────────────────────────────
        paths = _list_images(src_dir)

        if not paths:
            error_cb("Aucune image trouvée dans le répertoire sélectionné.")
            return

        n = len(paths)

        # ── Night scale; detection at full resolution (hot pixels are
        #    static: the temporal median removes them), background and
        #    output at the video size ───────────────────────────────────────
        cfg_det = dict(_load_cfg(params, paths, hot=False), clip=True)
        cfg = dict(cfg_det, clip=False, hot=bool(params.get("hot_pixels", True)),
                   max_width=int(params.get("video_max_width", 0) or 0))
        first_img = _first_frame(paths, cfg_det)
        first_r = _first_frame(paths, cfg)
        if first_img is None or first_r is None:
            error_cb("Impossible de lire la première image.")
            return
        h, w = first_img.shape[:2]
        rh, rw = first_r.shape[:2]
        renderer = _FrameRenderer(params["render"], cfg["sat_level"], cfg["srgb"])

        # ── Horizon mask ────────────────────────────────────────────────────
        mask_f32 = None
        if use_mask:
            mask_f32 = np.zeros((h, w), np.float32)
            r = int(mask_rad * min(h, w))
            cv2.circle(mask_f32, (w // 2, h // 2), r, 1.0, -1)

        # ── Trail stretch LUT ───────────────────────────────────────────────
        sat_lut = build_ghs_lut(SP=sat_sp, D=sat_d, b=0.0, LP=0.0, HP=1.0)

        # ── VideoWriter ──────────────────────────────────────────────────────
        writer = _make_writer(out_path, params, (rw, rh))
        if not writer.isOpened():
            error_cb(f"Impossible d'ouvrir le fichier de sortie :\n{out_path}")
            return

        # ── Build detection task args ────────────────────────────────────────
        #
        #   Pipeline architecture:
        #     cpu_pool   (_N_DET_WORKERS threads): load frames + half-res median → Dg
        #     hough_pool (_N_DET_WORKERS threads): HoughLinesP + tunnel mask    → E
        #
        #   HoughLinesP is CPU-only (no OpenCL UMat support), so unlike the old
        #   morphology stage it parallelizes freely across threads instead of
        #   being pinned to a single GPU command queue.
        k = win_det // 2
        cpu_task_args = []
        for i in range(n):
            det_lo = max(0, i - k)
            det_hi = min(n - 1, i + k)
            cpu_task_args.append((
                [paths[j] for j in range(det_lo, det_hi + 1)],
                i - det_lo,           # center_idx inside window
                cfg_det, sat_thresh, mask_f32,
            ))

        # EMA background state
        bg_ema:        "np.ndarray | None" = None
        alpha_bg = 2.0 / (win_bg + 1)

        # Rolling mean background state
        bg_roll_sum:   "np.ndarray | None" = None
        bg_roll_deque: deque = deque()

        # How many detection frames to keep in-flight simultaneously.
        # Bounds peak memory: LOOK_AHEAD × 8 MB (Dg float32 1920×1080).
        # Keep enough to saturate cpu_pool + hough_pool without buffering
        # thousands of frames for a full night's sequence.
        _LOOK_AHEAD = max(_N_DET_WORKERS * 4, 32)

        def compose(bg, p, acc_r, frame):
            out = renderer.render(bg, p)
            acc_u8 = np.clip(acc_r, 0, 255).astype(np.uint8)
            acc_s = cv2.LUT(acc_u8, sat_lut).astype(np.float32) * np.float32(beta / 255.0)
            if color_mode == "white":
                out += acc_s[:, :, None]
            else:   # tinted: (white-balanced) frame chrominance × detection intensity
                if p is not None:
                    frame = frame * p["gains"][::-1].astype(np.float32)
                lum = cv2.transform(frame, np.float32([[0.114, 0.587, 0.299]])) + 1.0
                out += frame * (acc_s / lum)[:, :, None]
            np.clip(out, 0.0, 1.0, out=out)
            return _quantize(out, writer.bits)

        # Pools: I/O (render frames), CPU detection (median), Hough (line
        # isolation), rendering
        with ThreadPoolExecutor(max_workers=_N_IO_WORKERS)  as io_pool,    \
             ThreadPoolExecutor(max_workers=_N_DET_WORKERS) as cpu_pool,   \
             ThreadPoolExecutor(max_workers=_N_DET_WORKERS) as hough_pool, \
             _RenderQueue(compose, writer, 2) as rq:

            dg_futures:  dict = {}   # i → Future[Dg]
            det_futures: dict = {}   # i → Future[E]

            def _submit_det(i: int):
                dg_futures[i] = cpu_pool.submit(_compute_Dg, cpu_task_args[i])
                # Pass a sliding window of Dg futures so HoughLinesP detects
                # on their per-pixel max — faint trails missed on a single frame
                # gain enough combined signal to cross the line threshold.
                # Popping dg_futures[i] later is safe: the Future objects remain
                # alive as long as the hough task closures that reference them.
                lo = max(0, i - sat_hough_dg_win + 1)
                dg_list = [dg_futures[j] for j in range(lo, i + 1)]
                det_futures[i] = hough_pool.submit(
                    _hough_E, dg_list, i - lo,
                    hough_thresh, hough_min_len, hough_max_gap, hough_tunnel_px)

            # Pre-fill the look-ahead window
            for i in range(min(_LOOK_AHEAD, n)):
                _submit_det(i)

            # Pre-fetch center frames (for background + render) via io_pool
            frame_pending: dict = {}
            next_frame_submit = [0]

            def _submit_frames_up_to(idx: int):
                while next_frame_submit[0] <= min(idx, n - 1):
                    j = next_frame_submit[0]
                    frame_pending[j] = io_pool.submit(
                        _load_linear_group, ([paths[j]], first_r, cfg))
                    next_frame_submit[0] += 1

            _submit_frames_up_to(_PREFETCH - 1)

            # Persistence accumulator (mono, float32)
            acc: "np.ndarray | None" = None
            # Temporal max-pool buffer: bridges frames where HoughLinesP misses
            # the trail (signal near threshold). max over the last sat_temporal_win
            # E maps so a gap of up to (sat_temporal_win-1) frames is filled.
            e_buf: deque = deque(maxlen=sat_temporal_win)

            for i in range(n):
                # Keep the look-ahead window full
                next_det = i + _LOOK_AHEAD
                if next_det < n:
                    _submit_det(next_det)

                _submit_frames_up_to(min(i + _PREFETCH, n - 1))

                # Collect detection result and release Dg memory immediately
                E = det_futures.pop(i).result()
                dg_futures.pop(i, None)

                # Collect center frame for background/render
                frame = frame_pending.pop(i).result()   # float32 BGR [0,255]

                # Resize E if detection returned a stub (bad file)
                if E.shape != (h, w):
                    E = np.zeros((h, w), np.float32)

                # Temporal max-pool: keeps signal alive across missed frames
                e_buf.append(E)
                E_smooth = (np.max(np.stack(e_buf), axis=0)
                            if len(e_buf) > 1 else E)

                # Persistence accumulator (sequential — depends on previous acc)
                if acc is None:
                    acc = E_smooth.copy()
                else:
                    acc = np.maximum(E_smooth, acc * sat_decay)

                # ── Track B: background ─────────────────────────────────────
                if bg_src == "current":
                    bg = frame
                elif bg_src == "rolling":
                    if bg_roll_sum is None:
                        bg_roll_sum = frame.astype(np.float64)
                    else:
                        bg_roll_sum += frame.astype(np.float64)
                    bg_roll_deque.append(frame)
                    if len(bg_roll_deque) > win_bg:
                        old = bg_roll_deque.popleft()
                        bg_roll_sum -= old.astype(np.float64)
                    bg = (bg_roll_sum / len(bg_roll_deque)).astype(np.float32)
                else:   # "mean" — EMA
                    if bg_ema is None:
                        bg_ema = frame.copy()
                    else:
                        cv2.addWeighted(frame, alpha_bg,
                                        bg_ema, 1.0 - alpha_bg,
                                        0.0, dst=bg_ema)
                    bg = bg_ema

                # ── Render: background (Track B) + trail (Track A) ──────────
                # acc is at detection resolution: grow it before downscaling
                # so thin trails keep their peak intensity.
                if (rw, rh) != (w, h):
                    f = max(1, int(np.ceil(w / rw)))
                    acc_r = cv2.dilate(acc, np.ones((f, f), np.uint8)) if f > 1 else acc
                    acc_r = cv2.resize(acc_r, (rw, rh), interpolation=cv2.INTER_AREA)
                else:
                    acc_r = acc
                bg_snap = bg.copy() if bg is bg_ema else bg      # EMA mutates in place
                rq.submit(bg_snap, renderer.measure(bg_snap), acc_r, frame)

                progress_cb(i + 1, n)   # every frame: the UI throttles, cancel reacts at once

        writer.release()
        writer.check()
        done_cb(out_path)

    except Exception as exc:
        if writer is not None:
            writer.release()
        error_cb(f"{exc}\n\n{traceback.format_exc()}")


# ─── Stack & Align — "freeze the ground, align the sky" (Sequator-style) ─────

def _detect_stars(gray_f32: np.ndarray, mask_u8: "np.ndarray | None",
                   max_stars: int = 150, k_sigma: float = 6.0,
                   min_area: int = 2, max_area: int = 60,
                   max_aspect: float = 3.0) -> np.ndarray:
    """
    Detect point-like bright sources (stars) in a grayscale frame.

    Flattens the sky gradient/vignetting with a large-sigma Gaussian blur,
    thresholds the residual robustly (mean + k_sigma*std inside the sky
    mask), then filters connected components by area (rejects hot pixels
    and large blobs = clouds/moon) and bounding-box aspect ratio (rejects
    elongated streaks = satellites/planes, not stars).

    Returns an (K, 2) float32 array of (x, y) centroids, brightest first,
    K <= max_stars. Empty (0, 2) array if none found.
    """
    h, w = gray_f32.shape
    sigma_bg = max(4.0, 0.02 * min(h, w))
    bg = cv2.GaussianBlur(gray_f32, (0, 0), sigmaX=sigma_bg)
    resid = gray_f32 - bg

    if mask_u8 is not None:
        m = mask_u8 > 0
    else:
        m = np.ones((h, w), bool)

    vals = resid[m]
    if vals.size == 0:
        return np.zeros((0, 2), np.float32)
    mu, sigma = float(vals.mean()), float(vals.std())
    thresh = mu + k_sigma * max(sigma, 1e-6)

    binary = ((resid > thresh) & m).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=8)
    if n_labels <= 1:
        return np.zeros((0, 2), np.float32)

    # Peak flux per component in one pass over the (sparse) detected pixels —
    # a per-label np.where(labels == lbl) is O(K·H·W), seconds on 1080p.
    on = binary > 0
    peak = np.full(n_labels, -np.inf, np.float32)
    np.maximum.at(peak, labels[on], resid[on])

    area = stats[1:, cv2.CC_STAT_AREA]
    bw = stats[1:, cv2.CC_STAT_WIDTH]
    bh = stats[1:, cv2.CC_STAT_HEIGHT]
    aspect = np.maximum(bw, bh) / np.maximum(1, np.minimum(bw, bh))
    # elongated -> satellite/plane streak, not a star
    keep = (area >= min_area) & (area <= max_area) & (aspect <= max_aspect)
    lbls = np.nonzero(keep)[0] + 1
    if lbls.size == 0:
        return np.zeros((0, 2), np.float32)
    order = np.argsort(-peak[lbls], kind="stable")[:max_stars]
    return centroids[lbls[order]].astype(np.float32)


def _star_signatures(stars: np.ndarray, k: int = 4) -> np.ndarray:
    """
    Rotation/translation-invariant signature per star: sorted distances to
    its k nearest neighbours. Brute-force O(K^2) distance matrix — fine for
    K <= ~150 (no scipy dependency in this project).
    """
    n = len(stars)
    if n == 0:
        return np.zeros((0, k), np.float32)
    diff = stars[:, None, :] - stars[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    kk = min(k, n - 1)
    if kk <= 0:
        return np.full((n, k), np.nan, np.float32)
    part = np.sort(dist, axis=1)[:, :kk].astype(np.float32)
    if kk < k:
        part = np.pad(part, ((0, 0), (0, k - kk)), constant_values=np.nan)
    return part


def _match_stars(ref_sig: np.ndarray, tgt_sig: np.ndarray) -> np.ndarray:
    """
    For each reference star, find the index of the target-frame star with
    the closest signature (nearest neighbour in signature space). Returns
    an (R,) int array: ref index i -> tgt index match_idx[i]. Some of these
    candidate correspondences will be wrong — RANSAC in
    cv2.estimateAffinePartial2D rejects them.
    """
    a = np.nan_to_num(ref_sig, nan=1e6)
    b = np.nan_to_num(tgt_sig, nan=1e6)
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)   # (R, T)
    return np.argmin(d, axis=1)


def _estimate_registration(ref_stars: np.ndarray, ref_sig: np.ndarray,
                            tgt_stars: np.ndarray, tgt_sig: np.ndarray,
                            min_inliers: int = 6):
    """
    Candidate-match ref/target star lists via nearest-signature
    correspondence, then robustly fit a similarity transform
    (rotation + translation, scale ~= 1 since the camera never moves) with
    cv2.estimateAffinePartial2D's internal RANSAC.

    Returns (M, n_inliers). M is None (n_inliers=0) if either frame has
    fewer than min_inliers stars, or fewer than min_inliers RANSAC inliers
    are found — caller should skip the frame from the sky stack, not abort
    the whole run.
    """
    if len(ref_stars) < min_inliers or len(tgt_stars) < min_inliers:
        return None, 0
    match_idx = _match_stars(ref_sig, tgt_sig)
    src_pts = tgt_stars[match_idx].reshape(-1, 1, 2)   # warps target -> ref space
    dst_pts = ref_stars.reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(
        src_pts, dst_pts, method=cv2.RANSAC,
        ransacReprojThreshold=2.0, confidence=0.99)
    if M is None or inliers is None:
        return None, 0
    n_inl = int(inliers.sum())
    if n_inl < min_inliers:
        return None, 0
    return M, n_inl


def process_stack_align(params: dict, progress_cb, done_cb, error_cb):
    """
    Sequator-style "Freeze the Ground, Align the Sky":
      1. Pass 1 (detection): stream-load N consecutive frames, detect stars
         per frame (sky-disk masked), discard the frame after detection —
         keeps peak RAM to O(1) frames, not O(N).
      2. Pass 2 (warp + accumulate): stream-load the same N frames again,
         register each against the reference frame's stars (RANSAC similarity
         transform), warp+accumulate the sky (weighted by a warped coverage
         mask to avoid dark rotated-in borders), and separately accumulate
         the raw (unwarped) ground — the camera never moves, so a plain
         average is optimal.
      3. Feather-blend sky/ground at the mask boundary, render with the
         shared _FrameRenderer (« Image & Couleur ») and save a 16-bit PNG.
    """
    try:
        src_dir    = params["src_dir"]
        out_path   = params["out_path"]
        bayer_code = params.get("bayer_code", None)

        align_n     = max(2, int(params["align_n"]))
        mask_rad    = float(params["align_mask_radius"])
        ground_cutoff = float(params.get("align_ground_cutoff", 0.0))
        k_sigma     = float(params["align_k_sigma"])
        ref_path    = params.get("align_ref_path", "") or ""
        min_inliers = 6
        max_stars   = 150

        # ── Collect images ──────────────────────────────────────────────
        paths = _list_images(src_dir)
        if not paths:
            error_cb("Aucune image trouvée dans le répertoire sélectionné.")
            return

        # ── Resolve start index from the optional reference image ──────
        start_idx = 0
        if ref_path:
            target = os.path.normcase(os.path.abspath(ref_path))
            for i, p in enumerate(paths):
                if os.path.normcase(os.path.abspath(p)) == target:
                    start_idx = i
                    break

        available = len(paths) - start_idx
        if available < 2:
            error_cb("Pas assez d'images après l'image de référence pour l'empilement "
                      "(minimum 2 requis).")
            return
        n_use = min(align_n, available)
        seq_paths = paths[start_idx:start_idx + n_use]

        # ── Night scale (FITS only) + probe first frame ────────────────
        cfg = _load_cfg(params, seq_paths)
        first_img = _first_frame(seq_paths, cfg)
        if first_img is None:
            error_cb("Impossible de lire la première image de la séquence.")
            return
        h, w = first_img.shape[:2]

        # ── Sky/ground disk mask + feathered alpha ──────────────────────
        # Radius is a fraction of the half-diagonal, so mask_rad=1.0 reaches
        # the frame corners consistently regardless of aspect ratio (a plain
        # fraction of min(h,w) silently covers 100% of some wide/short
        # frames well before 1.0, silently disabling ground exclusion).
        half_diag = 0.5 * float(np.hypot(h, w))
        sky_mask_u8 = np.zeros((h, w), np.uint8)
        r = int(mask_rad * half_diag)
        cv2.circle(sky_mask_u8, (w // 2, h // 2), r, 255, -1)
        if not params.get("align_use_ground", True):
            sky_mask_u8[:] = 255           # deep sky: no fixed landscape
            ground_cutoff = 0.0

        # Optional bottom cutoff: fixed AllSky rigs often have their
        # obstruction (roof/trees) concentrated in a band along the bottom
        # of the frame rather than a uniform outer ring — a circle alone
        # can't exclude that band without also cutting good sky near the
        # corners. ground_cutoff (fraction of H, measured from the bottom)
        # unconditionally forces that band to the raw/unwarped ground.
        if ground_cutoff > 0.0:
            cutoff_row = int(h * (1.0 - min(ground_cutoff, 0.9)))
            sky_mask_u8[cutoff_row:, :] = 0

        mask_f32 = sky_mask_u8.astype(np.float32) / 255.0
        feather_sigma = max(3.0, r * 0.02)
        alpha = cv2.GaussianBlur(mask_f32, (0, 0), feather_sigma)[:, :, None]

        load_args = [([seq_paths[i]], first_img, cfg) for i in range(n_use)]

        # ── Pass 1: detect stars per frame (bounded RAM: 1 frame at a time) ──
        stars_list: list = [None] * n_use
        with ThreadPoolExecutor(max_workers=_N_IO_WORKERS) as pool:
            pending: dict = {}
            next_submit = 0

            def fill(up_to: int) -> None:
                nonlocal next_submit
                while next_submit < min(up_to, n_use):
                    pending[next_submit] = pool.submit(_load_linear_group, load_args[next_submit])
                    next_submit += 1

            fill(_PREFETCH)
            for i in range(n_use):
                frame = pending.pop(i).result()
                fill(i + 1 + _PREFETCH)
                gray = (0.114 * frame[:, :, 0] + 0.587 * frame[:, :, 1]
                        + 0.299 * frame[:, :, 2])
                # Detection on the sky range only: unclipped star cores
                # would inflate the σ of the detection threshold.
                np.minimum(gray, 255.0, out=gray)
                stars_list[i] = _detect_stars(gray, sky_mask_u8,
                                               max_stars=max_stars, k_sigma=k_sigma)
                # First half of the bar: detection pass (both passes read the
                # same N images — reported as N total, not 2N, to match what
                # the user actually configured).
                progress_cb((i + 1) // 2, n_use)

        ref_stars = stars_list[0]
        if len(ref_stars) < min_inliers:
            error_cb(f"Pas assez d'étoiles détectées dans l'image de référence "
                      f"({len(ref_stars)} trouvées, {min_inliers} requises). "
                      "Choisissez une autre référence ou baissez la sensibilité (k·σ).")
            return
        ref_sig = _star_signatures(ref_stars)

        # ── Pass 2: warp + accumulate (bounded RAM: 1 frame + accumulators) ──
        sky_sum      = np.zeros((h, w, 3), np.float32)
        sky_weight   = np.zeros((h, w, 1), np.float32)
        ground_sum   = np.zeros((h, w, 3), np.float32)
        used = 0

        with ThreadPoolExecutor(max_workers=_N_IO_WORKERS) as pool:
            pending = {}
            next_submit = 0

            def fill(up_to: int) -> None:
                nonlocal next_submit
                while next_submit < min(up_to, n_use):
                    pending[next_submit] = pool.submit(_load_linear_group, load_args[next_submit])
                    next_submit += 1

            fill(_PREFETCH)
            for i in range(n_use):
                frame = pending.pop(i).result()
                fill(i + 1 + _PREFETCH)

                ground_sum += frame

                if i == 0:
                    warped, coverage = frame, np.ones((h, w, 1), np.float32)
                    used += 1
                else:
                    tgt_stars = stars_list[i]
                    if len(tgt_stars) < min_inliers:
                        progress_cb(n_use // 2 + (i + 1) // 2, n_use)
                        continue
                    tgt_sig = _star_signatures(tgt_stars)
                    M, n_inl = _estimate_registration(ref_stars, ref_sig,
                                                       tgt_stars, tgt_sig, min_inliers)
                    if M is None:
                        progress_cb(n_use // 2 + (i + 1) // 2, n_use)
                        continue
                    warped = cv2.warpAffine(frame, M, (w, h),
                                             flags=cv2.INTER_LANCZOS4, borderValue=0)
                    np.maximum(warped, 0.0, out=warped)    # Lanczos ringing at bright stars
                    coverage = cv2.warpAffine(np.ones((h, w), np.float32), M, (w, h),
                                               flags=cv2.INTER_LANCZOS4, borderValue=0)[:, :, None]
                    used += 1

                sky_sum    += warped * mask_f32[:, :, None] * coverage
                sky_weight += mask_f32[:, :, None] * coverage
                progress_cb(n_use // 2 + (i + 1) // 2, n_use)

        if used < 2:
            error_cb(f"Trop peu d'images alignées avec succès ({used}/{n_use}). "
                      "Essayez de baisser la sensibilité de détection ou d'augmenter "
                      "le rayon du masque.")
            return

        eps = 1e-6
        sky_stack    = sky_sum / np.maximum(sky_weight, eps)
        ground_stack = ground_sum / n_use
        final_f = alpha * sky_stack + (1.0 - alpha) * ground_stack

        # ── Shared renderer (same as the star trail's final image) ───────
        renderer = _FrameRenderer(params["render"], cfg["sat_level"], cfg["srgb"])
        disp = renderer.render(final_f, renderer.measure(final_f))

        png_path = os.path.splitext(out_path)[0] + "_stackalign.png"
        cv2.imwrite(png_path, _orient(_to_u16(disp), params.get("orient")))
        note = f"{used} / {n_use} images alignées avec succès."
        if params.get("sv_save_fits", True):
            fits_path = os.path.splitext(out_path)[0] + "_stackalign_linear.fits"
            err = _save_linear_fits(fits_path, _orient(final_f, params.get("orient")),
                                    cfg["sat_level"], used)
            note += f"\n{err}" if err else f"\nStack linéaire (Siril) : {fits_path}"
        done_cb(png_path, note)

    except Exception as exc:
        error_cb(f"{exc}\n\n{traceback.format_exc()}")


# ─── Stack Video — progressive live stack (port of Multicam's Live Stack) ────
#
# Video frame 0 = raw image, frame 1 = 1 image through the pipeline, frame k =
# k images stacked + pipeline … up to N. The per-frame pipeline mirrors
# Multicam's dso_stacker.js (hot pixels, star registration, background
# normalisation, noise weighting, running σ-clipping) and auto_stretch.js
# (colour-preserving arcsinh auto-stretch, local contrast, green removal),
# adapted to a fixed AllSky rig: aligned sky + frozen ground, as in
# process_stack_align.

_AS_SHADOWS_CLIP = -2.8    # black point = median − 2.8 σ
_AS_TARGET_MIN   = 0.10    # background level at the first (noisy) render
_AS_TARGET_MAX   = 0.18    # background level once noise is divided by 5 (~25 images)
_AS_RAMP_IMAGES  = 25
_AS_LCE_RADIUS   = 1 / 40  # local-contrast radius / largest dimension
_AS_SMOOTHING    = 0.5     # weight of the new render in the stats smoothing
_AS_LUT_N        = 65536   # entries of the stretch-curve table


def _srgb_to_linear_lut() -> np.ndarray:
    x = np.arange(256, dtype=np.float64) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return (lin * 255.0).astype(np.float32)


_SRGB_LIN_LUT = _srgb_to_linear_lut()

# Reductions over a size-3 last axis (img.max(axis=2), .mean(axis=2)) are ~10×
# slower than elementwise ops in NumPy — these helpers stay elementwise.
_LUMA_MEAN = np.float32([[1 / 3, 1 / 3, 1 / 3]])


def _max3(img: np.ndarray) -> np.ndarray:
    return np.maximum(np.maximum(img[:, :, 0], img[:, :, 1]), img[:, :, 2])


def _min3(img: np.ndarray) -> np.ndarray:
    return np.minimum(np.minimum(img[:, :, 0], img[:, :, 1]), img[:, :, 2])


def _remove_hot_pixels(frame: np.ndarray, k: float = 6.0) -> np.ndarray:
    """
    Replace isolated hot/dead pixels by their 3×3 median. A pixel is hot when
    it sticks out of its median by k·σ AND that median itself sits on the
    local background: a star core's neighbours stay bright, which raises its
    3×3 median, so stars are spared (same idea as Multicam's hotPixelsCPU).
    """
    med = cv2.medianBlur(frame, 3)
    resid = cv2.absdiff(frame, med)
    s = max(1.4826 * float(np.median(resid[::7, ::7])), 0.05)
    bad = resid > k * s
    del resid
    local = cv2.blur(med, (15, 15))
    np.subtract(med, local, out=local)              # height above local background
    bad &= local < 2.0 * s
    del local
    np.copyto(frame, med, where=bad)               # in place: frames are large
    return frame


def _load_fits_float(path: str, bayer_code, p_lo: float, p_hi: float):
    """
    FITS → float32 BGR on the global linear scale (p_lo → 0, p_hi → 255)
    WITHOUT clipping, debayered at full 16-bit precision. The other modes go
    through uint8 before debayering and clip at p_hi, which saturates every
    star and galaxy core of deep-sky data (e.g. IMX477 12-bit: sky ~280 ADU,
    p99.5 ~330 ADU, stars up to 4095). With no Bayer pattern chosen in the
    UI, the header's BAYERPAT is used for 2-D frames.
    """
    try:
        from astropy.io import fits as _fits
        with _fits.open(path, memmap=False) as hdul:
            hdu = hdul[0]
            if hdu.data is None:
                hdu = next((x for x in hdul[1:] if x.data is not None and x.data.ndim >= 2), None)
                if hdu is None:
                    return None
            data = np.asarray(hdu.data)
            pat = str(hdu.header.get("BAYERPAT", "")).strip().upper()
        scale = np.float32(255.0 / (p_hi - p_lo))
        if data.ndim == 2:
            code = bayer_code if bayer_code is not None else _BAYER_MAP.get(pat)
            if code is not None:
                raw = np.clip(data, 0, 65535).astype(np.uint16)
                bgr = cv2.cvtColor(raw, _BAYER_EA.get(code, code)).astype(np.float32)
            else:
                g = data.astype(np.float32)
                bgr = np.stack([g, g, g], axis=2)
        elif data.ndim == 3:
            arr = data.astype(np.float32)
            if arr.shape[0] in (1, 3) and arr.shape[0] < arr.shape[1] // 2:
                arr = arr.transpose(1, 2, 0)
            if arr.shape[2] == 3:
                bgr = np.ascontiguousarray(arr[:, :, ::-1])
            else:
                g = arr[:, :, 0]
                bgr = np.stack([g, g, g], axis=2)
        else:
            return None
        bgr -= np.float32(p_lo)
        bgr *= scale
        return bgr
    except Exception:
        return None


def _load_stack_frame(args: tuple):
    """
    Worker-side loading for process_stack_video: linear float32 BGR frame
    (sRGB JPEG/PNG optionally linearised), hot pixels removed (at full
    resolution), downscaled to the working size if smaller, stars detected.
    Returns (None, None) for an unreadable image or one whose size differs
    from the reference — it is skipped, not replaced.
    Also returns the sensor-clipping map (None if no clipping level): it must
    be found at full resolution — downscaling averages a clipped star core
    below any threshold.
    args = (path, (full_w, full_h), (work_w, work_h), bayer_code, p_lo, p_hi,
            linearize, hot, mask_u8, k_sigma, sat_level)
    """
    (path, full_size, work_size, bayer_code, p_lo, p_hi,
     linearize, hot, mask_u8, k_sigma, sat_level) = args
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.fit', '.fits'):
        frame = _load_fits_float(path, bayer_code, p_lo, p_hi)
    else:
        img = cv2.imread(path)
        if img is None:
            frame = None
        elif linearize:
            frame = _SRGB_LIN_LUT[img]
        else:
            frame = img.astype(np.float32)
    if frame is None or (frame.shape[1], frame.shape[0]) != tuple(full_size):
        return None, None, None
    if hot:
        frame = _remove_hot_pixels(frame)
    clip = None
    if sat_level:
        # clipped in any channel, grown 2 px (debayering spreads it)
        clip = (_max3(frame) >= 0.98 * sat_level).astype(np.float32)
        clip = cv2.dilate(clip, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if tuple(work_size) != tuple(full_size):
        frame = cv2.resize(frame, tuple(work_size), interpolation=cv2.INTER_AREA)
        if clip is not None:
            clip = cv2.resize(clip, tuple(work_size), interpolation=cv2.INTER_AREA)
    gray = cv2.transform(frame, np.float32([[0.114, 0.587, 0.299]]))
    stars = _detect_stars(gray, mask_u8, max_stars=150, k_sigma=k_sigma)
    return frame, stars, clip


def _background_poly(frame: np.ndarray, valid: "np.ndarray | None" = None,
                     deg: int = 2, grid: tuple = (24, 13)) -> np.ndarray:
    """
    Smooth sky model for deep-sky frames: a 2-D polynomial fitted per channel
    on box medians (1/8 scale), boxes on the object rejected by iterative
    clipping (above the model) — unlike _background_map, a large galaxy is
    not taken for background, and a defect of one frame (a dark band, a
    plane) cannot leak into the model. valid: pixels with data (bool).
    """
    h, w = frame.shape[:2]
    F = 8
    sw, sh = max(8, w // F), max(8, h // F)
    small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    vs = (cv2.resize(valid.astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
          if valid is not None else np.ones((sh, sw), bool))
    gx, gy = grid
    xs = np.linspace(0, sw, gx + 1).astype(int)
    ys = np.linspace(0, sh, gy + 1).astype(int)
    pts, vals = [], []
    for j in range(gy):
        for i in range(gx):
            box = small[ys[j]:ys[j + 1], xs[i]:xs[i + 1]][vs[ys[j]:ys[j + 1], xs[i]:xs[i + 1]]]
            if len(box) < 8:
                continue
            pts.append(((xs[i] + xs[i + 1]) / (2.0 * sw), (ys[j] + ys[j + 1]) / (2.0 * sh)))
            vals.append(np.median(box, axis=0))
    if len(pts) < 12:
        return np.broadcast_to(np.median(small[vs], axis=0).astype(np.float32),
                               frame.shape).copy()
    pts, vals = np.array(pts), np.array(vals, np.float64)

    def design(p):
        x, y = p[:, 0] * 2 - 1, p[:, 1] * 2 - 1
        return np.stack([x ** a * y ** b for a in range(deg + 1)
                         for b in range(deg + 1 - a)], axis=1)

    lum = vals.mean(axis=1)
    keep = np.ones(len(pts), bool)
    D_all = design(pts)
    for _ in range(5):
        coef = np.linalg.lstsq(D_all[keep], lum[keep], rcond=None)[0]
        res = lum - D_all @ coef
        r_k = res[keep]
        sig = max(1.4826 * float(np.median(np.abs(r_k - np.median(r_k)))), 1e-6)
        new = (res < 1.5 * sig) & (res > -4.0 * sig)
        if new.sum() < max(12, len(pts) // 4) or (new == keep).all():
            break
        keep = new
    yy, xx = np.mgrid[0:sh, 0:sw]
    D = design(np.stack([(xx.ravel() + 0.5) / sw, (yy.ravel() + 0.5) / sh], axis=1))
    model = np.empty((sh, sw, 3), np.float32)
    for c in range(3):
        coef = np.linalg.lstsq(D_all[keep], vals[keep, c], rcond=None)[0]
        model[:, :, c] = (D @ coef).reshape(sh, sw)
    return cv2.resize(model, (w, h), interpolation=cv2.INTER_LINEAR)


def _extract_background(img: np.ndarray, valid: "np.ndarray | None" = None) -> np.ndarray:
    """Remove the sky gradient (light pollution, vignetting); flat pedestal kept."""
    model = _background_poly(img, valid, deg=3, grid=(32, 18))
    ped = np.median(model.reshape(-1, 3), axis=0).astype(np.float32)
    out = img - model
    out += ped
    return out


def _background_map(frame: np.ndarray, mask_f32: "np.ndarray | None" = None,
                    scale: int = 16) -> np.ndarray:
    """
    Large-scale background (stars removed by the median), full size. With a
    mask, only masked pixels contribute (normalised convolution) and the map
    is smoothly extrapolated outside: the bright ground must not leak into the
    sky background, which is rotated with the sky afterwards.
    """
    h, w = frame.shape[:2]
    size = (max(4, w // scale), max(4, h // scale))
    if mask_f32 is None:
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
    else:
        num = cv2.resize(frame * mask_f32[:, :, None], size, interpolation=cv2.INTER_AREA)
        den = cv2.resize(mask_f32, size, interpolation=cv2.INTER_AREA)
        good = (den > 0.5).astype(np.float32)
        small = num / np.maximum(den, 1e-6)[:, :, None] * good[:, :, None]
        sig = max(size) / 8.0
        fill = (cv2.GaussianBlur(small, (0, 0), sig)
                / np.maximum(cv2.GaussianBlur(good, (0, 0), sig), 1e-6)[:, :, None])
        small = np.where(good[:, :, None] > 0, small, fill).astype(np.float32)
    small = cv2.medianBlur(small, 5)
    small = cv2.GaussianBlur(small, (0, 0), 2.0)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _frame_noise(frame: np.ndarray, bg: np.ndarray, mask: np.ndarray) -> float:
    """Robust σ (1.4826·MAD) of the background-subtracted luminance in the sky."""
    resid = cv2.transform(frame[::5, ::5] - bg[::5, ::5], _LUMA_MEAN)
    vals = resid[mask[::5, ::5]]
    if vals.size == 0:
        return 1.0
    med = float(np.median(vals))
    return max(1.4826 * float(np.median(np.abs(vals - med))), 1e-4)


class _ClipStack:
    """
    Running weighted mean + variance per pixel and per channel (weighted
    Welford), with streaming σ-rejection once `min_frames` samples are in:
    a value more than κ·σ above (satellite, plane, cosmic) or κ_low·σ below
    the running mean is not stacked. The tolerance includes a share of the
    signal, σ² + (β·signal)², so star wings of a softer frame survive.
    The tolerance moves slowly, so it is only refreshed every `tol_every`
    images (this runs on full-resolution 3-channel arrays at every image).
    """

    def __init__(self, shape, kappa: float, kappa_low: float = 5.0,
                 min_frames: int = 10, signal_tol: float = 0.15, tol_every: int = 4):
        self.mean = np.zeros(shape, np.float32)
        self.S    = np.zeros(shape, np.float32)
        self.W    = np.zeros(shape, np.float32)
        self.n    = np.zeros(shape, np.float32)
        self.kappa, self.kappa_low = kappa, kappa_low
        self.min_frames, self.signal_tol = min_frames, signal_tol
        self.tol_every = tol_every
        self.frames = 0          # upper bound of n
        self._hi = self._lo = self._young = None
        self.track_rejects = False   # add() returns the rejected fraction (preview)

    def _refresh_tolerance(self, bg: np.ndarray) -> None:
        sig2 = self.S / np.maximum(self.W, 1e-12)
        sig2 *= self.n / np.maximum(self.n - 1.0, 1.0)
        sgn = np.maximum(self.mean - bg, 0.0)
        sgn *= self.signal_tol
        sgn *= sgn
        sig2 += sgn
        np.sqrt(sig2, out=sig2)
        self._hi = sig2 * self.kappa
        sig2 *= -self.kappa_low
        self._lo = sig2
        self._young = self.n < self.min_frames     # too few samples to judge

    def add(self, x: np.ndarray, weight: float, valid: "np.ndarray | None",
            bg: np.ndarray) -> "float | None":
        self.frames += 1
        delta = x - self.mean
        acc = None
        rejected = None
        if self.kappa > 0 and self.frames > self.min_frames:
            if self._hi is None or (self.frames - self.min_frames - 1) % self.tol_every == 0:
                self._refresh_tolerance(bg)
            acc = (delta <= self._hi) & (delta >= self._lo)
            acc |= self._young
            if valid is not None:
                acc &= valid
            if self.track_rejects:
                n_cand = (3 * int(valid.sum())) if valid is not None else acc.size
                rejected = 1.0 - int(acc.sum()) / max(1, n_cand)
        elif valid is not None:
            acc = np.broadcast_to(valid, x.shape)
        if acc is None:
            w = np.full(x.shape, weight, np.float32)
            self.n += 1.0
        else:
            w = acc.astype(np.float32)
            self.n += w
            w *= weight
        self.W += w
        r = w / np.maximum(self.W, 1e-12)              # w = 0 wherever W = 0
        r *= delta
        self.mean += r
        w *= delta
        w *= x - self.mean
        self.S += w
        return rejected


class _MeanStack:
    """Plain weighted running mean — the frozen ground (camera never moves)."""

    def __init__(self, shape):
        self.sum = np.zeros(shape, np.float32)
        self.W = 0.0

    def add(self, x: np.ndarray, weight: float) -> None:
        self.sum += x * np.float32(weight)
        self.W += weight

    @property
    def mean(self) -> np.ndarray:
        return self.sum * np.float32(1.0 / max(self.W, 1e-12))


def _measure_auto_stretch(img: np.ndarray, valid: np.ndarray,
                          noise_img: "np.ndarray | None" = None,
                          noise_valid: "np.ndarray | None" = None) -> "dict | None":
    """
    Port of measureAutoStretch (auto_stretch.js). img: float BGR.
    noise_img: where the noise σ is measured, if not img (the stack video
    measures levels / colours / white on a fixed-size copy, so the preview
    and the video get the same stretch, but the noise at the render size).
    """
    pix = img[::2, ::2][valid[::2, ::2]][:, ::-1].astype(np.float64)   # (n, 3) RGB, 1/4
    if pix.shape[0] < 64:
        return None
    smp = pix[::4]                                                       # 1/16
    med = np.median(smp, axis=0)
    sigma = 1.4826 * np.median(np.abs(smp - med), axis=0)
    if noise_img is not None:
        nz = noise_img[::4, ::4][noise_valid[::4, ::4]][:, ::-1].astype(np.float64)
        if nz.shape[0] >= 64:
            nmed = np.median(nz, axis=0)
            sigma = 1.4826 * np.median(np.abs(nz - nmed), axis=0)
    mx = smp.max(axis=0)

    gains = np.ones(3)
    s4 = pix
    d = s4 - med
    sel = (np.all(d >= 10 * sigma, axis=1)
           & (s4.max(axis=1) <= 0.9 * float(mx.max())))
    if int(sel.sum()) > 100:
        sm = d[sel].sum(axis=0)
        if sm[0] > 0 and sm[2] > 0:
            gains = np.clip(np.array([sm[1] / sm[0], 1.0, sm[1] / sm[2]]), 0.25, 4.0)

    sig_mean = float((sigma * gains).mean())
    c0 = med + _AS_SHADOWS_CLIP * sig_mean
    bg = -_AS_SHADOWS_CLIP * sig_mean
    lum = smp.mean(axis=1)
    top = float(np.quantile(lum, 0.99995))
    white = max((top - float(med.mean())) * float(gains.mean()) + bg, bg * 4, 1e-6)
    return dict(med=med, gains=gains, c0=c0, bg=bg, white=white, sigma=sig_mean)


def _beta_for(x: float, t: float) -> float:
    """β such that asinh(β·x)/asinh(β) = t (log-scale bisection)."""
    if not (x > 0) or x >= t:
        return 1e-3
    a, b = 1e-3, 1e8
    for _ in range(70):
        c = float(np.sqrt(a * b))
        if np.arcsinh(c * x) / np.arcsinh(c) < t:
            a = c
        else:
            b = c
    return float(np.sqrt(a * b))


_AS_MEASURE_W = 1000   # stack-video stretch levels measured at this width


def _auto_stretch_params(img: np.ndarray, valid: np.ndarray, state: dict,
                         target: "float | None", count: int) -> "dict | None":
    """Port of autoStretchParams: stats smoothed from one render to the next."""
    h, w = img.shape[:2]
    if w > _AS_MEASURE_W:
        sw, sh = _AS_MEASURE_W, max(2, int(round(h * _AS_MEASURE_W / w)))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        small_v = cv2.resize(valid.astype(np.uint8), (sw, sh),
                             interpolation=cv2.INTER_NEAREST) > 0
        m = _measure_auto_stretch(small, small_v, img, valid)
    else:
        m = _measure_auto_stretch(img, valid)
    if m is None:
        return state.get("stats")
    p = state.get("stats")
    if p is not None:
        a = _AS_SMOOTHING
        for k in ("bg", "white", "sigma", "med", "gains", "c0"):
            m[k] = a * m[k] + (1 - a) * p[k]
    if state.get("sigma_ref") is None:
        state["sigma_ref"] = m["sigma"]
        state["n_ref"] = max(1, count)
    n_eff = state["n_ref"] * (state["sigma_ref"] / max(m["sigma"], 1e-12)) ** 2
    state["stats"] = m
    t = target
    if t is None:
        r = min(1.0, max(0.0, np.log(max(1.0, n_eff)) / np.log(_AS_RAMP_IMAGES)))
        t = _AS_TARGET_MIN + (_AS_TARGET_MAX - _AS_TARGET_MIN) * r
    return dict(m, beta=_beta_for(m["bg"] / m["white"], t), target=t, n_eff=n_eff)


def _stretch_input(img: np.ndarray, p: dict) -> np.ndarray:
    """
    Channels after black point, white balance and white normalisation —
    the [0, 1] domain the stretch curve is applied to (black = 0, white = 1).
    """
    med   = p["med"][::-1].astype(np.float32)          # RGB → BGR
    gains = p["gains"][::-1].astype(np.float32)
    c0    = p["c0"][::-1].astype(np.float32)
    inv = np.float32(1.0 / p["white"])
    # ((img − med)·gains + med − c0) / white, as one affine per channel
    return img * (gains * inv) + (med - c0 - med * gains) * inv


_GHS_LUT_CACHE: dict = {}


def _ghs_curve_lut(ghs: dict) -> np.ndarray:
    """GHS curve (_ghs_on_array, the app's formula) tabulated on [0, 1]."""
    key = tuple(round(float(ghs[k]), 6) for k in ("SP", "D", "b", "LP", "HP"))
    lut = _GHS_LUT_CACHE.get(key)
    if lut is None:
        x = np.linspace(0.0, 1.0, _AS_LUT_N)
        lut = _ghs_on_array(x, *key).astype(np.float32)
        # With HP = 1, _ghs_on_array returns the identity at exactly x = 1
        # (T(1) = 1 even when b has compressed the highlights to ~0.2): a
        # jump at the white point. Continue the curve smoothly instead.
        lut[-1] = 2.0 * lut[-2] - lut[-3]
        if len(_GHS_LUT_CACHE) > 32:
            _GHS_LUT_CACHE.clear()
        _GHS_LUT_CACHE[key] = lut
    return lut


def _chroma_denoise(v: np.ndarray, I: np.ndarray, radius: float, p: dict) -> np.ndarray:
    """
    Colour-noise reduction in the linear stretch domain: the chrominance
    (channels minus their mean, which keeps the luminance unchanged) is
    blurred at half resolution, except where the signal clearly stands above
    the sky noise (stars, galaxy cores): those keep their own colour.
    """
    h, w = v.shape[:2]
    white = max(float(p["white"]), 1e-12)
    sig_v = max(float(p["sigma"]) / white, 1e-7)
    bg_v = float(p["bg"]) / white
    c = v - I[:, :, None]
    sw, sh = max(2, w // 2), max(2, h // 2)
    cb = cv2.resize(c, (sw, sh), interpolation=cv2.INTER_AREA)
    cb = cv2.GaussianBlur(cb, (0, 0), max(0.3, radius / 2.0))
    cb = cv2.resize(cb, (w, h), interpolation=cv2.INTER_LINEAR)
    # 0 in the sky background → 1 at 12 σ above it
    keep = (I - np.float32(bg_v)) * np.float32(1.0 / (12.0 * sig_v))
    np.clip(keep, 0.0, 1.0, out=keep)
    c -= cb
    c *= keep[:, :, None]
    c += cb
    c += I[:, :, None]
    return c


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def _hdr_compress(fI: np.ndarray, strength: float, knee: float = 0.35) -> np.ndarray:
    """
    Large-scale highlight compression of the stretched luminance (HDR):
    an edge-preserving base layer (guided filter on a star-free 1/4-scale
    copy) is compressed above `knee`, the detail ratio fI / base is kept —
    a galaxy core regains its dust lanes without dimming the faint halo.
    """
    h, w = fI.shape[:2]
    F = 4
    sw, sh = max(4, w // F), max(4, h // F)
    sm = cv2.resize(fI, (sw, sh), interpolation=cv2.INTER_AREA)
    sm = cv2.medianBlur(sm, 5)                      # stars out of the base layer
    r = max(2, int(round(max(w, h) / 48 / F)))
    mI = _box(sm, r)
    vI = _box(sm * sm, r) - mI * mI
    a = vI / (vI + 1e-3)
    b = mI - a * mI
    base = _box(a, r) * sm + _box(b, r)
    base = cv2.GaussianBlur(base, (0, 0), r / 2.0)
    base = np.maximum(cv2.resize(base, (w, h), interpolation=cv2.INTER_LINEAR), 1e-4)
    ex = np.maximum(base - knee, 0.0) * np.float32(1.0 / (1.0 - knee))
    new = np.where(base > knee, knee + (1.0 - knee) * ex / (1.0 + strength * ex), base)
    return fI * (new / base).astype(np.float32)


# ── Multiscale tools (à trous / starlet wavelets) ──────────────────────────
_B3 = np.float32([1, 4, 6, 4, 1]) / 16.0
# σ of each starlet plane for unit Gaussian white noise
_STARLET_NOISE = (0.889, 0.200, 0.086, 0.041, 0.020, 0.010)


def _starlet(x: np.ndarray, n: int):
    """
    À trous (B3-spline) decomposition of a 2-D image: yields the n detail
    planes one at a time, then the residual — consumed plane by plane, only
    ~2 full-size planes are alive at once (native-size video frames).
    """
    c = x
    for j in range(n):
        step = 2 ** j
        k = np.zeros(4 * step + 1, np.float32)
        k[::step] = _B3
        smooth = cv2.sepFilter2D(c, -1, k, k, borderType=cv2.BORDER_REFLECT)
        yield c - smooth
        c = smooth
    yield c


def _plane_noise(plane0: np.ndarray) -> float:
    """Noise σ of the image from its finest starlet plane (robust MAD)."""
    smp = plane0[::3, ::3]
    return max(1.4826 * float(np.median(np.abs(smp - np.median(smp)))) / _STARLET_NOISE[0], 1e-7)


def _significance(x: np.ndarray, sigma: float, radius: float = 4.0) -> np.ndarray:
    """Local signal above the background, in σ of a radius-px average."""
    h, w = x.shape[:2]
    F = 4 if radius >= 6 else 1
    small = cv2.resize(x, (max(2, w // F), max(2, h // F)), interpolation=cv2.INTER_AREA) if F > 1 else x
    sm = cv2.GaussianBlur(small, (0, 0), radius / F)
    if F > 1:
        sm = cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = float(np.median(sm[::4, ::4]))
    return (sm - bg) * np.float32(2.0 * np.sqrt(np.pi) * radius / sigma)


def _wavelet_denoise(I: np.ndarray, strength: float) -> np.ndarray:
    """
    Background denoising of the linear luminance (in the spirit of VeraLux
    Silentium): starlet planes soft-thresholded at ~3σ of their noise, the
    threshold faded out wherever a signal (galaxy halo, nebula, star) stands
    above the background — the sky floor is cleaned, the object untouched.
    """
    n = 4
    out = gate = sig = None
    for j, d in enumerate(_starlet(I, n)):
        if j == 0:
            sig = _plane_noise(d)
            z = _significance(I, sig)
            gate = np.clip(1.0 - (z - 2.0) / 4.0, 0.0, 1.0)  # 1 on the floor, 0 from 6 σ
            del z
        if j < n:                                        # soft threshold, in place
            t = np.float32(3.0 * strength * sig * _STARLET_NOISE[j]) * gate
            a = np.abs(d)
            a -= t
            del t
            np.maximum(a, 0.0, out=a)
            a *= np.sign(d)
            d = a
        if out is None:
            out = d
        else:
            out += d
        del d
    return out.astype(np.float32, copy=False)


def _star_mask(fI: np.ndarray) -> tuple:
    """(white top-hat, smooth 0–1 star mask) of the stretched luminance."""
    h, w = fI.shape[:2]
    k = 2 * max(1, int(round(w / 600))) + 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    top = np.maximum(fI - cv2.morphologyEx(fI, cv2.MORPH_OPEN, se), 0.0)
    star = np.clip(top * 6.0, 0.0, 1.0)
    star = cv2.GaussianBlur(cv2.dilate(star, se), (0, 0), k / 3.0)
    return top, star, k


def _micro_contrast(fI: np.ndarray, amount: float, smask: "tuple | None" = None) -> np.ndarray:
    """
    Detail enhancement on the stretched luminance (in the spirit of VeraLux
    Revela): fine starlet planes (texture) gain ×(1 + 1.5·a), medium ones
    (structure) ×(1 + a), only where the signal clearly beats the noise and
    away from stars (no ringing, no amplified background grain).
    """
    n = 5
    out = act = None
    for j, d in enumerate(_starlet(fI, n)):
        if j == 0:
            sig = _plane_noise(d)
            # extended signal only: an isolated faint star is significant at a few
            # px but not over a 12 px average — no dark rings around stars
            act = np.clip((_significance(fI, sig, 12.0) - 3.0) / 6.0, 0.0, 1.0)
            top, _, k = smask or _star_mask(fI)
            star = np.clip(top * 40.0, 0.0, 1.0)         # faint stars too
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
            star = cv2.GaussianBlur(cv2.dilate(star, se), (0, 0), k / 2.0)
            act *= 1.0 - np.minimum(star, 1.0)
            del star, top
        if j < n:                                        # d · (1 + g·act), in place
            g = np.float32((1.5 if j < 2 else 1.0) * amount)
            d += d * (g * act)
        if out is None:
            out = d
        else:
            out += d
        del d
    np.maximum(out, 0.0, out=out)
    return out.astype(np.float32, copy=False)


def _star_reduce(v: np.ndarray, I: np.ndarray, fI: np.ndarray, amount: float,
                 smask: "tuple | None" = None) -> tuple:
    """
    Star reduction for deep-sky renders: the small bright sources (white
    top-hat of the stretched luminance, ~star size) are dimmed by `amount`
    and desaturated, and the blue halo lenses leave around bright stars is
    pulled back to neutral — the galaxy, not the star field, holds the eye.
    """
    top, star, k = smask or _star_mask(fI)
    fI = fI - amount * top
    v = v + (amount * star)[:, :, None] * (I[:, :, None] - v)
    # blue halo: around bright stars, blue limited to the R/G mean
    halo = cv2.dilate((top > 0.15).astype(np.float32),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * k, 3 * k)))
    halo = cv2.GaussianBlur(halo, (0, 0), k) * np.float32(amount)
    lim = 0.5 * (v[:, :, 1] + v[:, :, 2]) * 1.1
    v[:, :, 0] -= halo * np.maximum(v[:, :, 0] - lim, 0.0)
    return v, fI


def _tone_map(img: np.ndarray, p: dict, local_contrast: float = 0.0,
              clip: "np.ndarray | None" = None,
              curve: "np.ndarray | None" = None,
              chroma_nr: float = 0.0, hdr: float = 0.0,
              stars: float = 0.0, denoise: float = 0.0, detail: float = 0.0,
              converge: float = 0.0) -> np.ndarray:
    """
    Port of autoStretchRender: colour-preserving arcsinh (Lupton 2004) — the
    curve is computed on the luminance and R, G, B are scaled by the same
    factor, so hues survive. Optional large-scale local contrast.
    → float32 BGR, white ≈ 1 (bright stars may exceed it).
    clip (0–1 map): where the sensor clipped, the white balance is faded to a
    neutral gain — otherwise the equal clipped channels times the WB gains
    (×1.8 on R and B for a raw IMX477) turn star cores magenta/blue.
    curve: a manual tone curve tabulated on [0, 1] (GHS) replacing the auto
    arcsinh; black point, white balance and white stay the measured ones.
    chroma_nr: colour-noise blur radius in px (0 = off).
    hdr: large-scale highlight compression strength (0 = off, ~3–5 typical).
    stars: star reduction 0–1 (deep sky).
    denoise: linear background denoising 0–1 (wavelets, signal-gated).
    detail: micro-contrast of the object 0–1 (wavelets, star-protected).
    converge: colour convergence power — highlights tend to white like real
    star cores instead of saturating (VeraLux uses 3.5; 0 = off).
    """
    h, w = img.shape[:2]
    gains = p["gains"][::-1].astype(np.float32)
    beta  = p["beta"]
    v = _stretch_input(img, p)
    if clip is not None:
        t = np.minimum(clip * 3.0, 1.0)
        t = cv2.GaussianBlur(t, (0, 0), 1.0)[:, :, None]
        g_n = float(gains.mean())
        v_n = _stretch_input(img, dict(p, gains=np.full(3, g_n)))
        v_n -= v
        v_n *= t
        v += v_n
    I = cv2.transform(v, _LUMA_MEAN)
    if denoise > 0:
        I_dn = _wavelet_denoise(I, denoise)
        v = v + (I_dn - I)[:, :, None]           # same shift on R, G, B: hue kept
        I = I_dn
    if chroma_nr > 0:
        v = _chroma_denoise(v, I, chroma_nr, p)
    Ig = cv2.blur(I, (3, 3), borderType=cv2.BORDER_REPLICATE)   # no chroma noise
    ab = float(np.arcsinh(beta))
    if curve is None:
        # f(x) = asinh(βx)/asinh(β): table on [0, 1] (as in auto_stretch.js), exact above
        lut = (np.arcsinh(beta * np.linspace(0.0, 1.0, _AS_LUT_N)) / ab).astype(np.float32)
        slope0 = beta / ab                       # f(x)/x when x → 0
    else:
        lut = curve
        slope0 = float(lut[1]) * (_AS_LUT_N - 1)
    idx = np.clip(Ig * (_AS_LUT_N - 1) + 0.5, 0, _AS_LUT_N - 1).astype(np.int32)
    fI = lut[idx]
    fI[Ig <= 0] = 0.0
    over = Ig >= 1.0
    if over.any():
        if curve is None:
            fI[over] = np.arcsinh(beta * Ig[over]) / ab
        else:
            # beyond the white: continue with the curve's end slope
            end_slope = max(0.0, float(lut[-1] - lut[-2]) * (_AS_LUT_N - 1))
            fI[over] = float(lut[-1]) + (Ig[over] - 1.0) * end_slope
    if hdr > 0:
        fI = _hdr_compress(fI, hdr)
    smask = _star_mask(fI) if (detail > 0 or stars > 0) else None
    if detail > 0:
        fI = _micro_contrast(fI, detail, smask)
    if local_contrast > 0:
        F = 4
        sw, sh = -(-w // F), -(-h // F)
        small = cv2.resize(fI, (sw, sh), interpolation=cv2.INTER_AREA)
        r = max(1, round(max(w, h) * _AS_LCE_RADIUS / F))
        for _ in range(3):                                         # ≈ gaussian
            small = cv2.blur(small, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REPLICATE)
        blur = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        fI = np.maximum(0.0, fI + local_contrast * (fI - blur) * (1.0 - np.minimum(fI, 1.0)))
    if stars > 0:
        v, fI = _star_reduce(v, I, fI, stars, smask)
    k = np.where(Ig > 1e-7, fI / np.maximum(Ig, 1e-7), slope0).astype(np.float32)
    out = v * k[:, :, None]
    if converge > 0:
        q = np.power(np.clip(fI, 0.0, 1.0), converge)[:, :, None]
        out *= 1.0 - q
        out += fI[:, :, None] * q
    return out


def _auto_stretch_render(img: np.ndarray, valid: np.ndarray, p: dict,
                         local_contrast: float = 0.0,
                         clip: "np.ndarray | None" = None,
                         curve: "np.ndarray | None" = None,
                         chroma_nr: float = 0.0, hdr: float = 0.0,
                         stars: float = 0.0, denoise: float = 0.0,
                         detail: float = 0.0, converge: float = 0.0) -> np.ndarray:
    """_tone_map → uint8 BGR (out-of-gamut colours scaled down, hue kept)."""
    out = _tone_map(img, p, local_contrast, clip, curve, chroma_nr, hdr, stars,
                    denoise, detail, converge)
    mx = _max3(out)
    out *= (255.0 / np.maximum(mx, 1.0))[:, :, None]   # out of gamut: keep hue
    np.clip(out, 0.0, 255.0, out=out)
    out += 0.5
    out[~valid] = 0
    return out.astype(np.uint8)


def _remove_green_f(img: np.ndarray, vmax: float = 1.0) -> np.ndarray:
    """
    Port of removeGreen8: average-neutral SCNR (G ≤ (R+B)/2) computed on local
    means (image ÷4, blurred) and applied as a smooth factor, brightness
    restored with the same smoothed factor. Float BGR in [0, vmax].
    """
    h, w = img.shape[:2]
    small = cv2.resize(img, (-(-w // 4), -(-h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.blur(small, (3, 3), borderType=cv2.BORDER_REPLICATE)
    eps = 1e-3 * vmax / 255.0
    b, g, r = small[:, :, 0], small[:, :, 1], small[:, :, 2]
    fG = np.where(g > eps, np.minimum(1.0, (r + b) / np.maximum(2 * g, 1e-6 * vmax / 255.0)), 1.0)
    den = r + fG * g + b
    fL = np.where(den > eps, (r + g + b) / np.maximum(den, 1e-6 * vmax / 255.0), 1.0)
    fG = cv2.resize(fG.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    fL = cv2.resize(fL.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    out = img.astype(np.float32)
    out[:, :, 0] *= fL
    out[:, :, 1] *= fG * fL
    out[:, :, 2] *= fL
    out *= (vmax / np.maximum(_max3(out), vmax))[:, :, None]   # keep hue
    return np.where((fG >= 0.999)[:, :, None], img.astype(np.float32), out)


def _remove_green(img_u8: np.ndarray) -> np.ndarray:
    return (_remove_green_f(img_u8.astype(np.float32), 255.0) + 0.5).astype(np.uint8)


def _saturation_f(f: np.ndarray, sat: float, vmax: float = 1.0) -> np.ndarray:
    """Port of applySaturation (stacker.js): luminance kept, gain limited per pixel."""
    y = cv2.transform(f, np.float32([[0.114, 0.587, 0.299]]))
    d = f - y[:, :, None]
    # largest gain keeping every channel inside [0, vmax]
    k = np.full(y.shape, sat, np.float32)
    dmax, dmin = _max3(d), _min3(d)
    np.minimum(k, np.where(dmax > 1e-6, (vmax - y) / np.maximum(dmax, 1e-6), np.inf), out=k)
    np.minimum(k, np.where(dmin < -1e-6, y / np.maximum(-dmin, 1e-6), np.inf), out=k)
    d *= k[:, :, None]
    d += y[:, :, None]
    return d


def _apply_saturation_clamped(img_u8: np.ndarray, sat: float) -> np.ndarray:
    if abs(sat - 1.0) < 1e-3:
        return img_u8
    d = _saturation_f(img_u8.astype(np.float32), sat, 255.0)
    d += 0.5
    return np.clip(d, 0, 255).astype(np.uint8)


# sRGB-encoded 0–255 floats → linear 0–255, through a 4096-entry table
_SRGB_LIN_F = (lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
               * 255.0)(np.linspace(0.0, 1.0, 4096)).astype(np.float32)


def _srgb_to_linear_f(img: np.ndarray) -> np.ndarray:
    idx = img * np.float32(4095.0 / 255.0)
    idx += 0.5
    np.clip(idx, 0, 4095, out=idx)
    return _SRGB_LIN_F[idx.astype(np.int32)]


_STRETCHES = {"Automatique": "auto", "GHS manuel": "ghs", "Aucun (linéaire)": "none"}


class _FrameRenderer:
    """
    Linear frame (sky units) → display float BGR in [0, 1], for the
    timelapse, star-trail, satellite and stack-align outputs — the same
    engine as the stack video (Multicam auto stretch), driven by the
    « Image & Couleur » settings:
      black point per channel (neutral sky) → white balance (auto from the
      star colours, × manual R/G/B) → colour-noise reduction → tone curve
      (auto arcsinh to a target sky level, or GHS) → local contrast →
      SCNR → saturation → contrast / brightness.
    measure() must be called in frame order: its statistics are smoothed from
    one frame to the next (no flicker, slow sky changes are followed) and are
    measured on a fixed ~1024 px copy, so the look does not depend on the
    output resolution (preview = video). render() is thread-safe.
    """

    MEASURE_W = 1024

    def __init__(self, r: dict, sat_level: "float | None" = None,
                 srgb: bool = False, smoothing: float = 0.25, every: int = 3):
        self.r = r
        self.stretch = r.get("stretch", "auto")
        self.srgb = srgb and self.stretch != "none" and bool(r.get("linearize", True))
        self.sat_level = sat_level
        if self.srgb and sat_level:
            self.sat_level = float(_SRGB_LIN_F[-1])
        self.a, self.every = smoothing, every
        self.curve = _ghs_curve_lut(r["ghs"]) if self.stretch == "ghs" else None
        self.rgb = np.array([r.get("rgb_r", 1.0), r.get("rgb_g", 1.0), r.get("rgb_b", 1.0)])
        self._stats = None
        self._n = 0
        self.last: "dict | None" = None       # last stretch (« Partir de l'auto »)

    def _input(self, img: np.ndarray) -> np.ndarray:
        return _srgb_to_linear_f(img) if self.srgb else img

    def measure(self, img: np.ndarray) -> "dict | None":
        if self.stretch == "none":
            return None
        if self._stats is None or self._n % self.every == 0:
            small = _resize_to_width(img, self.MEASURE_W)
            small = self._input(small)
            m = _measure_auto_stretch(small, np.ones(small.shape[:2], bool))
            if m is not None:
                if self._stats is not None:
                    a = self.a
                    for k in ("bg", "white", "sigma", "med", "gains", "c0"):
                        m[k] = a * m[k] + (1 - a) * self._stats[k]
                self._stats = m
        self._n += 1
        if self._stats is None:
            return None
        p = dict(self._stats)
        gains = p["gains"] if self.r.get("auto_wb", True) else np.ones(3)
        p["gains"] = gains * self.rgb
        p["beta"] = _beta_for(p["bg"] / p["white"], float(self.r.get("target", 0.12)))
        self.last = p
        return p

    def render(self, img: np.ndarray, p: "dict | None") -> np.ndarray:
        r = self.r
        if p is None:
            # no stretch: sky units as they are (old behaviour without GHS)
            out = img * (np.float32(1.0 / 255.0) * self.rgb[::-1].astype(np.float32))
        else:
            x = self._input(img)
            clip = None
            if self.sat_level:
                clip = (_max3(x) >= 0.95 * self.sat_level).astype(np.float32)
                if clip.any():
                    clip = cv2.dilate(clip, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                else:
                    clip = None
            out = _tone_map(x, p, float(r.get("lce", 0.0)), clip, self.curve,
                            float(r.get("chroma_nr", 0.0)), float(r.get("hdr", 0.0)),
                            float(r.get("stars", 0.0)), float(r.get("denoise", 0.0)),
                            float(r.get("detail", 0.0)),
                            3.5 if r.get("converge", True) else 0.0)
        return self.finish(out)

    def finish(self, out: np.ndarray) -> np.ndarray:
        r = self.r
        mx = _max3(out)
        out *= (1.0 / np.maximum(mx, 1.0))[:, :, None]      # out of gamut: keep hue
        np.clip(out, 0.0, 1.0, out=out)
        if r.get("rm_green"):
            out = _remove_green_f(out, 1.0)
        sat = float(r.get("saturation", 1.0))
        if abs(sat - 1.0) > 1e-3:
            out = _saturation_f(out, sat, 1.0)
        c, b = float(r.get("contrast", 1.0)), float(r.get("brightness", 0.0))
        if abs(c - 1.0) > 1e-3 or abs(b) > 1e-3:
            out -= 0.5
            out *= np.float32(c)
            out += np.float32(0.5 + b / 255.0)
        np.clip(out, 0.0, 1.0, out=out)
        return out


def _draw_stamp(img: np.ndarray, text: str) -> None:
    """Date/heure en bas à droite (blanc ombré, taille proportionnelle à la
    hauteur ; uint8 ou uint16)."""
    h, w = img.shape[:2]
    scale = max(0.45, h / 1080.0 * 0.9)
    thick = max(1, int(round(scale * 2)))
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    org = (w - tw - int(20 * scale), h - int(20 * scale))
    top = 65535 if img.dtype == np.uint16 else 255
    shadow = (org[0] + thick, org[1] + thick)
    cv2.putText(img, text, shadow, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 1, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (int(top * 0.92),) * 3, thick, cv2.LINE_AA)


def _frame_time_label(path: str) -> str:
    """Heure locale d'écriture de la pose d'origine : liens suivis, copies
    débruitées (.denoised/) ramenées au fichier de la séance."""
    import datetime as _dt
    real = os.path.realpath(path)
    d = os.path.dirname(real)
    if os.path.basename(d).startswith(".") and os.path.basename(d) != ".frames":
        orig = os.path.join(os.path.dirname(d), os.path.basename(real))
        if os.path.exists(orig):
            real = orig
    try:
        return _dt.datetime.fromtimestamp(os.stat(real).st_mtime).strftime("%Y-%m-%d %H:%M:%S")
    except OSError:
        return ""


def _draw_counter(img_u8: np.ndarray, text: str) -> None:
    h = img_u8.shape[0]
    scale = max(0.5, h / 1080.0 * 1.1)
    thick = max(1, int(round(scale * 2)))
    org = (int(20 * scale), h - int(24 * scale))
    shadow = (org[0] + thick, org[1] + thick)
    cv2.putText(img_u8, text, shadow, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img_u8, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (235, 235, 235), thick, cv2.LINE_AA)


def _stack_video_schedule(n_imgs: int, n_frames: int, progression: str) -> list:
    """
    Stack count shown by each video frame: frame 0 = raw (0), then 1 … n_imgs,
    spread over n_frames. Fewer images than frames → each state is held
    several frames; more → intermediate states are skipped (still stacked).
    'log' gives more time to the first images, where the image changes most.
    """
    n_frames = max(3, n_frames)
    counts = [0]
    for j in range(1, n_frames):
        t = (j - 1) / (n_frames - 2)
        if progression == "log":
            c = int(round(n_imgs ** t))
        else:
            c = 1 + int(round(t * (n_imgs - 1)))
        counts.append(min(n_imgs, max(counts[-1], c, 1)))
    counts[-1] = n_imgs
    return counts


def _sensor_saturation_level(path: str, p_lo: float, p_hi: float,
                             linearize: bool) -> "float | None":
    """
    Sensor clipping level in stack units (same scale as _load_stack_frame),
    or None if the first frame shows no clipping. 8-bit images: 255. FITS:
    the frame's maximum ADU, if enough pixels sit on it (a 12-bit IMX477 in a
    uint16 FITS clips at 4095, not 65535).
    """
    ext = os.path.splitext(path)[1].lower()
    if ext not in ('.fit', '.fits'):
        return float(_SRGB_LIN_LUT[255]) if linearize else 255.0
    try:
        from astropy.io import fits as _fits
        with _fits.open(path, memmap=False) as hdul:
            data = next((x.data for x in hdul if x.data is not None and x.data.ndim >= 2), None)
        if data is None:
            return None
        top = float(data.max())
        if int((data >= top).sum()) < 10:
            return None
        return (top - p_lo) * 255.0 / (p_hi - p_lo)
    except Exception:
        return None


def _stack_snapshot(sky: "_ClipStack", grnd: "_MeanStack | None",
                    alpha: np.ndarray) -> np.ndarray:
    """Current stack as a new array: aligned sky feathered into frozen ground."""
    if grnd is None:
        return sky.mean.copy()        # uncovered pixels: W = 0 → mean = 0 (black)
    g_mean = grnd.mean
    sky_img = np.where(sky.W > 0, sky.mean, g_mean)
    return alpha * sky_img + (1.0 - alpha) * g_mean


class _StackVideoError(Exception):
    """User-facing error of the stack-video pipeline (message shown as is)."""


def _stack_video_config(params: dict) -> dict:
    """Stack-video settings from the UI params (shared by the run and the preview)."""
    return dict(
        bayer_code    = params.get("bayer_code", None),
        mask_rad      = float(params["align_mask_radius"]),
        use_ground    = bool(params.get("align_use_ground", True)),
        ground_cutoff = float(params.get("align_ground_cutoff", 0.0)),
        k_sigma       = float(params["align_k_sigma"]),
        target        = params["sv_target"],                # None = auto
        lce           = float(params["sv_local_contrast"]),
        rm_green      = bool(params["sv_remove_green"]),
        saturation    = float(params["sv_saturation"]),
        kappa         = float(params["sv_kappa"]),          # 0 = no σ-rejection
        linearize     = bool(params["sv_linearize"]),
        hot           = bool(params["sv_hot_pixels"]),
        bg_norm       = bool(params["sv_bg_norm"]),
        weighting     = bool(params["sv_weighting"]),
        stretch       = params.get("sv_stretch", "auto"),   # "auto" | "ghs"
        bg_extract    = bool(params.get("sv_bg_extract", False)),
        hdr           = float(params.get("sv_hdr", 0.0)),
        chroma_nr     = float(params.get("sv_chroma_nr", 0.0)),
        stars         = float(params.get("sv_stars", 0.0)),
        denoise       = float(params.get("sv_denoise", 0.0)),
        detail        = float(params.get("sv_detail", 0.0)),
        converge      = bool(params.get("sv_converge", True)),
        save_fits     = bool(params.get("sv_save_fits", True)),
        final_image   = params.get("sv_final_image", "") or "",
        crop          = bool(params.get("sv_crop", True)),
        ghs           = params.get("sv_ghs", dict(SP=0.0, D=100.0, b=0.0, LP=0.0, HP=1.0)),
    )


def _stack_video_paths(params: dict, n_max: int) -> list:
    """Sorted images of src_dir from the reference image on, at most n_max."""
    src_dir = params["src_dir"]
    paths = _list_images(src_dir)
    if not paths:
        raise _StackVideoError("Aucune image trouvée dans le répertoire sélectionné.")
    start_idx = 0
    ref_path = params.get("align_ref_path", "") or ""
    if ref_path:
        target_p = os.path.normcase(os.path.abspath(ref_path))
        for i, p in enumerate(paths):
            if os.path.normcase(os.path.abspath(p)) == target_p:
                start_idx = i
                break
    if len(paths) - start_idx < 2:
        raise _StackVideoError("Pas assez d'images après l'image de référence pour "
                               "l'empilement (minimum 2 requis).")
    return paths[start_idx:start_idx + max(2, n_max)]


def _image_size(path: str) -> "tuple | None":
    """(w, h) from the file header only — no pixel decoding."""
    try:
        if os.path.splitext(path)[1].lower() in ('.fit', '.fits'):
            from astropy.io import fits as _fits
            hd = _fits.getheader(path)
            if hd.get("NAXIS", 0) < 2:
                hd = _fits.getheader(path, 1)
            n1, n2, n3 = hd.get("NAXIS1"), hd.get("NAXIS2"), hd.get("NAXIS3")
            # (C, H, W) colour FITS: NAXIS1 = W, NAXIS2 = H; (H, W, C): NAXIS1 = C
            if n1 in (1, 3) and n3 and n3 > 3:
                return (n2, n3)
            return (n1, n2)
        with _PILImage.open(path) as im:
            return im.size
    except Exception:
        return None


def _sequence_warnings(seq_paths: list, sample: int = 24) -> list:
    """Mixed formats / image sizes in the sequence (e.g. raw + processed FITS)."""
    warns = []
    exts = sorted({os.path.splitext(p)[1].lower() for p in seq_paths})
    if len(exts) > 1:
        warns.append("Formats mélangés dans la séquence : " + ", ".join(exts)
                     + " — vérifier que le dossier ne contient que les images brutes.")
    step = max(1, len(seq_paths) // sample)
    sizes: dict = {}
    for p in seq_paths[::step]:
        sizes.setdefault(_image_size(p), []).append(os.path.basename(p))
    sizes.pop(None, None)
    if len(sizes) > 1:
        desc = "; ".join(f"{s[0]}×{s[1]} ({len(v)}, ex. {v[0]})" for s, v in sizes.items())
        warns.append("Tailles d'image différentes : " + desc
                     + " — les images d'une autre taille que la référence seront ignorées.")
    return warns


class _StackGeometry:
    """Sky/ground mask + feathered alpha (same geometry as Stack & Align)."""

    def __init__(self, h: int, w: int, mask_rad: float, ground_cutoff: float,
                 use_ground: bool = True):
        self.h, self.w = h, w
        self.has_ground = use_ground
        half_diag = 0.5 * float(np.hypot(h, w))
        self.radius = int(mask_rad * half_diag)
        self.cutoff_row = (int(h * (1.0 - min(ground_cutoff, 0.9)))
                           if ground_cutoff > 0.0 and use_ground else None)
        if use_ground:
            m = np.zeros((h, w), np.uint8)
            cv2.circle(m, (w // 2, h // 2), self.radius, 255, -1)
            if self.cutoff_row is not None:
                m[self.cutoff_row:, :] = 0
        else:
            # deep sky: the whole frame is sky, aligned
            m = np.full((h, w), 255, np.uint8)
        self.sky_mask_u8 = m
        self.sky_mask = m > 0
        self.mask_f32 = m.astype(np.float32) / 255.0
        self.alpha = cv2.GaussianBlur(self.mask_f32, (0, 0),
                                      max(3.0, self.radius * 0.02))[:, :, None]
        # Sky covers the whole frame (deep sky, or mask ≥ the corners): no
        # frozen-ground track needed — saves a full-size accumulator.
        self.use_ground = bool(self.alpha.min() < 0.999)

    def sky_mask_at(self, w: int, h: int) -> np.ndarray:
        if (w, h) == (self.w, self.h):
            return self.sky_mask
        return cv2.resize(self.sky_mask_u8, (w, h), interpolation=cv2.INTER_NEAREST) > 0

    def draw_overlay(self, img_u8: np.ndarray) -> np.ndarray:
        """Sky/ground boundary drawn on a (possibly resized) copy."""
        out = img_u8.copy()
        if not self.has_ground:
            return out
        ih, iw = out.shape[:2]
        sx, sy = iw / self.w, ih / self.h
        th = max(1, int(round(2 * max(iw, ih) / 1000)))
        cv2.ellipse(out, (int(iw / 2), int(ih / 2)),
                    (int(self.radius * sx), int(self.radius * sy)),
                    0, 0, 360, (0, 200, 255), th, cv2.LINE_AA)
        if self.cutoff_row is not None:
            y = int(self.cutoff_row * sy)
            cv2.line(out, (0, y), (iw, y), (0, 200, 255), th, cv2.LINE_AA)
        return out


def _prepare_stack_sequence(seq_paths: list, cfg: dict,
                            work_width: int = 0) -> dict:
    """
    Global FITS scale, raw first frame, processing size and geometry.
    work_width > 0: frames are processed downscaled to that width (preview);
    the mask geometry is relative, so it matches the full-size run.
    """
    bayer_code = cfg["bayer_code"]
    p_lo, p_hi = compute_global_scale(seq_paths, bayer_code=bayer_code)
    raw_u8 = None
    for p in seq_paths:
        ext = os.path.splitext(p)[1].lower()
        # FITS: the p0.5–p99.5 linear scale shown as is = the raw frame
        img = (_load_fits_float(p, bayer_code, p_lo, p_hi)
               if ext in ('.fit', '.fits') else cv2.imread(p))
        if img is not None:
            raw_u8 = np.clip(img, 0, 255).astype(np.uint8)
            break
    if raw_u8 is None:
        raise _StackVideoError("Impossible de lire la première image de la séquence.")
    full_h, full_w = raw_u8.shape[:2]
    if 0 < work_width < full_w:
        w = work_width
        h = max(2, int(round(full_h * w / full_w)))
        raw_u8 = cv2.resize(raw_u8, (w, h), interpolation=cv2.INTER_AREA)
    else:
        h, w = full_h, full_w
    return dict(
        p_lo=p_lo, p_hi=p_hi, raw_u8=raw_u8, h=h, w=w, full_h=full_h, full_w=full_w,
        sat_level=_sensor_saturation_level(seq_paths[0], p_lo, p_hi, cfg["linearize"]),
        geom=_StackGeometry(h, w, cfg["mask_rad"], cfg["ground_cutoff"],
                            cfg.get("use_ground", True)),
    )


def _stack_load_args(seq_paths: list, cfg: dict, prep: dict) -> list:
    full = (prep["full_w"], prep["full_h"])
    work = (prep["w"], prep["h"])
    return [(p, full, work, cfg["bayer_code"], prep["p_lo"], prep["p_hi"],
             cfg["linearize"], cfg["hot"], prep["geom"].sky_mask_u8, cfg["k_sigma"],
             prep["sat_level"])
            for p in seq_paths]


class _LiveStacker:
    """
    One image at a time: background normalisation, noise weighting, star
    registration on the reference (first image), σ-clipped sky stack and
    frozen-ground mean. add() returns per-image diagnostics.
    """
    MIN_INLIERS = 6

    def __init__(self, prep: dict, cfg: dict, track_rejects: bool = False):
        self.cfg, self.geom = cfg, prep["geom"]
        h, w = prep["h"], prep["w"]
        self.h, self.w = h, w
        self.sky = _ClipStack((h, w, 3), cfg["kappa"])
        self.sky.track_rejects = track_rejects
        self.grnd = _MeanStack((h, w, 3)) if self.geom.use_ground else None
        # Sensor clipping seen in any image, in the stack's geometry (sky
        # warped, ground fixed) — the renderer neutralises colour there.
        self.clip = np.zeros((h, w), np.float32) if prep["sat_level"] else None
        self.ref_stars = self.ref_sig = self.bg_ref = self.bg_sky_ref = None
        self.sigma_ref = 1.0
        self.count = self.aligned = self.skipped = 0

    def add(self, frame: "np.ndarray | None", stars,
            clip: "np.ndarray | None" = None) -> dict:
        self.count += 1
        if frame is None:
            self.skipped += 1
            return dict(status="skipped")
        geom, cfg, bg_norm = self.geom, self.cfg, self.cfg["bg_norm"]
        first = self.ref_stars is None
        bg = (_background_map(frame)
              if self.grnd is not None and (bg_norm or first) else None)
        if bg_norm or first:
            # Deep sky: smooth polynomial model (the object and any defect of
            # the reference stay out of it). Allsky: local map, sky-masked.
            bg_s = (_background_map(frame, geom.mask_f32) if geom.has_ground
                    else _background_poly(frame))
        else:
            bg_s = None
        if first:
            if len(stars) < self.MIN_INLIERS:
                raise _StackVideoError(
                    f"Pas assez d'étoiles détectées dans l'image de référence "
                    f"({len(stars)} trouvées, {self.MIN_INLIERS} requises). "
                    "Choisissez une autre référence ou baissez la sensibilité (k·σ).")
            self.ref_stars, self.ref_sig = stars, _star_signatures(stars)
            self.bg_ref, self.bg_sky_ref = bg, bg_s
            self.sigma_ref = _frame_noise(frame, bg_s, geom.sky_mask)

        weight = 1.0
        if cfg["weighting"] and not first:
            sig = _frame_noise(frame, bg_s if bg_s is not None else self.bg_sky_ref,
                               geom.sky_mask)
            weight = float(np.clip((self.sigma_ref / sig) ** 2, 0.1, 10.0))

        # Background brought back to the reference (sensor space for the
        # ground, then warped for the sky): a sky gradient that changes
        # during the night is not taken for an outlier.
        if self.grnd is not None:
            self.grnd.add(frame - bg + self.bg_ref if bg_norm else frame, weight)
        del bg

        M, n_inl = None, 0
        if first:
            M, n_inl = np.float32([[1, 0, 0], [0, 1, 0]]), len(stars)
        elif len(stars) >= self.MIN_INLIERS:
            M, n_inl = _estimate_registration(self.ref_stars, self.ref_sig, stars,
                                              _star_signatures(stars), self.MIN_INLIERS)
        info = dict(status="aligned" if M is not None else "not_aligned",
                    stars=len(stars), inliers=n_inl, weight=weight, rejected=None)
        if M is not None:
            h, w = self.h, self.w
            if bg_norm:
                frame -= bg_s                      # in place: not used after
            warped = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LANCZOS4,
                                    borderValue=0)
            del frame
            if bg_norm:
                warped += self.bg_sky_ref
            cov = cv2.warpAffine(np.ones((h, w), np.float32), M, (w, h),
                                 flags=cv2.INTER_LINEAR, borderValue=0)
            info["rejected"] = self.sky.add(warped, weight, (cov > 0.999)[:, :, None],
                                            self.bg_sky_ref)
            self.aligned += 1
            if clip is not None and self.clip is not None:
                wc = cv2.warpAffine(clip, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
                a = self.geom.alpha[:, :, 0]
                np.maximum(self.clip, a * wc + (1.0 - a) * clip, out=self.clip)
        return info

    def snapshot(self) -> tuple:
        """(stack image, clip map or None) — new arrays, safe to hand to a thread."""
        return (_stack_snapshot(self.sky, self.grnd, self.geom.alpha),
                None if self.clip is None else self.clip.copy())


class _StackRenderer:
    """Multicam Live Stack rendering of a stack snapshot → uint8 BGR."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.last_params: "dict | None" = None     # stretch of the last render

    def render(self, snap: tuple, sky_m: np.ndarray, count: int,
               state: dict) -> "np.ndarray | None":
        return self.finish(self.prepare(snap, sky_m, count, state))

    def prepare(self, snap: tuple, sky_m: np.ndarray, count: int,
                state: dict) -> "tuple | None":
        """Sequential part (call in stack order): gradient removal and the
        smoothed stretch statistics."""
        final_f, clip = snap
        cfg = self.cfg
        fmax = _max3(final_f)
        valid = fmax > 0.0
        if cfg.get("bg_extract"):
            final_f = _extract_background(final_f, valid)
        stats_mask = valid & sky_m & (fmax > 0.5)
        if int(stats_mask.sum()) < 1000:
            stats_mask = valid
        p_st = _auto_stretch_params(final_f, stats_mask, state, cfg["target"], count)
        self.last_params = p_st
        if p_st is None:
            return None
        return final_f, valid, p_st, clip

    def finish(self, job: "tuple | None") -> "np.ndarray | None":
        """Pixel part — thread-safe, may run on a pool."""
        if job is None:
            return None
        final_f, valid, p_st, clip = job
        cfg = self.cfg
        curve = _ghs_curve_lut(cfg["ghs"]) if cfg["stretch"] == "ghs" else None
        out = _auto_stretch_render(final_f, valid, p_st, cfg["lce"], clip, curve,
                                   cfg.get("chroma_nr", 0.0), cfg.get("hdr", 0.0),
                                   cfg.get("stars", 0.0), cfg.get("denoise", 0.0),
                                   cfg.get("detail", 0.0),
                                   3.5 if cfg.get("converge", True) else 0.0)
        if cfg["rm_green"]:
            out = _remove_green(out)
        return _apply_saturation_clamped(out, cfg["saturation"])


def _stack_workers(h: int, w: int) -> tuple:
    """
    Bounded loading: a full-size float frame of an 8.7 MP sensor is ~105 MB,
    and each loader thread holds ~5 such temporaries (hot pixels, star
    detection) — the default 8 threads / 16-frame window would need several
    GB. ~1 GB budget, at least 2 threads. → (n_workers, prefetch)
    """
    frame_bytes = h * w * 3 * 4
    n_workers = int(max(2, min(_N_IO_WORKERS, 2**30 // (6 * frame_bytes))))
    return n_workers, int(min(_PREFETCH, n_workers + 2))


def _iter_stack_frames(load_args: list, n_workers: int, prefetch: int,
                       cancelled=lambda: False):
    """Yield (frame, stars, clip) in order, loaded ahead by a bounded thread pool."""
    n = len(load_args)
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        pending: dict = {}
        next_submit = 0

        def fill(up_to: int) -> None:
            nonlocal next_submit
            while next_submit < min(up_to, n):
                pending[next_submit] = pool.submit(_load_stack_frame,
                                                   load_args[next_submit])
                next_submit += 1

        fill(prefetch)
        for i in range(n):
            if cancelled():
                for f in pending.values():
                    f.cancel()
                return
            res = pending.pop(i).result()
            fill(i + 1 + prefetch)
            yield res


# Memory of one deep-sky render (every option on), per video pixel: peak
# measured +0.65 GB for a native 3943×1757 frame of M31, plus its queued
# job (snapshot, masks, output).
_RENDER_BYTES_PX = 120


def _stack_render_plan(full_w: int, full_h: int, vw: int, vh: int,
                       codec: str) -> tuple:
    """
    Fit the stack video in the RAM: (parallel renders, codec). 2 renders
    when the stack, the encoder and two renders fit, else 1; at native size
    of a big sensor, H.265 (~1.5 GB encoder) falls back to the GPU H.264
    (~0.2 GB) or x264 (~0.8 GB) when even one render does not fit.
    """
    def need(c: str, n: int) -> float:
        return (_stack_video_estimate(1, full_w, full_h, 1, vw, vh, 0.0, c)["mem_gb"]
                + (n - 1) * _RENDER_BYTES_PX * vw * vh / 1e9)
    avail = _mem_available_gb()
    if avail is None:
        return (1 if vw * vh > 4e6 else 2), codec
    if need(codec, 2) < 0.8 * avail:
        return 2, codec
    if codec == "h265" and need(codec, 1) > 0.9 * avail:
        codec = "h264_gpu" if _VAAPI_DEV else "h264"
    return 1, codec


def _stack_video_estimate(n_use: int, full_w: int, full_h: int, n_video: int,
                          vw: int, vh: int, sec_per_mpx: float,
                          codec: str = "h264") -> dict:
    """
    Rough cost of a full run: stacking time scales with the sensor size
    (sec_per_mpx measured by the preview), memory ≈ 0.3 GB + ~23 full-size
    float frames (measured: 2.7 GB for 4056×2160, 0.9 GB for 1920×1080)
    + one render of a video frame + the encoder.
    """
    mpx = full_w * full_h / 1e6
    frame_bytes = full_w * full_h * 3 * 4
    return dict(seconds=n_use * mpx * sec_per_mpx,
                mem_gb=(0.3 + 23 * frame_bytes / 1e9 + _RENDER_BYTES_PX * vw * vh / 1e9
                        + _encoder_mem_gb(codec, vw, vh)),
                n_video=n_video, video_size=(vw, vh))


def _common_crop(seq_paths: list, cfg: dict, prep: dict, n_samples: int = 24) -> "tuple | None":
    """
    Rectangle (x0, y0, x1, y1), in reference coordinates, covered by every
    image of a deep-sky sequence: a quick pass registers ~n_samples images
    spread over the sequence (the mount's drift is smooth) and intersects
    their footprints. Edges seen by only part of the night stay noisier
    and darker in the stack — the video is cropped to the common area.
    None if it cannot be measured or would lose more than half the frame.
    """
    h, w = prep["h"], prep["w"]
    idx = sorted(set(np.linspace(0, len(seq_paths) - 1, n_samples).round().astype(int)))
    args = _stack_load_args([seq_paths[i] for i in idx], cfg, prep)
    args = [a[:7] + (False,) + a[8:] for a in args]     # no hot-pixel pass needed
    with ThreadPoolExecutor(max_workers=min(4, _N_IO_WORKERS)) as pool:
        stars = [r[1] for r in pool.map(_load_stack_frame, args)]
    ref = stars[0]
    if ref is None or len(ref) < _LiveStacker.MIN_INLIERS:
        return None
    ref_sig = _star_signatures(ref)
    x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)
    corners = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    for st in stars[1:]:
        if st is None or len(st) < _LiveStacker.MIN_INLIERS:
            continue
        M, _ = _estimate_registration(ref, ref_sig, st, _star_signatures(st),
                                      _LiveStacker.MIN_INLIERS)
        if M is None:
            continue
        c = corners @ M[:, :2].T + M[:, 2]          # frame corners in the reference
        x0, x1 = max(x0, c[0, 0], c[2, 0]), min(x1, c[1, 0], c[3, 0])
        y0, y1 = max(y0, c[0, 1], c[1, 1]), min(y1, c[2, 1], c[3, 1])
    mx, my = 0.005 * w, 0.005 * h                   # margin: drift between samples
    x0, y0 = int(np.ceil(x0 + mx)), int(np.ceil(y0 + my))
    x1, y1 = int(np.floor(x1 - mx)), int(np.floor(y1 - my))
    if (x1 - x0) * (y1 - y0) < 0.5 * w * h:
        return None
    if (x0, y0, x1, y1) == (0, 0, w, h):
        return None
    return x0, y0, x1, y1


def _save_linear_fits(path: str, img: np.ndarray, sat_level: "float | None",
                      n_images: int) -> "str | None":
    """
    Linear stack → 32-bit float RGB FITS in [0, 1] (white = sensor clipping
    level, or the brightest pixel), for finishing in Siril (e.g. VeraLux).
    Returns an error message, or None.
    """
    try:
        from astropy.io import fits as _fits
    except ImportError:
        return "astropy absent : FITS linéaire non enregistré."
    top = max(float(sat_level or 0.0), float(img.max()))
    data = np.clip(img / max(top, 1e-6), 0.0, None).astype(np.float32)
    data = np.ascontiguousarray(data[:, :, ::-1].transpose(2, 0, 1))   # BGR → RGB planes
    try:
        hdr = _fits.Header()                       # FITS headers: ASCII only
        hdr["STACKCNT"] = (int(n_images), "number of stacked frames")
        hdr["CREATOR"] = "AllskyStudio"
        hdr["COMMENT"] = "Linear (unstretched) stack, 0-1 = sensor saturation level."
        _fits.PrimaryHDU(data, header=hdr).writeto(path, overwrite=True)
    except Exception as exc:
        return f"FITS linéaire non enregistré : {exc}"
    return None


def _load_display_image(path: str, size: tuple) -> "np.ndarray | None":
    """Any 8/16-bit or float image (e.g. a Siril export) → uint8 BGR at size."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype.kind == "f":
        img = np.clip(img * (255.0 if img.max() <= 1.5 else 1.0) + 0.5, 0, 255).astype(np.uint8)
    w, h = size
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)                          # fit, centred on black
    nw, nh = max(1, int(round(iw * s))), max(1, int(round(ih * s)))
    out = np.zeros((h, w, 3), np.uint8)
    x0, y0 = (w - nw) // 2, (h - nh) // 2
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def process_stack_video(params: dict, progress_cb, done_cb, error_cb):
    """
    Progressive stack video: the sky is star-aligned (as in Stack & Align)
    and stacked one image at a time; after each image the running stack goes
    through the Multicam Live Stack rendering pipeline and is written to the
    MP4 — the viewer watches the sky gain detail and lose noise.
    """
    try:
        out_path    = params["out_path"]
        fps         = int(params["fps"])
        duration    = float(params["sv_duration"])
        progression = params["sv_progression"]           # "linear" | "log"
        counter     = bool(params["sv_counter"])
        max_width   = int(params.get("sv_max_width", 1920))   # 0 = native

        cfg = _stack_video_config(params)
        seq_paths = _stack_video_paths(params, int(params["align_n"]))
        n_use = len(seq_paths)
        prep = _prepare_stack_sequence(seq_paths, cfg)
        h, w, geom = prep["h"], prep["w"], prep["geom"]

        # Deep sky: crop to the area every image covers (mount drift)
        crop = (_common_crop(seq_paths, cfg, prep)
                if cfg.get("crop") and not geom.has_ground else None)
        x0, y0, x1, y1 = crop or (0, 0, w, h)
        cw, ch = x1 - x0, y1 - y0

        def cut(a):
            return a if crop is None else a[y0:y1, x0:x1]

        # Video frame size (stacking and the final PNG stay at full size)
        if 0 < max_width < cw:
            vw = max_width - max_width % 2
            vh = int(round(ch * vw / cw)) // 2 * 2
        else:
            vw, vh = cw - cw % 2, ch - ch % 2
        sky_c = np.ascontiguousarray(cut(geom.sky_mask))
        small_sky = (sky_c if (vw, vh) == (cw, ch) else
                     cv2.resize(sky_c.astype(np.uint8), (vw, vh),
                                interpolation=cv2.INTER_NEAREST) > 0)

        # ── Video schedule + writer ────────────────────────────────────
        n_frames = max(3, int(round(duration * fps)))
        counts = _stack_video_schedule(n_use, n_frames, progression)
        n_hold = max(0, int(round(float(params.get("sv_hold", 3.0)) * fps)))
        n_hold_end = max(0, int(round(float(params.get("sv_hold_end", 8.0)) * fps)))
        video_path = os.path.splitext(out_path)[0] + "_stackvideo.mp4"
        orient = params.get("orient", "none")
        ow, oh = _orient_size(vw, vh, orient)
        codec_req = params.get("video_codec", "h264")
        n_render, codec = _stack_render_plan(w, h, vw, vh, codec_req)
        writer = _make_writer(video_path, dict(params, video_codec=codec), (ow, oh),
                              orient="none")
        if not writer.isOpened():
            error_cb(f"Impossible de créer la vidéo : {video_path}")
            return

        j = 0
        raw_c = np.ascontiguousarray(cut(prep["raw_u8"]))
        first = (cv2.resize(raw_c, (vw, vh), interpolation=cv2.INTER_AREA)
                 if (vw, vh) != (cw, ch) else raw_c.copy())
        first = _orient(first, orient)
        if counter:
            _draw_counter(first, "Image brute")   # Hershey fonts: ASCII only
        for _ in range(n_hold):                  # pause on the raw image
            writer.write(first)
        while j < len(counts) and counts[j] == 0:
            writer.write(first)
            j += 1

        stacker = _LiveStacker(prep, cfg)
        renderer = _StackRenderer(cfg)
        stretch_state: dict = {}
        last = {"u8": first}

        def prepare(snap: tuple, count: int):
            # In stack order (smoothed statistics); the pixel work then runs
            # on the render pool, overlapping the stacking of the next images.
            snap = tuple(None if a is None else
                         (cv2.resize(cut(a), (vw, vh), interpolation=cv2.INTER_AREA)
                          if (vw, vh) != (cw, ch) else np.ascontiguousarray(cut(a)))
                         for a in snap)
            return renderer.prepare(snap, small_sky, count, stretch_state)

        def write_out(out, count: int, n_rep: int) -> None:
            if out is not None:
                last["u8"] = out
            frame_u8 = _orient(last["u8"], orient).copy()
            if counter:
                _draw_counter(frame_u8, f"Stack : {count} image{'s' if count > 1 else ''}")
            for _ in range(n_rep):
                writer.write(frame_u8)
            last["frame"] = frame_u8

        n_workers, prefetch = _stack_workers(h, w)
        load_args = _stack_load_args(seq_paths, cfg, prep)
        try:
            with ThreadPoolExecutor(max_workers=n_render) as render_pool:
                pending: deque = deque()
                for frame, stars, clip in _iter_stack_frames(load_args, n_workers, prefetch):
                    stacker.add(frame, stars, clip)
                    del frame
                    count = stacker.count
                    if j < len(counts) and counts[j] == count:
                        n_rep = 0
                        while j < len(counts) and counts[j] == count:
                            n_rep += 1
                            j += 1
                        # Snapshot (new array) of the stack, rendered in the background
                        job = prepare(stacker.snapshot(), count)
                        pending.append((render_pool.submit(renderer.finish, job), count, n_rep))
                        while len(pending) > n_render:   # written in order
                            fut, c, r = pending.popleft()
                            write_out(fut.result(), c, r)
                    progress_cb(count, n_use)
                while pending:
                    fut, c, r = pending.popleft()
                    write_out(fut.result(), c, r)
            end = last.get("frame", last["u8"])
            ext = (_load_display_image(cfg["final_image"], (ow, oh))
                   if cfg.get("final_image") else None)
            n_fade = min(n_hold_end, max(1, fps)) if ext is not None else 0
            for i in range(n_hold_end):          # pause on the finished stack
                if ext is None:
                    writer.write(end)
                elif i < n_fade:                 # 1 s cross-fade to the external image
                    a = (i + 1) / n_fade
                    writer.write(cv2.addWeighted(end, 1.0 - a, ext, a, 0.0))
                else:
                    writer.write(ext)
        finally:
            writer.release()
        writer.check()

        png_path = os.path.splitext(out_path)[0] + "_stackvideo_final.png"
        if (vw, vh) != (cw, ch):
            # Final image at full sensor resolution (the video is downscaled)
            snap = tuple(None if a is None else np.ascontiguousarray(cut(a))
                         for a in stacker.snapshot())
            out = renderer.render(snap, sky_c, n_use, {})
            if out is not None:
                last["u8"] = out
        cv2.imwrite(png_path, _orient(last["u8"], orient))
        fits_note = ""
        if cfg.get("save_fits"):
            fits_path = os.path.splitext(out_path)[0] + "_stackvideo_linear.fits"
            lin = _orient(np.ascontiguousarray(cut(stacker.snapshot()[0])), orient)
            err = _save_linear_fits(fits_path, lin, prep["sat_level"], stacker.aligned)
            fits_note = f"\n{err}" if err else f"\nStack linéaire (Siril) : {fits_path}"
        note = (f"{stacker.aligned} / {n_use} images alignées sur le ciel.\n"
                + (f"Encodée en H.264{' GPU' if codec == 'h264_gpu' else ''} : "
                   f"RAM insuffisante pour l'H.265 à {vw}×{vh} px.\n"
                   if codec != codec_req else "")
                + (f"Recadrage sur la zone commune : {cw}×{ch} px (dérive de la monture).\n"
                   if crop else "")
                + f"{len(counts) + n_hold + n_hold_end} images vidéo à {fps} ips "
                f"({(len(counts) + n_hold + n_hold_end) / fps:.1f} s, pauses comprises).\n"
                f"Image finale : {png_path}" + fits_note)
        if stacker.skipped:
            note += (f"\n{stacker.skipped} image(s) ignorée(s) : illisibles ou d'une autre "
                     "taille que la référence.")
        done_cb(video_path, note)

    except _StackVideoError as exc:
        error_cb(str(exc))
    except Exception as exc:
        error_cb(f"{exc}\n\n{traceback.format_exc()}")


# ─── Preview window — single-frame pipeline simulators ───────────────────────
#
# These mirror process_video / process_satellites closely enough to give a
# faithful settings preview, but only ever touch a small local window of
# files around the selected frame (never the full night's sequence). Any
# step that is normally cumulative over the whole video (EMA, satellite
# boost background) is therefore approximated using a bounded trailing
# window — close enough to judge a parameter's effect, not bit-exact with
# a full run.

_PREVIEW_TRAIL = 40   # frames used to locally approximate night-long EMA states
_PREVIEW_WIDTH = 1400 # working width of the background preview (px)


def _load_preview_frames(paths: list, cfg: dict, keep_none: bool = False) -> list:
    """Load a small list of frames (in parallel), skipping unreadable files."""
    if not paths:
        return []
    with ThreadPoolExecutor(max_workers=_N_IO_WORKERS) as pool:
        frames = list(pool.map(lambda p: _load_linear(p, cfg), paths))
    return frames if keep_none else [f for f in frames if f is not None]


def _preview_resolve_window(src_dir: str, picked_path: str) -> tuple:
    """
    Locates picked_path inside the sorted file list of src_dir (same listing
    as the real pipelines), so the two dynamic preview panels can pull
    neighbouring frames exactly like the full processing run would.

    Returns (paths, idx). If picked_path isn't found in src_dir's listing
    (e.g. picked from another folder), returns ([picked_path], 0) — the
    dynamic panels then degrade to a single-frame window.
    """
    paths = _list_images(src_dir)
    target = os.path.normcase(os.path.abspath(picked_path))
    for i, p in enumerate(paths):
        if os.path.normcase(os.path.abspath(p)) == target:
            return paths, i
    return [picked_path], 0


def _preview_background(paths: list, idx: int, params: dict, cfg: dict) -> np.ndarray:
    """
    Linear background (sky units) that the *active* mode would render:
      - Satellites → Track B (EMA lissé / Moyenne glissante / Image courante).
      - Sinon → Stacking glissant + Boost satellites + EMA (process_video),
        the night-long EMA states approximated on a trailing window.
    """
    if params.get("use_sat_enhanced"):
        win_bg = max(1, int(params["sat_win_bg"]))
        bg_src = params["sat_bg_src"]
        lo = max(0, idx - win_bg + 1) if bg_src != "current" else idx
        frames = _load_preview_frames(paths[lo:idx + 1], cfg)
        if bg_src == "current":
            return frames[-1]
        if bg_src == "rolling":
            return np.mean(frames, axis=0)
        alpha = 2.0 / (win_bg + 1)           # "mean" — EMA lissé
        bg = frames[0].copy()
        for f in frames[1:]:
            bg = alpha * f + (1.0 - alpha) * bg
        return bg

    stack_n = max(1, int(params["stack_n"])) if params.get("use_stack") else 1
    sat_boost = float(params.get("sat_boost", 1.0))
    need_trail = sat_boost > 1.01 or params.get("use_ema")
    lo = max(0, idx - _PREVIEW_TRAIL) if need_trail else idx
    hi = min(len(paths), idx + stack_n)
    loaded = _load_preview_frames(paths[lo:hi], cfg, keep_none=True)
    group = [f for f in loaded[idx - lo:] if f is not None]
    trail = [f for f in loaded[:idx - lo + 1] if f is not None]
    bg = np.mean(group, axis=0) if len(group) > 1 else group[0]

    if sat_boost > 1.01:
        ema_bg = trail[0].copy()
        for f in trail[1:]:
            ema_bg = 0.02 * f + 0.98 * ema_bg
        excess = np.maximum(bg - ema_bg - float(params.get("sat_thresh", 0.0)), 0.0)
        bg = bg + (sat_boost - 1.0) * excess

    if params.get("use_ema"):
        alpha = float(params.get("alpha_ema", 0.3))
        ema = trail[0].copy()
        for f in trail[1:]:
            ema = alpha * f + (1.0 - alpha) * ema
        bg = ema
    return bg.astype(np.float32)


def _preview_satellite_E(paths: list, idx: int, params: dict, cfg: dict) -> tuple:
    """
    Single-frame simulation of the Hough-based satellite/aircraft isolation
    (median diff → Hough tunnel mask), at full resolution like the real run
    (the Hough settings are in pixels). → (E, centre frame).
    """
    win_det = int(params["sat_win_det"]) | 1
    k = win_det // 2
    lo = max(0, idx - k)
    hi = min(len(paths) - 1, idx + k)
    frames = _load_preview_frames(paths[lo:hi + 1], cfg)
    ci = min(idx - lo, len(frames) - 1)

    gray = np.stack([cv2.transform(f, np.float32([[0.114, 0.587, 0.299]]))
                     for f in frames])
    fond = np.median(gray, axis=0)
    Dg = np.maximum(gray[ci] - fond - float(params["sat_thresh2"]), 0.0)

    binary = (Dg > 0).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(binary, rho=1, theta=np.pi / 180,
                            threshold=int(params["sat_hough_thresh"]),
                            minLineLength=int(params["sat_hough_min_len"]),
                            maxLineGap=int(params["sat_hough_max_gap"]))
    tunnel = np.zeros_like(binary)
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):   # (N,1,4) or (N,4) (OpenCV 5)
            cv2.line(tunnel, (x1, y1), (x2, y2), 255,
                     thickness=int(params["sat_hough_tunnel"]))
    return Dg * (tunnel > 0), frames[ci]


def _preview_satellite_render(E: np.ndarray, frame: np.ndarray, params: dict) -> np.ndarray:
    """
    The isolated trail signal alone on black — exactly the β·stretch_dur(A)
    term the real video adds onto the background, so Hough false positives
    and missed detections are obvious, undiluted by the sky.
    """
    sat_lut = build_ghs_lut(SP=float(params.get("sat_stretch_SP", 0.02)),
                            D=float(params.get("sat_stretch_D", 12.0)),
                            b=0.0, LP=0.0, HP=1.0)
    acc_s = cv2.LUT(np.clip(E, 0, 255).astype(np.uint8), sat_lut).astype(np.float32)
    acc_s *= np.float32(float(params.get("sat_beta", 1.5)))
    if params.get("sat_color", "white") == "white":
        out = np.repeat(acc_s[:, :, None], 3, axis=2)
    else:   # tinted
        lum = cv2.transform(frame, np.float32([[0.114, 0.587, 0.299]])) + 1.0
        out = frame * (acc_s / lum)[:, :, None]
    return np.clip(out, 0, 255).astype(np.uint8)


class _ZoomWindow(ctk.CTkToplevel):
    """Full-size popup for a single preview panel, opened by clicking its thumbnail.
    Rescales on its own resize and can receive live updates from PreviewWindow."""

    def __init__(self, master: ctk.CTk, title: str, bgr: np.ndarray):
        super().__init__(master)
        self.title(title)
        self._bgr = bgr
        self._photo = None
        self._resize_job: str | None = None
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = int(sw * 0.85), int(sh * 0.85)
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")
        self._lbl = _tk.Label(self, background=_C["canvas"])
        self._lbl.pack(fill="both", expand=True)
        self._lbl.bind("<Button-1>", lambda e: self.destroy())
        self.bind("<Configure>", self._on_resize)
        self.bind("<Escape>", lambda e: self.destroy())
        self.lift()
        self.focus_force()
        self._render()

    def update_image(self, bgr: np.ndarray):
        self._bgr = bgr
        self._render()

    def _on_resize(self, event):
        if event.widget is not self:
            return
        if self._resize_job:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(80, self._render)

    def _render(self):
        self._resize_job = None
        if self._bgr is None:
            return
        w = max(50, self.winfo_width())
        h = max(50, self.winfo_height())
        rgb = cv2.cvtColor(self._bgr, cv2.COLOR_BGR2RGB)
        pil = _PILImage.fromarray(rgb)
        pil.thumbnail((w, h), _PILImage.LANCZOS)
        if _HAS_PIL_TK:
            self._photo = _PILImageTk.PhotoImage(pil)
        else:
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            self._photo = _tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode())
        self._lbl.configure(image=self._photo)


class PreviewWindow(ctk.CTkToplevel):
    """
    Three-panel live preview: Original | Fond de ciel | Filtre Satellites.
    Refreshes automatically (debounced 120 ms) whenever any param changes.
    Panels rescale when the window is resized, and clicking a panel opens
    a full-size, independently resizable view of that image.
    """

    _W = 380   # initial panel width  (px)
    _H = 320   # initial panel height (px)

    def __init__(self, master: ctk.CTk, get_params):
        super().__init__(master)
        self.title("Aperçu — Fond de ciel & Filtre Satellites")
        self.geometry(f"{self._W * 3 + 100}x{self._H + 110}")
        self.resizable(True, True)
        self._get_params  = get_params
        self._orig_bgr: np.ndarray | None = None
        self._last_bg_bgr: np.ndarray | None = None
        self._last_sat_bgr: np.ndarray | None = None
        self._dir_paths: list = []
        self._idx: int = 0
        self._bayer_code = None
        self._scale: "tuple | None" = None        # night (p_lo, p_hi)
        self._cache: dict = {}                    # costly intermediate results
        self._last_p: "dict | None" = None        # last auto stretch (GHS button)
        self._refresh_job: str | None     = None
        self._resize_job: str | None      = None
        self._zoom_wins: dict             = {"orig": None, "bg": None, "sat": None}
        self._build()
        self.bind("<Configure>", self._on_window_resize)
        self.lift()
        self.focus_force()

    def _build(self):
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=10, pady=(10, 4))
        ctk.CTkButton(bar, text="Choisir une image…", width=170,
                      command=self._pick).pack(side="left")
        self._lbl_name = ctk.CTkLabel(bar, text="—", anchor="w")
        self._lbl_name.pack(side="left", padx=10)
        ctk.CTkButton(bar, text="GHS : partir de l'auto", width=170,
                      command=self._ghs_from_auto).pack(side="right")
        self._lbl_status = ctk.CTkLabel(bar, text="", anchor="e", text_color=_C["muted"])
        self._lbl_status.pack(side="right", padx=10, fill="x", expand=True)

        panels = ctk.CTkFrame(self, fg_color="transparent")
        panels.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._panels = panels

        for title, attr, key in (("Original (étirement par image)", "_lbl_orig", "orig"),
                                  ("Rendu (fond de ciel)", "_lbl_bg", "bg"),
                                  ("Filtre Satellites (Hough)", "_lbl_sat", "sat")):
            col = ctk.CTkFrame(panels)
            col.pack(side="left", fill="both", expand=True, padx=4)
            ctk.CTkLabel(col, text=title,
                         font=ctk.CTkFont(size=12, weight="bold")).pack(pady=(8, 0))
            ctk.CTkLabel(col, text="(cliquer pour agrandir)",
                         font=ctk.CTkFont(size=10), text_color="gray60").pack(pady=(0, 2))
            # tk.Label instead of CTkLabel: supports PIL.ImageTk and tk.PhotoImage
            # directly, no CTkImage wrapper needed → avoids PIL.ImageTk import check
            lbl = _tk.Label(col, background=_C["canvas"],
                            width=self._W, height=self._H, cursor="hand2")
            lbl.pack(fill="both", expand=True, padx=4, pady=(0, 6))
            lbl.bind("<Button-1>", lambda e, k=key: self._open_zoom(k))
            setattr(self, attr, lbl)

    # ── Public ────────────────────────────────────────────────────────────────

    def refresh(self, *_):
        """Debounced refresh — safe to call on every slider event."""
        if self._orig_bgr is None:
            return
        if self._refresh_job:
            self.after_cancel(self._refresh_job)
        self._refresh_job = self.after(120, self._do_refresh)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _on_window_resize(self, event):
        """Rescale the three thumbnails to fill the window as it's resized."""
        if event.widget is not self:
            return
        if self._resize_job:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(150, self._apply_resize)

    def _apply_resize(self):
        self._resize_job = None
        self.update_idletasks()
        total_w = self._panels.winfo_width()
        total_h = self._panels.winfo_height()
        if total_w < 60 or total_h < 60:
            return
        new_w = max(120, total_w // 3 - 20)
        new_h = max(100, total_h - 40)
        if abs(new_w - self._W) < 4 and abs(new_h - self._H) < 4:
            return
        self._W, self._H = new_w, new_h
        for lbl in (self._lbl_orig, self._lbl_bg, self._lbl_sat):
            lbl.configure(width=self._W, height=self._H)
        if self._orig_bgr is not None:
            bg  = self._last_bg_bgr  if self._last_bg_bgr  is not None else self._orig_bgr
            sat = self._last_sat_bgr if self._last_sat_bgr is not None else self._orig_bgr
            self._show(self._orig_bgr, bg, sat)

    def _open_zoom(self, key: str):
        bgr = {"orig": self._orig_bgr,
               "bg":   self._last_bg_bgr,
               "sat":  self._last_sat_bgr}.get(key)
        if bgr is None:
            return
        win = self._zoom_wins.get(key)
        if win is not None and win.winfo_exists():
            win.lift()
            win.focus_force()
            return
        title = {"orig": "Original",
                 "bg":   "Fond de ciel",
                 "sat":  "Filtre Satellites (Hough)"}[key]
        self._zoom_wins[key] = _ZoomWindow(self, title, bgr)

    def _pick(self):
        src_dir = getattr(self.master, "_src_dir", "")
        path = filedialog.askopenfilename(
            title="Image de référence pour le réglage",
            initialdir=src_dir or None,
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.fit *.fits *.JPG *.JPEG *.PNG *.FIT *.FITS"),
                ("JPEG",   "*.jpg *.jpeg"),
                ("PNG",    "*.png"),
                ("FITS",   "*.fit *.fits"),
            ])
        if not path:
            return
        ext = os.path.splitext(path)[1].lower()
        bayer_code = self._get_params().get("bayer_code", None)
        if ext in ('.fit', '.fits'):
            # Use current bayer setting from main app params so preview matches processing
            img = _load_fits(path, bayer_code)
            if img is not None:
                img = np.clip(img, 0, 255).astype(np.uint8)
        else:
            img = cv2.imread(path)
        if img is None:
            messagebox.showerror(
                "Erreur",
                f"Impossible de lire :\n{path}\n\n"
                "Pour les FITS, vérifiez que astropy est installé\n"
                "(pip install astropy).",
                parent=self)
            return
        self._orig_bgr = img
        self._lbl_name.configure(text=os.path.basename(path))

        # Resolve the file's position in its directory's sorted sequence so
        # the Fond de ciel / Filtre Satellites panels can pull the same
        # neighbouring frames the real pipelines would use (stack/median
        # window). Falls back to a single-frame window if not found.
        self._dir_paths, self._idx = _preview_resolve_window(
            src_dir or os.path.dirname(path), path)
        self._bayer_code = bayer_code
        self._scale = None          # night scale: computed by the first refresh
        self._cache.clear()
        self._set_status("Calcul…")
        self.refresh()

    def _do_refresh(self):
        self._refresh_job = None
        orig   = self._orig_bgr.copy()
        params = self._get_params()
        threading.Thread(target=self._compute,
                         args=(orig, params, list(self._dir_paths), self._idx),
                         daemon=True).start()

    def _cached(self, key: tuple, fn):
        """Cache one result per kind: slider moves that only change the
        rendering do not reload / restack any frame."""
        hit = self._cache.get(key[0])
        if hit is not None and hit[0] == key:
            return hit[1]
        val = fn()
        self._cache[key[0]] = (key, val)
        return val

    def _compute(self, orig_bgr: np.ndarray, params: dict, dir_paths: list, idx: int):
        status = ""
        try:
            bayer = params.get("bayer_code")
            scale = self._cached(("scale", bayer, tuple(dir_paths[:1]), len(dir_paths)),
                                 lambda: compute_global_scale(dir_paths, bayer_code=bayer))
            hot = bool(params.get("hot_pixels", True))
            cfg = _load_cfg(params, dir_paths, max_width=_PREVIEW_WIDTH, hot=hot, scale=scale)
            noise_keys = ("use_sat_enhanced", "sat_win_bg", "sat_bg_src", "use_stack",
                          "stack_n", "sat_boost", "sat_thresh", "use_ema", "alpha_ema")
            bg = self._cached(("bg", idx, bayer, hot, scale)
                              + tuple(params.get(k) for k in noise_keys),
                              lambda: _preview_background(dir_paths, idx, params, cfg))
            renderer = _FrameRenderer(params["render"], cfg["sat_level"], cfg["srgb"])
            bg_u8 = _to_u8(renderer.render(bg, renderer.measure(bg)))
            self._last_p = renderer.last
            if renderer.last is not None:
                status = (f"Étirement auto : β {renderer.last['beta']:.0f}  ·  balance "
                          + " / ".join(f"{g:.2f}" for g in renderer.last["gains"]))
        except Exception as exc:
            bg_u8 = orig_bgr
            status = f"Erreur de rendu : {exc}"
        try:
            cfg_det = dict(_load_cfg(params, dir_paths, hot=False, scale=scale), clip=True)
            det_keys = ("sat_win_det", "sat_thresh2", "sat_hough_thresh", "sat_hough_min_len",
                        "sat_hough_max_gap", "sat_hough_tunnel")
            E, frame = self._cached(("sat", idx, bayer, scale)
                                    + tuple(params.get(k) for k in det_keys),
                                    lambda: _preview_satellite_E(dir_paths, idx, params, cfg_det))
            sat_u8 = _preview_satellite_render(E, frame, params)
        except Exception:
            sat_u8 = orig_bgr
        o = params.get("orient", "none")
        orig_o, bg_o, sat_o = _orient(orig_bgr, o), _orient(bg_u8, o), _orient(sat_u8, o)
        self.after(0, lambda: (self._show(orig_o, bg_o, sat_o), self._set_status(status)))

    def _ghs_from_auto(self):
        if self._last_p is None:
            self._set_status("Choisir une image (étirement « Automatique ») d'abord.")
            return
        self.master._ghs_from_auto(self._last_p["beta"])
        self._set_status(f"GHS initialisé sur l'étirement auto : SP 0, D {self._last_p['beta']:.0f}, b 0.")

    def _set_status(self, text: str):
        if self.winfo_exists():
            self._lbl_status.configure(text=text)

    def _show(self, orig_bgr: np.ndarray, bg_bgr: np.ndarray, sat_bgr: np.ndarray):
        def _to_photo(bgr: np.ndarray):
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pil = _PILImage.fromarray(rgb)
            pil.thumbnail((self._W, self._H), _PILImage.LANCZOS)
            if _HAS_PIL_TK:
                return _PILImageTk.PhotoImage(pil)
            # Fallback: PNG → base64 → tk.PhotoImage (no PIL.ImageTk needed)
            buf = io.BytesIO()
            pil.save(buf, format="PNG")
            return _tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode())

        # Keep references to prevent GC from destroying the photos
        self._photo_orig = _to_photo(orig_bgr)
        self._photo_bg    = _to_photo(bg_bgr)
        self._photo_sat   = _to_photo(sat_bgr)
        self._lbl_orig.configure(image=self._photo_orig)
        self._lbl_bg.configure(image=self._photo_bg)
        self._lbl_sat.configure(image=self._photo_sat)

        self._last_bg_bgr  = bg_bgr
        self._last_sat_bgr = sat_bgr
        for key, bgr in (("orig", orig_bgr), ("bg", bg_bgr), ("sat", sat_bgr)):
            win = self._zoom_wins.get(key)
            if win is not None and win.winfo_exists():
                win.update_image(bgr)


_SV_PREVIEW_WIDTH = 1000   # working width of the preview mini-stack (px)


def _mem_available_gb() -> "float | None":
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def _draw_stretch_histogram(lum: np.ndarray, curve: np.ndarray, w: int, h: int,
                            bg_x: "float | None", sp: "float | None") -> np.ndarray:
    """
    Histogram of the stack luminance in the stretch domain (black = 0,
    white = 1) with the tone curve on top. √x horizontal axis: the sky
    background sits at 1–3 % of the white on linear data and would be a
    single column on a linear axis. Pure OpenCV drawing (no matplotlib).
    """
    img = np.full((h, w, 3), 26, np.uint8)
    m_l, m_r, m_t, m_b = 6, 6, 8, 18
    pw, ph = w - m_l - m_r, h - m_t - m_b
    X = lambda x: m_l + int(round(np.sqrt(np.clip(x, 0.0, 1.0)) * (pw - 1)))
    Y = lambda y: m_t + int(round((1.0 - np.clip(y, 0.0, 1.0)) * (ph - 1)))
    # histogram (log counts) in √x bins
    u = np.sqrt(np.clip(lum, 0.0, 1.0))
    counts, _ = np.histogram(u, bins=pw, range=(0.0, 1.0))
    c = np.log1p(counts.astype(np.float64))
    if c.max() > 0:
        c /= c.max()
    for i, v in enumerate(c):
        if v > 0:
            cv2.line(img, (m_l + i, m_t + ph - 1), (m_l + i, m_t + ph - 1 - int(v * (ph - 1))),
                     (95, 95, 95), 1)
    # ticks
    for t in (0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        x = X(t)
        cv2.line(img, (x, m_t + ph), (x, m_t + ph + 3), (150, 150, 150), 1)
        lbl = f"{t:g}"
        cv2.putText(img, lbl, (min(x - 4, w - 6 * len(lbl) - 2), h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (170, 170, 170), 1, cv2.LINE_AA)
    # background / SP markers
    if bg_x is not None:
        cv2.line(img, (X(bg_x), m_t), (X(bg_x), m_t + ph), (90, 200, 90), 1)
        cv2.putText(img, "fond", (X(bg_x) + 3, m_t + 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (90, 200, 90), 1, cv2.LINE_AA)
    if sp is not None and sp > 0:
        cv2.line(img, (X(sp), m_t), (X(sp), m_t + ph), (230, 200, 60), 1)
        cv2.putText(img, "SP", (X(sp) + 3, m_t + 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.35, (230, 200, 60), 1, cv2.LINE_AA)
    # tone curve (output 0–1 vertical, linear)
    xs = (np.arange(pw) / max(1, pw - 1)) ** 2
    ys = curve[np.clip((xs * (len(curve) - 1)).astype(np.int64), 0, len(curve) - 1)]
    pts = np.array([[m_l + i, Y(y)] for i, y in enumerate(ys)], np.int32)
    cv2.polylines(img, [pts], False, (40, 150, 255), 2, cv2.LINE_AA)
    return img


def _bgr_to_photo(bgr: np.ndarray, w: int, h: int):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = _PILImage.fromarray(rgb)
    pil.thumbnail((w, h), _PILImage.LANCZOS)
    if _HAS_PIL_TK:
        return _PILImageTk.PhotoImage(pil)
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return _tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode())


class StackVideoPreview(ctk.CTkToplevel):
    """
    Preview of the stack video before a long run: a mini-stack of the first
    K images, downscaled to ~1000 px, through the very same components as
    process_stack_video (_LiveStacker / _StackRenderer). Three panels:
    raw | 1 image processed | K images stacked, plus diagnostics and a cost
    estimate. Rendering settings re-render instantly from the cached stack
    states; stacking settings recompute the mini-stack (debounced).
    """

    _W = 380
    _H = 230

    def __init__(self, master: ctk.CTk, get_params):
        super().__init__(master)
        self.title("Aperçu — Vidéo de progression du stack")
        self.geometry(f"{self._W * 3 + 100}x{self._H + 600}")
        self.resizable(True, True)
        self._get_params = get_params
        self._gen = 0                      # bumped at each recompute: stale threads stop
        self._data: "dict | None" = None
        self._imgs: dict = {"raw": None, "one": None, "k": None}
        self._stack_job = self._render_job = self._resize_job = None
        self._zoom_wins: dict = {"raw": None, "one": None, "k": None}
        self._k_var = ctk.IntVar(value=20)
        self._show_mask = ctk.BooleanVar(value=False)
        self._build()
        self.bind("<Configure>", self._on_window_resize)
        self.lift()
        self.focus_force()
        self.after(150, self._start_stack)

    # ── Layout ────────────────────────────────────────────────────────────────

    def _build(self):
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=10, pady=(10, 2))
        ctk.CTkLabel(bar, text="Images du mini-stack (K) :", anchor="w").pack(side="left")
        k_lbl = ctk.CTkLabel(bar, text=str(self._k_var.get()), width=34)
        ctk.CTkSlider(bar, from_=2, to=100, number_of_steps=98, width=200,
                      variable=self._k_var,
                      command=lambda v: (k_lbl.configure(text=str(int(round(v)))),
                                         self.refresh_stack())).pack(side="left", padx=6)
        k_lbl.pack(side="left")
        ctk.CTkCheckBox(bar, text="Masque ciel/sol", variable=self._show_mask,
                        command=self.refresh_render).pack(side="left", padx=14)
        ctk.CTkButton(bar, text="Recalculer", width=110,
                      command=self._start_stack).pack(side="right")
        ctk.CTkButton(bar, text="GHS : partir de l'auto", width=170,
                      command=self._ghs_from_auto).pack(side="right", padx=8)

        self._progress = ctk.CTkProgressBar(self)
        self._progress.set(0.0)
        self._progress.pack(fill="x", padx=12, pady=(4, 0))
        self._lbl_status = ctk.CTkLabel(self, text="—", anchor="w")
        self._lbl_status.pack(fill="x", padx=12)

        panels = ctk.CTkFrame(self, fg_color="transparent")
        panels.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        self._panels = panels
        self._titles: dict = {}
        self._lbls: dict = {}
        for key, title in (("raw", "Image brute"), ("one", "1 image traitée"),
                           ("k", "K images empilées")):
            col = ctk.CTkFrame(panels)
            col.pack(side="left", fill="both", expand=True, padx=4)
            t = ctk.CTkLabel(col, text=title, font=ctk.CTkFont(size=12, weight="bold"))
            t.pack(pady=(8, 0))
            ctk.CTkLabel(col, text="(cliquer pour agrandir)",
                         font=ctk.CTkFont(size=10), text_color="gray60").pack(pady=(0, 2))
            lbl = _tk.Label(col, background=_C["canvas"],
                            width=self._W, height=self._H, cursor="hand2")
            lbl.pack(fill="both", expand=True, padx=4, pady=(0, 6))
            lbl.bind("<Button-1>", lambda e, k=key: self._open_zoom(k))
            self._titles[key], self._lbls[key] = t, lbl

        hist_row = ctk.CTkFrame(self, fg_color="transparent")
        hist_row.pack(fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(hist_row, text="Histogramme du stack (K images, échelle √) et "
                                    "courbe d'étirement",
                     font=ctk.CTkFont(size=11), text_color="gray60").pack(anchor="w")
        self._lbl_hist = _tk.Label(hist_row, background=_C["canvas"], height=150)
        self._lbl_hist.pack(fill="x")

        self._diag = ctk.CTkTextbox(self, height=190, wrap="word",
                                    font=ctk.CTkFont(family="monospace", size=12))
        self._diag.pack(fill="x", padx=12, pady=(0, 10))
        self._diag.configure(state="disabled")

    # ── Public (called by the main window's variable traces) ─────────────────

    def refresh_stack(self, *_):
        """Stacking setting changed: recompute the mini-stack (debounced)."""
        if self._stack_job:
            self.after_cancel(self._stack_job)
        self._stack_job = self.after(800, self._start_stack)

    def refresh_render(self, *_):
        """Rendering setting changed: re-render from the cached stack states."""
        if self._data is None:
            return
        if self._render_job:
            self.after_cancel(self._render_job)
        self._render_job = self.after(120, self._render_panels)

    # ── Mini-stack (background thread) ────────────────────────────────────────

    def _start_stack(self):
        self._stack_job = None
        params = self._get_params()
        if not params.get("src_dir"):
            self._set_status("Sélectionnez d'abord un répertoire source.")
            return
        self._gen += 1
        gen, k = self._gen, int(self._k_var.get())
        self._progress.set(0.0)
        self._set_status("Calcul du mini-stack…")
        threading.Thread(target=self._compute, args=(params, gen, k), daemon=True).start()

    def _post(self, gen: int, fn):
        def run():
            if gen == self._gen and self.winfo_exists():
                fn()
        try:
            self.after(0, run)
        except Exception:
            pass          # window closed meanwhile

    def _compute(self, params: dict, gen: int, k: int):
        try:
            cfg = _stack_video_config(params)
            n_full = max(2, int(params["align_n"]))
            seq_full = _stack_video_paths(params, n_full)
            seq = seq_full[:max(2, min(k, len(seq_full)))]
            warns = _sequence_warnings(seq_full)
            prep = _prepare_stack_sequence(seq, cfg, work_width=_SV_PREVIEW_WIDTH)
            stacker = _LiveStacker(prep, cfg, track_rejects=True)
            n_workers, prefetch = _stack_workers(prep["full_h"], prep["full_w"])
            load_args = _stack_load_args(seq, cfg, prep)
            rows, snap1 = [], None
            t0, t_stack = time.perf_counter(), 0.0
            for frame, stars, clip in _iter_stack_frames(load_args, n_workers, prefetch,
                                                         cancelled=lambda: gen != self._gen):
                ta = time.perf_counter()
                info = stacker.add(frame, stars, clip)
                t_stack += time.perf_counter() - ta
                del frame
                info["name"] = os.path.basename(seq[stacker.count - 1])
                rows.append(info)
                if snap1 is None and info["status"] == "aligned":
                    snap1 = stacker.snapshot()
                c = stacker.count
                self._post(gen, lambda c=c: (
                    self._progress.set(c / len(seq)),
                    self._set_status(f"Calcul du mini-stack… {c} / {len(seq)}")))
            if gen != self._gen:
                return
            t_total = time.perf_counter() - t0
            data = dict(cfg=cfg, prep=prep, seq=seq, n_full=len(seq_full),
                        seq_first=seq_full[0], seq_last=seq_full[-1],
                        rows=rows, warns=warns, snap1=snap1, snapk=stacker.snapshot(),
                        k=stacker.count, aligned=stacker.aligned,
                        skipped=stacker.skipped, ref_stars=len(stacker.ref_stars),
                        t_total=t_total, t_stack=t_stack, n_workers=n_workers)
            self._post(gen, lambda: self._on_stack_done(data))
        except _StackVideoError as exc:
            msg = str(exc)
            self._post(gen, lambda: self._on_error(msg))
        except Exception as exc:
            msg = f"{exc}\n{traceback.format_exc(limit=3)}"
            self._post(gen, lambda: self._on_error(msg))

    def _on_error(self, msg: str):
        self._data = None
        self._progress.set(0.0)
        self._set_status("Erreur — voir le détail ci-dessous.")
        self._set_diag("⚠ " + msg)

    def _on_stack_done(self, data: dict):
        self._data = data
        self._progress.set(1.0)
        self._set_status(f"Mini-stack de {data['k']} images calculé en "
                         f"{data['t_total']:.1f} s.")
        self._render_panels()

    # ── Rendering (UI thread: small images, ~0.1 s) ──────────────────────────

    def _render_panels(self):
        self._render_job = None
        d = self._data
        if d is None:
            return
        params = self._get_params()
        cfg = dict(d["cfg"])
        cfg.update({k: v for k, v in _stack_video_config(params).items()
                    if k in ("target", "lce", "rm_green", "saturation", "stretch", "ghs",
                             "bg_extract", "hdr", "chroma_nr", "stars", "denoise",
                             "detail", "converge")})
        prep, geom = d["prep"], d["prep"]["geom"]
        renderer = _StackRenderer(cfg)
        counter = bool(params.get("sv_counter", True))

        st1: dict = {}
        one = (renderer.render(d["snap1"], geom.sky_mask, 1, st1)
               if d["snap1"] is not None else None)
        # The K panel continues the noise ramp started at 1 image, like the video
        stk = {"sigma_ref": st1.get("sigma_ref"), "n_ref": st1.get("n_ref")}
        t_r = time.perf_counter()
        kimg = renderer.render(d["snapk"], geom.sky_mask, d["k"], stk)
        t_render = time.perf_counter() - t_r
        p_k = renderer.last_params

        raw = prep["raw_u8"].copy()
        if self._show_mask.get():
            raw = geom.draw_overlay(raw)
            one = geom.draw_overlay(one) if one is not None else None
            kimg = geom.draw_overlay(kimg) if kimg is not None else None
        o = params.get("orient", "none")             # as in the video
        raw, one, kimg = _orient(raw, o), _orient(one, o), _orient(kimg, o)
        if counter:
            raw = raw.copy()
            _draw_counter(raw, "Image brute")
            if one is not None:
                one = one.copy()
                _draw_counter(one, "Stack : 1 image")
            if kimg is not None:
                kimg = kimg.copy()
                _draw_counter(kimg, f"Stack : {d['k']} images")
        self._imgs = {"raw": raw, "one": one, "k": kimg}
        self._titles["k"].configure(text=f"{d['k']} images empilées")
        self._show()
        self._p_k = p_k
        if p_k is not None:
            img_k = d["snapk"][0]
            lum = cv2.transform(_stretch_input(img_k, p_k), _LUMA_MEAN)
            lum = lum[geom.sky_mask & (_max3(img_k) > 0.0)][::4]
            ghs_on = cfg["stretch"] == "ghs"
            curve = (_ghs_curve_lut(cfg["ghs"]) if ghs_on else
                     (np.arcsinh(p_k["beta"] * np.linspace(0.0, 1.0, _AS_LUT_N))
                      / np.arcsinh(p_k["beta"])).astype(np.float32))
            hw = max(300, self._panels.winfo_width() - 10)
            hist = _draw_stretch_histogram(lum, curve, hw, 150,
                                           p_k["bg"] / p_k["white"],
                                           cfg["ghs"]["SP"] if ghs_on else None)
            self._hist_bgr = hist
            self._photo_hist = _bgr_to_photo(hist, hw, 150)
            self._lbl_hist.configure(image=self._photo_hist)
        self._set_diag(self._diagnostics(d, params, p_k, t_render))

    def _show(self):
        for key, lbl in self._lbls.items():
            bgr = self._imgs.get(key)
            if bgr is None:
                lbl.configure(image="")
                continue
            photo = _bgr_to_photo(bgr, self._W, self._H)
            setattr(self, f"_photo_{key}", photo)     # keep a reference (GC)
            lbl.configure(image=photo)
            win = self._zoom_wins.get(key)
            if win is not None and win.winfo_exists():
                win.update_image(bgr)

    def _diagnostics(self, d: dict, params: dict, p_k: "dict | None",
                     t_render: float) -> str:
        prep, rows = d["prep"], d["rows"]
        fw, fh = prep["full_w"], prep["full_h"]
        L = []
        L.append(f"Séquence : {d['n_full']} images à empiler "
                 f"({os.path.basename(d['seq_first'])} → {os.path.basename(d['seq_last'])}), "
                 f"{fw}×{fh} px. Aperçu : {d['k']} premières images réduites à "
                 f"{prep['w']}×{prep['h']} px.")
        L.append(f"Référence : {d['ref_stars']} étoiles détectées (k·σ = "
                 f"{d['cfg']['k_sigma']:.1f}).")
        bad = [r["name"] for r in rows if r["status"] == "not_aligned"]
        line = (f"Alignement : {d['aligned']} / {d['k']} alignées")
        if bad:
            line += f", {len(bad)} non alignée(s) ({', '.join(bad[:4])}{'…' if len(bad) > 4 else ''})"
        if d["skipped"]:
            line += f", {d['skipped']} ignorée(s) (illisible ou autre taille)"
        L.append(line + ".")
        ws = [r["weight"] for r in rows if r["status"] == "aligned"]
        if len(ws) > 1:
            L.append(f"Poids (bruit) : min {min(ws):.2f} · médiane {float(np.median(ws)):.2f}"
                     f" · max {max(ws):.2f}" + ("" if d["cfg"]["weighting"]
                                               else "  (pondération désactivée)"))
        rej = [(r["rejected"], r["name"]) for r in rows if r.get("rejected") is not None]
        if d["cfg"]["kappa"] <= 0:
            L.append("Rejet σ : désactivé.")
        elif rej:
            worst = max(rej)
            L.append(f"Rejet σ (κ = {d['cfg']['kappa']:.2f}) : {100 * np.mean([x for x, _ in rej]):.2f} % "
                     f"des pixels rejetés en moyenne, max {100 * worst[0]:.2f} % ({worst[1]}).")
        else:
            L.append(f"Rejet σ : actif à partir de la 11e image — augmenter K pour le voir agir.")
        sat = prep["sat_level"]
        is_fits = os.path.splitext(d["seq"][0])[1].lower() in (".fit", ".fits")
        if not sat:
            L.append("Saturation capteur : aucune détectée dans la 1re image.")
        else:
            L.append("Saturation capteur : " + ("détectée" if is_fits else "niveau 8 bits")
                     + f" ({sat:.0f} en unités du stack) — couleur neutralisée sur les "
                       "cœurs d'étoiles écrêtés. Un halo coloré autour des étoiles "
                       "brillantes vient de l'optique (aberration chromatique).")
        cfg_now = _stack_video_config(params)
        if p_k is not None and cfg_now["stretch"] == "ghs":
            g = cfg_now["ghs"]
            lut = _ghs_curve_lut(g)
            bg_x = p_k["bg"] / p_k["white"]
            bg_out = float(lut[int(round(np.clip(bg_x, 0, 1) * (_AS_LUT_N - 1)))])
            L.append(f"Étirement : GHS manuel (SP {g['SP']:.4f}, D {g['D']:.0f}, b {g['b']:.1f}, "
                     f"LP {g['LP']:.4f}, HP {g['HP']:.2f}) — fond à {100 * bg_x:.1f} % du blanc "
                     f"en entrée → {100 * bg_out:.0f} % en sortie (l'auto viserait "
                     f"{100 * p_k['target']:.0f} %, β = {p_k['beta']:.0f}).")
        elif p_k is not None:
            L.append(f"Étirement ({d['k']} images) : fond visé {100 * p_k['target']:.0f} %, "
                     f"β = {p_k['beta']:.0f}, gains R/V/B = "
                     + "/".join(f"{g:.2f}" for g in p_k["gains"])
                     + f", rampe du fond auto n_eff = {p_k['n_eff']:.1f} / {_AS_RAMP_IMAGES}"
                       " (baisse du bruit mesurée, gradient de ciel inclus).")

        # Video + cost estimate for the full run
        fps = int(params.get("fps", 30))
        n_video = max(3, int(round(float(params["sv_duration"]) * fps)))
        n_hold = max(0, int(round(float(params.get("sv_hold", 3.0)) * fps)))
        n_hold_end = max(0, int(round(float(params.get("sv_hold_end", 8.0)) * fps)))
        n_use = d["n_full"]
        mw = int(params.get("sv_max_width", 1920))
        vw, vh = ((mw - mw % 2, int(round(fh * mw / fw)) // 2 * 2)
                  if 0 < mw < fw else (fw, fh))
        hold = (n_video - 1) / max(1, n_use)
        L.append(f"Vidéo : {n_video + n_hold + n_hold_end} images à {fps} ips "
                 f"({(n_video + n_hold + n_hold_end) / fps:.1f} s dont {n_hold / fps:.1f} s "
                 f"+ {n_hold_end / fps:.1f} s de pause), "
                 f"{vw}×{vh} px — "
                 + (f"chaque étape tenue ~{hold:.1f} image(s)." if hold >= 1 else
                    f"~{n_use - (n_video - 1)} étapes intermédiaires sautées "
                    "(toutes les images restent empilées)."))
        k = max(1, d["k"])
        px_ratio = (fw * fh) / float(prep["w"] * prep["h"])
        load_per_img = max(0.0, d["t_total"] - d["t_stack"]) / k
        # Measured on M31 (4056×2160, 597 images): 26 min real vs ×1.3 → 47 min
        # estimated — the small preview frames carry a fixed per-image cost
        # that doesn't scale with the pixel count.
        stack_per_img = d["t_stack"] / k * px_ratio * 0.7
        render_per_img = t_render * (vw * vh) / float(prep["w"] * prep["h"]) * 1.5
        codec_req = params.get("video_codec", "h264")
        n_render, codec = _stack_render_plan(fw, fh, vw, vh, codec_req)
        if n_render == 1:                        # no render overlap: renders queue up
            render_per_img *= 2.0
        per_img = max(load_per_img, stack_per_img, render_per_img)
        est = _stack_video_estimate(n_use, fw, fh, n_video, vw, vh,
                                    per_img / (fw * fh / 1e6), codec)
        avail = _mem_available_gb()
        mem_line = f"≈ {est['mem_gb']:.1f} Go de RAM"
        if avail is not None:
            mem_line += f" (disponible : {avail:.1f} Go)"
            if est["mem_gb"] > 0.9 * avail:
                mem_line += "  ⚠ risque de manque de mémoire"
        secs = est["seconds"]
        dur = f"{secs / 60:.0f} min" if secs >= 90 else f"{max(1, secs):.0f} s"
        L.append(f"Estimation du traitement complet : ≈ {dur} "
                 f"(~{per_img:.1f} s/image), {mem_line}.")
        if codec != codec_req:
            L.append("⚠ RAM insuffisante pour l'H.265 à cette taille : la vidéo sera "
                     f"encodée en H.264{' GPU' if codec == 'h264_gpu' else ''} "
                     "(ou réduisez la largeur de la vidéo).")
        for wmsg in d["warns"]:
            L.append("⚠ " + wmsg)
        return "\n".join(L)

    # ── Misc ──────────────────────────────────────────────────────────────────

    def _ghs_from_auto(self):
        p_k = getattr(self, "_p_k", None)
        if p_k is None:
            self._set_status("Attendre la fin du mini-stack avant « partir de l'auto ».")
            return
        self.master._sv_ghs_from_auto(p_k["beta"])
        self._set_status(f"GHS initialisé sur l'étirement auto : SP 0, D {p_k['beta']:.0f}, b 0.")

    def _set_status(self, text: str):
        self._lbl_status.configure(text=text)

    def _set_diag(self, text: str):
        self._diag.configure(state="normal")
        self._diag.delete("1.0", "end")
        self._diag.insert("1.0", text)
        self._diag.configure(state="disabled")

    def _open_zoom(self, key: str):
        bgr = self._imgs.get(key)
        if bgr is None:
            return
        win = self._zoom_wins.get(key)
        if win is not None and win.winfo_exists():
            win.lift()
            win.focus_force()
            return
        self._zoom_wins[key] = _ZoomWindow(self, self._titles[key].cget("text"), bgr)

    def _on_window_resize(self, event):
        if event.widget is not self:
            return
        if self._resize_job:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(150, self._apply_resize)

    def _apply_resize(self):
        self._resize_job = None
        self.update_idletasks()
        total_w = self._panels.winfo_width()
        total_h = self._panels.winfo_height()
        if total_w < 60 or total_h < 60:
            return
        new_w, new_h = max(120, total_w // 3 - 20), max(100, total_h - 50)
        if abs(new_w - self._W) < 4 and abs(new_h - self._H) < 4:
            return
        self._W, self._H = new_w, new_h
        for lbl in self._lbls.values():
            lbl.configure(width=self._W, height=self._H)
        self._show()

    def destroy(self):
        self._gen += 1            # stop a running mini-stack
        super().destroy()


# ─── GUI ──────────────────────────────────────────────────────────────────────

class _Cancelled(Exception):
    """Raised from the progress callback to stop a running pipeline."""


class _Tooltip:
    """Small delayed hover tooltip for any (CTk) widget."""

    def __init__(self, widget, text: str, delay: int = 450):
        self._widget, self.text, self._delay = widget, text, delay
        self._job = None
        self._tip = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _=None):
        self._cancel()
        self._job = self._widget.after(self._delay, self._show)

    def _cancel(self):
        if self._job is not None:
            self._widget.after_cancel(self._job)
            self._job = None

    def _show(self):
        self._job = None
        if self._tip is not None or not self.text:
            return
        x = self._widget.winfo_pointerx() + 14
        y = self._widget.winfo_pointery() + 18
        tip = _tk.Toplevel(self._widget)
        tip.wm_overrideredirect(True)
        tip.configure(background=_C["border"])
        _tk.Label(tip, text=self.text, justify="left", wraplength=420,
                  background=_C["surface2"], foreground=_C["text"],
                  font=("TkDefaultFont", 10), padx=9, pady=6).pack(padx=1, pady=1)
        tip.wm_geometry(f"+{x}+{y}")
        self._tip = tip

    def _hide(self, _=None):
        self._cancel()
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


# Processing modes: key → (selector label, run-button label)
_MODES = {
    "timelapse":  "Timelapse",
    "star":       "Filé d'étoiles",
    "sat":        "Satellites",
    "align":      "Stack aligné",
    "stackvideo": "Vidéo de stack",
}
_MODE_BY_LABEL = {v: k for k, v in _MODES.items()}


def _fmt_duration(sec: float) -> str:
    sec = int(round(sec))
    if sec < 60:
        return f"{sec} s"
    m, s = divmod(sec, 60)
    if m < 60:
        return f"{m} min {s:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


class AllSkyApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("AllskyStudio")
        self.geometry("980x860")
        self.minsize(860, 640)
        self.resizable(True, True)
        self.configure(fg_color=_C["bg"])
        self._src_dir: str = ""
        self._n_images: int = 0
        self._processing: bool = False
        self._cancel = threading.Event()
        self._run_t0: float = 0.0
        self._last_progress_ui: float = 0.0
        self._last_output: str = ""
        self._preview_win: PreviewWindow | None = None
        self._sv_preview_win: StackVideoPreview | None = None
        self._hints: list = []           # (label, pack kwargs) — « Aide » switch
        self._deps: list = []            # (frame, predicate) — enabled-state rules
        self._tab_banners: list = []     # (label, modes where the tab applies)
        self._build_ui()
        self._load_settings()
        self._bind_shortcuts()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self):
        if self._processing and not messagebox.askyesno(
                "Traitement en cours",
                "Un traitement est en cours. Quitter quand même ?\n"
                "(le fichier de sortie sera incomplet)"):
            return
        self._cancel.set()
        self._save_settings()
        self.destroy()

    # ── Settings persistence ──────────────────────────────────────────────────

    def _setting_vars(self) -> list:
        """Ordered list of (key, tkVar) for all persistent UI parameters."""
        return [
            ("fits_bayer",       self._fits_bayer),
            ("fits_pattern",     self._fits_pattern_var),
            ("fps",              self._fps_var),
            ("use_stack",        self._use_stack),
            ("stack_n",          self._stack_n),
            ("use_ema",          self._use_ema),
            ("alpha",            self._alpha_var),
            ("use_sat_boost",    self._use_sat_boost),
            ("sat_boost",        self._sat_boost_var),
            ("sat_thresh",       self._sat_thresh_var),
            ("hot_pixels",       self._hot_pixels),
            ("r_stretch",        self._r_stretch),
            ("r_target",         self._r_target),
            ("r_linearize",      self._r_linearize),
            ("r_ghs_SP",         self._r_ghs_SP),
            ("r_ghs_D",          self._r_ghs_D),
            ("r_ghs_b",          self._r_ghs_b),
            ("r_ghs_LP",         self._r_ghs_LP),
            ("r_ghs_HP",         self._r_ghs_HP),
            ("r_auto_wb",        self._r_auto_wb),
            ("r_rgb_r",          self._r_rgb_r),
            ("r_rgb_g",          self._r_rgb_g),
            ("r_rgb_b",          self._r_rgb_b),
            ("r_saturation",     self._r_saturation),
            ("r_chroma_nr",      self._r_chroma_nr),
            ("r_rm_green",       self._r_rm_green),
            ("r_lce",            self._r_lce),
            ("r_hdr",            self._r_hdr),
            ("r_denoise",        self._r_denoise),
            ("r_detail",         self._r_detail),
            ("r_converge",       self._r_converge),
            ("r_contrast",       self._r_contrast),
            ("r_brightness",     self._r_brightness),
            ("video_codec",      self._video_codec),
            ("video_crf",        self._video_crf),
            ("video_max_width",  self._video_max_width),
            ("orient",           self._orient_var),
            ("use_star",         self._use_star),
            ("star_mode",        self._star_mode_var),
            ("star_decay",       self._star_decay),
            ("star_boost",       self._star_boost),
            ("star_thresh",      self._star_thresh),
            ("use_sat_enhanced", self._use_sat_enhanced),
            ("sat_win_det",      self._sat_win_det),
            ("sat_thresh2",      self._sat_thresh2),
            ("sat_hough_thresh", self._sat_hough_thresh),
            ("sat_hough_min_len", self._sat_hough_min_len),
            ("sat_hough_max_gap", self._sat_hough_max_gap),
            ("sat_hough_tunnel", self._sat_hough_tunnel),
            ("sat_hough_dg_win", self._sat_hough_dg_win),
            ("sat_temporal_win", self._sat_temporal_win),
            ("sat_decay",        self._sat_decay),
            ("sat_win_bg",       self._sat_win_bg),
            ("sat_bg_src",       self._sat_bg_src_var),
            ("sat_beta",         self._sat_beta),
            ("sat_color",        self._sat_color_var),
            ("sat_stretch_SP",   self._sat_stretch_SP),
            ("sat_stretch_D",    self._sat_stretch_D),
            ("sat_use_mask",     self._sat_use_mask),
            ("sat_mask_radius",  self._sat_mask_radius),
            ("use_align_stack",   self._use_align_stack),
            ("align_n",           self._align_n),
            ("align_use_ground",  self._align_use_ground),
            ("align_mask_radius", self._align_mask_radius),
            ("align_ground_cutoff", self._align_ground_cutoff),
            ("align_k_sigma",     self._align_k_sigma),
            ("align_out",         self._align_out_var),
            ("sv_duration",       self._sv_duration),
            ("sv_hold",           self._sv_hold),
            ("sv_hold_end",       self._sv_hold_end),
            ("sv_progression",    self._sv_progression_var),
            ("sv_target_auto",    self._sv_target_auto),
            ("sv_target",         self._sv_target),
            ("sv_lce",            self._sv_lce),
            ("sv_saturation",     self._sv_saturation),
            ("sv_kappa",          self._sv_kappa),
            ("sv_remove_green",   self._sv_remove_green),
            ("sv_linearize",      self._sv_linearize),
            ("sv_hot_pixels",     self._sv_hot_pixels),
            ("sv_bg_norm",        self._sv_bg_norm),
            ("sv_weighting",      self._sv_weighting),
            ("sv_counter",        self._sv_counter),
            ("sv_stretch",        self._sv_stretch_var),
            ("sv_bg_extract",     self._sv_bg_extract),
            ("sv_hdr",            self._sv_hdr),
            ("sv_chroma_nr",      self._sv_chroma_nr),
            ("sv_stars",          self._sv_stars),
            ("sv_crop",           self._sv_crop),
            ("sv_denoise",        self._sv_denoise),
            ("sv_detail",         self._sv_detail),
            ("sv_converge",       self._sv_converge),
            ("sv_save_fits",      self._sv_save_fits),
            ("sv_final_image",    self._sv_final_image),
            ("sv_ghs_SP",         self._sv_ghs_SP),
            ("sv_ghs_D",          self._sv_ghs_D),
            ("sv_ghs_b",          self._sv_ghs_b),
            ("sv_ghs_LP",         self._sv_ghs_LP),
            ("sv_ghs_HP",         self._sv_ghs_HP),
            ("show_help",         self._show_help),
        ]

    def _save_settings(self):
        data: dict = {
            "src_dir":  self._src_dir,
            "out_name": self._out_entry.get(),
            "align_ref_path": self._align_ref_path,
            "geometry": self.geometry(),
            "tab": self._tabview.get(),
        }
        for key, var in self._setting_vars():
            data[key] = var.get()
        try:
            os.makedirs(os.path.dirname(_SETTINGS_FILE), exist_ok=True)
            with open(_SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except OSError:
            pass

    def _load_settings(self):
        try:
            with open(_SETTINGS_FILE, encoding="utf-8") as f:
                data: dict = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            data = {}

        src = data.get("src_dir", "")
        if src and os.path.isdir(src):
            self._set_src_dir(src, notify=False)

        out = data.get("out_name", "")
        if out:
            self._out_entry.delete(0, "end")
            self._out_entry.insert(0, out)

        ref = data.get("align_ref_path", "")
        if ref and os.path.isfile(ref):
            self._align_ref_path = ref
            self._lbl_align_ref.configure(text=os.path.basename(ref))

        if "video_max_width" not in data and "sv_max_width" in data:
            data["video_max_width"] = data["sv_max_width"]
        for key, var in self._setting_vars():
            if key in data:
                try:
                    var.set(data[key])
                except Exception:
                    pass

        geo = data.get("geometry", "")
        if geo:
            try:
                self.geometry(geo)
            except Exception:
                pass
        if data.get("tab") in self._tab_names:
            self._show_tab(data["tab"])

        # Setting a variable doesn't fire widget commands: re-derive the mode
        # from the saved flags and re-sync every enabled/disabled panel.
        self._mode_seg.set(_MODES[self._current_mode()])
        self._apply_help_visibility()
        self._sync_states()
        self._update_mode_ui()

    # ── Layout helpers ────────────────────────────────────────────────────────

    def _card(self, parent, title: str = "", subtitle: str = "",
              switch_var=None, pady=(0, 10)) -> ctk.CTkFrame:
        """
        Rounded panel with an optional title. With switch_var, the title row
        gets an on/off switch and the returned body is enabled only when on.
        """
        card = ctk.CTkFrame(parent, fg_color=_C["surface"], corner_radius=10,
                            border_width=1, border_color=_C["border"])
        card.pack(fill="x", pady=pady, padx=2)
        if title:
            head = ctk.CTkFrame(card, fg_color="transparent")
            head.pack(fill="x", padx=14, pady=(10, 2))
            if switch_var is not None:
                ctk.CTkSwitch(head, text=title, variable=switch_var,
                              font=ctk.CTkFont(size=13, weight="bold"),
                              command=self._sync_states).pack(side="left")
            else:
                ctk.CTkLabel(head, text=title, text_color=_C["text"],
                             font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
            if subtitle:
                ctk.CTkLabel(head, text=subtitle, text_color=_C["muted"],
                             font=ctk.CTkFont(size=11)).pack(side="left", padx=10)
        body = ctk.CTkFrame(card, fg_color="transparent")
        body.pack(fill="x", padx=14, pady=(2, 10))
        if switch_var is not None:
            self._deps.append((body, switch_var.get))
        return body

    def _subhead(self, parent, text: str):
        ctk.CTkLabel(parent, text=text.upper(), text_color=_C["accent_soft"],
                     font=ctk.CTkFont(size=11, weight="bold")).pack(
            anchor="w", pady=(10, 0))

    def _hint(self, parent, text: str, **pack_kw):
        """Muted help text, wrapped to the panel width, hidden by « Aide »."""
        pack_kw = {"anchor": "w", "fill": "x", "pady": (0, 6), **pack_kw}
        lbl = ctk.CTkLabel(parent, text=text, text_color=_C["muted"],
                           font=ctk.CTkFont(size=11), justify="left", anchor="w",
                           wraplength=600)
        lbl.pack(**pack_kw)

        def rewrap(_=None):
            w = lbl.winfo_width() / lbl._get_widget_scaling() - 8
            if w > 100 and abs(w - lbl.cget("wraplength")) > 4:
                lbl.configure(wraplength=w)
        lbl.bind("<Configure>", rewrap)
        self._hints.append((lbl, pack_kw))
        return lbl

    def _apply_help_visibility(self, *_):
        """Show/hide all help texts, keeping each at its original position."""
        show = self._show_help.get()
        if show == getattr(self, "_hints_shown", True):
            return
        self._hints_shown = show
        if not show:
            for lbl, _kw in self._hints:
                slaves = lbl.master.pack_slaves()
                i = slaves.index(lbl)
                lbl._next_sibling = slaves[i + 1] if i + 1 < len(slaves) else None
            for lbl, _kw in self._hints:
                lbl.pack_forget()
        else:
            # Reverse order: a hint followed by another hint finds it repacked.
            for lbl, kw in reversed(self._hints):
                nxt = getattr(lbl, "_next_sibling", None)
                if nxt is not None and nxt.winfo_manager() == "pack":
                    lbl.pack(**kw, before=nxt)
                else:
                    lbl.pack(**kw)

    def _row(self, parent, label: str, width: int = 250, tip: str = "") -> ctk.CTkFrame:
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", pady=3)
        lbl = ctk.CTkLabel(row, text=label, width=width, anchor="w")
        lbl.pack(side="left")
        if tip:
            _Tooltip(lbl, tip)
        return row

    def _option_row(self, parent, label: str, variable, values: list,
                    width: int = 240, command=None, tip: str = "") -> ctk.CTkOptionMenu:
        row = self._row(parent, label, tip=tip)
        menu = ctk.CTkOptionMenu(row, variable=variable, values=values, width=width,
                                 dynamic_resizing=False,
                                 command=command or (lambda *_: None))
        menu.pack(side="left", padx=8)
        return menu

    def _slider_row(self, parent, label: str, variable,
                    from_: float, to: float, step: float,
                    integer: bool = False, decimals: int = 2,
                    tip: str = "") -> ctk.CTkSlider:
        """
        Labelled slider + editable value field. Typing a value then Enter
        (or leaving the field) applies it; double-clicking the label restores
        the default value.
        """
        default = variable.get()
        fmt = (lambda v: str(int(round(v)))) if integer else (lambda v: f"{v:.{decimals}f}")
        row = self._row(parent, label,
                        tip=(tip + "\n\n" if tip else "")
                        + f"Double-clic : valeur par défaut ({fmt(default)})")
        lbl = row.winfo_children()[0]

        entry = ctk.CTkEntry(row, width=70, justify="right", border_width=1)
        entry.pack(side="right", padx=(0, 2))
        editing = {"on": False}

        def show(*_):
            if editing["on"]:
                return
            try:
                txt = fmt(variable.get())
            except (ValueError, _tk.TclError):
                return
            disabled = entry.cget("state") == "disabled"
            if disabled:                 # a disabled Entry ignores insert/delete
                entry.configure(state="normal")
            entry.delete(0, "end")
            entry.insert(0, txt)
            if disabled:
                entry.configure(state="disabled")

        def commit(_=None):
            editing["on"] = False
            try:
                v = float(entry.get().replace(",", ".").strip())
            except ValueError:
                show()
                return
            v = min(max(v, from_), to)
            variable.set(int(round(v)) if integer else round(v, max(decimals, 4)))
            show()

        entry.bind("<FocusIn>", lambda _: editing.update(on=True))
        entry.bind("<FocusOut>", commit)
        entry.bind("<Return>", commit)
        entry.bind("<KP_Enter>", commit)
        entry.bind("<Escape>", lambda _: (editing.update(on=False), show(), self.focus()))
        variable.trace_add("write", show)
        show()

        lbl.bind("<Double-Button-1>", lambda _: variable.set(default))

        def on_change(raw):
            if integer:
                variable.set(int(round(float(raw))))
            else:
                v = round(float(raw) / step) * step
                variable.set(round(v, 10))

        slider = ctk.CTkSlider(row, from_=from_, to=to,
                               number_of_steps=max(1, round((to - from_) / step)),
                               variable=variable, command=on_change)
        slider.pack(side="left", fill="x", expand=True, padx=10)
        return slider

    def _set_frame_state(self, frame, enabled: bool):
        """Recursively enable/disable every widget inside a frame."""
        state = "normal" if enabled else "disabled"
        for widget in frame.winfo_children():
            if isinstance(widget, ctk.CTkFrame):
                self._set_frame_state(widget, enabled)
                continue
            try:
                widget.configure(state=state)
            except Exception:
                pass
            if isinstance(widget, ctk.CTkSlider):   # no disabled look of its own
                widget.configure(button_color=_C["accent"] if enabled else _C["dim"],
                                 progress_color=_C["accent_dark"] if enabled else _C["border"])

    def _sync_states(self, *_):
        """Apply all enabled/disabled rules (parents registered before children)."""
        for frame, pred in self._deps:
            self._set_frame_state(frame, bool(pred()))

    # ── Full UI ───────────────────────────────────────────────────────────────

    def _build_ui(self):
        self._show_help = ctk.BooleanVar(value=True)

        # ── Title bar ─────────────────────────────────────────────────────
        top = ctk.CTkFrame(self, fg_color="transparent")
        top.pack(fill="x", padx=18, pady=(14, 6))
        ctk.CTkLabel(top, text="✦", text_color=_C["accent"],
                     font=ctk.CTkFont(size=24)).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(top, text="AllskyStudio", text_color=_C["text"],
                     font=ctk.CTkFont(size=21, weight="bold")).pack(side="left")
        ctk.CTkLabel(top, text="traitement des nuits allsky", text_color=_C["muted"],
                     font=ctk.CTkFont(size=12)).pack(side="left", padx=12, pady=(5, 0))
        help_sw = ctk.CTkSwitch(top, text="Aide", variable=self._show_help,
                                command=self._apply_help_visibility, width=60)
        help_sw.pack(side="right")
        _Tooltip(help_sw, "Affiche ou masque les textes d'explication sous les réglages.\n"
                          "Les infobulles des réglages restent disponibles.")

        # ── Source & output ───────────────────────────────────────────────
        io_card = ctk.CTkFrame(self, fg_color=_C["surface"], corner_radius=10,
                               border_width=1, border_color=_C["border"])
        io_card.pack(fill="x", padx=18, pady=(0, 8))
        io_card.grid_columnconfigure(1, weight=1)

        def cap(text, r):
            ctk.CTkLabel(io_card, text=text, text_color=_C["muted"],
                         font=ctk.CTkFont(size=11, weight="bold")).grid(
                row=r, column=0, sticky="w", padx=(14, 10), pady=(10 if r == 0 else 4, 4))

        cap("SOURCE", 0)
        src_row = ctk.CTkFrame(io_card, fg_color="transparent")
        src_row.grid(row=0, column=1, sticky="ew", padx=(0, 14), pady=(10, 4))
        btn_browse = ctk.CTkButton(src_row, text="Parcourir…", width=110,
                                   command=self._browse_src)
        btn_browse.pack(side="left")
        _Tooltip(btn_browse, "Dossier des images de la nuit (Ctrl+O)\n"
                             "Formats : .jpg / .jpeg / .png / .fit / .fits")
        self._lbl_dir = ctk.CTkLabel(src_row, text="Aucun dossier sélectionné",
                                     text_color=_C["muted"], anchor="w",
                                     font=ctk.CTkFont(size=13, weight="bold"))
        self._lbl_dir.pack(side="left", padx=(12, 6))
        self._lbl_dir_tip = _Tooltip(self._lbl_dir, "")
        self._lbl_count = ctk.CTkLabel(src_row, text="", anchor="w",
                                       text_color=_C["muted"])
        self._lbl_count.pack(side="left")

        # FITS Bayer debayer option (inline)
        self._fits_bayer       = ctk.BooleanVar(value=False)
        self._fits_pattern_var = ctk.StringVar(value="RGGB")
        bayer_box = ctk.CTkFrame(src_row, fg_color="transparent")
        bayer_box.pack(side="right")
        cb = ctk.CTkCheckBox(bayer_box, text="Débayeriser les FITS",
                             variable=self._fits_bayer, command=self._sync_states,
                             checkbox_width=20, checkbox_height=20)
        cb.pack(side="left")
        _Tooltip(cb, "Capteur RAW Bayer : reconstruit la couleur des FITS mono.\n"
                     "RGGB = ZWO/Sony standard. Ignoré si le FITS est déjà en "
                     "couleur (3 canaux).")
        bayer_sub = ctk.CTkFrame(bayer_box, fg_color="transparent")
        bayer_sub.pack(side="left", padx=(8, 0))
        ctk.CTkOptionMenu(bayer_sub, variable=self._fits_pattern_var,
                          values=["RGGB", "BGGR", "GRBG", "GBRG"],
                          width=90).pack()
        self._deps.append((bayer_sub, self._fits_bayer.get))

        cap("SORTIE", 1)
        out_row = ctk.CTkFrame(io_card, fg_color="transparent")
        out_row.grid(row=1, column=1, sticky="ew", padx=(0, 14), pady=4)
        self._out_entry = ctk.CTkEntry(out_row, width=240,
                                       placeholder_text="allsky_timelapse.mp4")
        self._out_entry.insert(0, "allsky_timelapse.mp4")
        self._out_entry.pack(side="left")
        self._orient_var = ctk.StringVar(value="Normale")
        ctk.CTkLabel(out_row, text="Orientation", text_color=_C["muted"]).pack(
            side="left", padx=(16, 6))
        om = ctk.CTkOptionMenu(out_row, variable=self._orient_var, values=list(_ORIENTS),
                               width=190, dynamic_resizing=False)
        om.pack(side="left")
        _Tooltip(om, "Retourne toutes les sorties (vidéos, PNG, FITS) et les aperçus — "
                     "par exemple Rotation 180° pour avoir M31 « à l'endroit ».")
        self._out_entry.bind("<KeyRelease>", lambda _: self._update_mode_ui())
        _Tooltip(self._out_entry, "Nom de base du fichier produit, enregistré dans le "
                                  "dossier source. Le suffixe dépend du mode.")
        self._fps_var = ctk.IntVar(value=30)
        fps_lbl = ctk.CTkLabel(out_row, text="—", width=56, anchor="e")
        fps_lbl.pack(side="right")
        ctk.CTkSlider(out_row, from_=10, to=60, number_of_steps=10,
                      variable=self._fps_var, width=150).pack(side="right", padx=6)
        ctk.CTkLabel(out_row, text="Cadence", text_color=_C["muted"]).pack(side="right")
        self._fps_var.trace_add(
            "write", lambda *_: fps_lbl.configure(text=f"{self._fps_var.get()} ips"))
        fps_lbl.configure(text=f"{self._fps_var.get()} ips")
        self._fps_var.trace_add("write", lambda *_: self._update_mode_ui())

        cap("VIDÉO", 2)
        vid_row = ctk.CTkFrame(io_card, fg_color="transparent")
        vid_row.grid(row=2, column=1, sticky="ew", padx=(0, 14), pady=4)
        codecs = list(_CODECS) if _FFMPEG else ["MPEG-4 (OpenCV, sans ffmpeg)"]
        self._video_codec = ctk.StringVar(value=codecs[0])
        menu = ctk.CTkOptionMenu(vid_row, variable=self._video_codec, values=codecs,
                                 width=250, dynamic_resizing=False)
        menu.pack(side="left")
        _Tooltip(menu, "H.264 : lisible partout.\nH.265 10 bits : dégradés du ciel sans "
                       "bandes, fichiers plus petits (lecteurs récents).\nMPEG-4 : ancien "
                       "codec OpenCV, de secours."
                       + ("\nH.264 GPU : encodé par la carte graphique — rapide, très peu "
                          "de RAM (vidéo en résolution native), fichiers ~2,5× plus gros "
                          "à qualité égale." if _VAAPI_DEV else "")
                       + ("" if _FFMPEG else "\n\nffmpeg introuvable : installer le paquet "
                                             "« ffmpeg » pour H.264 / H.265."))
        self._video_max_width = ctk.StringVar(value="1920")
        ctk.CTkOptionMenu(vid_row, variable=self._video_max_width,
                          values=["1280", "1920", "2560", "3840", "Native"],
                          width=96).pack(side="right")
        lbl = ctk.CTkLabel(vid_row, text="Largeur max", text_color=_C["muted"])
        lbl.pack(side="right", padx=(16, 6))
        _Tooltip(lbl, "Largeur maximale de la vidéo (px). Les traitements internes et les "
                      "images PNG restent en pleine résolution quand c'est utile (détection "
                      "des satellites, empilement, filé final).")
        self._video_crf = ctk.IntVar(value=18)
        crf_box = ctk.CTkFrame(vid_row, fg_color="transparent")   # off for MPEG-4
        crf_box.pack(side="right")
        q = ctk.CTkLabel(crf_box, text="Qualité (CRF)", text_color=_C["muted"])
        q.pack(side="left", padx=(16, 0))
        ctk.CTkSlider(crf_box, from_=12, to=30, number_of_steps=18,
                      variable=self._video_crf, width=110).pack(side="left", padx=6)
        crf_lbl = ctk.CTkLabel(crf_box, text="", width=28, anchor="e")
        crf_lbl.pack(side="left")
        _Tooltip(q, "Plus bas = meilleure qualité, fichier plus gros. 18 ≈ visuellement "
                    "sans perte ; 23 = défaut des encodeurs.")
        self._video_crf.trace_add("write", lambda *_: crf_lbl.configure(
            text=str(self._video_crf.get())))
        crf_lbl.configure(text=str(self._video_crf.get()))
        self._deps.append((crf_box, lambda: _CODECS.get(self._video_codec.get()) != "mp4v"))
        menu.configure(command=lambda *_: self._sync_states())

        self._lbl_out_preview = ctk.CTkLabel(io_card, text="", anchor="w",
                                             text_color=_C["muted"],
                                             font=ctk.CTkFont(size=11))
        self._lbl_out_preview.grid(row=3, column=1, sticky="w", padx=(0, 14), pady=(0, 10))

        # ── Mode selector ─────────────────────────────────────────────────
        mode_row = ctk.CTkFrame(self, fg_color="transparent")
        mode_row.pack(fill="x", padx=18, pady=(2, 4))
        ctk.CTkLabel(mode_row, text="MODE", text_color=_C["muted"],
                     font=ctk.CTkFont(size=11, weight="bold"), width=62,
                     anchor="w").pack(side="left", padx=(14, 0))
        self._mode_seg = ctk.CTkSegmentedButton(
            mode_row, values=list(_MODES.values()), height=34,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._on_mode_selected)
        self._mode_seg.pack(side="left", fill="x", expand=True)
        self._mode_seg.set(_MODES["timelapse"])

        # ── Tabbed settings (each tab scrolls independently) ─────────────
        self._tabview = tabview = ctk.CTkTabview(
            self, fg_color=_C["bg"], segmented_button_fg_color=_C["surface2"],
            segmented_button_unselected_color=_C["surface2"], corner_radius=10)
        tabview.pack(fill="both", expand=True, padx=14, pady=(0, 2))

        self._tab_names = ["Bruit", "Image & Couleur", "Filé d'étoiles",
                           "Satellites", "Stack & Align"]
        tab_modes = [{"timelapse", "star", "sat", "align"},
                     {"timelapse", "star", "sat", "align"},
                     {"star"}, {"sat"}, {"align", "stackvideo"}]
        tabs = []
        for name, modes in zip(self._tab_names, tab_modes):
            tabview.add(name)
            f = ctk.CTkScrollableFrame(tabview.tab(name), fg_color="transparent")
            f.pack(fill="both", expand=True)
            banner = ctk.CTkLabel(f, text="", anchor="w", corner_radius=8, height=30,
                                  font=ctk.CTkFont(size=12))
            banner.pack(fill="x", pady=(0, 10), padx=2)
            self._tab_banners.append((banner, modes))
            tabs.append(f)
        tab_bruit, tab_image, tab_star, tab_sat, tab_align = tabs

        self._build_tab_noise(tab_bruit)
        self._build_tab_image(tab_image)
        self._build_tab_star(tab_star)
        self._build_tab_sat(tab_sat)
        self._build_tab_align(tab_align)

        # ── Footer: progress + actions (always visible) ──────────────────
        footer = ctk.CTkFrame(self, fg_color=_C["surface"], corner_radius=10,
                              border_width=1, border_color=_C["border"])
        footer.pack(fill="x", padx=18, pady=(4, 14))

        prog = ctk.CTkFrame(footer, fg_color="transparent")
        prog.pack(fill="x", padx=14, pady=(12, 4))
        self._progress_bar = ctk.CTkProgressBar(prog, height=10,
                                                progress_color=_C["surface2"])
        self._progress_bar.set(0.0)
        self._progress_bar.pack(fill="x")
        stat = ctk.CTkFrame(footer, fg_color="transparent")
        stat.pack(fill="x", padx=14)
        self._lbl_progress = ctk.CTkLabel(stat, text="Prêt.", anchor="w",
                                          text_color=_C["muted"])
        self._lbl_progress.pack(side="left")
        self._lbl_eta = ctk.CTkLabel(stat, text="", anchor="e", text_color=_C["muted"])
        self._lbl_eta.pack(side="right")

        btns = ctk.CTkFrame(footer, fg_color="transparent")
        btns.pack(fill="x", padx=14, pady=(4, 12))
        self._btn_preview = ctk.CTkButton(
            btns, text="Aperçu…", width=130, height=44,
            fg_color=_C["surface2"], hover_color=_C["border"],
            command=self._open_mode_preview)
        self._btn_preview.pack(side="left")
        self._preview_tip = _Tooltip(self._btn_preview, "")
        self._btn_open = ctk.CTkButton(
            btns, text="Ouvrir le dossier", width=150, height=44,
            fg_color=_C["surface2"], hover_color=_C["border"],
            command=self._open_output_dir)
        self._btn_open.pack(side="left", padx=8)
        _Tooltip(self._btn_open, "Ouvre le dossier source, où sont enregistrés les résultats.")

        self._btn_run = ctk.CTkButton(
            btns, text="Générer", height=44,
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self._start_processing)
        self._btn_run.pack(side="right", fill="x", expand=True, padx=(8, 0))
        _Tooltip(self._btn_run, "Ctrl+Entrée")
        self._btn_cancel = ctk.CTkButton(
            btns, text="Annuler", width=110, height=44,
            fg_color=_C["danger"], hover_color=_C["danger_hover"],
            command=self._request_cancel)
        # packed only while processing

        # Trace all params that affect the preview (background + correction + GHS)
        for var in (self._r_stretch, self._r_target, self._r_linearize,
                    self._r_ghs_SP, self._r_ghs_D, self._r_ghs_b,
                    self._r_ghs_LP, self._r_ghs_HP,
                    self._r_auto_wb, self._r_rgb_r, self._r_rgb_g, self._r_rgb_b,
                    self._r_saturation, self._r_chroma_nr, self._r_rm_green,
                    self._r_lce, self._r_hdr, self._r_denoise, self._r_detail,
                    self._r_converge, self._r_contrast, self._r_brightness,
                    self._hot_pixels, self._orient_var,
                    self._fits_bayer, self._fits_pattern_var,
                    self._use_stack, self._stack_n,
                    self._use_ema, self._alpha_var,
                    self._use_sat_boost, self._sat_boost_var, self._sat_thresh_var,
                    self._use_sat_enhanced,
                    self._sat_win_det, self._sat_thresh2,
                    self._sat_hough_thresh, self._sat_hough_min_len,
                    self._sat_hough_max_gap, self._sat_hough_tunnel,
                    self._sat_win_bg, self._sat_bg_src_var,
                    self._sat_beta, self._sat_color_var,
                    self._sat_stretch_SP, self._sat_stretch_D):
            var.trace_add("write", self._notify_preview)

        # Stack-video preview: rendering settings re-render the cached
        # mini-stack, stacking settings recompute it.
        for var in (self._sv_target_auto, self._sv_target, self._sv_lce,
                    self._sv_saturation, self._sv_remove_green, self._sv_counter,
                    self._sv_duration, self._sv_hold, self._sv_hold_end,
                    self._sv_progression_var,
                    self._video_max_width, self._fps_var, self._sv_stretch_var,
                    self._sv_ghs_SP, self._sv_ghs_D, self._sv_ghs_b,
                    self._sv_ghs_LP, self._sv_ghs_HP,
                    self._sv_bg_extract, self._sv_hdr, self._sv_chroma_nr, self._sv_stars,
                    self._sv_denoise, self._sv_detail, self._sv_converge, self._orient_var):
            var.trace_add("write", lambda *_: self._notify_sv_preview(stack=False))
        for var in (self._align_n, self._align_use_ground,
                    self._align_mask_radius, self._align_ground_cutoff,
                    self._align_k_sigma, self._sv_kappa, self._sv_linearize,
                    self._sv_hot_pixels, self._sv_bg_norm, self._sv_weighting,
                    self._fits_bayer, self._fits_pattern_var, self._video_max_width):
            var.trace_add("write", lambda *_: self._notify_sv_preview(stack=True))

        self._sync_states()
        self._update_mode_ui()

    # ── Tabs ──────────────────────────────────────────────────────────────────

    def _build_tab_noise(self, tab):
        self._hot_pixels = ctk.BooleanVar(value=True)
        body = self._card(tab, "Pixels chauds", "tous les modes sauf la vidéo de stack",
                          switch_var=self._hot_pixels)
        self._hint(body, "Remplace les pixels isolés anormalement brillants (capteur chaud) par la "
                         "médiane de leurs voisins ; les étoiles sont épargnées. Indispensable "
                         "depuis que les étoiles ne sont plus écrêtées : un pixel chaud y "
                         "apparaîtrait comme une étoile fixe.")
        self._use_stack = ctk.BooleanVar(value=False)
        self._stack_n   = ctk.IntVar(value=3)
        body = self._card(tab, "Stacking glissant", "Timelapse · moyenne de N images",
                          switch_var=self._use_stack)
        self._slider_row(body, "Nombre d'images (N)", self._stack_n, 2, 10, 1, integer=True,
                         tip="Chaque image vidéo est la moyenne de N images : moins de "
                             "bruit, mouvement des étoiles légèrement lissé.")

        self._use_ema   = ctk.BooleanVar(value=False)
        self._alpha_var = ctk.DoubleVar(value=0.35)
        body = self._card(tab, "Filtre EMA", "Timelapse · moyenne mobile exponentielle",
                          switch_var=self._use_ema)
        self._slider_row(body, "Facteur alpha (α)", self._alpha_var, 0.05, 1.00, 0.05,
                         tip="Poids de l'image courante : petit α = lissage fort "
                             "(traînées de mouvement), 1.0 = aucun lissage.")

        self._use_sat_boost  = ctk.BooleanVar(value=False)
        self._sat_boost_var  = ctk.DoubleVar(value=2.0)
        self._sat_thresh_var = ctk.IntVar(value=15)
        body = self._card(tab, "Boost satellites", "Timelapse · amplifie les transitoires",
                          switch_var=self._use_sat_boost)
        self._slider_row(body, "Boost satellites", self._sat_boost_var, 1.0, 8.0, 0.5)
        self._slider_row(body, "Seuil de détection (niveau)",
                         self._sat_thresh_var, 0, 60, 1, integer=True)
        self._hint(body, "Amplifie les transitoires (satellites) par rapport au fond stable "
                         "(étoiles). 2–4 = satellites bien visibles  •  >5 = très agressif  •  "
                         "seuil typique JPEG : 10–20.")

        self._hint(tab, "ℹ  Ordre du pipeline : Pixels chauds → Stacking → Boost satellites → "
                        "EMA. Stacking, boost et EMA ne concernent que le mode Timelapse.", padx=6)

    def _build_tab_image(self, tab):
        # Same rendering engine as the stack video (Multicam auto stretch),
        # on unclipped linear data. New setting keys (r_*): the old 8-bit
        # contrast/GHS values do not translate to this scale.
        self._r_stretch   = ctk.StringVar(value="Automatique")
        self._r_target    = ctk.DoubleVar(value=0.12)
        self._r_linearize = ctk.BooleanVar(value=True)
        self._r_ghs_SP = ctk.DoubleVar(value=0.0)
        self._r_ghs_D  = ctk.DoubleVar(value=50.0)
        self._r_ghs_b  = ctk.DoubleVar(value=0.0)
        self._r_ghs_LP = ctk.DoubleVar(value=0.0)
        self._r_ghs_HP = ctk.DoubleVar(value=1.0)

        body = self._card(tab, "Étirement", "noir et blanc mesurés, étoiles non écrêtées")
        self._option_row(body, "Courbe", self._r_stretch, list(_STRETCHES), width=200,
                         command=lambda *_: self._sync_states(),
                         tip="Automatique : arcsinh préservant les couleurs (Multicam), "
                             "le fond de ciel est amené au niveau choisi.\n"
                             "GHS manuel : votre courbe, entre les mêmes points noir et blanc.\n"
                             "Aucun : données brutes sur l'échelle de la nuit (étoiles "
                             "écrêtées) — pour des JPEG déjà traités par la caméra.")
        auto_sub = ctk.CTkFrame(body, fg_color="transparent")
        auto_sub.pack(fill="x")
        self._slider_row(auto_sub, "Niveau du fond de ciel", self._r_target, 0.03, 0.40, 0.01,
                         tip="Luminosité visée pour le fond de ciel (fraction du blanc).")
        self._deps.append((auto_sub, lambda: self._r_stretch.get() == "Automatique"))

        ghs_sub = ctk.CTkFrame(body, fg_color="transparent")
        ghs_sub.pack(fill="x")
        self._slider_row(ghs_sub, "SP — Symmetry Point", self._r_ghs_SP, 0.0, 0.05, 0.0001,
                         decimals=4, tip="Placer juste sous le niveau du fond de ciel.")
        self._slider_row(ghs_sub, "D — Intensité", self._r_ghs_D, 0.0, 500.0, 1.0, integer=True)
        self._slider_row(ghs_sub, "b — Compression hautes lumières", self._r_ghs_b, 0.0, 10.0, 0.1)
        self._slider_row(ghs_sub, "LP — Protection des ombres", self._r_ghs_LP, 0.0, 0.05, 0.0001,
                         decimals=4)
        self._slider_row(ghs_sub, "HP — Protection hautes lumières", self._r_ghs_HP, 0.50, 1.00, 0.01)
        self._hint(ghs_sub, "Échelle linéaire : le fond n'est qu'à quelques % du blanc (l'étoile la "
                            "plus brillante), d'où SP au 1/10000 et D jusqu'à 500. Bouton « GHS : "
                            "partir de l'auto » de l'aperçu : SP = 0, b = 0, D = β reproduit "
                            "exactement l'étirement automatique.")
        self._deps.append((ghs_sub, lambda: self._r_stretch.get() == "GHS manuel"))

        lin_sub = ctk.CTkFrame(body, fg_color="transparent")
        lin_sub.pack(fill="x")
        ctk.CTkCheckBox(lin_sub, text="Linéariser les JPEG/PNG (sRGB → linéaire) avant l'étirement",
                        variable=self._r_linearize, checkbox_width=20,
                        checkbox_height=20).pack(anchor="w", pady=(6, 0))
        self._deps.append((lin_sub, lambda: self._r_stretch.get() != "Aucun (linéaire)"))

        self._r_auto_wb  = ctk.BooleanVar(value=True)
        self._r_rgb_r    = ctk.DoubleVar(value=1.0)
        self._r_rgb_g    = ctk.DoubleVar(value=1.0)
        self._r_rgb_b    = ctk.DoubleVar(value=1.0)
        self._r_saturation = ctk.DoubleVar(value=1.2)
        self._r_chroma_nr  = ctk.DoubleVar(value=2.0)
        self._r_rm_green   = ctk.BooleanVar(value=False)
        body = self._card(tab, "Couleur")
        ctk.CTkCheckBox(body, text="Balance des blancs automatique (couleur moyenne des étoiles)",
                        variable=self._r_auto_wb, checkbox_width=20,
                        checkbox_height=20).pack(anchor="w", pady=(0, 4))
        self._subhead(body, "Correction RVB (× la balance auto)")
        self._slider_row(body, "Rouge (R)", self._r_rgb_r, 0.5, 2.0, 0.01)
        self._slider_row(body, "Vert (G)", self._r_rgb_g, 0.5, 2.0, 0.01)
        self._slider_row(body, "Bleu (B)", self._r_rgb_b, 0.5, 2.0, 0.01)
        self._subhead(body, "Bruit et saturation")
        self._slider_row(body, "Réduction du bruit de couleur (px)", self._r_chroma_nr,
                         0.0, 6.0, 0.5, decimals=1,
                         tip="Lisse la couleur du fond de ciel sans toucher à la luminance : "
                             "supprime les pixels colorés du bruit. Les étoiles gardent leur "
                             "couleur. 0 = désactivé.")
        self._slider_row(body, "Saturation", self._r_saturation, 0.0, 3.0, 0.05,
                         tip="Luminance préservée, sans débordement de couleur.")
        ctk.CTkCheckBox(body, text="Retrait du vert (SCNR)", variable=self._r_rm_green,
                        checkbox_width=20, checkbox_height=20).pack(anchor="w", pady=(6, 0))
        self._hint(body, "Le fond de ciel est neutralisé canal par canal (plus de dominante "
                         "verte) ; la balance des blancs s'applique sur les données linéaires.",
                   pady=(6, 0))

        self._r_lce        = ctk.DoubleVar(value=0.0)
        self._r_contrast   = ctk.DoubleVar(value=1.0)
        self._r_brightness = ctk.IntVar(value=0)
        body = self._card(tab, "Finition")
        self._r_denoise = ctk.DoubleVar(value=0.0)
        self._slider_row(body, "Débruitage du fond (ondelettes)", self._r_denoise, 0.0, 1.0, 0.05,
                         tip="Nettoie le grain du fond de ciel, s'arrête sur le signal. "
                             "0 = désactivé.")
        self._r_detail = ctk.DoubleVar(value=0.0)
        self._slider_row(body, "Finesse des détails (ondelettes)", self._r_detail, 0.0, 1.0, 0.05,
                         tip="Renforce les détails là où le signal domine le bruit, étoiles "
                             "protégées. 0 = désactivé.")
        self._r_converge = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(body, text="Cœurs d'étoiles blancs (convergence des hautes lumières)",
                        variable=self._r_converge, checkbox_width=20,
                        checkbox_height=20).pack(anchor="w", pady=3)
        self._r_hdr = ctk.DoubleVar(value=0.0)
        self._slider_row(body, "Compression HDR des zones brillantes", self._r_hdr, 0.0, 10.0, 0.5,
                         decimals=1, tip="Baisse la luminosité à grande échelle des zones "
                                         "brillantes (cœur de galaxie, Lune, lueur de ville) en "
                                         "gardant leurs détails. 0 = désactivé.")
        self._slider_row(body, "Contraste local", self._r_lce, 0.0, 1.5, 0.05,
                         tip="Renforce les structures à grande échelle (Voie lactée). 0 = désactivé.")
        self._slider_row(body, "Contraste (centré)", self._r_contrast, 0.5, 2.0, 0.05)
        self._slider_row(body, "Luminosité", self._r_brightness, -60, 60, 1, integer=True)
        self._hint(body, "Ordre : noir / balance → bruit couleur → courbe → contraste local → "
                         "SCNR → saturation → contraste / luminosité.", pady=(4, 0))

    def _build_tab_star(self, tab):
        self._use_star = ctk.BooleanVar(value=False)   # set by the mode selector
        body = self._card(tab, "Filé d'étoiles", "maximum cumulé des images")

        self._star_mode_var = ctk.StringVar(value="Progressif — vidéo animée (.mp4)")
        self._option_row(body, "Sortie", self._star_mode_var,
                         ["Progressif — vidéo animée (.mp4)",
                          "Image finale — cliché unique (.png)"],
                         width=300, command=lambda *_: self._update_mode_ui())

        self._star_decay = ctk.DoubleVar(value=1.00)
        self._slider_row(body, "Persistance (decay)", self._star_decay, 0.90, 1.00, 0.01)
        self._hint(body, "1.00 = traînées permanentes  •  < 1.00 = effet comète "
                         "(les vieilles traînées s'effacent).")

        self._star_boost = ctk.DoubleVar(value=1.0)
        self._slider_row(body, "Boost satellites", self._star_boost, 1.0, 8.0, 0.5)
        self._hint(body, "Amplifie les signaux transitoires (satellites) par rapport au fond "
                         "stable (étoiles). 1.0 = désactivé  •  2–4 = satellites bien "
                         "visibles  •  >5 = très agressif.")

        self._star_thresh = ctk.IntVar(value=15)
        self._slider_row(body, "Seuil de détection (niveau)",
                         self._star_thresh, 0, 60, 1, integer=True)
        self._hint(body, "Marge minimum au-dessus du fond pour qu'un signal soit considéré "
                         "comme transitoire. Montez ce seuil pour supprimer le bruit amplifié "
                         "(typique JPEG : 10–20) ; un satellite dépasse généralement le fond "
                         "de 30–100+ niveaux.")
        self._hint(tab, "ℹ  En mode Filé d'étoiles, Stacking et EMA ne s'appliquent pas ; "
                        "les réglages « Image & Couleur » oui.", padx=6)

    def _build_tab_sat(self, tab):
        self._use_sat_enhanced = ctk.BooleanVar(value=False)   # set by the mode selector

        self._sat_win_det = ctk.IntVar(value=7)
        self._sat_thresh2 = ctk.IntVar(value=15)
        body = self._card(tab, "Détection", "médiane temporelle glissante")
        self._slider_row(body, "Fenêtre médiane (images, impair)",
                         self._sat_win_det, 3, 15, 2, integer=True)
        self._slider_row(body, "Seuil (niveau au-dessus du fond)",
                         self._sat_thresh2, 0, 60, 1, integer=True)
        self._hint(body, "Fenêtre impaire ≥ 5 : les satellites disparaissent de la médiane. "
                         "Seuil 3–8 pour FITS/PNG, 12–20 pour JPEG.")

        self._sat_hough_thresh  = ctk.IntVar(value=15)
        self._sat_hough_min_len = ctk.IntVar(value=12)
        self._sat_hough_max_gap = ctk.IntVar(value=4)
        self._sat_hough_tunnel  = ctk.IntVar(value=5)
        self._sat_hough_dg_win  = ctk.IntVar(value=3)
        body = self._card(tab, "Isolation par transformée de Hough")
        self._slider_row(body, "Seuil de vote (pixels alignés)",
                         self._sat_hough_thresh, 5, 40, 1, integer=True,
                         tip="10–20 pour des poses de 3–6 s.")
        self._slider_row(body, "Longueur minimale du segment (px)",
                         self._sat_hough_min_len, 5, 40, 1, integer=True,
                         tip="10–20 px pour des poses de 3–6 s.")
        self._slider_row(body, "Saut maximal entre segments (px)",
                         self._sat_hough_max_gap, 0, 20, 1, integer=True,
                         tip="4–8 px pour relier les pointillés d'un satellite ou d'un avion.")
        self._slider_row(body, "Épaisseur du tunnel de sélection (px)",
                         self._sat_hough_tunnel, 1, 15, 1, integer=True)
        self._slider_row(body, "Fenêtre Dg combinée (images)",
                         self._sat_hough_dg_win, 1, 7, 1, integer=True,
                         tip="3–5 : cumule N cartes Dg avant Hough → détecte les traînées "
                             "trop faibles sur une seule image.")
        self._hint(body, "Permet de baisser le seuil pour capter les satellites faibles : Hough "
                         "ne retient que les alignements de pixels, pas le bruit dispersé. Les "
                         "pixels d'origine sont conservés dans le tunnel détecté (rendu naturel, "
                         "sans lignes redessinées).")

        self._sat_temporal_win = ctk.IntVar(value=3)
        self._sat_decay        = ctk.DoubleVar(value=0.97)
        body = self._card(tab, "Persistance")
        self._slider_row(body, "Fenêtre de lissage temporel (images)",
                         self._sat_temporal_win, 1, 9, 1, integer=True,
                         tip="Max glissant sur N images : comble les trous où Hough rate "
                             "la traînée. 1 = désactivé  •  3 = recommandé  •  7 = trous de "
                             "3–4 images.")
        self._slider_row(body, "Atténuation par image (α)",
                         self._sat_decay, 0.80, 1.00, 0.01)
        self._hint(body, "0.95 = évanouissement rapide (étoile filante)  •  0.97–0.99 = "
                         "traînée longue  •  1.00 = toute la nuit.")

        self._sat_win_bg     = ctk.IntVar(value=31)
        self._sat_bg_src_var = ctk.StringVar(value="EMA lissé")
        body = self._card(tab, "Fond de ciel")
        self._option_row(body, "Source du fond de ciel", self._sat_bg_src_var,
                         ["EMA lissé", "Moyenne glissante (N images)", "Image courante"])
        self._slider_row(body, "Nombre d'images du fond",
                         self._sat_win_bg, 5, 101, 2, integer=True,
                         tip="Équivalent EMA ou taille de la moyenne glissante.")
        self._hint(body, "EMA lissé : fond lisse à faible coût mémoire  •  Moyenne glissante : "
                         "moyenne exacte sur N images (plus précis, ~N×25 Mo de RAM)  •  Image "
                         "courante : étoiles fluides mais fond bruité.")

        self._sat_beta       = ctk.DoubleVar(value=1.5)
        self._sat_color_var  = ctk.StringVar(value="Blanc")
        self._sat_stretch_SP = ctk.DoubleVar(value=0.02)
        self._sat_stretch_D  = ctk.DoubleVar(value=12.0)
        body = self._card(tab, "Fusion et stretch des traînées")
        self._slider_row(body, "Gain des traînées (β)", self._sat_beta, 0.5, 3.0, 0.1)
        self._option_row(body, "Couleur des traînées", self._sat_color_var,
                         ["Blanc", "Teinté (chrominance originale)"])
        self._slider_row(body, "Stretch traînée — SP", self._sat_stretch_SP, 0.005, 0.10, 0.005,
                         decimals=3)
        self._slider_row(body, "Stretch traînée — D", self._sat_stretch_D, 2.0, 20.0, 1.0)
        self._hint(body, "SP bas + D élevé = satellites faibles très boostés sans saturer le "
                         "fond. Ajuster β pour doser la visibilité globale des traînées.")

        self._sat_use_mask    = ctk.BooleanVar(value=False)
        self._sat_mask_radius = ctk.DoubleVar(value=0.45)
        body = self._card(tab, "Masque d'horizon", "exclut arbres et bâtiments",
                          switch_var=self._sat_use_mask)
        self._slider_row(body, "Rayon (fraction de min(H, L))",
                         self._sat_mask_radius, 0.20, 0.50, 0.01)
        self._hint(body, "0.45 = typique allsky 180°  •  Réduit les faux positifs "
                         "(branches, insectes).")

        self._hint(tab, "ℹ  Le GHS de « Image & Couleur » s'applique au fond de ciel ; le "
                        "stretch traînée est dédié aux satellites.", padx=6)

    def _build_tab_align(self, tab):
        self._use_align_stack = ctk.BooleanVar(value=False)    # set by the mode selector
        self._align_out_var = ctk.StringVar(value="Image finale (.png)")

        body = self._card(tab, "Empilement aligné", "ciel aligné, sol figé")
        self._align_ref_path: str = ""
        ref_row = self._row(body, "Image de référence")
        ctk.CTkButton(ref_row, text="Choisir…", width=100,
                      command=self._pick_align_ref).pack(side="left", padx=8)
        ctk.CTkButton(ref_row, text="✕", width=30, fg_color=_C["surface2"],
                      hover_color=_C["border"],
                      command=self._clear_align_ref).pack(side="left")
        self._lbl_align_ref = ctk.CTkLabel(ref_row, text="", anchor="w",
                                           text_color=_C["muted"])
        self._lbl_align_ref.pack(side="left", padx=10, fill="x", expand=True)
        self._clear_align_ref(notify=False)

        self._align_n = ctk.IntVar(value=10)
        self._slider_row(body, "Nombre d'images à empiler (N)",
                         self._align_n, 3, 1500, 1, integer=True)
        self._hint(body, "Les N images consécutives à partir de la référence (ou du début du "
                         "dossier) sont alignées sur le ciel puis moyennées. N élevé = moins de "
                         "bruit mais traitement plus long.")

        self._align_use_ground = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(body, text="Paysage fixe dans le champ (horizon, arbres, toits…)",
                        variable=self._align_use_ground, command=self._sync_states,
                        checkbox_width=20, checkbox_height=20).pack(anchor="w", pady=(8, 2))
        self._hint(body, "À décocher pour le ciel profond (télescope, téléobjectif) : toute "
                         "l'image est alors alignée sur les étoiles.")
        ground_sub = ctk.CTkFrame(body, fg_color="transparent")
        ground_sub.pack(fill="x", padx=(28, 0))
        self._deps.append((ground_sub, self._align_use_ground.get))
        self._align_mask_radius = ctk.DoubleVar(value=0.96)
        self._slider_row(ground_sub, "Rayon du masque ciel/sol",
                         self._align_mask_radius, 0.20, 1.10, 0.01,
                         tip="Fraction de la demi-diagonale.")
        self._hint(ground_sub, "Le disque central = ciel (aligné), l'extérieur = sol/horizon (figé, "
                         "simplement moyenné). 1.0 = le disque atteint exactement les coins de "
                         "l'image. On veut en général aligner un maximum de ciel : monter vers "
                         "~1.0 élimine la couture entre étoiles nettes et traînées. Ne réduire "
                         "que si un vrai décor encercle largement le ciel jusque près du zénith.")

        self._align_ground_cutoff = ctk.DoubleVar(value=0.0)
        self._slider_row(ground_sub, "Bas de l'image toujours figé",
                         self._align_ground_cutoff, 0.0, 0.5, 0.01,
                         tip="Fraction de la hauteur, depuis le bas. 0 = désactivé.")
        self._hint(ground_sub, "Force une bande en bas de l'image à rester non alignée (toit, "
                         "arbres), quel que soit le rayon ci-dessus. À augmenter si le décor du "
                         "bas montre un dédoublement après traitement ; viser juste au-dessus "
                         "du point le plus haut du décor.")

        self._sv_save_fits = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(body, text="Enregistrer aussi le stack linéaire (FITS 32 bits, pour Siril)",
                        variable=self._sv_save_fits, checkbox_width=20,
                        checkbox_height=20).pack(anchor="w", pady=(8, 2))
        self._hint(body, "Image non étirée, à finir dans Siril (VeraLux, GHS…) ; le résultat "
                         "peut ensuite servir d'image finale de la vidéo de stack.")

        self._align_k_sigma = ctk.DoubleVar(value=6.0)
        self._slider_row(body, "Sensibilité détection étoiles (k·σ)",
                         self._align_k_sigma, 3.0, 10.0, 0.5)
        self._hint(body, "Plus bas = plus d'étoiles faibles (mais plus de faux positifs). Plus "
                         "haut = seulement les étoiles brillantes (registration plus fiable, "
                         "risque d'échec si trop peu d'étoiles). 6.0 = bon point de départ pour "
                         "un ciel JPEG.")

        # ── Stack video (Multicam Live Stack pipeline) ─────────────────────
        sv = self._card(tab, "Vidéo de progression du stack",
                        "mode « Vidéo de stack » — pipeline Live Stack Multicam")
        # The preview button stays usable in every mode (it switches the
        # stack-video mode on); the settings below only matter in that mode.
        ctk.CTkButton(sv, text="Aperçu de la vidéo de stack…", height=32,
                      command=self._open_sv_preview).pack(anchor="w", pady=(2, 4))
        self._hint(sv, "Mini-stack des K premières images (réduites) avec le même pipeline : "
                       "brute | 1 image | K images, diagnostics (alignement, poids, rejet σ, "
                       "saturation) et estimation du temps et de la mémoire.")
        sv = self._sv_sub = ctk.CTkFrame(sv, fg_color="transparent")
        sv.pack(fill="x")
        self._deps.append((sv, lambda: self._current_mode() == "stackvideo"))

        self._sv_duration = ctk.IntVar(value=30)
        self._slider_row(sv, "Durée de la progression (s)", self._sv_duration, 5, 120, 1,
                         integer=True, tip="Sans les pauses de début et de fin.")
        self._sv_hold = ctk.DoubleVar(value=3.0)
        self._slider_row(sv, "Pause sur l'image brute (s)",
                         self._sv_hold, 0.0, 10.0, 0.5, decimals=1)
        self._sv_hold_end = ctk.DoubleVar(value=8.0)
        self._slider_row(sv, "Pause sur l'image finale (s)",
                         self._sv_hold_end, 0.0, 30.0, 0.5, decimals=1)
        self._sv_final_image = ctk.StringVar(value="")
        fin_row = self._row(sv, "Image finale personnalisée",
                            tip="Image traitée ailleurs (Siril, VeraLux…) à partir du FITS "
                                "linéaire : affichée en fondu enchaîné pendant la pause de fin, "
                                "à la place du rendu automatique.")
        ctk.CTkButton(fin_row, text="Choisir…", width=100,
                      command=self._pick_final_image).pack(side="left", padx=8)
        ctk.CTkButton(fin_row, text="✕", width=30, fg_color=_C["surface2"],
                      hover_color=_C["border"],
                      command=lambda: self._sv_final_image.set("")).pack(side="left")
        fin_lbl = ctk.CTkLabel(fin_row, text="", anchor="w", text_color=_C["muted"])
        fin_lbl.pack(side="left", padx=10, fill="x", expand=True)
        self._sv_final_image.trace_add("write", lambda *_: fin_lbl.configure(
            text=os.path.basename(self._sv_final_image.get()) or "Aucune — rendu automatique"))
        fin_lbl.configure(text="Aucune — rendu automatique")
        self._sv_progression_var = ctk.StringVar(value="Logarithmique")
        self._option_row(sv, "Progression", self._sv_progression_var,
                         ["Linéaire", "Logarithmique"], width=180)
        self._hint(sv, "Image 1 = brute, image 2 = 1 image traitée, image 3 = 2 images "
                       "empilées… jusqu'à N. Le nombre d'images vidéo vaut durée × cadence : si N "
                       "est plus petit, chaque étape est tenue plusieurs images ; sinon des "
                       "étapes sont sautées (toutes les images restent empilées). "
                       "Logarithmique = plus de temps sur les premières images.")

        self._sv_stretch_var = ctk.StringVar(value="Automatique (Multicam)")
        self._option_row(sv, "Étirement", self._sv_stretch_var,
                         ["Automatique (Multicam)", "GHS manuel"], width=220,
                         command=lambda *_: self._sync_states())
        sv_ghs = ctk.CTkFrame(sv, fg_color="transparent")
        sv_ghs.pack(fill="x", padx=(28, 0))
        self._sv_ghs_SP = ctk.DoubleVar(value=0.0)
        self._sv_ghs_D  = ctk.DoubleVar(value=100.0)
        self._sv_ghs_b  = ctk.DoubleVar(value=0.0)
        self._sv_ghs_LP = ctk.DoubleVar(value=0.0)
        self._sv_ghs_HP = ctk.DoubleVar(value=1.0)
        self._slider_row(sv_ghs, "SP — Symmetry Point",
                         self._sv_ghs_SP, 0.0, 0.05, 0.0001, decimals=4)
        self._slider_row(sv_ghs, "D — Intensité",
                         self._sv_ghs_D, 0.0, 500.0, 1.0, integer=True)
        self._slider_row(sv_ghs, "b — Compression hautes lumières",
                         self._sv_ghs_b, 0.0, 10.0, 0.1)
        self._slider_row(sv_ghs, "LP — Protection des ombres",
                         self._sv_ghs_LP, 0.0, 0.05, 0.0001, decimals=4)
        self._slider_row(sv_ghs, "HP — Protection hautes lumières",
                         self._sv_ghs_HP, 0.50, 1.00, 0.01)
        self._hint(sv_ghs, "Courbe GHS entre les points noir et blanc mesurés sur le stack. "
                           "Échelle linéaire : le fond n'est qu'à 0,1–3 % du blanc, d'où SP au "
                           "1/10000 et D jusqu'à 500 — placer SP sous le marqueur « fond » de "
                           "l'histogramme de l'aperçu. SP = 0, b = 0 et D = β reproduisent "
                           "l'étirement automatique (bouton « Partir de l'auto »). Courbe fixe : "
                           "le fond garde la même luminosité pendant toute la vidéo.")
        self._deps.append((sv_ghs, lambda: self._sv_stretch_var.get() == "GHS manuel"))

        crop_sub = ctk.CTkFrame(sv, fg_color="transparent")
        crop_sub.pack(fill="x")
        self._sv_crop = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(crop_sub, text="Recadrer sur la zone couverte par toutes les images",
                        variable=self._sv_crop, checkbox_width=20,
                        checkbox_height=20).pack(anchor="w", pady=3)
        self._hint(crop_sub, "Ciel profond (sans paysage fixe) : la dérive de la monture laisse des "
                             "bords vus par une partie des images seulement, plus bruités ; ils "
                             "sont retirés de la vidéo et de l'image finale.")
        self._deps.append((crop_sub, lambda: self._current_mode() == "stackvideo"
                           and not self._align_use_ground.get()))

        self._subhead(sv, "Rendu")
        self._sv_bg_extract = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(sv, text="Extraire le gradient de fond (pollution lumineuse, vignetage)",
                        variable=self._sv_bg_extract, checkbox_width=20,
                        checkbox_height=20).pack(anchor="w", pady=3)
        self._hint(sv, "Modèle de ciel lisse ajusté hors de l'objet puis soustrait : permet "
                       "d'étirer fort pour faire sortir les extensions faibles. Pour le ciel "
                       "profond ; à éviter en allsky (l'horizon n'est pas un gradient).")
        self._sv_hdr = ctk.DoubleVar(value=4.5)
        self._slider_row(sv, "Compression HDR des zones brillantes", self._sv_hdr, 0.0, 10.0, 0.5,
                         decimals=1, tip="Baisse la luminosité à grande échelle du cœur des "
                                         "galaxies en gardant ses détails fins : on peut alors "
                                         "étirer fort pour la périphérie. 3–5 = point de départ.")
        self._sv_chroma_nr = ctk.DoubleVar(value=1.5)
        self._slider_row(sv, "Réduction du bruit de couleur (px)", self._sv_chroma_nr,
                         0.0, 6.0, 0.5, decimals=1)
        self._sv_denoise = ctk.DoubleVar(value=0.6)
        self._slider_row(sv, "Débruitage du fond (ondelettes)", self._sv_denoise, 0.0, 1.0, 0.05,
                         tip="Nettoie le grain du fond de ciel sur les données linéaires ; "
                             "s'arrête dès qu'un signal (galaxie, nébuleuse, étoile) apparaît. "
                             "0 = désactivé.")
        self._sv_detail = ctk.DoubleVar(value=0.5)
        self._slider_row(sv, "Finesse des détails (ondelettes)", self._sv_detail, 0.0, 1.0, 0.05,
                         tip="Renforce textures et structures de l'objet (bandes de poussière, "
                             "bras) là où le signal domine le bruit, étoiles protégées. "
                             "0 = désactivé.")
        self._sv_converge = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(sv, text="Cœurs d'étoiles blancs (convergence des hautes lumières)",
                        variable=self._sv_converge, checkbox_width=20,
                        checkbox_height=20).pack(anchor="w", pady=3)
        self._sv_stars = ctk.DoubleVar(value=0.75)
        self._slider_row(sv, "Réduction des étoiles", self._sv_stars, 0.0, 1.0, 0.05,
                         tip="Atténue et désature les étoiles (et le halo bleu des plus "
                             "brillantes) pour mettre la galaxie ou la nébuleuse en valeur. "
                             "Ciel profond ; 0 = désactivé.")
        self._sv_target_auto = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(sv, text="Fond de ciel automatique (10 % → 18 % quand le bruit baisse)",
                        variable=self._sv_target_auto, command=self._sync_states,
                        checkbox_width=20, checkbox_height=20).pack(anchor="w", pady=3)
        target_sub = ctk.CTkFrame(sv, fg_color="transparent")
        target_sub.pack(fill="x", padx=(28, 0))
        self._sv_target = ctk.DoubleVar(value=0.14)
        self._slider_row(target_sub, "Niveau du fond", self._sv_target, 0.03, 0.40, 0.01)
        self._deps.append((target_sub, lambda: not self._sv_target_auto.get()))

        self._sv_lce = ctk.DoubleVar(value=0.45)
        self._slider_row(sv, "Contraste local", self._sv_lce, 0.0, 1.5, 0.05,
                         tip="0 = désactivé.")
        self._sv_saturation = ctk.DoubleVar(value=1.15)
        self._slider_row(sv, "Saturation", self._sv_saturation, 0.0, 3.0, 0.05)

        self._subhead(sv, "Empilement")
        self._sv_kappa = ctk.DoubleVar(value=2.5)
        self._slider_row(sv, "Rejet σ (κ)", self._sv_kappa, 0.0, 6.0, 0.25,
                         tip="0 = désactivé.")
        self._hint(sv, "Rejet σ au fil de l'eau (actif après 10 images) : une valeur à plus de "
                       "κ·σ au-dessus de la moyenne (satellite, avion, rayon cosmique) n'est pas "
                       "empilée. Les réglages « Image & Couleur » ne s'appliquent pas à cette "
                       "vidéo.")

        self._sv_remove_green = ctk.BooleanVar(value=True)
        self._sv_linearize    = ctk.BooleanVar(value=True)
        self._sv_hot_pixels   = ctk.BooleanVar(value=True)
        self._sv_bg_norm      = ctk.BooleanVar(value=True)
        self._sv_weighting    = ctk.BooleanVar(value=True)
        self._sv_counter      = ctk.BooleanVar(value=True)
        grid = ctk.CTkFrame(sv, fg_color="transparent")
        grid.pack(fill="x", pady=(4, 0))
        grid.grid_columnconfigure((0, 1), weight=1, uniform="c")
        for i, (text, var) in enumerate((
                ("Corriger les pixels chauds", self._sv_hot_pixels),
                ("Linéariser les JPEG/PNG (sRGB → linéaire)", self._sv_linearize),
                ("Normaliser le fond sur la référence", self._sv_bg_norm),
                ("Pondérer par le bruit (σ_réf / σ)²", self._sv_weighting),
                ("Retrait du vert (SCNR)", self._sv_remove_green),
                ("Afficher le compteur d'images", self._sv_counter))):
            ctk.CTkCheckBox(grid, text=text, variable=var, checkbox_width=20,
                            checkbox_height=20).grid(row=i // 2, column=i % 2,
                                                     sticky="w", pady=3)

        self._hint(tab, "ℹ  Empilement aligné : détecte les étoiles, aligne le ciel par "
                        "rotation/translation (RANSAC) sur l'image de référence, moyenne le ciel "
                        "aligné et le sol figé, puis fusionne avec un dégradé à la frontière du "
                        "masque. Indépendant des autres onglets.", padx=6)

    # ── Mode ──────────────────────────────────────────────────────────────────

    def _current_mode(self) -> str:
        # Same precedence the pipelines dispatch with
        if self._use_star.get():
            return "star"
        if self._use_sat_enhanced.get():
            return "sat"
        if self._use_align_stack.get():
            return "stackvideo" if self._align_is_video() else "align"
        return "timelapse"

    def _on_mode_selected(self, label: str):
        self._set_mode(_MODE_BY_LABEL[label])

    def _set_mode(self, mode: str, show_tab: bool = True):
        self._use_star.set(mode == "star")
        self._use_sat_enhanced.set(mode == "sat")
        self._use_align_stack.set(mode in ("align", "stackvideo"))
        if mode in ("align", "stackvideo"):
            self._align_out_var.set("Vidéo de progression du stack (.mp4)"
                                    if mode == "stackvideo" else "Image finale (.png)")
        self._mode_seg.set(_MODES[mode])
        if show_tab:
            tab = {"timelapse": "Image & Couleur", "star": "Filé d'étoiles",
                   "sat": "Satellites", "align": "Stack & Align",
                   "stackvideo": "Stack & Align"}[mode]
            self._show_tab(tab)
        self._sync_states()
        self._update_mode_ui()

    def _show_tab(self, name: str):
        self._tabview.set(name)
        # CTkTabview.set() hides the other tabs 100 ms later, so two quick
        # switches would hide the one finally shown: re-select it afterwards.
        self.after(150, lambda: self._tabview.set(self._tabview.get()))

    def _output_names(self) -> list:
        """Files the current mode will write (base name from the entry)."""
        name = self._out_entry.get().strip() or "allsky_timelapse.mp4"
        base = os.path.splitext(name)[0] if name.lower().endswith(".mp4") else name
        mode = self._current_mode()
        if mode == "star" and "png" in self._star_mode_var.get().lower():
            return [base + "_startrail.png"]
        if mode == "align":
            return [base + "_stackalign.png"]
        if mode == "stackvideo":
            return [base + "_stackvideo.mp4", base + "_stackvideo_final.png"]
        return [base + ".mp4"]

    def _update_mode_ui(self, *_):
        mode = self._current_mode()
        label = _MODES[mode]
        for banner, modes in self._tab_banners:
            if mode in modes:
                banner.configure(text=f"  ●  Utilisé par le mode « {label} »",
                                 fg_color=_C["ok_bg"], text_color=_C["ok"])
            else:
                banner.configure(text=f"  ○  Sans effet sur le mode « {label} »",
                                 fg_color=_C["surface2"], text_color=_C["muted"])

        is_png = self._output_names()[0].endswith(".png")
        run_txt = {"timelapse": "Générer le timelapse",
                   "star": "Générer le filé d'étoiles",
                   "sat": "Générer la vidéo satellites",
                   "align": "Générer l'image empilée",
                   "stackvideo": "Générer la vidéo de stack"}[mode]
        if not self._processing:
            self._btn_run.configure(text="▶  " + run_txt)
        outs = "  +  ".join(self._output_names())
        extra = "" if is_png else f"  ·  {self._fps_var.get()} ips"
        self._lbl_out_preview.configure(text=f"→  {outs}{extra}")
        self._preview_tip.text = (
            "Aperçu de la vidéo de stack : brute | 1 image | K images (Ctrl+P)"
            if mode == "stackvideo" else
            "Aperçu en direct : Original | Fond de ciel | Filtre satellites, mis à jour "
            "à chaque réglage (Ctrl+P)")

    def _align_is_video(self) -> bool:
        return "mp4" in self._align_out_var.get().lower()

    def _toggle_align_stack(self):
        """Kept for callers of the previous UI: re-sync the mode display."""
        self._mode_seg.set(_MODES[self._current_mode()])
        self._sync_states()
        self._update_mode_ui()

    def _pick_align_ref(self):
        path = filedialog.askopenfilename(
            title="Image de référence pour l'empilement aligné",
            initialdir=self._src_dir or None,
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.fit *.fits *.JPG *.JPEG *.PNG *.FIT *.FITS"),
                ("JPEG",   "*.jpg *.jpeg"),
                ("PNG",    "*.png"),
                ("FITS",   "*.fit *.fits"),
            ])
        if not path:
            return
        self._align_ref_path = path
        self._lbl_align_ref.configure(text=os.path.basename(path), text_color=_C["text"])
        self._notify_sv_preview(stack=True)

    def _pick_final_image(self):
        path = filedialog.askopenfilename(
            title="Image finale de la vidéo de stack",
            initialdir=self._src_dir or None,
            filetypes=[("Images", "*.png *.tif *.tiff *.jpg *.jpeg *.PNG *.TIF *.TIFF *.JPG"),
                       ("Tous les fichiers", "*")])
        if path:
            self._sv_final_image.set(path)

    def _clear_align_ref(self, notify: bool = True):
        self._align_ref_path = ""
        self._lbl_align_ref.configure(text="Aucune — première image du dossier",
                                      text_color=_C["muted"])
        if notify:
            self._notify_sv_preview(stack=True)

    # ── Preview ───────────────────────────────────────────────────────────────

    def _open_mode_preview(self):
        if self._current_mode() == "stackvideo":
            self._open_sv_preview()
        else:
            self._open_preview()

    def _open_preview(self):
        if self._preview_win is not None and self._preview_win.winfo_exists():
            self._preview_win.lift()
            self._preview_win.focus_force()
            return
        self._preview_win = PreviewWindow(self, self._get_preview_params)

    def _get_preview_params(self) -> dict:
        params = self._collect_params()
        params["src_dir"] = self._src_dir
        params["fps"] = self._fps_var.get()
        return params

    def _render_dict(self) -> dict:
        return dict(
            stretch    = _STRETCHES.get(self._r_stretch.get(), "auto"),
            target     = self._r_target.get(),
            linearize  = self._r_linearize.get(),
            ghs        = dict(SP=self._r_ghs_SP.get(), D=self._r_ghs_D.get(),
                              b=self._r_ghs_b.get(), LP=self._r_ghs_LP.get(),
                              HP=self._r_ghs_HP.get()),
            auto_wb    = self._r_auto_wb.get(),
            rgb_r      = self._r_rgb_r.get(),
            rgb_g      = self._r_rgb_g.get(),
            rgb_b      = self._r_rgb_b.get(),
            saturation = self._r_saturation.get(),
            chroma_nr  = self._r_chroma_nr.get(),
            rm_green   = self._r_rm_green.get(),
            lce        = self._r_lce.get(),
            hdr        = self._r_hdr.get(),
            denoise    = self._r_denoise.get(),
            detail     = self._r_detail.get(),
            converge   = self._r_converge.get(),
            contrast   = self._r_contrast.get(),
            brightness = self._r_brightness.get(),
        )

    def _ghs_from_auto(self, beta: float):
        """GHS curve identical to the current auto stretch: SP = 0, b = 0, D = β."""
        self._r_ghs_SP.set(0.0)
        self._r_ghs_D.set(int(round(min(500.0, max(0.0, beta)))))
        self._r_ghs_b.set(0.0)
        self._r_ghs_LP.set(0.0)
        self._r_ghs_HP.set(1.0)
        self._r_stretch.set("GHS manuel")
        self._sync_states()

    def _open_sv_preview(self):
        win = self._sv_preview_win
        if win is not None and win.winfo_exists():
            win.lift()
            win.focus_force()
            return
        if not self._src_dir:
            messagebox.showwarning("Dossier manquant",
                                   "Veuillez d'abord sélectionner un répertoire source.")
            return
        # The preview is about the stack video: switch that mode on, so
        # « Générer » produces what is previewed.
        if self._current_mode() != "stackvideo":
            self._set_mode("stackvideo")
        try:
            self._sv_preview_win = StackVideoPreview(self, self._get_preview_params)
        except Exception as exc:
            messagebox.showerror("Aperçu impossible",
                                 f"{exc}\n\n{traceback.format_exc()}")

    def _sv_ghs_from_auto(self, beta: float):
        """GHS curve identical to the current auto stretch: SP = 0, b = 0, D = β."""
        self._sv_ghs_SP.set(0.0)
        self._sv_ghs_D.set(int(round(min(500.0, max(0.0, beta)))))
        self._sv_ghs_b.set(0.0)
        self._sv_ghs_LP.set(0.0)
        self._sv_ghs_HP.set(1.0)
        self._sv_stretch_var.set("GHS manuel")
        self._sync_states()
        self._update_mode_ui()

    def _notify_sv_preview(self, stack: bool):
        win = self._sv_preview_win
        if win is not None and win.winfo_exists():
            (win.refresh_stack if stack else win.refresh_render)()

    def _notify_preview(self, *_):
        if self._preview_win is not None and self._preview_win.winfo_exists():
            self._preview_win.refresh()

    # ── Source folder ─────────────────────────────────────────────────────────

    def _browse_src(self):
        d = filedialog.askdirectory(title="Sélectionner le répertoire d'images AllSky",
                                    initialdir=self._src_dir or None)
        if d:
            self._set_src_dir(d)

    def _set_src_dir(self, d: str, notify: bool = True):
        self._src_dir = d
        paths = _list_images(d)
        n = self._n_images = len(paths)
        self._lbl_dir.configure(text=os.path.basename(d.rstrip("/")) or d,
                                text_color=_C["text"])
        self._lbl_dir_tip.text = d
        if n:
            kinds = sorted({os.path.splitext(p)[1].lower().lstrip(".") for p in paths})
            self._lbl_count.configure(
                text=f"{n} image{'s' if n != 1 else ''}  ·  {', '.join(kinds)}",
                text_color=_C["muted"])
        else:
            self._lbl_count.configure(text="aucune image compatible",
                                      text_color=_C["warn"])
        if notify:
            self._notify_sv_preview(stack=True)

    def _open_output_dir(self):
        d = os.path.dirname(self._last_output) if self._last_output else self._src_dir
        if not d or not os.path.isdir(d):
            return
        try:
            import subprocess
            subprocess.Popen(["xdg-open", d], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        except OSError as exc:
            messagebox.showerror("Ouverture impossible", str(exc))

    # ── Keyboard shortcuts ────────────────────────────────────────────────────

    def _bind_shortcuts(self):
        self.bind("<Control-o>", lambda _: self._browse_src())
        self.bind("<Control-Return>", lambda _: self._start_processing())
        self.bind("<Control-KP_Enter>", lambda _: self._start_processing())
        self.bind("<Control-p>", lambda _: self._open_mode_preview())
        self.bind("<Escape>", lambda _: self._request_cancel() if self._processing else None)
        for i, mode in enumerate(_MODES, start=1):
            self.bind(f"<Alt-Key-{i}>", lambda _, m=mode: None if self._processing
                      else self._set_mode(m))

    # ── Start processing ──────────────────────────────────────────────────────

    def _collect_params(self) -> dict:
        """
        All UI parameters except src_dir/out_path/fps — shared by the actual
        processing pipelines (_start_processing) and the live preview windows,
        so the preview always reflects exactly what a real run would produce.
        """
        use_sat_enhanced = self._use_sat_enhanced.get()
        star_mode = ("final"
                     if "png" in self._star_mode_var.get().lower()
                     else "progressive")

        bayer_code = None
        if self._fits_bayer.get():
            bayer_code = _BAYER_MAP.get(self._fits_pattern_var.get())

        max_w = self._video_max_width.get()
        max_w = 0 if max_w == "Native" else int(max_w)
        return dict(
            render     = self._render_dict(),
            hot_pixels = self._hot_pixels.get(),
            video_codec = _CODECS.get(self._video_codec.get(), "h264"),
            video_crf  = self._video_crf.get(),
            video_max_width = max_w,
            orient     = _ORIENTS.get(self._orient_var.get(), "none"),
            bayer_code = bayer_code,
            use_star   = self._use_star.get(),
            use_sat_enhanced = use_sat_enhanced,
            # Timelapse-only
            use_stack  = self._use_stack.get(),
            stack_n    = self._stack_n.get(),
            use_ema    = self._use_ema.get(),
            alpha_ema  = self._alpha_var.get(),
            sat_boost        = self._sat_boost_var.get() if self._use_sat_boost.get() else 1.0,
            sat_thresh       = float(self._sat_thresh_var.get()),
            # Star trail-only
            star_mode  = star_mode,
            star_decay = self._star_decay.get(),
            star_boost  = self._star_boost.get(),
            star_thresh = float(self._star_thresh.get()),
            # Satellite enhancement
            sat_win_det    = self._sat_win_det.get(),
            sat_thresh2    = float(self._sat_thresh2.get()),
            sat_hough_thresh  = self._sat_hough_thresh.get(),
            sat_hough_min_len = self._sat_hough_min_len.get(),
            sat_hough_max_gap = self._sat_hough_max_gap.get(),
            sat_hough_tunnel  = self._sat_hough_tunnel.get(),
            sat_decay      = self._sat_decay.get(),
            sat_win_bg     = self._sat_win_bg.get(),
            sat_bg_src     = ("mean"    if "EMA"      in self._sat_bg_src_var.get() else
                              "rolling" if "Moyenne"  in self._sat_bg_src_var.get() else
                              "current"),
            sat_beta       = self._sat_beta.get(),
            sat_color      = ("white" if self._sat_color_var.get() == "Blanc"
                              else "tinted"),
            sat_stretch_SP = self._sat_stretch_SP.get(),
            sat_stretch_D  = self._sat_stretch_D.get(),
            sat_use_mask   = self._sat_use_mask.get(),
            sat_mask_radius = self._sat_mask_radius.get(),
            # Stack & Align
            use_align_stack   = self._use_align_stack.get(),
            align_n           = self._align_n.get(),
            align_use_ground  = self._align_use_ground.get(),
            align_mask_radius = self._align_mask_radius.get(),
            align_ground_cutoff = self._align_ground_cutoff.get(),
            align_k_sigma     = self._align_k_sigma.get(),
            align_ref_path    = self._align_ref_path,
            align_video       = self._align_is_video(),
            # Stack video (Multicam Live Stack pipeline)
            sv_duration       = self._sv_duration.get(),
            sv_hold           = self._sv_hold.get(),
            sv_hold_end       = self._sv_hold_end.get(),
            sv_progression    = ("log" if self._sv_progression_var.get() == "Logarithmique"
                                 else "linear"),
            sv_target         = None if self._sv_target_auto.get() else self._sv_target.get(),
            sv_local_contrast = self._sv_lce.get(),
            sv_saturation     = self._sv_saturation.get(),
            sv_kappa          = self._sv_kappa.get(),
            sv_remove_green   = self._sv_remove_green.get(),
            sv_linearize      = self._sv_linearize.get(),
            sv_hot_pixels     = self._sv_hot_pixels.get(),
            sv_bg_norm        = self._sv_bg_norm.get(),
            sv_weighting      = self._sv_weighting.get(),
            sv_counter        = self._sv_counter.get(),
            sv_max_width      = max_w,
            sv_stretch        = ("ghs" if self._sv_stretch_var.get() == "GHS manuel"
                                 else "auto"),
            sv_bg_extract     = self._sv_bg_extract.get(),
            sv_hdr            = self._sv_hdr.get(),
            sv_chroma_nr      = self._sv_chroma_nr.get(),
            sv_stars          = self._sv_stars.get(),
            sv_crop           = self._sv_crop.get(),
            sv_denoise        = self._sv_denoise.get(),
            sv_detail         = self._sv_detail.get(),
            sv_converge       = self._sv_converge.get(),
            sv_save_fits      = self._sv_save_fits.get(),
            sv_final_image    = self._sv_final_image.get(),
            sv_ghs            = dict(SP=self._sv_ghs_SP.get(), D=self._sv_ghs_D.get(),
                                     b=self._sv_ghs_b.get(), LP=self._sv_ghs_LP.get(),
                                     HP=self._sv_ghs_HP.get()),
        )

    def _start_processing(self):
        if self._processing:
            return

        if not self._src_dir:
            messagebox.showwarning("Dossier manquant",
                                   "Veuillez d'abord sélectionner un répertoire source.")
            return
        if self._n_images == 0:
            messagebox.showwarning("Aucune image",
                                   "Le dossier source ne contient aucune image "
                                   "(.jpg / .png / .fit / .fits).")
            return

        out_name = self._out_entry.get().strip() or "allsky_timelapse.mp4"
        if not out_name.lower().endswith(".mp4"):
            out_name += ".mp4"
        out_path = os.path.join(self._src_dir, out_name)

        existing = [n for n in self._output_names()
                    if os.path.exists(os.path.join(self._src_dir, n))]
        if existing and not messagebox.askyesno(
                "Fichier existant",
                "Ces fichiers existent déjà et seront remplacés :\n\n"
                + "\n".join(existing) + "\n\nContinuer ?"):
            return

        params = self._collect_params()
        params["src_dir"]  = self._src_dir
        params["out_path"] = out_path
        params["fps"]      = self._fps_var.get()

        mode = self._current_mode()
        status = {"timelapse": "Traitement du timelapse…",
                  "star": "Calcul du filé d'étoiles…",
                  "sat": "Renforcement des traînées satellites…",
                  "align": "Empilement aligné (détection des étoiles + RANSAC)…",
                  "stackvideo": "Vidéo de progression du stack…"}[mode]
        target_fn = {"timelapse": process_video,
                     "star": process_star_trail,
                     "sat": process_satellites,
                     "align": process_stack_align,
                     "stackvideo": process_stack_video}[mode]

        self._processing = True
        self._cancel.clear()
        self._run_t0 = time.monotonic()
        self._last_progress_ui = 0.0
        self._btn_run.configure(state="disabled", text=status)
        self._btn_cancel.configure(state="normal", text="Annuler")
        self._btn_cancel.pack(side="right", before=self._btn_run)
        self._mode_seg.configure(state="disabled")
        self._progress_bar.configure(progress_color=_C["accent"])
        self._progress_bar.set(0.0)
        self._lbl_progress.configure(text="Chargement des premières images…", text_color=_C["text"])
        self._lbl_eta.configure(text="")

        threading.Thread(
            target=target_fn,
            args=(params, self._cb_progress, self._cb_done, self._cb_error),
            daemon=True,
        ).start()

    def _request_cancel(self):
        if self._processing:
            self._cancel.set()
            self._btn_cancel.configure(state="disabled", text="Arrêt…")
            self._lbl_progress.configure(text="Annulation en cours…")

    def _finish_run(self):
        self._processing = False
        self._btn_cancel.pack_forget()
        self._mode_seg.configure(state="normal")
        self._btn_run.configure(state="normal")
        self._update_mode_ui()

    # ── Thread callbacks (always dispatched via .after() to the GUI thread) ───

    def _cb_progress(self, done: int, total: int):
        # Runs on the worker thread: raising here unwinds the pipeline.
        if self._cancel.is_set():
            raise _Cancelled()
        now = time.monotonic()
        if now - self._last_progress_ui < 0.15 and done < total:
            return
        self._last_progress_ui = now
        frac = done / total if total else 0.0
        elapsed = now - self._run_t0
        eta = ""
        if 0.02 < frac < 1.0 and elapsed > 3.0:
            eta = f"  ·  reste ~{_fmt_duration(elapsed * (1.0 - frac) / frac)}"
        text = f"{int(frac * 100)} %  —  {done} / {total}"
        timing = f"{_fmt_duration(elapsed)} écoulées{eta}"

        def ui():
            if not self._processing:
                return
            self._progress_bar.set(frac)
            if not self._cancel.is_set():
                self._lbl_progress.configure(text=text)
            self._lbl_eta.configure(text=timing)
        self.after(0, ui)

    def _cb_done(self, out_path: str, note: str = ""):
        elapsed = time.monotonic() - self._run_t0

        def ui():
            self._finish_run()
            self._last_output = out_path
            self._progress_bar.configure(progress_color=_C["ok"])
            self._progress_bar.set(1.0)
            self._lbl_progress.configure(text=f"✓  Terminé : {os.path.basename(out_path)}",
                                         text_color=_C["ok"])
            self._lbl_eta.configure(text=f"en {_fmt_duration(elapsed)}")
            self.bell()
            msg = f"Traitement terminé en {_fmt_duration(elapsed)} :\n\n{out_path}"
            if note:
                msg += f"\n\n{note}"
            messagebox.showinfo("Traitement terminé", msg)
        self.after(0, ui)

    def _cb_error(self, msg: str):
        cancelled = self._cancel.is_set()

        def ui():
            self._finish_run()
            self._progress_bar.configure(progress_color=_C["danger"])
            if cancelled:
                self._lbl_progress.configure(
                    text="Annulé — le fichier de sortie est incomplet.",
                    text_color=_C["warn"])
                return
            self._lbl_progress.configure(text="✕  Échec du traitement",
                                         text_color=_C["danger"])
            messagebox.showerror("Erreur de traitement", msg)
        self.after(0, ui)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Enable GPU acceleration via OpenCL (AMD RX 570 / any OpenCL device).
    # cv2.UMat operations in _detect_E_with_load will use the GPU automatically.
    if cv2.ocl.haveOpenCL():
        cv2.ocl.setUseOpenCL(True)
        dev = cv2.ocl.Device.getDefault()
        print(f"[GPU] OpenCL activé : {dev.name()} "
              f"({dev.maxComputeUnits()} unités, "
              f"{dev.globalMemSize() // 1024 // 1024} Mo)")
    else:
        print("[GPU] OpenCL non disponible — traitement CPU uniquement")

    app = AllSkyApp()
    app.mainloop()
