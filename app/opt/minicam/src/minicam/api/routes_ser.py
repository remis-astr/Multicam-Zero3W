"""Enregistrement SER sur la carte (repris de Multicam A7S).

Chaque image produite par la caméra (fonction de rappel du contrôleur, aucune
image ratée) est recadrée au ROI centré, convertie en 8 bits (octet de poids
fort) ou en 16 bits (12 bits utiles, alignés en haut, comme le flux /ws/raw et
le lecteur ser_file_source.js), puis rangée dans un tampon circulaire en RAM.
Un thread d'écriture vide ce tampon vers la SD (~60 Mo/s mesurés).

Quand l'image arrive plus vite que la SD ne l'écrit, le tampon se remplit ;
plein, les images suivantes sont perdues (compteur `dropped`) jusqu'à ce qu'il
se libère : l'enregistrement continue au débit de la SD, les horodatages du
fichier gardent la trace des trous. La taille du tampon dépend de la RAM
libre au démarrage (MemAvailable moins une réserve pour le système).

Format SER v3 (LUCAM-RECORDER) : en-tête de 178 octets, images, puis un
horodatage UTC par image (int64, pas de 100 ns depuis l'an 1). Champ
LittleEndian à 0, comme FireCapture/SharpCap : données en petit-boutiste.
"""
from __future__ import annotations

import datetime
import logging
import os
import shutil
import struct
import threading
import time
from collections import deque
from typing import Any

import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from minicam.api.routes_capture import PHOTOS_DIR
from minicam.api.routes_raw_stream import _center_box

log = logging.getLogger(__name__)
router = APIRouter()

_HEADER_SIZE = 178
_COLOR_ID = {"RGGB": 8, "GRBG": 9, "GBRG": 10, "BGGR": 11}
_RAM_RESERVE = 500 << 20     # laissés au système et au service (2 Go sur la Zero 3W)
_RAM_MAX = 3 << 30
_DISK_MARGIN = 500 << 20     # jamais remplir la SD complètement
_SYNC_BYTES = 64 << 20       # fdatasync + abandon du cache de page
_TICKS_1970 = 621355968000000000   # pas de 100 ns de l'an 1 à 1970
# Débit d'écriture supposé tant qu'aucun enregistrement ne l'a mesuré
# (SanDisk 117 Go de la carte : 71-72 Mo/s tampon saturé, NOTES.md du 17/10).
_sd_rate = 70e6


def _ticks(unix_s: float) -> int:
    return int(_TICKS_1970 + unix_s * 1e7)


def _mem_available() -> int:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    return 0


def _geometry(camera, bits: int, roi: tuple[int, int] | None) -> dict[str, Any]:
    """Boîte du ROI dans l'image capturée (pleine largeur du capteur) et
    taille d'une image SER."""
    mode = camera.current_mode
    dw, dh = mode.delivered_size
    x0, y0, w, h = _center_box(dw, dh, roi)
    x0 += camera.width_crop_x0()    # modes à crop_width : RAW non recadré
    itemsize = 1 if bits == 8 else 2
    return {"mode": mode, "box": (x0, y0, w, h), "w": w, "h": h,
            "frame_bytes": w * h * itemsize, "dtype": np.uint8 if bits == 8 else np.uint16}


def _ram_slots(frame_bytes: int) -> int:
    return int(max(0, min(_RAM_MAX, _mem_available() - _RAM_RESERVE)) // frame_bytes)


class SerRecorder:
    def __init__(self, camera, bits: int, roi: tuple[int, int] | None,
                 max_frames: int, max_seconds: float) -> None:
        self.camera = camera
        self.bits = bits
        g = _geometry(camera, bits, roi)
        self.mode, self.box = g["mode"], g["box"]
        self.w, self.h, self.frame_bytes = g["w"], g["h"], g["frame_bytes"]
        self.raw_bits = camera.raw_bits
        free = shutil.disk_usage(PHOTOS_DIR).free - _DISK_MARGIN
        disk_frames = max(0, free // (self.frame_bytes + 8))
        self.max_frames = int(min(max_frames or disk_frames, disk_frames))
        self.max_seconds = max_seconds
        if self.max_frames < 1:
            raise RuntimeError("SD pleine")
        nslots = min(_ram_slots(self.frame_bytes), self.max_frames)
        if nslots < 8:
            raise RuntimeError("RAM libre insuffisante pour le tampon")
        # np.empty : pages réservées seulement quand on y écrit
        self.ring = np.empty((nslots, self.h, self.w), dtype=g["dtype"])
        self.free: deque[int] = deque(range(nslots))
        self.ready: deque[tuple[int, int]] = deque()
        self.cond = threading.Condition()
        self.stamps: list[int] = []
        self.captured = self.written = self.dropped = 0
        self.max_used = 0
        self.state = "recording"
        self.stop_reason: str | None = None
        self.error: str | None = None
        self._stopping = False
        self._clock = time.time() - time.monotonic()   # horodatage V4L2 (monotone) -> UTC
        self.t_start = time.monotonic()
        self.t_first: float | None = None
        self.t_last: float | None = None
        self.t_end: float | None = None
        self.write_seconds = 0.0
        stamp = datetime.datetime.now()
        PHOTOS_DIR.mkdir(parents=True, exist_ok=True)
        self.filename = (f"ser_{stamp:%Y%m%d_%H%M%S}_{self.mode.name}_"
                         f"{self.w}x{self.h}_{bits}b.ser")
        self.path = PHOTOS_DIR / self.filename
        self.fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        self.local_ticks = _ticks(stamp.timestamp() + (stamp.astimezone().utcoffset() or datetime.timedelta()).total_seconds())
        self.utc_ticks = _ticks(stamp.timestamp())
        os.write(self.fd, self._header(0))
        self._writer = threading.Thread(target=self._write_loop, name="ser-writer", daemon=True)
        self._writer.start()
        camera.add_frame_callback(self._on_frame)
        log.info("[ser] %s : %dx%d, %d bits, tampon %d images (%.0f Mo), max %d images / %s s",
                 self.filename, self.w, self.h, bits, nslots, nslots * self.frame_bytes / 1e6,
                 self.max_frames, max_seconds or "∞")

    def _header(self, frames: int) -> bytes:
        def text(s: str) -> bytes:
            return s.encode("ascii", "replace")[:40].ljust(40, b"\0")
        return (b"LUCAM-RECORDER"
                + struct.pack("<7i", 0, _COLOR_ID.get(self.camera.bayer_pattern, 0), 0,
                              self.w, self.h, 16 if self.bits == 16 else 8, frames)
                + text("") + text(f"{self.camera.sensor.upper()} Radxa Zero 3W Multicam") + text("")
                + struct.pack("<qq", self.local_ticks, self.utc_ticks))

    # --- thread de capture ------------------------------------------------
    def _on_frame(self, request) -> None:
        if self._stopping:
            return
        if tuple(request.config["raw"]["size"]) != self.mode.size:
            self.request_stop("mode capteur changé")
            return
        with self.cond:
            if not self.free:
                self.dropped += 1
                return
            k = self.free.popleft()
        x0, y0, w, h = self.box
        src = request.array[y0:y0 + h, x0:x0 + w]
        if self.bits == 8:
            np.right_shift(src, self.raw_bits - 8, out=self.ring[k], casting="unsafe")
        else:
            np.left_shift(src, 16 - self.raw_bits, out=self.ring[k])
        ts = request.get_metadata().get("SensorTimestamp", 0) / 1e9
        now = time.monotonic()
        with self.cond:
            self.ready.append((k, _ticks(ts + self._clock)))
            self.captured += 1
            self.max_used = max(self.max_used, len(self.ring) - len(self.free))
            self.cond.notify()
        if self.t_first is None:
            self.t_first = now
        self.t_last = now
        if self.captured >= self.max_frames:
            self.request_stop("nombre d'images atteint")
        elif self.max_seconds and now - self.t_start >= self.max_seconds:
            self.request_stop("durée atteinte")

    def request_stop(self, reason: str) -> None:
        if self._stopping:
            return
        self._stopping = True
        self.stop_reason = reason
        self.camera.remove_frame_callback(self._on_frame)
        with self.cond:
            self.state = "flushing"
            self.cond.notify()
        log.info("[ser] arrêt : %s (%d images, %d perdues)", reason, self.captured, self.dropped)

    # --- thread d'écriture ------------------------------------------------
    def _write_loop(self) -> None:
        global _sd_rate
        unsynced = 0
        synced_to = _HEADER_SIZE
        try:
            while True:
                with self.cond:
                    while not self.ready and not self._stopping:
                        self.cond.wait(1.0)
                    if not self.ready:
                        break
                    k, stamp = self.ready.popleft()
                t = time.monotonic()
                mv = memoryview(self.ring[k]).cast("B")
                while mv:
                    mv = mv[os.write(self.fd, mv):]
                unsynced += self.frame_bytes
                if unsynced >= _SYNC_BYTES:
                    # sans cela le cache de page grossit et concurrence le tampon
                    os.fdatasync(self.fd)
                    os.posix_fadvise(self.fd, synced_to, unsynced, os.POSIX_FADV_DONTNEED)
                    synced_to += unsynced
                    unsynced = 0
                self.write_seconds += time.monotonic() - t
                self.stamps.append(stamp)
                self.written += 1
                with self.cond:
                    self.free.append(k)
            os.write(self.fd, np.asarray(self.stamps, dtype="<i8").tobytes())
            os.pwrite(self.fd, self._header(self.written), 0)
            os.fsync(self.fd)
            # Mesure retenue seulement si la SD a limité (tampon presque plein) :
            # sinon les écritures vont dans le cache de page, bien plus vite.
            if self.max_used > 0.8 * len(self.ring) and self.write_seconds > 5:
                _sd_rate = self.written * self.frame_bytes / self.write_seconds
            self.state = "done"
        except Exception as e:
            log.exception("[ser] écriture en échec")
            self.error = str(e)
            self.state = "error"
            self._stopping = True
            self.camera.remove_frame_callback(self._on_frame)
        finally:
            os.close(self.fd)
            self.ring = None
            self.t_end = time.monotonic()
            log.info("[ser] %s : %d images écrites (%.0f Mo/s), %d perdues", self.filename,
                     self.written, self.written * self.frame_bytes / max(self.write_seconds, 1e-3) / 1e6,
                     self.dropped)

    def status(self) -> dict[str, Any]:
        now = self.t_end or time.monotonic()
        dur = (self.t_last - self.t_first) if self.t_first and self.t_last else 0.0
        slots = len(self.ring) if self.ring is not None else 0
        return {
            "state": self.state, "filename": self.filename, "bits": self.bits,
            "width": self.w, "height": self.h,
            "captured": self.captured, "written": self.written, "dropped": self.dropped,
            "fps": round((self.captured - 1) / dur, 1) if dur > 0 else None,
            "elapsed_s": round(now - self.t_start, 1),
            "buffer_frames": slots,
            "buffer_used": slots - len(self.free) if slots else 0,
            "write_mbps": round(self.written * self.frame_bytes / self.write_seconds / 1e6, 1)
                          if self.write_seconds > 0 else None,
            "size_mb": round((_HEADER_SIZE + self.written * self.frame_bytes) / 1e6, 1),
            "stop_reason": self.stop_reason, "error": self.error,
        }


_rec: SerRecorder | None = None
_lock = threading.Lock()


def _parse(body: dict[str, Any]) -> tuple[int, tuple[int, int] | None]:
    bits = 8 if int(body.get("bits", 16)) == 8 else 16
    rw, rh = body.get("roi_w"), body.get("roi_h")
    roi = (int(rw) & ~1, int(rh) & ~1) if rw and rh and int(rw) > 0 and int(rh) > 0 else None
    return bits, roi


@router.get("/ser/estimate")
async def ser_estimate(request: Request, bits: int = 16, roi_w: int = 0, roi_h: int = 0) -> JSONResponse:
    """Ce que la carte peut enregistrer avec la cadence actuelle (pose comprise)."""
    camera = request.app.state.camera
    bits, roi = _parse({"bits": bits, "roi_w": roi_w, "roi_h": roi_h})
    g = _geometry(camera, bits, roi)
    fi = camera.frame_interval
    fps = 1 / fi if fi else None
    in_rate = fps * g["frame_bytes"] if fps else None
    slots = _ram_slots(g["frame_bytes"])
    if _rec is not None and _rec.state in ("recording", "flushing") and _rec.ring is not None:
        slots = len(_rec.ring)   # RAM déjà prise par l'enregistrement en cours
    free = shutil.disk_usage(PHOTOS_DIR).free - _DISK_MARGIN
    burst = None
    if in_rate and in_rate > _sd_rate:
        burst = slots * g["frame_bytes"] / (in_rate - _sd_rate)
    return JSONResponse({
        "width": g["w"], "height": g["h"], "bits": bits,
        "fps": round(fps, 1) if fps else None,
        "in_mbps": round(in_rate / 1e6, 1) if in_rate else None,
        "sd_mbps": round(_sd_rate / 1e6, 1),
        "sustained_fps": round(min(fps, _sd_rate / g["frame_bytes"]), 1) if fps else None,
        "buffer_frames": slots,
        "burst_s": round(burst, 1) if burst is not None else None,   # None = continu
        "disk_frames": int(max(0, free) // (g["frame_bytes"] + 8)),
    })


@router.post("/ser/start")
async def ser_start(request: Request) -> JSONResponse:
    global _rec
    body = await request.json()
    camera = request.app.state.camera
    with _lock:
        if _rec is not None and _rec.state in ("recording", "flushing"):
            return JSONResponse({"error": "enregistrement déjà en cours"}, status_code=409)
        if camera.status().get("open") is False:
            return JSONResponse({"error": "caméra fermée"}, status_code=409)
        bits, roi = _parse(body)
        try:
            _rec = SerRecorder(camera, bits, roi, int(body.get("max_frames") or 0),
                               float(body.get("max_seconds") or 0))
        except (RuntimeError, OSError) as e:
            return JSONResponse({"error": str(e)}, status_code=507)
    return JSONResponse(_rec.status())


@router.post("/ser/stop")
async def ser_stop() -> JSONResponse:
    if _rec is None:
        return JSONResponse({"state": "idle"})
    _rec.request_stop("arrêt demandé")
    return JSONResponse(_rec.status())


@router.get("/ser/status")
async def ser_status() -> JSONResponse:
    return JSONResponse(_rec.status() if _rec is not None else {"state": "idle"})
