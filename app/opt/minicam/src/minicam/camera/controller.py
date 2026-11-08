"""Caméra de Multicam sur la Radxa Zero 3W : capture V4L2 directe (rkcif).

Même interface publique que la version picamera2 du Raspberry Pi Zero 2 W
(minicam_program) : les routes et les pages ne changent pas. Ce qui change :
  - pas de libcamera ni d'ISP : le RAW est lu sur /dev/video0 (rkcif) en
    uint16 non empaqueté (0..2**bits-1, voir v4l2cam.py) ;
  - le flux couleur "main" de l'ISP est remplacé par un rendu logiciel du RAW
    (_develop : noir, balance des blancs, gamma, contraste, saturation,
    netteté) ;
  - pose et gain sont écrits sur le subdev du capteur en unités du driver
    (lignes, pas de 0,3 dB), la durée d'image (VBLANK) suivant la pose comme
    le faisait FrameDurationLimits ;
  - l'orientation passe par HFLIP/VFLIP du capteur (Transform de libcamera
    sur le Pi), posés avant le démarrage du flux.

Structure (fil de capture, attente des images aux bons réglages) reprise de
Multicam A7S (balance des blancs auto, courbe asinh, coupure des poses longues),
sans ses ajouts propres à l'A7S (HDR, Halide, NPU).
"""
from __future__ import annotations

import ctypes
import logging
import math
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from minicam.camera import sensor_ctrl
from minicam.camera.request import FrameRequest
from minicam.camera.sensors import RawMode, bits_from_format, flipped_bayer, get_sensor_profile
from minicam.camera.v4l2cam import (
    V4L2_CID_ANALOGUE_GAIN,
    V4L2_CID_EXPOSURE,
    V4L2_CID_HBLANK,
    V4L2_CID_HFLIP,
    V4L2_CID_VBLANK,
    V4L2_CID_VFLIP,
    Frame,
    V4L2Camera,
    set_subdev_ctrl,
)
from minicam.config import load_config, read_state, write_state

log = logging.getLogger(__name__)

TONE_CURVES = ("gamma", "asinh")
SKY_LEVEL = 0.10     # courbe asinh : niveau du fond du ciel dans l'image (0..1), par défaut
SKY_LEVEL_RANGE = (0.05, 0.30)   # bornes du réglage « Fond »
SKY_PCT = 20.0       # courbe asinh : percentile de l'image pris pour le fond, par défaut
SKY_PCT_RANGE = (5.0, 50.0)      # bornes du réglage « Noir » (50 = médiane)
SKY_EMA = 0.15       # lissage du fond et du bruit mesurés d'une pose à l'autre


def _asinh_k(ped: float, level: float) -> float:
    """k tel que asinh(k·ped) / asinh(k) = level (fond posé à `level`)."""
    lo, hi = 1e-1, 1e8
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        if np.arcsinh(mid * ped) / np.arcsinh(mid) < level:
            lo = mid
        else:
            hi = mid
    return (lo * hi) ** 0.5


# Fréquence pixel : V4L2_CID_PIXEL_RATE du driver, lue à l'ouverture ; une
# ligne dure (largeur + HBLANK) / fréquence pixel. Valeur de l'imx327 avant.
V4L2_CID_PIXEL_RATE = 0x009F0902
_PIXEL_RATE = 148.5e6
# Pose la plus longue d'une image : VMAX - marge (lignes). IMX290/327 : SHS
# >= 1, 2 lignes ; IMX477 : IMX477_EXPOSURE_OFFSET du driver, 22 lignes ;
# Starvis 2 (IMX585/678/662) : SHR = VMAX - pose, SHR >= 8.
_EXPOSURE_MARGINS = {"imx477": 22, "imx585": 8, "imx678": 8, "imx662": 8}
_EXPOSURE_MARGIN = 2
# Loi du registre de gain analogique. Famille IMX290 et Starvis 2 : pas de
# 0,3 dB. IMX477 : gain = 1024 / (1024 - code), code 0..978 (x22,3).
_GAIN_STEP_DB = 0.3
_GAIN_LAW_1024 = {"imx477"}


def _gain_from_code(sensor: str, code: int) -> float:
    if sensor in _GAIN_LAW_1024:
        return 1024 / (1024 - code)
    return 10 ** (code * _GAIN_STEP_DB / 20)


def _code_from_gain(sensor: str, gain: float) -> int:
    gain = max(1.0, gain)
    if sensor in _GAIN_LAW_1024:
        return round(1024 - 1024 / gain)
    return round(20 * math.log10(gain) / _GAIN_STEP_DB)
# Gain de conversion (FDG_SEL) : contrôle "Gain Register HCG" des drivers
# (registre de gain + bit 8 HCG, écrits dans la même image sous REGHOLD).
# Bascule en HCG à partir d'un gain effectif, gain du registre divisé par le
# rapport HCG/LCG : pas de saut de luminosité. Rapports mesurés sur Multicam
# A7S (propres au capteur, pas à la carte) :
#  - IMX327 (et IMX462, même famille, non mesuré) : x2,535 (26/10/2026),
#    bruit de lecture ~26 % plus bas, bascule dès x3 ; driver imx327-rk ;
#  - IMX585 : x5,85, bascule dès x19 (registre >= 34, minimum du driver en
#    HCG) ; IMX678 : x2,48, dès x8 (idem) ; drivers imx585-rk / imx678-rk.
# Starvis 2 : registre borné à 120 (36 dB, comme l'A7S : x374 en HCG sur
# l'IMX585, x159 sur l'IMX678) ; le driver va à 240 (gain numérique).
V4L2_CID_IMX290_GAIN_CG = 0x00982907
V4L2_CID_MULTICAM_GAIN_CG = 0x00982914
_GAIN_CG_HCG = 0x100
# capteur : (contrôle, rapport HCG/LCG, gain effectif de bascule)
_GAIN_CG = {
    "imx327": (V4L2_CID_IMX290_GAIN_CG, 2.535, 3.0),
    "imx462": (V4L2_CID_IMX290_GAIN_CG, 2.535, 3.0),
    "imx585": (V4L2_CID_MULTICAM_GAIN_CG, 5.85, 19.0),
    "imx678": (V4L2_CID_MULTICAM_GAIN_CG, 2.48, 8.0),
}
_GAIN_REG_CAP = {"imx585": 120, "imx678": 120, "imx662": 120}

# Images à attendre après un changement de pose/gain avant qu'une capture
# reflète les nouveaux réglages (le capteur les prend à la frontière d'image
# suivante, l'image en cours de lecture garde les anciens).
_SETTLE_FRAMES = 2

# Changement de pose ou de gain pendant une pose longue (repris de Multicam
# A7S) : redémarrer le flux coupe la pose en cours et coûte ≈ _RESTART_S + 2
# poses nouvelles (1re image du flux écartée) ; écrire à chaud coûte le reste
# de la pose en cours + 2 poses nouvelles. On redémarre si ce reste dépasse
# _RESTART_S + une pose nouvelle.
_RESTART_S = 1.0

# Rendu demi-résolution de l'aperçu en Halide (native/, compilé sur la carte
# par native/build.sh) : ~10x plus rapide que la version numpy, qui reste le
# repli si la bibliothèque manque.
_DEVELOP_LIB = Path(__file__).resolve().parents[3] / "native" / "libdevelop.so"
_u16p = ctypes.POINTER(ctypes.c_uint16)
_u8p = ctypes.POINTER(ctypes.c_uint8)


def _load_develop() -> Any:
    try:
        lib = ctypes.CDLL(str(_DEVELOP_LIB))
    except OSError:
        log.warning("%s absente : aperçu rendu en numpy (plus lent)", _DEVELOP_LIB)
        return None
    fn = lib.develop_half_run
    fn.argtypes = [_u16p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                   _u8p, _u8p, _u8p, ctypes.c_int, ctypes.c_int, _u8p]
    fn.restype = ctypes.c_int
    return fn


_develop_half_run: Any = None
_develop_loaded = False

# OpenCV nomme ses codes Bayer d'après la 2e ligne du motif (voir
# routes_capture._CV2_BAYER_CODE) ; ici en sortie BGR.
_CV2_BAYER_BGR = {
    "RGGB": cv2.COLOR_BayerBG2BGR,
    "BGGR": cv2.COLOR_BayerRG2BGR,
    "GRBG": cv2.COLOR_BayerGB2BGR,
    "GBRG": cv2.COLOR_BayerGR2BGR,
}


class CameraController:
    def __init__(self) -> None:
        cfg = load_config()
        state = read_state()
        self.sensor: str = cfg["camera"].get("sensor", "imx327")
        try:
            self.profile = get_sensor_profile(self.sensor)
        except ValueError:
            log.error("Capteur inconnu %r en config — repli sur imx327", self.sensor)
            self.sensor = "imx327"
            self.profile = get_sensor_profile(self.sensor)
        # Gain maximal réel : borne du contrôle du driver (relevée à
        # l'ouverture), sous profile.gain_max qui comptait le gain numérique
        # de l'ISP du Pi.
        self._gain_code_max: int | None = None
        self._has_gain_cg = False
        self._gain_cg_id, self._hcg_factor, self._hcg_from = _GAIN_CG.get(
            self.sensor, (V4L2_CID_IMX290_GAIN_CG, 1.0, float("inf")))
        self._has_gain_cg = False
        self.hcg_active = False
        # borné à l'ouverture (gain_max dépend du driver chargé)
        self.gain: float = max(1.0, float(state.get("gain", cfg["camera"]["default_gain"])))
        self.exposure_us: int = int(state.get("exposure_us", cfg["camera"]["default_exposure_ms"] * 1000))
        self.raw_mode: str = state.get("raw_mode", self.profile.raw_modes[0].name)
        if self.raw_mode not in {m.name for m in self.profile.raw_modes}:
            self.raw_mode = self.profile.raw_modes[0].name
        self.wb_red: float = state.get("wb_red", 1.0)
        self.wb_blue: float = state.get("wb_blue", 1.0)
        # Balance des blancs automatique (gray world sur le RAW, _auto_wb) :
        # sans ISP ni matrice couleur, le RAW brut tire franchement vers le vert.
        self.wb_auto: bool = bool(state.get("wb_auto", True))
        # Courbe de la table RAW -> 8 bits : "gamma" (2,2) ou "asinh"
        # (étirement de nuit : noir de chaque canal posé sur le fond du ciel,
        # mesuré à chaque pose et lissé, fond posé à SKY_LEVEL). Repris de
        # Multicam A7S.
        self.tone_curve: str = state.get("tone_curve", "gamma")
        if self.tone_curve not in TONE_CURVES:
            self.tone_curve = "gamma"
        self.sky_level: float = min(SKY_LEVEL_RANGE[1], max(SKY_LEVEL_RANGE[0], float(state.get("sky_level", SKY_LEVEL))))
        self.sky_pct: float = min(SKY_PCT_RANGE[1], max(SKY_PCT_RANGE[0], float(state.get("sky_pct", SKY_PCT))))
        self._sky: "np.ndarray | None" = None
        self._sky_last: "np.ndarray | None" = None
        self._sky_sigma: float | None = None
        self.contrast: float = float(state.get("contrast", 1.0))
        self.sharpness: float = float(state.get("sharpness", 1.0))
        self.saturation: float = float(state.get("saturation", 1.0))
        self.brightness: float = float(state.get("brightness", 0.0))
        self.noise_reduction: int = int(state.get("noise_reduction", 1))
        # Orientation de l'image (HFLIP/VFLIP du capteur) : bit 0 miroir
        # gauche-droite, bit 1 miroir haut-bas, 3 = 180° ; gardée par capteur
        self.orientation: int = int(state.get("orientations", {}).get(self.sensor, 0)) & 3
        # Fenêtre du capteur (profile.zone) : décalage depuis la position
        # centrée du mode, pixels natifs de l'image, déplacé pendant le flux ;
        # taille du mode "zone" (fenêtre libre). zone_available : le driver
        # installé a les contrôles (relevé à l'ouverture).
        self.crop_offset: tuple[int, int] = tuple(state.get("crop_offset", (0, 0)))
        self.zone_size: tuple[int, int] = tuple(state.get("zone_size", (1024, 768)))
        self.zone_available: bool = False
        self._subdev: str | None = None
        self._lock = threading.Lock()
        self._cam: V4L2Camera | None = None
        self._thread: threading.Thread | None = None
        self._running = False
        # Durée d'une ligne du mode ouvert (µs) et bornes de VBLANK
        self._pixel_rate = _PIXEL_RATE
        self._exp_margin = _EXPOSURE_MARGINS.get(self.sensor, _EXPOSURE_MARGIN)
        self._line_us = 2200 / _PIXEL_RATE * 1e6
        self._vblank_range = (0, 0)
        self._vblank = 0
        self._hblank_range = (0, 0)
        self._hblank = 0
        # Dernière image reçue + attente des suivantes (capture_*)
        self._cond = threading.Condition()
        self._frame: Frame | None = None
        # Captures en attente d'une image : le fil de capture ne copie une
        # image que si quelqu'un l'attend ou si une fonction de rappel est
        # inscrite (V4L2Camera.read(copy=)).
        self._waiters = 0
        # Réglages effectivement sur le capteur à partir de l'image _settle_seq
        self._settle_seq = 0
        self._sensor_exp_us = self.exposure_us
        self._sensor_gain = self.gain
        # dernière demande écrite (comparée avant d'écrire : pas de
        # redémarrage du flux pour un réglage inchangé)
        self._req_exp_us = -1
        self._req_gain = -1.0
        self._prev_exp_us = self.exposure_us
        self._prev_gain = self.gain
        # Numéros d'image croissants d'une ouverture à l'autre
        self._seq_base = 0
        self._restarting = False
        # gain changé sans attente (set_gain_live) : images avant _live_seq
        # étiquetées avec _live_prev_gain
        self._live_seq = 0
        self._live_prev_gain = 0.0
        # Appelées par le fil de capture pour chaque image produite — voir
        # add_frame_callback.
        self._frame_callbacks: list = []
        self._luts: tuple | None = None
        # Intervalle mesuré entre images (s), moyenne glissante : la cadence
        # réelle, pose comprise (estimation des durées d'enregistrement SER).
        self.frame_interval: float | None = None

    # --- modes ---------------------------------------------------------------
    def _mode_info(self, mode: RawMode) -> RawMode:
        """Le mode "zone" prend la taille choisie (zone_size) ; sans fenêtre
        horizontale sur le capteur (hw_x faux), la largeur est un recadrage
        logiciel de la lecture pleine largeur."""
        zone = self.profile.zone
        if mode.name != "zone" or zone is None:
            return mode
        if zone.hw_x:
            return replace(mode, size=self.zone_size, analog=self.zone_size)
        w, h = self.zone_size
        return replace(mode, size=(zone.array[0], h), analog=(w, h),
                       crop_width=w if w < zone.array[0] else None)

    @property
    def current_mode(self) -> RawMode:
        return self._mode_info(self.profile.get_raw_mode(self.raw_mode))

    @property
    def raw_modes(self) -> list[RawMode]:
        """Modes proposés : sans les fenêtres que le driver installé n'a pas."""
        return [self._mode_info(m) for m in self.profile.raw_modes
                if not m.zone_driver or self.zone_available]

    def _raw_stream(self) -> tuple[tuple[int, int], str]:
        mode = self.current_mode
        return mode.size, mode.format

    @property
    def raw_bits(self) -> int:
        _, raw_format = self._raw_stream()
        return bits_from_format(raw_format)

    @property
    def raw_size(self) -> tuple[int, int]:
        """Taille RAW livrée (après recadrage logiciel en largeur)."""
        return self.current_mode.delivered_size

    @property
    def gain_max(self) -> float:
        """Gain effectif maximal (équivalent LCG) : borne du registre de gain
        du driver, x2,535 en HCG. Avant la première ouverture : celui du profil."""
        if self._gain_code_max is None:
            return self.profile.gain_max
        g = _gain_from_code(self.sensor, self._gain_code_max)
        return g * self._hcg_factor if self._has_gain_cg else g

    @property
    def bayer_pattern(self) -> str:
        """Vrai ordre Bayer de l'image : celui du mode, tourné par
        l'orientation si le capteur ne décale pas sa lecture."""
        cam = self._cam
        if cam is not None:
            # lu sur le capteur au démarrage du flux (V4L2Camera.start)
            return cam.bayer_actual
        if self.profile.flip_bayer and self.orientation:
            return flipped_bayer(self.current_mode.bayer, self.orientation)
        return self.current_mode.bayer

    def width_crop_x0(self) -> int:
        """Première colonne du recadrage logiciel en largeur (crop_width) :
        centré, décalé de crop_offset[0] pour les capteurs sans fenêtre
        horizontale ; pair (phase Bayer)."""
        mode = self.current_mode
        if mode.crop_width is None:
            return 0
        x0 = (mode.size[0] - mode.crop_width) // 2
        if self.profile.zone and not self.profile.zone.hw_x:
            x0 += self.crop_offset[0]
        return max(0, min(mode.size[0] - mode.crop_width, x0)) & ~1

    def _apply_width_crop(self, raw_arr: np.ndarray) -> np.ndarray:
        mode = self.current_mode
        if mode.crop_width is None:
            return raw_arr
        x0 = self.width_crop_x0()
        return raw_arr[:, x0:x0 + mode.crop_width]

    # --- ouverture / fermeture -----------------------------------------------
    def open(self) -> None:
        with self._lock:
            self._open_locked()

    def _open_locked(self) -> None:
        # taille de la zone libre et position de la fenêtre avant le format
        self._write_zone_ctrls(roi=True)
        if self.current_mode.zone_driver and not self.zone_available:
            log.warning("Driver sans fenêtre déplaçable : mode %s", self.profile.raw_modes[0].name)
            self.raw_mode = self.profile.raw_modes[0].name
        mode = self.current_mode
        cam = V4L2Camera(mode.size[0], mode.size[1], bayer=mode.bayer,
                         sensor_prefix=self.sensor, bits=bits_from_format(mode.format))

        def prepare() -> None:
            # bornes du mode, puis pose et gain dans le driver avant le flux :
            # la première image est déjà prise avec eux
            self._hblank_range = cam.ctrl_range(V4L2_CID_HBLANK)
            self._hblank = cam.get_ctrl(V4L2_CID_HBLANK)
            try:
                self._pixel_rate = float(cam.get_ctrl64(V4L2_CID_PIXEL_RATE)) or _PIXEL_RATE
            except OSError:
                self._pixel_rate = _PIXEL_RATE
            self._line_us = (mode.size[0] + self._hblank) / self._pixel_rate * 1e6
            self._vblank_range = cam.ctrl_range(V4L2_CID_VBLANK)
            self._vblank = cam.get_ctrl(V4L2_CID_VBLANK)
            self._gain_code_max = min(cam.ctrl_range(V4L2_CID_ANALOGUE_GAIN)[1],
                                      _GAIN_REG_CAP.get(self.sensor, 1 << 30))
            self._has_gain_cg = False
            if self.sensor in _GAIN_CG:
                self._gain_cg_id, self._hcg_factor, self._hcg_from = _GAIN_CG[self.sensor]
                try:
                    cam.ctrl_range(self._gain_cg_id)
                    self._has_gain_cg = True
                except OSError:
                    pass
            if not self._has_gain_cg:
                log.warning("Driver sans contrôle LCG/HCG : gain LCG seul")
            self._cam = cam
            self.gain = min(self.gain, self.gain_max)
            self._write_controls(self.exposure_us, self.gain)

        try:
            # retournements : pris par le driver au démarrage du flux seulement
            cam.start({V4L2_CID_HFLIP: self.orientation & 1,
                       V4L2_CID_VFLIP: (self.orientation >> 1) & 1}, prepare=prepare)
        except Exception:
            self._cam = None
            raise
        with self._cond:
            # réglages posés avant le flux ; 1re image écartée (pose incomplète)
            self._prev_exp_us, self._prev_gain = self._sensor_exp_us, self._sensor_gain
            self._settle_seq = self._seq_base + 1
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, name="v4l2-capture", daemon=True)
        self._thread.start()
        log.info("Camera opened mode=%s gain=%.1f exposure_us=%d (ligne %.2f µs, gain max %.1f)",
                 self.raw_mode, self.gain, self.exposure_us, self._line_us, self.gain_max)

    def close(self) -> None:
        with self._lock:
            self._close_locked()
            log.info("Camera closed")

    def _close_locked(self) -> None:
        self._running = False
        self.frame_interval = None
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._cam:
            self._cam.stop()
            self._cam = None
        with self._cond:
            if self._frame is not None:
                self._seq_base = self._frame.sequence + 1
            self._frame = None
            self._cond.notify_all()

    def _reopen_locked(self) -> None:
        was_open = self._cam is not None
        self._close_locked()
        if was_open:
            self._open_locked()
        else:
            self._write_zone_ctrls(roi=True)

    def _capture_loop(self) -> None:
        cam = self._cam
        base = self._seq_base
        while self._running and cam is self._cam:
            try:
                frame = cam.read(0.5, copy=self._waiters > 0 or bool(self._frame_callbacks))
            except OSError:
                log.exception("Lecture V4L2 en échec")
                time.sleep(0.5)
                continue
            if frame is None:
                continue
            frame.sequence += base
            prev = self._frame
            if prev is not None and frame.sequence > prev.sequence:
                dt = (frame.timestamp - prev.timestamp) / (frame.sequence - prev.sequence)
                fi = self.frame_interval
                self.frame_interval = dt if fi is None or abs(dt / fi - 1) > 0.5 else 0.9 * fi + 0.1 * dt
            with self._cond:
                if frame.sequence >= self._settle_seq:
                    frame.exposure_us, frame.gain = self._sensor_exp_us, self._sensor_gain
                else:
                    frame.exposure_us, frame.gain = self._prev_exp_us, self._prev_gain
                if frame.sequence < self._live_seq:
                    frame.gain = self._live_prev_gain
                self._frame = frame
                self._cond.notify_all()
            if self._frame_callbacks and frame.array is not None:
                request = FrameRequest(frame.array, self.current_mode.size, self._metadata(frame))
                for fn in list(self._frame_callbacks):
                    try:
                        fn(request)
                    except Exception:
                        log.exception("Callback d'image en échec")

    def add_frame_callback(self, fn) -> None:
        """`fn(request)` est appelée dans le fil de capture pour chaque image
        produite (présélection Lucky Stack : aucune image ratée). Elle doit
        rendre la main vite. Survit aux réouvertures de la caméra."""
        self._frame_callbacks.append(fn)

    def remove_frame_callback(self, fn) -> None:
        if fn in self._frame_callbacks:
            self._frame_callbacks.remove(fn)

    # --- réglages du capteur ------------------------------------------------
    def _write_controls(self, exposure_us: int, gain: float) -> None:
        """Pose (lignes), durée d'image (VBLANK) et gain (pas de 0,3 dB) sur
        le subdev ; les captures suivantes attendent que l'image les reflète
        (_settle_seq)."""
        cam = self._cam
        if cam is None:
            return
        with self._cond:
            frame = self._frame
            same = (exposure_us, gain) == (self._req_exp_us, self._req_gain)
            # pose en cours : celle de l'image qui suit la dernière reçue
            nxt = self._sensor_exp_us if frame is None or frame.sequence + 1 >= self._settle_seq \
                else self._prev_exp_us
        if not same and frame is not None and self._thread is not None and not self._restarting:
            remaining = frame.timestamp + nxt / 1e6 - time.monotonic()
            if remaining > _RESTART_S + exposure_us / 1e6:
                self._restart_locked(exposure_us, gain)
                return
        self._req_exp_us, self._req_gain = exposure_us, gain
        width, height = self.current_mode.size
        vmin, vmax = self._vblank_range
        # Pose longue : au-delà de VMAX maximal (262143 lignes, 3,9 s en
        # 1080p), la ligne s'allonge (HMAX jusqu'à 65535, écrit pendant le
        # flux) : jusqu'à ~115 s. Ligne minimale du mode sinon.
        hmin, hmax = self._hblank_range
        need = exposure_us * 1e-6 * self._pixel_rate / (vmax + height - self._exp_margin)
        hblank = max(hmin, min(hmax, math.ceil(need) - width))
        if hblank != self._hblank:
            cam.set_ctrl(V4L2_CID_HBLANK, hblank)
            self._hblank = hblank
            self._line_us = (width + hblank) / self._pixel_rate * 1e6
        lines = max(1, round(exposure_us / self._line_us))
        vblank = max(vmin, min(vmax, lines + self._exp_margin - height))
        lines = min(lines, vblank + height - self._exp_margin)
        code, hcg, real_gain = self._gain_code(gain)
        # allonger l'image avant la pose (sa borne suit VBLANK), la raccourcir après
        order = ((V4L2_CID_VBLANK, vblank), (V4L2_CID_EXPOSURE, lines))
        if vblank < self._vblank:
            order = order[::-1]
        for cid, value in order:
            cam.set_ctrl(cid, value)
        self._vblank = vblank
        self._set_gain_ctrl(cam, code, hcg)
        real_exp = int(lines * self._line_us)
        with self._cond:
            last = self._frame.sequence if self._frame else self._seq_base - 1
            self._prev_exp_us, self._prev_gain = self._sensor_exp_us, self._sensor_gain
            self._sensor_exp_us, self._sensor_gain = real_exp, real_gain
            self._settle_seq = last + 1 + _SETTLE_FRAMES

    def _gain_code(self, gain: float) -> tuple[int, bool, float]:
        """Gain effectif -> (registre, HCG, gain effectif obtenu)."""
        hcg = self._has_gain_cg and gain >= self._hcg_from
        reg_gain = gain / self._hcg_factor if hcg else gain
        code = _code_from_gain(self.sensor, reg_gain)
        code = max(0, min(self._gain_code_max or 0, code))
        return code, hcg, _gain_from_code(self.sensor, code) * (self._hcg_factor if hcg else 1.0)

    def _set_gain_ctrl(self, cam: V4L2Camera, code: int, hcg: bool) -> None:
        if self._has_gain_cg:
            cam.set_ctrl(self._gain_cg_id, code | (_GAIN_CG_HCG if hcg else 0))
        else:
            cam.set_ctrl(V4L2_CID_ANALOGUE_GAIN, code)
        self.hcg_active = hcg

    def set_gain_live(self, gain: float) -> float:
        """Gain automatique des timelapses (repris de Multicam A7S) : gain
        écrit sur le capteur sans que les captures attendent qu'il
        s'applique ; le capteur le prend _SETTLE_FRAMES images plus tard, et
        d'ici là les images gardent l'étiquette (et le GAIN des FITS) de
        l'ancien gain. Ni self.gain ni l'état enregistré ne changent."""
        clamped = max(1.0, min(self.gain_max, gain))
        with self._lock:
            cam = self._cam
            if cam is None:
                return clamped
            code, hcg, real = self._gain_code(clamped)
            self._set_gain_ctrl(cam, code, hcg)
            self._req_gain = clamped
            with self._cond:
                last = self._frame.sequence if self._frame else self._seq_base - 1
                self._live_prev_gain = self._sensor_gain
                self._sensor_gain = real
                self._live_seq = last + 1 + _SETTLE_FRAMES
        return clamped

    def _restart_locked(self, exposure_us: int, gain: float) -> None:
        """Coupe la pose en cours (arrêt du flux) et repart avec ces
        réglages ; les captures en attente prennent la première image utile
        du nouveau flux (voir _open_locked)."""
        t0 = time.monotonic()
        with self._cond:
            self._restarting = True
        try:
            self._close_locked()
            keep = self.exposure_us, self.gain
            self.exposure_us, self.gain = exposure_us, gain
            try:
                self._open_locked()
            finally:
                self.exposure_us, self.gain = keep
        finally:
            with self._cond:
                self._restarting = False
                self._cond.notify_all()
        log.info("Pose en cours coupée : flux redémarré en %.2f s (pose %d µs, gain %.2f)",
                 time.monotonic() - t0, exposure_us, gain)

    def set_gain(self, gain: float) -> None:
        with self._lock:
            self.gain = max(1.0, min(self.gain_max, gain))
            self._write_controls(self.exposure_us, self.gain)
        self._persist()
        log.info("Gain set to %.2f", self.gain)

    def set_gain_transient(self, gain: float) -> float:
        """Apply gain to the sensor without updating self.gain or persisting.
        Used by timelapse auto-gain so restore_preview_settings recovers the original value."""
        clamped = max(1.0, min(self.gain_max, gain))
        with self._lock:
            self._write_controls(self.exposure_us, clamped)
        return clamped

    def set_exposure_ms(self, ms: float) -> None:
        with self._lock:
            self.exposure_us = int(max(0.1, min(120000.0, ms)) * 1000)
            self._write_controls(self.exposure_us, self.gain)
        self._persist()
        log.info("Exposure set to %d µs (sur le capteur : %d µs)", self.exposure_us, self._sensor_exp_us)

    def set_orientation(self, orientation: int) -> None:
        """Orientation de l'image (0..3) : caméra rouverte (retournements
        pris au démarrage du flux)."""
        with self._lock:
            self.orientation = int(orientation) & 3
            self._reopen_locked()
        self._persist()
        log.info("Orientation %d", self.orientation)

    def set_mode(self, name: str) -> None:
        """Change de mode capteur : flux arrêté, nouveau format, relancé."""
        if self.profile.get_raw_mode(name).zone_driver and not self.zone_available:
            raise ValueError(f"{self.sensor} : mode {name} absent du driver installé")
        with self._lock:
            self.raw_mode = name
            self._reopen_locked()
        self._persist()
        log.info("Raw mode set to %s", self.raw_mode)

    # --- fenêtre du capteur (profile.zone) -----------------------------------
    def _write_zone_ctrls(self, roi: bool = False) -> None:
        """Position de la fenêtre (et, avec roi, taille de la zone libre :
        flux arrêté seulement) sur le subdev du capteur. Relève au passage si
        le driver installé a ces contrôles."""
        zone = self.profile.zone
        if zone is None:
            return
        if self._subdev is None:
            self._subdev = sensor_ctrl.find_subdev(self.sensor)
            if self._subdev is None:
                log.warning("Subdev %s introuvable : fenêtre du capteur non réglée", self.sensor)
                return
            cid = next(c for c in zone.ctrl_crop + zone.ctrl_roi if c is not None)
            self.zone_available = sensor_ctrl.has_ctrl(self._subdev, cid)
            if not self.zone_available:
                log.warning("Driver %s sans fenêtre déplaçable (driver d'origine ?)", self.sensor)
        if not self.zone_available:
            return
        mode = self.current_mode
        values = []
        if roi:
            size = self.zone_size if zone.hw_x else (zone.array[0], self.zone_size[1])
            values += [(c, v) for c, v in zip(zone.ctrl_roi, size) if c is not None]
        self.crop_offset = self._clamp_crop(mode, *self.crop_offset)
        values += [(c, v) for c, v in zip(zone.ctrl_crop, self.crop_offset) if c is not None]
        for cid, v in values:
            set_subdev_ctrl(self._subdev, cid, v)

    def _clamp_crop(self, mode: RawMode, x: int, y: int) -> tuple[int, int]:
        """Décalage borné au capteur et ramené vers 0 sur le pas du driver
        (zone.crop_step) : la valeur gardée est la position réelle."""
        zone = self.profile.zone
        if zone is None or mode.analog is None:
            return (0, 0)
        st = zone.crop_step
        out = []
        for v, a, s in zip((x, y), zone.array, mode.analog):
            m = (a - s) // 2
            v = max(-m, min(m, int(v)))
            out.append(v // st * st if v >= 0 else -((-v) // st * st))
        return out[0], out[1]

    def set_crop(self, x: int, y: int) -> tuple[int, int]:
        """Déplace la fenêtre du mode courant pendant le flux, sans
        réouverture : le capteur la prend 2 images plus tard."""
        zone = self.profile.zone
        if zone is None or not self.zone_available:
            raise ValueError(f"{self.sensor} : fenêtre du capteur non déplaçable")
        with self._lock:
            self.crop_offset = (int(x), int(y))
            self._write_zone_ctrls()
        self._persist()
        log.info("Fenêtre du capteur décalée de %s", self.crop_offset)
        return self.crop_offset

    def set_zone(self, width: int, height: int, x: int, y: int) -> None:
        """Passe dans le mode "zone" (fenêtre libre width x height, pixels
        natifs, décalée de x, y depuis le centre) : caméra rouverte."""
        zone = self.profile.zone
        if zone is None or not self.zone_available:
            raise ValueError(f"{self.sensor} : pas de fenêtre libre")
        size = []
        for v, lo, hi, st in zip((width, height), zone.roi_min, zone.roi_max, zone.roi_step):
            v = lo + round((max(lo, min(hi, int(v))) - lo) / st) * st
            size.append(min(v, hi - (hi - lo) % st))
        # le driver choisit le mode par la taille seule : éviter celles des
        # modes fixes ; sans fenêtre horizontale, la taille lue est la pleine
        # largeur × hauteur
        fixed = {m.size for m in self.profile.raw_modes if m.name != "zone"}
        i = 0 if zone.hw_x else 1
        hw = tuple(size) if zone.hw_x else (zone.array[0], size[1])
        if hw in fixed:
            size[i] += -zone.roi_step[i] if size[i] - zone.roi_step[i] >= zone.roi_min[i] else zone.roi_step[i]
        with self._lock:
            self.zone_size = (size[0], size[1])
            self.raw_mode = "zone"
            self.crop_offset = (int(x), int(y))
            self._reopen_locked()
        self._persist()
        log.info("Fenêtre libre %dx%d, décalage %s", size[0], size[1], self.crop_offset)

    def zone_status(self) -> dict[str, Any] | None:
        """Fenêtre du capteur pour sensor_zone.js ; None sans driver adapté."""
        zone = self.profile.zone
        if zone is None or not self.zone_available:
            return None
        mode = self.current_mode
        return {
            "array": list(zone.array), "roi_min": list(zone.roi_min), "roi_max": list(zone.roi_max),
            "roi_step": list(zone.roi_step),
            "timing": {"clock_hz": zone.clock_hz, "line_clk_per_bit": zone.line_clk_per_bit,
                       "line_extra": zone.line_extra, "line_min": zone.line_min,
                       "vblank": zone.vblank, "bits": zone.bits},
            "crop_offset": list(self.crop_offset),
            "crop_range": [(a - s) // 2 for a, s in zip(zone.array, mode.analog)] if mode.analog else [0, 0],
            "mode": mode.name, "size": list(mode.delivered_size),
            "analog": list(mode.analog) if mode.analog else None,
            "binned": mode.binned,
            "full_mode": min((m for m in self.profile.raw_modes if m.analog == zone.array),
                             key=lambda m: m.size[0] * m.size[1]).name,
        }

    def hcg_status(self) -> dict[str, Any] | None:
        """Gain de conversion (pastille LCG/HCG des pages, gain_badge.js) ;
        None si le driver n'a pas la bascule."""
        if not self._has_gain_cg:
            return None
        return {"threshold": self._hcg_from, "active": self.hcg_active}

    def reset_mode_to_default(self) -> None:
        """Revenir (caméra fermée) au mode par défaut, persisté pour le
        prochain démarrage."""
        self.raw_mode = self.profile.raw_modes[0].name
        self._persist()

    # --- rendu (remplace l'ISP) -------------------------------------------------
    def set_isp_controls(
        self,
        contrast: float,
        sharpness: float,
        saturation: float,
        brightness: float,
        noise_reduction: int,
    ) -> None:
        with self._lock:
            self.contrast = max(0.0, min(32.0, contrast))
            self.sharpness = max(0.0, min(16.0, sharpness))
            self.saturation = max(0.0, min(32.0, saturation))
            self.brightness = max(-1.0, min(1.0, brightness))
            self.noise_reduction = max(0, min(3, noise_reduction))
            self._luts = None
        self._persist()
        log.info("Rendu : contrast=%.1f sharpness=%.1f saturation=%.1f brightness=%.2f NR=%d",
                 self.contrast, self.sharpness, self.saturation, self.brightness, self.noise_reduction)

    def set_tone_curve(self, curve: str) -> None:
        if curve not in TONE_CURVES:
            raise ValueError(f"courbe inconnue : {curve}")
        with self._lock:
            self.tone_curve = curve
            self._sky = self._sky_sigma = self._sky_last = None
            self._luts = None
        self._persist()
        log.info("Tone curve: %s", curve)

    def set_sky_level(self, level: float) -> None:
        """Courbe asinh : niveau du fond du ciel dans l'image (réglage « Fond »)."""
        with self._lock:
            self.sky_level = min(SKY_LEVEL_RANGE[1], max(SKY_LEVEL_RANGE[0], float(level)))
            self._luts = None
        self._persist()
        log.info("Sky level: %.2f", self.sky_level)

    def set_sky_pct(self, pct: float) -> None:
        """Courbe asinh : percentile de l'image pris pour le fond (réglage
        « Noir »). Un ciel inégal (nuages, lueur) sous la médiane partirait au
        noir : un percentile plus bas le garde, au prix d'un ciel plus clair."""
        with self._lock:
            self.sky_pct = min(SKY_PCT_RANGE[1], max(SKY_PCT_RANGE[0], float(pct)))
            self._sky = self._sky_sigma = None
            self._luts = None
        self._persist()
        log.info("Sky percentile: %.0f", self.sky_pct)

    def _measure_sky(self, raw: np.ndarray) -> None:
        """Courbe asinh : fond de chaque canal (percentile sky_pct, 1 pixel sur 8) et
        bruit (écart de pixels voisins de même couleur, plan G), lissés
        d'une pose à l'autre ; tables refaites si le fond bouge de plus de
        0,1 σ ou le bruit de plus de 2 %."""
        bits = self.raw_bits
        black = self.profile.black_level / 2 ** (16 - bits) if self.profile.black_level else 0.0
        pattern = self.bayer_pattern
        low: dict[str, list[float]] = {}
        med: dict[str, list[float]] = {}
        for dy in (0, 1):
            for dx in (0, 1):
                c = pattern[dy * 2 + dx]
                p, m = np.percentile(raw[dy::8, dx::8], (self.sky_pct, 50.0))
                low.setdefault(c, []).append(float(p) - black)
                med.setdefault(c, []).append(float(m) - black)
        sky = np.array([np.mean(low["R"]), np.mean(low["G"]), np.mean(low["B"])])
        gi = pattern.index("G")
        dy, dx = gi // 2, gi % 2
        g = raw[dy::8, dx::4].astype(np.float32)
        d = g[:, 1:] - g[:, :-1]
        sigma = float(np.median(np.abs(d))) * 1.4826 / np.sqrt(2)
        # gain automatique : médiane, indépendante du réglage « Noir »
        self._sky_last = np.array([np.mean(med["R"]), np.mean(med["G"]), np.mean(med["B"])])
        a = SKY_EMA
        if self._sky is None:
            new_sky, new_sigma = sky, sigma
        else:
            new_sky = (1 - a) * self._sky + a * sky
            new_sigma = (1 - a) * self._sky_sigma + a * sigma
        if (self._sky is None or np.max(np.abs(new_sky - self._sky)) > 0.1 * max(new_sigma, 1e-3)
                or abs(new_sigma / max(self._sky_sigma, 1e-6) - 1) > 0.02):
            self._sky, self._sky_sigma = new_sky, new_sigma
            self._luts = None
        else:
            self._sky, self._sky_sigma = new_sky, new_sigma

    def sky_lum(self) -> "float | None":
        """Courbe asinh : fond du ciel de la dernière pose (médiane, non
        lissée) rendu comme par la courbe gamma (balance des blancs, gamma 2,2,
        contraste, luminosité ; moyenne R, G, B sur 8 bits). Sert au gain
        automatique : en asinh, l'image développée pose toujours le fond au
        même niveau et ne dit plus rien du gain. None en gamma."""
        sky = self._sky_last
        if self.tone_curve != "asinh" or sky is None:
            return None
        bits = self.raw_bits
        black = self.profile.black_level / 2 ** (16 - bits) if self.profile.black_level else 0.0
        span = self.raw_white - black
        g = np.array([self.wb_red, 1.0, self.wb_blue])
        v = np.clip(sky / span * g, 0.0, 1.0) ** (1 / 2.2)
        v = np.clip((v - 0.5) * self.contrast + 0.5 + self.brightness, 0.0, 1.0)
        return float(v.mean()) * 255

    def set_wb(self, red: float, blue: float) -> None:
        with self._lock:
            self.wb_red = max(0.1, min(8.0, red))
            self.wb_blue = max(0.1, min(8.0, blue))
            self._luts = None
        self._persist()
        log.info("WB set R=%.2f B=%.2f", self.wb_red, self.wb_blue)

    def set_wb_auto(self, enabled: bool) -> None:
        """Balance automatique ; en la coupant, les derniers gains calculés
        restent comme réglage manuel."""
        with self._lock:
            self.wb_auto = enabled
        self._persist()
        log.info("WB auto %s (R=%.2f B=%.2f)", "on" if enabled else "off", self.wb_red, self.wb_blue)

    def _auto_wb(self, raw: np.ndarray) -> None:
        """Gray world : gains R et B qui égalisent les moyennes des plans R,
        G, B (noir retiré), sur une image sous-échantillonnée, lissés d'une
        image à l'autre. Tables refaites seulement si un gain bouge de >1 %."""
        bits = self.raw_bits
        black = self.profile.black_level / 2 ** (16 - bits) if self.profile.black_level else 0.0
        means = {}
        pattern = self.bayer_pattern
        for dy in (0, 1):
            for dx in (0, 1):
                c = pattern[dy * 2 + dx]
                m = float(raw[dy::8, dx::8].mean()) - black
                means[c] = means.get(c, 0.0) + m / (2 if c == "G" else 1)
        if min(means.values()) <= 1.0:
            return  # image noire : rien à équilibrer
        alpha = 0.3
        red = min(8.0, max(0.1, (1 - alpha) * self.wb_red + alpha * means["G"] / means["R"]))
        blue = min(8.0, max(0.1, (1 - alpha) * self.wb_blue + alpha * means["G"] / means["B"]))
        if abs(red / self.wb_red - 1) > 0.01 or abs(blue / self.wb_blue - 1) > 0.01:
            self.wb_red, self.wb_blue = red, blue
            self._luts = None

    @property
    def raw_white(self) -> int:
        return 2 ** self.raw_bits - 1

    def _lut_set(self) -> tuple:
        """Tables RAW -> 8 bits pour R, G, B : noir, balance des blancs,
        luminosité/contraste, gamma ~sRGB, en une seule indexation."""
        bits = self.raw_bits
        luts = self._luts
        # tables propres à la profondeur du mode (IMX477 : RAW12 natif,
        # RAW10 binné, noir 256 ou 64) : à refaire quand elle change
        if luts is not None and luts[0].size == 2 ** bits:
            return luts
        black = self.profile.black_level / 2 ** (16 - bits) if self.profile.black_level else 0.0
        x = np.arange(2 ** bits, dtype=np.float32)
        lin = np.clip((x - black) / (self.raw_white - black), 0.0, None)

        def finish(v: np.ndarray) -> np.ndarray:
            v = (v - 0.5) * self.contrast + 0.5 + self.brightness
            return (np.clip(v, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)

        if self.tone_curve == "asinh" and self._sky is not None:
            # x = signal au-dessus du fond du canal (balance des blancs
            # appliquée) + piédestal de 2 σ : ciel neutre, bruit non écrêté
            span = self.raw_white - black
            sig = max(self._sky_sigma / span, 1e-6)
            ped = 2 * sig
            k = _asinh_k(ped, self.sky_level)
            ak = float(np.arcsinh(k))

            def lut(gain: float, sky: float) -> np.ndarray:
                x = np.clip(lin * gain - sky / span * gain + ped, 0.0, None)
                return finish(np.minimum(np.arcsinh(k * x) / ak, 1.0))

            luts = (lut(self.wb_red, self._sky[0]), lut(1.0, self._sky[1]), lut(self.wb_blue, self._sky[2]))
        else:
            def lut(gain: float) -> np.ndarray:
                return finish(np.clip(lin * gain, 0.0, 1.0) ** (1 / 2.2))

            luts = (lut(self.wb_red), lut(1.0), lut(self.wb_blue))
        self._luts = luts
        return luts

    def _develop(self, raw: np.ndarray) -> np.ndarray:
        """RAW uint16 -> BGR uint8 (h, w, 3) pleine résolution, comme le flux
        "main" de l'ISP."""
        if self.wb_auto:
            self._auto_wb(raw)
        if self.tone_curve == "asinh":
            self._measure_sky(raw)
        lut_r, lut_g, lut_b = self._lut_set()
        pattern = self.bayer_pattern
        out = np.empty(raw.shape, dtype=np.uint8)
        for dy in (0, 1):
            for dx in (0, 1):
                c = pattern[dy * 2 + dx]
                lut = lut_r if c == "R" else lut_b if c == "B" else lut_g
                out[dy::2, dx::2] = lut[raw[dy::2, dx::2]]
        return self._finish(cv2.cvtColor(out, _CV2_BAYER_BGR[pattern]))

    def _develop_half(self, raw: np.ndarray) -> np.ndarray:
        """RAW uint16 -> BGR uint8 en demi-résolution : chaque carré 2x2 du
        motif Bayer donne un pixel (R, moyenne des deux G, B), sans
        dématriçage. Pour l'aperçu."""
        if self.wb_auto:
            self._auto_wb(raw)
        if self.tone_curve == "asinh":
            self._measure_sky(raw)
        global _develop_half_run, _develop_loaded
        lut_r, lut_g, lut_b = self._lut_set()
        h, w = raw.shape
        raw = raw[:h & ~1, :w & ~1]
        if not _develop_loaded:
            _develop_half_run, _develop_loaded = _load_develop(), True
        if _develop_half_run is not None and lut_r.size == 4096 and raw.strides[1] == 2:
            pattern = self.bayer_pattern
            ri = pattern.index("R")
            h, w = raw.shape
            out = np.empty((h // 2, w // 2, 3), dtype=np.uint8)
            err = _develop_half_run(
                raw.ctypes.data_as(_u16p), w, h, raw.strides[0] // 2,
                lut_r.ctypes.data_as(_u8p), lut_g.ctypes.data_as(_u8p), lut_b.ctypes.data_as(_u8p),
                ri % 2, ri // 2, out.ctypes.data_as(_u8p))
            if err == 0:
                return self._finish(out)
            log.warning("develop_half_run : erreur Halide %d, repli numpy", err)
        planes: dict[str, list[np.ndarray]] = {"R": [], "G": [], "B": []}
        pattern = self.bayer_pattern
        for dy in (0, 1):
            for dx in (0, 1):
                planes[pattern[dy * 2 + dx]].append(raw[dy::2, dx::2])
        g0, g1 = planes["G"]
        g = (g0 + g1) >> 1   # 2 x 12 bits tient dans uint16
        bgr = cv2.merge([lut_b[planes["B"][0]], lut_g[g], lut_r[planes["R"][0]]])
        return self._finish(bgr)

    def _finish(self, bgr: np.ndarray) -> np.ndarray:
        """Saturation et netteté, communes aux deux rendus."""
        if abs(self.saturation - 1.0) > 1e-3:
            gray = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            bgr = cv2.addWeighted(bgr, self.saturation, gray, 1.0 - self.saturation, 0)
        if self.sharpness > 1.0 + 1e-3:
            blur = cv2.GaussianBlur(bgr, (0, 0), 1.0)
            amount = min(self.sharpness - 1.0, 4.0)
            bgr = cv2.addWeighted(bgr, 1.0 + amount, blur, -amount, 0)
        return bgr

    # --- captures -----------------------------------------------------------
    def _metadata(self, frame: Frame) -> dict[str, Any]:
        return {
            "ExposureTime": frame.exposure_us,
            "AnalogueGain": frame.gain,
            "SensorTimestamp": int(frame.timestamp * 1e9),
            "FrameSequence": frame.sequence,
            # échelle 16 bits, comme libcamera
            "SensorBlackLevels": [self.profile.black_level] * 4,
        }

    def _next_frame(self) -> Frame:
        """Prochaine image reçue après l'appel, prise avec les réglages en
        cours (attend _settle_seq après un changement)."""
        with self._cond:
            if self._cam is None:
                raise RuntimeError("Camera not open")
            last = self._frame.sequence if self._frame else self._seq_base - 1
            target = max(last + 1, self._settle_seq)
            frame_s = max(self._sensor_exp_us, self._prev_exp_us, self.exposure_us) / 1e6
            timeout = 3.0 + (_SETTLE_FRAMES + 2) * frame_s
            self._waiters += 1
            try:
                ok = self._cond.wait_for(
                    lambda: (self._cam is None and not self._restarting)
                    or (self._frame is not None and self._frame.array is not None
                        and self._frame.sequence >= max(target, self._settle_seq)),
                    timeout)
            finally:
                self._waiters -= 1
            if self._cam is None:
                raise RuntimeError("Camera closed")
            if not ok:
                raise RuntimeError(f"aucune image de la caméra en {timeout:.0f} s")
            return self._frame

    def capture_raw(self) -> tuple[Any, dict[str, Any]]:
        frame = self._next_frame()
        return self._apply_width_crop(frame.array), self._metadata(frame)

    def capture_raw_with_settings(self, gain: float, exposure_ms: float) -> Any:
        """Capture one RAW frame with temporary settings, then restore."""
        with self._lock:
            if not self._cam:
                raise RuntimeError("Camera not open")
            exp_us = int(max(0.1, min(120000.0, exposure_ms)) * 1000)
            self._write_controls(exp_us, max(1.0, min(self.gain_max, gain)))
        try:
            frame = self._next_frame()
        finally:
            with self._lock:
                self._write_controls(self.exposure_us, self.gain)
        return self._apply_width_crop(frame.array)

    def capture_frame(self, fix_rows: bool = False) -> Any:
        """Image couleur (BGR 8 bits) pleine résolution du mode courant.
        fix_rows : bandes de lignes retirées du RAW avant développement
        (allsky.rowfix, IMX678 seulement)."""
        frame = self._next_frame()
        raw = self._apply_width_crop(frame.array)
        if fix_rows:
            from minicam.allsky import rowfix
            raw = rowfix.correct_u16(raw)
            np.minimum(raw, (1 << self.raw_bits) - 1, out=raw)
        return self._develop(raw)

    def capture_preview(self) -> Any:
        """Image couleur de l'aperçu, en demi-résolution (sans dématriçage)."""
        frame = self._next_frame()
        return self._develop_half(self._apply_width_crop(frame.array))

    def capture_frame_with_settings(self, gain: float, exposure_ms: float) -> Any:
        """Capture one frame with temporary settings, then restore preview settings."""
        return self._develop(self.capture_raw_with_settings(gain, exposure_ms))

    def capture_frame_full_res(self) -> Any:
        """Sans ISP, pas de flux "main" plus petit que le RAW : rien à
        reconfigurer, l'image du mode courant est déjà pleine résolution."""
        return self.capture_frame()

    def apply_timelapse_settings(self) -> None:
        """Remettre les réglages mémorisés sur le capteur et attendre une
        image qui les reflète."""
        with self._lock:
            if not self._cam:
                raise RuntimeError("Camera not open")
            self._write_controls(self.exposure_us, self.gain)
        frame = self._next_frame()
        log.info("Timelapse settings applied from frame #%d: exposure=%d µs gain=%.2f",
                 frame.sequence, frame.exposure_us, frame.gain)

    def restore_preview_settings(self) -> None:
        """Restore persistent preview settings after a sequence or timelapse."""
        with self._lock:
            self._write_controls(self.exposure_us, self.gain)
        log.info("Preview settings restored: gain=%.2f exposure_us=%d", self.gain, self.exposure_us)

    # --- état ---------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        return {
            "sensor": self.sensor,
            "gain": self.gain,
            "gain_max": round(self.gain_max, 1),
            "exposure_us": self.exposure_us,
            "exposure_ms": self.exposure_us / 1000,
            "raw_mode": self.raw_mode,
            "raw_modes": [m.name for m in self.raw_modes],
            "raw_modes_info": [
                {"name": m.name, "width": m.delivered_size[0], "height": m.delivered_size[1],
                 "binned": m.binned, "bits": bits_from_format(m.format)}
                for m in self.raw_modes
            ],
            "sensor_zone": self.zone_status(),
            "raw_size": list(self.raw_size),
            "wb_red": self.wb_red,
            "wb_blue": self.wb_blue,
            "wb_auto": self.wb_auto,
            "tone_curve": self.tone_curve,
            "sky_level": self.sky_level,
            "sky_pct": self.sky_pct,
            "contrast": self.contrast,
            "sharpness": self.sharpness,
            "saturation": self.saturation,
            "brightness": self.brightness,
            "noise_reduction": self.noise_reduction,
            "open": self._cam is not None,
            "hcg": self.hcg_active,
        }

    def _persist(self) -> None:
        state = read_state()
        state.update({
            "gain": self.gain,
            "exposure_us": self.exposure_us,
            "raw_mode": self.raw_mode,
            "wb_red": self.wb_red,
            "wb_blue": self.wb_blue,
            "wb_auto": self.wb_auto,
            "tone_curve": self.tone_curve,
            "sky_level": self.sky_level,
            "sky_pct": self.sky_pct,
            "contrast": self.contrast,
            "sharpness": self.sharpness,
            "saturation": self.saturation,
            "brightness": self.brightness,
            "noise_reduction": self.noise_reduction,
            "crop_offset": list(self.crop_offset),
            "zone_size": list(self.zone_size),
            "orientations": {**state.get("orientations", {}), self.sensor: self.orientation},
        })
        write_state(state)
