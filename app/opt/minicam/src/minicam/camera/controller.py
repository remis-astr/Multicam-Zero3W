from __future__ import annotations

import logging
import threading
import time
from dataclasses import replace
from typing import Any

import cv2
from libcamera import Transform
from picamera2 import Picamera2

from minicam.config import load_config, read_state, write_state
from minicam.camera import sensor_ctrl
from minicam.camera.sensors import RawMode, bits_from_format, flipped_bayer, get_sensor_profile

log = logging.getLogger(__name__)

# Au-delà de cette taille, "main" passe en YUV420 avec 2 buffers : en RGB888
# (3 o/px) un seul buffer natif IMX477 fait 37 Mo, et ni 4 ni même 2 buffers
# ne s'allouent dans le CMA du Pi Zero 2 W (mesuré : ~135 Mo libres au boot,
# EBUSY/ENOMEM même à 2 buffers). En YUV420 (1,5 o/px), 2 buffers passent.
# Les captures sont reconverties en BGR dans _main_to_bgr(), donc les
# appelants voient toujours le même tableau qu'en RGB888.
_LARGE_MAIN_PIXELS = 5_000_000


def _main_stream_params(size: tuple[int, int], buffer_count: int) -> tuple[str, int]:
    if size[0] * size[1] > _LARGE_MAIN_PIXELS:
        return "YUV420", min(buffer_count, 2)
    return "RGB888", buffer_count


def _main_to_bgr(main_config: dict[str, Any], arr: Any) -> Any:
    """Tableau "main" capturé -> BGR (h, w, 3), quel que soit le format du flux.

    Le stride YUV420 est aligné (4096 pour 4056 px de large) : les colonnes
    de padding sont du bruit vert et sont retirées après conversion."""
    if main_config["format"] != "YUV420":
        return arr
    width = main_config["size"][0]
    return cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_I420)[:, :width]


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
        self.gain: float = min(state.get("gain", cfg["camera"]["default_gain"]), self.profile.gain_max)
        self.exposure_us: int = int(state.get("exposure_us", cfg["camera"]["default_exposure_ms"] * 1000))
        self.raw_mode: str = state.get("raw_mode", self.profile.raw_modes[0].name)
        if self.raw_mode not in {m.name for m in self.profile.raw_modes}:
            self.raw_mode = self.profile.raw_modes[0].name
        self.wb_red: float = state.get("wb_red", 1.0)
        self.wb_blue: float = state.get("wb_blue", 1.0)
        self.contrast: float = float(state.get("contrast", 1.0))
        self.sharpness: float = float(state.get("sharpness", 1.0))
        self.saturation: float = float(state.get("saturation", 1.0))
        self.brightness: float = float(state.get("brightness", 0.0))
        self.noise_reduction: int = int(state.get("noise_reduction", 1))
        # Orientation de l'image (Transform de libcamera, faite par le
        # capteur) : bit 0 miroir gauche-droite, bit 1 miroir haut-bas,
        # 3 = 180° ; gardée par capteur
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
        self._picam2: Picamera2 | None = None
        # Appelées par picamera2 (son thread caméra) pour chaque image produite
        # — voir add_frame_callback.
        self._frame_callbacks: list = []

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
        """True sensor/RAW capture size+format, per the selected raw_mode —
        must match what libcamera actually negotiates (see the check in
        open()). Use `raw_size` instead for anything describing data as
        delivered to callers (FITS header, WS metadata, UI) — modes with a
        `crop_width` deliver a narrower width than they capture."""
        mode = self.current_mode
        return mode.size, mode.format

    @property
    def raw_bits(self) -> int:
        _, raw_format = self._raw_stream()
        return bits_from_format(raw_format)

    @property
    def raw_size(self) -> tuple[int, int]:
        """Delivered RAW size — what capture_raw()/capture_raw_with_settings()
        actually hand back after CameraController._apply_width_crop, and what
        FITS/WS metadata should describe. See _raw_stream() for the true
        (possibly wider) sensor capture size."""
        return self.current_mode.delivered_size

    @property
    def bayer_pattern(self) -> str:
        """True Bayer phase of the active raw_mode's output (see RawMode.bayer),
        turned by the orientation when the sensor does not keep it
        (profile.flip_bayer)."""
        if self.profile.flip_bayer and self.orientation:
            return flipped_bayer(self.current_mode.bayer, self.orientation)
        return self.current_mode.bayer

    def _transform(self) -> Transform:
        return Transform(hflip=self.orientation & 1, vflip=(self.orientation >> 1) & 1)

    def width_crop_x0(self) -> int:
        """Première colonne du recadrage logiciel en largeur (crop_width)
        dans l'image capturée : centré, décalé de crop_offset[0] pour les
        capteurs sans fenêtre horizontale (zone.hw_x faux) ; sur un groupe
        de packing entier (phase Bayer gardée)."""
        mode = self.current_mode
        if mode.crop_width is None:
            return 0
        group = 4 if bits_from_format(mode.format) == 10 else 2
        x0 = (mode.size[0] - mode.crop_width) // 2
        if self.profile.zone and not self.profile.zone.hw_x:
            x0 += self.crop_offset[0]
        return max(0, min(mode.size[0] - mode.crop_width, x0)) // group * group

    def _make_config(
        self,
        main_size: tuple[int, int] | None = None,
        buffer_count: int = 4,
    ) -> Any:
        raw_size, raw_format = self._raw_stream()
        if main_size is None:
            # The ISP scaler crops/scales "main" independently of RAW, so a
            # crop_width mode can get its narrower width here for free (a
            # real ISP crop) — unlike RAW, which has no such lever and needs
            # _apply_width_crop after capture instead.
            main_size = self.raw_size
        main_format, buffer_count = _main_stream_params(main_size, buffer_count)
        return self._picam2.create_video_configuration(  # type: ignore[union-attr]
            main={"format": main_format, "size": main_size},
            raw={"format": raw_format, "size": raw_size},
            display=None,
            buffer_count=buffer_count,
            transform=self._transform(),
        )

    def _apply_width_crop(self, raw_arr: Any) -> Any:
        """Center-crop a captured RAW array's width to the active mode's
        crop_width, if set — see RawMode.crop_width for why this exists
        (no hardware width-crop lever on this sensor).

        `raw_arr` is picamera2's packed-format array, shape
        (height, width_bytes) — width_bytes bytes-per-row, not pixels, so
        the crop is a plain byte-range slice, not a pixel slice. This is only
        exact (no repacking needed) because both the pixel offset and the
        crop width are chosen to land on whole packing-group boundaries
        (2 pixels/3 bytes at 12-bit, 4 pixels/5 bytes at 10-bit) — asserted
        below rather than silently misaligning the Bayer phase or corrupting
        the packed data if a future mode picks a width that doesn't divide
        evenly.
        """
        mode = self.current_mode
        if mode.crop_width is None:
            return raw_arr
        bits = bits_from_format(mode.format)
        pixel_group, byte_group = (4, 5) if bits == 10 else (2, 3)
        pixel_offset = self.width_crop_x0()
        if pixel_offset % pixel_group or mode.crop_width % pixel_group:
            raise ValueError(
                f"crop_width {mode.crop_width} ne s'aligne pas sur les groupes de "
                f"packing {bits} bits ({pixel_group} px/{byte_group} octets) pour le mode {mode.name!r}"
            )
        byte_offset = pixel_offset * byte_group // pixel_group
        byte_width = mode.crop_width * byte_group // pixel_group
        return raw_arr[:, byte_offset:byte_offset + byte_width]

    def _full_res_config(self, buffer_count: int = 2) -> Any:
        """Config at the sensor's true native resolution (profile.raw_size),
        independent of the currently selected `raw_mode` crop — used only by
        the full-res still/timelapse paths, never by the fast preview loop.
        """
        main_format, buffer_count = _main_stream_params(self.profile.raw_size, buffer_count)
        return self._picam2.create_video_configuration(  # type: ignore[union-attr]
            main={"format": main_format, "size": self.profile.raw_size},
            raw={"format": self.profile.raw_format, "size": self.profile.raw_size},
            display=None,
            buffer_count=buffer_count,
            transform=self._transform(),
        )

    def _frame_duration_us(self, exposure_us: int) -> int:
        """Minimum frame duration to accommodate the requested exposure.

        Used to be a hard `max(33333, ...)` (30 fps) floor regardless of the
        active sensor mode — that silently capped the fast "planetary" crop
        modes (some good for 100+ fps) at 30 fps even with a short exposure.
        The real floor is exposure alone; nothing here should impose a
        slower-than-necessary frame rate; the sensor mode's own timing
        (frm_length_default / HBLANK, enforced by the kernel driver) is the
        actual lower bound picamera2/libcamera will clamp to.
        """
        return max(1, exposure_us)

    def open(self) -> None:
        with self._lock:
            self._open_locked()

    def _open_locked(self) -> None:
        # Avant Picamera2() : libcamera relève les tailles du capteur
        # (dont celle du mode "zone") au démarrage de son CameraManager.
        self._write_zone_ctrls(roi=True)
        if self.current_mode.zone_driver and not self.zone_available:
            log.warning("Driver sans fenêtre déplaçable : mode %s", self.profile.raw_modes[0].name)
            self.raw_mode = self.profile.raw_modes[0].name
        try:
            self._picam2 = Picamera2()
            self._picam2.post_callback = self._dispatch_frame
            self._picam2.configure(self._make_config())
            # libcamera silently renegotiates an unsatisfiable RAW request
            # down to whatever the physically connected sensor actually
            # supports, instead of raising — so a wrong/mismatched sensor
            # profile would otherwise "succeed" while reporting incorrect
            # metadata (gain range, bit depth, FITS INSTRUME...) for data
            # that's really coming from a different sensor. Catch that
            # here explicitly.
            expected_raw_size, _ = self._raw_stream()
            negotiated_raw_size = tuple(self._picam2.camera_config["raw"]["size"])
            if negotiated_raw_size != expected_raw_size:
                raise RuntimeError(
                    f"capteur détecté incompatible avec le profil {self.sensor!r} : "
                    f"RAW attendu {expected_raw_size}, négocié {negotiated_raw_size} "
                    "— vérifie le capteur branché et l'overlay dtoverlay actif"
                )
            # ordre Bayer annoncé par libcamera (suit le Transform) contre
            # celui du profil : signale un capteur dont le comportement sous
            # retournement n'a pas été mesuré (flip_bayer)
            told = self._picam2.camera_config["raw"]["format"][1:5]
            if told != self.bayer_pattern:
                log.warning("Bayer : libcamera annonce %s, profil %s (orientation %d)",
                            told, self.bayer_pattern, self.orientation)
            fd = self._frame_duration_us(self.exposure_us)
            self._picam2.set_controls({
                "AnalogueGain": self.gain,
                "ExposureTime": self.exposure_us,
                "FrameDurationLimits": (fd, fd),
                "AeEnable": False,
                "AwbEnable": False,
                "ColourGains": (self.wb_red, self.wb_blue),
                "Contrast":   self.contrast,
                "Sharpness":  self.sharpness,
                "Saturation": self.saturation,
                "Brightness": self.brightness,
                "NoiseReductionMode": self.noise_reduction,
            })
            self._picam2.start()
            log.info("Camera opened mode=%s gain=%.1f exposure_us=%d", self.raw_mode, self.gain, self.exposure_us)
        except Exception:
            # Never leave a half-configured Picamera2 behind — status()
            # reports "open" from `self._picam2 is not None`, and a stale
            # reference here would claim the camera is open when it isn't.
            if self._picam2 is not None:
                try:
                    self._picam2.close()
                except Exception:
                    pass
                self._picam2 = None
            raise

    def _dispatch_frame(self, request: Any) -> None:
        for fn in list(self._frame_callbacks):
            try:
                fn(request)
            except Exception:
                log.exception("Callback d'image en échec")

    def add_frame_callback(self, fn) -> None:
        """`fn(request)` est appelée dans le thread caméra de picamera2 pour
        chaque image produite, y compris celles qu'aucune capture ne demande
        (présélection Lucky Stack : aucune image ratée). Elle doit rendre la
        main vite : pour garder l'image plus longtemps, `request.acquire()`
        puis `request.release()` depuis un autre thread. Survit aux
        réouvertures de la caméra."""
        self._frame_callbacks.append(fn)

    def remove_frame_callback(self, fn) -> None:
        if fn in self._frame_callbacks:
            self._frame_callbacks.remove(fn)

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self._picam2:
            p, self._picam2 = self._picam2, None
            p.stop()
            # captures en attente (boucle d'aperçu, flux /ws/raw) : annulées,
            # sinon elles attendraient pour toujours une caméra refermée
            p.cancel_all_and_flush()
            p.close()
            log.info("Camera closed")

    def set_gain(self, gain: float) -> None:
        with self._lock:
            self.gain = max(1.0, min(self.profile.gain_max, gain))
            if self._picam2:
                self._picam2.set_controls({"AnalogueGain": self.gain})
        self._persist()
        log.info("Gain set to %.2f", self.gain)

    def set_gain_transient(self, gain: float) -> float:
        """Apply gain to the sensor without updating self.gain or persisting.
        Used by timelapse auto-gain so restore_preview_settings recovers the original value."""
        clamped = max(1.0, min(self.profile.gain_max, gain))
        with self._lock:
            if self._picam2:
                self._picam2.set_controls({"AnalogueGain": clamped})
        return clamped

    def set_orientation(self, orientation: int) -> None:
        """Orientation de l'image (0..3) : caméra rouverte avec le nouveau
        Transform."""
        with self._lock:
            self.orientation = int(orientation) & 3
            if self._picam2:
                self._close_locked()
                self._open_locked()
        self._persist()
        log.info("Orientation %d", self.orientation)

    def set_mode(self, name: str) -> None:
        """Switch the active raw/main sensor mode (crop size + binning)."""
        if self.profile.get_raw_mode(name).zone_driver and not self.zone_available:
            raise ValueError(f"{self.sensor} : mode {name} absent du driver installé")
        with self._lock:
            self.raw_mode = name
            if self._picam2 and name == "zone":
                # taille de la zone relevée par libcamera à l'ouverture seulement
                self._close_locked()
                self._open_locked()
            elif self._picam2:
                self._picam2.stop()
                # flux arrêté : position bornée pour ce mode, prise au démarrage
                self._write_zone_ctrls()
                self._picam2.configure(self._make_config())
                fd = self._frame_duration_us(self.exposure_us)
                self._picam2.set_controls({
                    "AnalogueGain": self.gain,
                    "ExposureTime": self.exposure_us,
                    "FrameDurationLimits": (fd, fd),
                    "AeEnable": False,
                    "AwbEnable": False,
                    "ColourGains": (self.wb_red, self.wb_blue),
                })
                self._picam2.start()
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
            sensor_ctrl.set_ctrl(self._subdev, cid, v)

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
        natifs, décalée de x, y depuis le centre) : caméra rouverte, seul
        moyen pour que libcamera voie la nouvelle taille."""
        zone = self.profile.zone
        if zone is None or not self.zone_available:
            raise ValueError(f"{self.sensor} : pas de fenêtre libre")
        size = []
        for v, lo, hi, st in zip((width, height), zone.roi_min, zone.roi_max, zone.roi_step):
            v = lo + round((max(lo, min(hi, int(v))) - lo) / st) * st
            size.append(min(v, hi - (hi - lo) % st))
        # le driver choisit le mode par la taille seule : éviter celles des
        # modes fixes (binnés surtout, champ double) ; sans fenêtre
        # horizontale, la taille lue est la pleine largeur × hauteur
        fixed = {m.size for m in self.profile.raw_modes if m.name != "zone"}
        i = 0 if zone.hw_x else 1
        hw = tuple(size) if zone.hw_x else (zone.array[0], size[1])
        if hw in fixed:
            size[i] += -zone.roi_step[i] if size[i] - zone.roi_step[i] >= zone.roi_min[i] else zone.roi_step[i]
        with self._lock:
            was_open = self._picam2 is not None
            self._close_locked()
            self.zone_size = (size[0], size[1])
            self.raw_mode = "zone"
            self.crop_offset = (int(x), int(y))
            if was_open:
                self._open_locked()
            else:
                self._write_zone_ctrls(roi=True)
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
            # taille livrée (après recadrage logiciel en largeur) : celle de l'aperçu
            "mode": mode.name, "size": list(mode.delivered_size),
            "analog": list(mode.analog) if mode.analog else None,
            "binned": mode.binned,
            # plein champ le plus léger (binné de préférence) pour choisir une zone
            "full_mode": min((m for m in self.profile.raw_modes if m.analog == zone.array),
                             key=lambda m: m.size[0] * m.size[1]).name,
        }

    def reset_mode_to_default(self) -> None:
        """Revenir (caméra fermée) au mode par défaut, persisté pour le
        prochain démarrage — repli quand le mode mémorisé ne s'alloue pas."""
        self.raw_mode = self.profile.raw_modes[0].name
        self._persist()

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
            if self._picam2:
                self._picam2.set_controls({
                    "Contrast":   self.contrast,
                    "Sharpness":  self.sharpness,
                    "Saturation": self.saturation,
                    "Brightness": self.brightness,
                    "NoiseReductionMode": self.noise_reduction,
                })
        self._persist()
        log.info("ISP controls: contrast=%.1f sharpness=%.1f saturation=%.1f brightness=%.2f NR=%d",
                 self.contrast, self.sharpness, self.saturation, self.brightness, self.noise_reduction)

    def set_wb(self, red: float, blue: float) -> None:
        with self._lock:
            self.wb_red = max(0.1, min(8.0, red))
            self.wb_blue = max(0.1, min(8.0, blue))
            if self._picam2:
                self._picam2.set_controls({"ColourGains": (self.wb_red, self.wb_blue)})
        self._persist()
        log.info("WB set R=%.2f B=%.2f", self.wb_red, self.wb_blue)

    def set_exposure_ms(self, ms: float) -> None:
        with self._lock:
            self.exposure_us = int(max(0.1, min(120000.0, ms)) * 1000)
            if self._picam2:
                fd = self._frame_duration_us(self.exposure_us)
                self._picam2.set_controls({
                    "ExposureTime": self.exposure_us,
                    "FrameDurationLimits": (fd, fd),
                })
        self._persist()
        log.info("Exposure set to %d µs", self.exposure_us)

    def capture_raw_with_settings(self, gain: float, exposure_ms: float) -> Any:
        """Capture one RAW frame with temporary settings, then restore."""
        with self._lock:
            if not self._picam2:
                raise RuntimeError("Camera not open")
            p = self._picam2
            exp_us = int(max(0.1, min(120000.0, exposure_ms)) * 1000)
            fd = self._frame_duration_us(exp_us)
            p.set_controls({
                "AnalogueGain": max(1.0, min(self.profile.gain_max, gain)),
                "ExposureTime": exp_us,
                "FrameDurationLimits": (fd, fd),
            })
            restore_gain = self.gain
            restore_exp_us = self.exposure_us
            restore_fd = self._frame_duration_us(self.exposure_us)
        # Blocking calls outside the lock so set_gain / set_exposure can proceed
        p.capture_arrays(["raw"])  # discard — wait for settings
        arrays, _meta = p.capture_arrays(["raw"])
        with self._lock:
            if self._picam2 is p:
                p.set_controls({
                    "AnalogueGain": restore_gain,
                    "ExposureTime": restore_exp_us,
                    "FrameDurationLimits": (restore_fd, restore_fd),
                })
        return self._apply_width_crop(arrays[0])

    def capture_frame_with_settings(self, gain: float, exposure_ms: float) -> Any:
        """Capture one frame with temporary settings, then restore preview settings."""
        with self._lock:
            if not self._picam2:
                raise RuntimeError("Camera not open")
            p = self._picam2
            exp_us = int(max(0.1, min(120000.0, exposure_ms)) * 1000)
            fd = self._frame_duration_us(exp_us)
            p.set_controls({
                "AnalogueGain": max(1.0, min(self.profile.gain_max, gain)),
                "ExposureTime": exp_us,
                "FrameDurationLimits": (fd, fd),
            })
            restore_gain = self.gain
            restore_exp_us = self.exposure_us
            restore_fd = self._frame_duration_us(self.exposure_us)
            main_config = p.camera_config["main"]
        # Blocking calls outside the lock
        p.capture_array("main")  # discard — wait for settings to apply
        frame = _main_to_bgr(main_config, p.capture_array("main"))
        with self._lock:
            if self._picam2 is p:
                p.set_controls({
                    "AnalogueGain": restore_gain,
                    "ExposureTime": restore_exp_us,
                    "FrameDurationLimits": (restore_fd, restore_fd),
                })
        return frame

    def capture_frame_full_res(self) -> Any:
        """Capture one ISP-processed frame at the sensor's native resolution.

        The live "main" stream is kept small (preview resolution) so it stays
        cheap to JPEG-encode continuously — see the preview capture loop.
        A single still capture can afford the cost of a real reconfigure:
        stop, switch "main" to the full native size, capture, then switch
        back. This briefly interrupts the live preview (~1-2s).
        """
        with self._lock:
            if not self._picam2:
                raise RuntimeError("Camera not open")
            p = self._picam2
            preview_config = self._make_config()
            full_config = self._full_res_config(buffer_count=2)
            fd = self._frame_duration_us(self.exposure_us)
            controls = {
                "AnalogueGain": self.gain,
                "ExposureTime": self.exposure_us,
                "FrameDurationLimits": (fd, fd),
                "AeEnable": False,
                "AwbEnable": False,
                "ColourGains": (self.wb_red, self.wb_blue),
                "Contrast":   self.contrast,
                "Sharpness":  self.sharpness,
                "Saturation": self.saturation,
                "Brightness": self.brightness,
                "NoiseReductionMode": self.noise_reduction,
            }
            p.stop()
            try:
                p.configure(full_config)
                p.set_controls(controls)
                p.start()
                p.capture_array("main")  # discard — let the new mode settle
                frame = _main_to_bgr(p.camera_config["main"], p.capture_array("main"))
            finally:
                # Must always leave the camera back in its preview config,
                # started — a bare `stop()`/`configure()` sequence without
                # this guarantee left the camera frozen (no exception, just
                # a stuck preview) the one time the full-res reconfigure hit
                # the CMA allocation issue mid-capture.
                try:
                    p.stop()
                    p.configure(preview_config)
                    p.set_controls(controls)
                    p.start()
                except Exception:
                    # The restore attempt hit the same CMA exhaustion right
                    # after the first failure — a further in-process retry
                    # just cascades (confirmed: buffers from a failed
                    # configure() aren't released until the process exits).
                    # Mark the camera as closed so status()/preview honestly
                    # report it as unavailable instead of silently freezing
                    # with a half-broken but "open" camera — only a full
                    # service restart can recover from here.
                    log.error("Camera restore-after-failure also failed — marking camera closed")
                    try:
                        p.close()
                    except Exception:
                        pass
                    self._picam2 = None
        return frame

    def apply_timelapse_settings(self) -> None:
        """Confirm stored settings are active on the sensor (drain pipeline).

        Captures at whatever raw_mode is currently selected — same as the
        live preview and raw_fits, no separate reconfigure. Previously this
        forced a jump to the sensor's true native resolution for isp_jpeg/
        isp_png sessions (independent of the selected mode), from back when
        "main" was always a small fixed size; now that "main" already mirrors
        the selected raw_mode (which can itself be "native" if that's what's
        wanted), forcing that extra reconfigure was both redundant and the
        single heaviest CMA allocation the app could make, causing spurious
        "Cannot allocate memory" failures on isp_jpeg timelapses while
        raw_fits (which never reconfigured) kept working fine.
        """
        with self._lock:
            if not self._picam2:
                raise RuntimeError("Camera not open")
            p = self._picam2
            exp_us = self.exposure_us
            fd = self._frame_duration_us(exp_us)
            p.set_controls({
                "AnalogueGain": self.gain,
                "ExposureTime": exp_us,
                "FrameDurationLimits": (fd, fd),
                "Contrast":   self.contrast,
                "Sharpness":  self.sharpness,
                "Saturation": self.saturation,
                "Brightness": self.brightness,
                "ColourGains": (self.wb_red, self.wb_blue),
                "NoiseReductionMode": self.noise_reduction,
            })
        tolerance = max(500, exp_us // 20)
        actual = 0
        for attempt in range(8):
            _, meta = p.capture_arrays(["raw"])
            actual = meta.get("ExposureTime", 0)
            if abs(actual - exp_us) <= tolerance:
                log.info(
                    "Timelapse settings confirmed after %d discard(s): "
                    "requested=%d µs actual=%d µs",
                    attempt + 1, exp_us, actual,
                )
                break
        else:
            log.warning(
                "Timelapse settings not confirmed after 8 frames "
                "(requested=%d µs, last actual=%d µs) — proceeding anyway",
                exp_us, actual,
            )

    def restore_preview_settings(self) -> None:
        """Restore persistent preview settings after a sequence or timelapse."""
        with self._lock:
            if not self._picam2:
                return
            p = self._picam2
            fd = self._frame_duration_us(self.exposure_us)
            p.set_controls({
                "AnalogueGain": self.gain,
                "ExposureTime": self.exposure_us,
                "FrameDurationLimits": (fd, fd),
                "Contrast":   self.contrast,
                "Sharpness":  self.sharpness,
                "Saturation": self.saturation,
                "Brightness": self.brightness,
                "ColourGains": (self.wb_red, self.wb_blue),
                "NoiseReductionMode": self.noise_reduction,
            })
        log.info("Preview settings restored: gain=%.2f exposure_us=%d", self.gain, self.exposure_us)

    def capture_raw(self) -> tuple[Any, dict[str, Any]]:
        with self._lock:
            if not self._picam2:
                raise RuntimeError("Camera not open")
            p = self._picam2
        # Release lock before the blocking picamera2 call so set_gain / set_exposure
        # and the preview loop are never serialised behind a long-exposure wait.
        arrays, metadata = p.capture_arrays(["raw"])
        return self._apply_width_crop(arrays[0]), metadata

    def capture_frame(self) -> Any:
        with self._lock:
            if not self._picam2:
                raise RuntimeError("Camera not open")
            p = self._picam2
            main_config = p.camera_config["main"]
        return _main_to_bgr(main_config, p.capture_array("main"))

    def status(self) -> dict[str, Any]:
        return {
            "sensor": self.sensor,
            "gain": self.gain,
            "gain_max": self.profile.gain_max,
            "exposure_us": self.exposure_us,
            "exposure_ms": self.exposure_us / 1000,
            "raw_mode": self.raw_mode,
            "raw_modes": [m.name for m in self.raw_modes],
            # Dimensions livrées de chaque mode (Live Stack : choix du mode et du ROI)
            "raw_modes_info": [
                {"name": m.name, "width": m.delivered_size[0], "height": m.delivered_size[1],
                 "binned": m.binned, "bits": bits_from_format(m.format)}
                for m in self.raw_modes
            ],
            "sensor_zone": self.zone_status(),
            "raw_size": list(self.raw_size),
            "wb_red": self.wb_red,
            "wb_blue": self.wb_blue,
            "contrast": self.contrast,
            "sharpness": self.sharpness,
            "saturation": self.saturation,
            "brightness": self.brightness,
            "noise_reduction": self.noise_reduction,
            "open": self._picam2 is not None,
        }

    def _persist(self) -> None:
        state = read_state()
        state.update({
            "gain": self.gain,
            "exposure_us": self.exposure_us,
            "raw_mode": self.raw_mode,
            "wb_red": self.wb_red,
            "wb_blue": self.wb_blue,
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
