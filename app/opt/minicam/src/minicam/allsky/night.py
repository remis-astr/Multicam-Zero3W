"""Traitement allsky d'une séquence timelapse sur la carte.

- Pendant la séquence : détection des traînées (satellites, météores,
  avions) sur chaque image enregistrée -> <session>/streaks.json et une
  vignette par traînée dans <session>/streaks/ (exemples à étiqueter pour un
  futur classifieur NPU).
- À la fin : timelapse MP4 par le moteur d'AllskyStudio (même rendu que sur
  le PC), avec débruitage NPU en option, en tâche de fond à basse priorité,
  une séquence à la fois -> <session>/timelapse.mp4 ; état dans
  session_info.json (« video » : queued / running / done / error).

Réglages du rendu : /var/lib/minicam/allsky_settings.json s'il existe (copie
de ~/.config/allsky_app/settings.json du PC), sinon ceux de
engine.DEFAULT_SETTINGS.
"""
from __future__ import annotations

import json
import logging
import math
import os
import queue
import shutil
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from minicam.allsky import engine, rowfix
from minicam.allsky.streaks import StreakDetector, continues_from

log = logging.getLogger(__name__)

ALLSKY_APP = Path(__file__).resolve().parents[3] / "allsky" / "allsky_app.py"
NPU_MODEL = Path(__file__).resolve().parents[3] / "npu" / "dncnn.nb"
# modèles appris dans npu/allsky du dépôt A7S (traînées, débruitage temporel RAW)
STREAK_MODEL = Path(__file__).resolve().parents[3] / "npu" / "streaknet.nb"
# même réseau, entrée 1088×1920 : poses 4K (demi-résolution) en une passe
STREAK_MODEL_4K = Path(__file__).resolve().parents[3] / "npu" / "streaknet_1088.nb"
TDENOISE_MODEL = Path(__file__).resolve().parents[3] / "npu" / "tdenoise.nb"
# DnCNN appris sur les JPEG développés à la capture (npu/denoise/train_jpeg.py) :
# s'il est installé, les nuits JPEG/PNG sont débruitées à la lecture (avant
# détection et rendu) au lieu de l'être après le rendu par dncnn.nb
JPEG_MODEL = Path(__file__).resolve().parents[3] / "npu" / "dncnn_jpeg.nb"
STREAK_ACCENT = 1.3     # traînées légèrement accentuées dans la vidéo débruitée
# vidéo : cadence, qualité (CRF de x264/x265) et codec choisis dans la page Timelapse
VIDEO_CODECS = {"h264": "H.264 (compatible partout)", "h265": "H.265 10 bits (meilleure qualité)"}
VIDEO_FPS = (12, 15, 24, 25, 30, 50, 60)
# ralenti du montage autour des météores : ×SLOW_FACTOR à SLOW_FLAT poses ou
# moins, retour progressif à la vitesse normale à SLOW_SPAN poses ; la pose du
# météore reste SLOW_HOLD_S à l'écran. Au plus SLOW_MAX_EVENTS, les plus
# brillants d'abord, pour qu'une nuit de fausses détections reste regardable.
# Un météore dure moins de METEOR_MAX_S : prolongé sur plus de poses que ça
# n'en couvre, c'est un avion ou un satellite ; sa détection peut avoir des trous
# de SLOW_LINK poses. Une traînée encore là aux mêmes pixels sur une pose voisine
# (plus de SLOW_FIXED_RATIO de son contraste) est un objet fixe.
SLOW_FACTOR = 4
SLOW_FLAT = 2
SLOW_SPAN = 5
SLOW_HOLD_S = 1.0
METEOR_MAX_S = 1.0
SLOW_MAX_EVENTS = 10
SLOW_MIN_BRIGHTNESS = 40.0       # FITS 12 bits
SLOW_MIN_BRIGHTNESS_JPEG = 8.0   # JPEG 8 bits étirés
SLOW_LINK = 5
# un météore à profil régulier ou la pose suivante d'un météore à cheval sont
# classés « satellite » : acceptés assez longs, un vrai satellite sort par la durée
SLOW_SATELLITE_MIN_LEN = 100     # px pleine résolution
# fond du ciel changeant de plus de ça d'une pose à l'autre : phares sur les
# fils, aube. Un météore ne change pas le fond (≤ 6 % mesuré, 14 % et plus sinon).
SLOW_LIGHT_JUMP = 0.10
SLOW_FIXED_RATIO = 0.5


def _half_res(s: dict) -> tuple:
    """Segment de streaks.json (pleine résolution) à l'échelle de la détection."""
    return (s["x1"] / 2, s["y1"] / 2, s["x2"] / 2, s["y2"] / 2)


def _poses_seen(s: dict, by_frame: dict[int, list[tuple]]) -> int:
    """Nombre de poses, trous compris, où la traînée s se prolonge sur la même droite."""
    ends = []
    for step in (1, -1):
        seg, f = _half_res(s), s["frame"]
        while True:
            nxt = next(((f + step * k, w) for k in range(1, SLOW_LINK + 1)
                        for w in by_frame.get(f + step * k, ())
                        if continues_from(seg, w, k) or continues_from(w, seg, k)), None)
            if nxt is None:
                break
            f, seg = nxt
        ends.append(f)
    return ends[0] - ends[1] + 1


def _trail_contrast(gray: np.ndarray, s: dict) -> float:
    """Contraste de l'image (demi-résolution) le long du segment s, par rapport
    à deux bandes parallèles de chaque côté."""
    x1, y1, x2, y2 = _half_res(s)
    length = max(math.hypot(x2 - x1, y2 - y1), 1.0)
    t = np.linspace(0.0, 1.0, max(int(length), 2))
    nx, ny = (y1 - y2) / length, (x2 - x1) / length

    def line(offset: float) -> np.ndarray:
        xs = np.rint(x1 + t * (x2 - x1) + offset * nx).astype(int)
        ys = np.rint(y1 + t * (y2 - y1) + offset * ny).astype(int)
        ok = (xs >= 0) & (xs < gray.shape[1]) & (ys >= 0) & (ys < gray.shape[0])
        return gray[ys[ok], xs[ok]]

    on = np.concatenate([line(o) for o in (-1, 0, 1)])
    off = np.concatenate([line(o) for o in (-8, -6, 6, 8)])
    return float(np.median(on) - np.median(off)) if on.size and off.size else 0.0


def _is_fixed(s: dict, load) -> bool:
    """La traînée s est déjà là aux mêmes pixels sur une pose voisine."""
    img = load(s["frame"])
    here = _trail_contrast(img, s) if img is not None else 0.0
    if here <= 0:
        return False
    return any(g is not None and _trail_contrast(g, s) > SLOW_FIXED_RATIO * here
               for g in (load(s["frame"] - 1), load(s["frame"] + 1)))


def _light_changed(frame: int, load) -> bool:
    """Le fond du ciel saute entre cette pose et une voisine."""
    here = load(frame)
    if here is None:
        return False
    sky = float(np.median(here[::8, ::8]))
    for g in (load(frame - 1), load(frame + 1)):
        if g is not None:
            other = float(np.median(g[::8, ::8]))
            if abs(sky - other) > SLOW_LIGHT_JUMP * max(sky, other):
                return True
    return False


def _slow_candidate(s: dict, min_brightness: float) -> bool:
    if s.get("brightness", 0) < min_brightness:
        return False
    return s.get("kind") == "météore" or (
        s.get("kind") == "satellite"
        and math.hypot(s["x2"] - s["x1"], s["y2"] - s["y1"]) >= SLOW_SATELLITE_MIN_LEN)


def _frame_loader(session_dir: Path):
    """numéro de fichier -> image grise en demi-résolution, ou None."""
    files = {int(f.stem): f for f in session_dir.iterdir()
             if f.stem.isdigit() and f.suffix.lower() in (".fits", ".jpg", ".png")}
    fits_files = [f for f in files.values() if f.suffix.lower() == ".fits"]
    fix_rows = bool(fits_files) and rowfix.wanted(_fits_instrument(fits_files[0]))

    def load(frame: int) -> np.ndarray | None:
        f = files.get(frame)
        try:
            if f is None:
                return None
            if f.suffix.lower() == ".fits":
                from astropy.io import fits
                raw = fits.getdata(f).astype(np.uint16)
                raw = rowfix.correct_u16(raw) if fix_rows else raw
                h, w = raw.shape[0] // 2 * 2, raw.shape[1] // 2 * 2
                return raw[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3), dtype=np.float32)
            g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            return None if g is None else cv2.resize(
                g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA).astype(np.float32)
        except (OSError, ValueError):
            return None
    return load


def slow_repeats(streaks: list[dict], fps: int, exposure_s: float = 1.0, load=None,
                 min_brightness: float = SLOW_MIN_BRIGHTNESS) -> dict[int, int]:
    """Ralenti d'après streaks.json : {numéro de fichier : nombre d'écritures}.
    Une détection à moins de SLOW_SPAN poses d'un événement retenu en fait partie.
    load(numéro) rend l'image grise en demi-résolution, pour écarter les objets fixes."""
    by_frame: dict[int, list[tuple]] = {}
    for s in streaks:
        by_frame.setdefault(s["frame"], []).append(_half_res(s))
    max_poses = math.ceil(METEOR_MAX_S / max(exposure_s, 0.01)) + 1  # à cheval sur deux poses
    found = sorted((s for s in streaks if _slow_candidate(s, min_brightness)
                    and _poses_seen(s, by_frame) <= max_poses),
                   key=lambda s: s["brightness"], reverse=True)
    cache: dict[int, np.ndarray | None] = {}

    def cached(frame: int) -> np.ndarray | None:
        if frame not in cache:
            cache[frame] = load(frame)
        return cache[frame]

    events: list[int] = []
    for s in found:
        if len(events) < SLOW_MAX_EVENTS and all(abs(s["frame"] - e) > SLOW_SPAN for e in events) \
                and not (load and (_is_fixed(s, cached) or _light_changed(s["frame"], cached))):
            events.append(s["frame"])
    hold = max(SLOW_FACTOR, round(fps * SLOW_HOLD_S))
    repeats: dict[int, int] = {}
    for e in events:
        for d in range(-SLOW_SPAN + 1, SLOW_SPAN):
            a = abs(d)
            r = hold if a == 0 else SLOW_FACTOR if a <= SLOW_FLAT else \
                round(1 + (SLOW_FACTOR - 1) * (SLOW_SPAN - a) / (SLOW_SPAN - SLOW_FLAT))
            repeats[e + d] = max(repeats.get(e + d, 1), r)
    return repeats


def video_opts(d: dict | None) -> dict:
    """Options vidéo validées (valeurs inconnues -> défauts : 25 i/s, CRF 18, H.264,
    pas de traînée). ema = α de la moyenne glissante exponentielle des images
    linéaires (après débruitage, avant étirement) : 1 = aucune, plus petit = traînée
    plus longue. rem = effacement par pose de la rémanence (traînée « comète »,
    séquences FITS) : 0 = aucune ; exclusive de l'EMA."""
    d = d or {}
    try:
        fps = int(d.get("video_fps", 25))
    except (TypeError, ValueError):
        fps = 25
    try:
        crf = int(d.get("video_crf", 18))
    except (TypeError, ValueError):
        crf = 18
    try:
        ema = float(d.get("video_ema", 1.0))
    except (TypeError, ValueError):
        ema = 1.0
    try:
        rem = float(d.get("video_rem", 0.0))
    except (TypeError, ValueError):
        rem = 0.0
    rem = round(min(max(rem, 0.0), 0.98), 3)
    codec = d.get("video_codec", "h264")
    try:
        stamp = bool(int(d.get("video_stamp", 1)))
    except (TypeError, ValueError):
        stamp = True
    try:
        slow = bool(int(d.get("video_slow", 0)))
    except (TypeError, ValueError):
        slow = False
    return {"fps": fps if fps in VIDEO_FPS else 25, "crf": min(max(crf, 10), 35),
            "codec": codec if codec in VIDEO_CODECS else "h264",
            "ema": 1.0 if rem > 0 else round(min(max(ema, 0.05), 1.0), 3), "rem": rem,
            "stamp": stamp, "slow": slow}
SETTINGS = Path("/var/lib/minicam/allsky_settings.json")
# mode « événements seulement » : seules sont écrites les poses autour d'une
# détection d'un type choisi (EVENT_CONTEXT avant et après) et une pose de
# fond toutes les EVENT_BACKGROUND_S secondes (petit timelapse de la nuit)
EVENT_KINDS = ("avion", "météore", "satellite")
EVENT_CONTEXT = 5
EVENT_BACKGROUND_S = 60.0
# zone d'exclusion des traînées (page Timelapse) : PNG en niveaux de gris,
# blanc = exclu, EXCLUSION_GRID cases étirées sur l'image entière ; la zone
# actuelle sert à la capture comme aux rejeux, copiée dans la séance pour mémoire
EXCLUSION = Path("/var/lib/minicam/streak_exclusion.png")
EXCLUSION_NAME = "streak_exclusion.png"
EXCLUSION_GRID = (192, 108)


def load_exclusion(path: Path) -> np.ndarray | None:
    """Grille booléenne de la zone (None : pas de fichier, illisible ou vide)."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.exists() else None
    if m is None or not (m > 127).any():
        return None
    return m > 127

_CV2_BAYER_BGR = {"RGGB": cv2.COLOR_BayerBG2BGR, "BGGR": cv2.COLOR_BayerRG2BGR,
                  "GRBG": cv2.COLOR_BayerGB2BGR, "GBRG": cv2.COLOR_BayerGR2BGR}


def npu_model_available(path: Path = NPU_MODEL) -> bool:
    return path.exists() and os.path.exists("/dev/vipcore")


def _streak_detector() -> StreakDetector:
    """StreakNet sur le NPU si son modèle est installé, sinon Hough."""
    if npu_model_available(STREAK_MODEL):
        try:
            from minicam.allsky.npu import NbgModel
            return StreakDetector(model=NbgModel(str(STREAK_MODEL)),
                                  big_model=str(STREAK_MODEL_4K) if STREAK_MODEL_4K.exists() else None)
        except Exception:
            log.exception("[allsky] StreakNet indisponible, détection par Hough")
    return StreakDetector()


def _update_info(session_dir: Path, **kv) -> None:
    f = session_dir / "session_info.json"
    try:
        info = json.loads(f.read_text()) if f.exists() else {}
    except Exception:
        info = {}
    if kv.get("video") in ("running", "done"):
        info.pop("video_error", None)     # erreur d'une tentative précédente
    info.update(kv)
    f.write_text(json.dumps(info))


class NightSession:
    def __init__(self, session_dir: Path, bayer: str, options: dict) -> None:
        self.dir = session_dir
        self.bayer = bayer
        self.video = bool(options.get("allsky_video"))
        self.denoise = bool(options.get("allsky_denoise")) and (
            npu_model_available() or npu_model_available(TDENOISE_MODEL))
        # le mode « événements » a besoin de la détection, le débruitage
        # temporel aussi (traînées protégées, sinon fondues sur 5 poses)
        self.streaks = bool(options.get("allsky_streaks") or options.get("allsky_events_only")
                            or self.denoise)
        self.video_opts = video_opts(options)
        self.detector = _streak_detector() if self.streaks else None
        if self.detector is not None:
            self.detector.exclude = load_exclusion(EXCLUSION)
            own = session_dir / EXCLUSION_NAME
            if self.detector.exclude is not None:
                shutil.copyfile(EXCLUSION, own)
            else:
                own.unlink(missing_ok=True)
        self.found: list[dict] = []
        self._lock = threading.Lock()
        self.events = bool(options.get("allsky_events_only")) and self.detector is not None
        kinds = options.get("allsky_event_kinds")
        self.event_kinds = set(kinds if isinstance(kinds, list) and kinds else EVENT_KINDS)
        self._before: deque = deque(maxlen=EVENT_CONTEXT)   # (idx, chemin, octets) en attente
        self._after = 0
        self._last_bg = -EVENT_BACKGROUND_S
        self.saved = 0
        info = {"allsky": {"video": self.video, "denoise": self.denoise, "streaks": self.streaks},
                "video_opts": self.video_opts}
        if self.events:
            info["events_only"] = sorted(self.event_kinds)
        _update_info(session_dir, **info)

    def save(self, idx: int, path: Path, data: bytes,
             raw: np.ndarray | None = None, bgr: np.ndarray | None = None) -> None:
        """Pose encodée (`data`, à écrire dans `path`) : analysée, puis écrite
        tout de suite, ou en mode « événements » gardée en attente et écrite
        seulement si une traînée d'un type choisi arrive dans les EVENT_CONTEXT
        poses suivantes."""
        if not self.events:
            path.write_bytes(data)
            self.saved += 1
            self.on_frame(idx, raw=raw, bgr=bgr)
            return
        kinds = self.on_frame(idx, raw=raw, bgr=bgr)
        now = time.monotonic()
        if self.event_kinds.intersection(kinds):
            for i, p, d in self._before:
                if i >= idx - EVENT_CONTEXT:
                    p.write_bytes(d)
                    self.saved += 1
            self._before.clear()
            self._after = EVENT_CONTEXT
        elif self._after > 0:
            self._after -= 1
        elif now - self._last_bg >= EVENT_BACKGROUND_S:
            self._last_bg = now
        else:
            self._before.append((idx, path, data))
            return
        path.write_bytes(data)
        self.saved += 1

    def on_frame(self, idx: int, raw: np.ndarray | None = None, bgr: np.ndarray | None = None) -> list[str]:
        """Image de la séquence : RAW uint16 (Bayer) ou BGR 8 bits -> types des
        traînées retenues."""
        if self.detector is None:
            return []
        try:
            img = bgr if bgr is not None else cv2.cvtColor(raw, _CV2_BAYER_BGR[self.bayer])
            with self._lock:
                streaks = self.detector.add(img)
            if not streaks:
                return []
            (self.dir / "streaks").mkdir(exist_ok=True)
            for k, s in enumerate(streaks):
                name = f"{idx:08d}_{k}_{s.kind}.jpg"
                c = s.crop.astype(np.float32)
                lo, hi = np.percentile(c, (1, 99.8))
                c = np.clip((c - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.5
                cv2.imwrite(str(self.dir / "streaks" / name), (c * 255).astype(np.uint8),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                self.found.append(dict(frame=idx, kind=s.kind, crop=name,
                                       x1=s.x1, y1=s.y1, x2=s.x2, y2=s.y2,
                                       length=round(s.length), angle=round(s.angle, 1),
                                       brightness=round(s.brightness, 1),
                                       profile_cv=round(s.profile_cv, 2), gaps=round(s.gaps, 2),
                                       continues=s.continues))
            (self.dir / "streaks.json").write_text(json.dumps(self.found))
            return [s.kind for s in streaks]
        except Exception:
            log.exception("[allsky] traînées, image %d", idx)
            return []

    def finish(self) -> None:
        counts: dict[str, int] = {}
        for s in self.found:
            counts[s["kind"]] = counts.get(s["kind"], 0) + 1
        _update_info(self.dir, streak_counts=counts,
                     disturbed_frames=self.detector.disturbed if self.detector else 0,
                     fixed_streaks=self.detector.fixed if self.detector else 0,
                     excluded_streaks=self.detector.excluded if self.detector else 0,
                     **({"saved_frames": self.saved} if self.events else {}))
        if self.detector is not None:
            self.detector.close()
        if self.video:
            queue_video(self.dir, self.bayer, self.denoise, self.video_opts)


def reset_interrupted(root: Path) -> None:
    """Au démarrage du service : rejeu ou montage resté « en cours » (service
    redémarré pendant le travail) -> marqué interrompu, restes effacés."""
    if not root.exists():
        return
    for d in root.iterdir():
        f = d / "session_info.json"
        if not f.exists():
            continue
        try:
            info = json.loads(f.read_text())
        except Exception:
            continue
        kv = {}
        if info.get("video") in ("running", "queued"):
            kv.update(video="error", video_error="interrompu (redémarrage du service)")
        if info.get("replay") not in (None, "done", "error"):
            kv.update(replay="error", replay_error="interrompu (redémarrage du service)")
        if kv:
            _update_info(d, **kv)
            shutil.rmtree(d / ".denoised", ignore_errors=True)
            (d / "timelapse.part.mp4").unlink(missing_ok=True)
            log.info("[allsky] %s : travail interrompu par un redémarrage", d.name)


# --- rejeu d'une session enregistrée (détection + vidéo) --------------------
_replay_lock = threading.Lock()


def session_bayer(session_dir: Path, default: str) -> str:
    """Ordre Bayer des FITS de la session (en-tête BAYERPAT), sinon `default`."""
    f = next(iter(sorted(session_dir.glob("[0-9]*.fits"))), None)
    if f is not None:
        try:
            from astropy.io import fits
            return str(fits.getheader(f).get("BAYERPAT", default)).strip() or default
        except Exception:
            pass
    return default


def replay_session(session_dir: Path, bayer: str, denoise: bool, opts: dict | None = None) -> bool:
    """Refait la détection des traînées d'une session enregistrée (ici ou sur un
    autre appareil, dans l'ordre des images, avec le détecteur actuel), puis
    monte la vidéo. Un rejeu à la fois ; False si un rejeu est déjà en cours."""
    if not _replay_lock.acquire(blocking=False):
        return False
    _update_info(session_dir, replay="0/?")
    threading.Thread(target=_replay, args=(session_dir, bayer, denoise, video_opts(opts)),
                     name="allsky-replay", daemon=True).start()
    return True


def _replay(session_dir: Path, bayer: str, denoise: bool, opts: dict) -> None:
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except OSError:
        pass
    try:
        frames = sorted((f for f in session_dir.iterdir()
                         if f.stem.isdigit() and f.suffix.lower() in (".fits", ".jpg", ".png")),
                        key=lambda f: int(f.stem))
        shutil.rmtree(session_dir / "streaks", ignore_errors=True)
        (session_dir / "streaks.json").unlink(missing_ok=True)
        ns = NightSession(session_dir, bayer, {"allsky_streaks": True, "allsky_video": True,
                                                "allsky_denoise": denoise,
                                                **{f"video_{k}": v for k, v in opts.items()}})
        for k, f in enumerate(frames, 1):
            if f.suffix.lower() == ".fits":
                from astropy.io import fits
                ns.on_frame(int(f.stem), raw=fits.getdata(f).astype(np.uint16))
            else:
                img = cv2.imread(str(f), cv2.IMREAD_COLOR)
                if img is not None:
                    ns.on_frame(int(f.stem), bgr=img)
            if k % 10 == 0 or k == len(frames):
                _update_info(session_dir, replay=f"{k}/{len(frames)}")
        _update_info(session_dir, replay="done")
        ns.finish()
    except Exception as e:
        log.exception("[allsky] rejeu de %s", session_dir)
        _update_info(session_dir, replay="error", replay_error=str(e)[:300])
    finally:
        _replay_lock.release()


# --- montage vidéo : une file, un thread à basse priorité ------------------
_jobs: queue.Queue = queue.Queue()
_worker: threading.Thread | None = None
_app = None


def queue_video(session_dir: Path, bayer: str, denoise: bool, opts: dict | None = None) -> None:
    global _worker
    opts = video_opts({f"video_{k}": v for k, v in opts.items()} if opts else None)
    _update_info(session_dir, video="queued", video_opts=opts)
    _jobs.put((session_dir, bayer, denoise, opts))
    if _worker is None or not _worker.is_alive():
        _worker = threading.Thread(target=_video_worker, name="allsky-video", daemon=True)
        _worker.start()


# Montage : mémoire de Python au-delà de son niveau de départ, par pixel de
# vidéo (mesuré 01/11, 4K H264 : +1,2 Go ; images 16 bits en H265 : ×2)
_VIDEO_PY_BYTES_PX = 150


def _video_headroom_gb() -> float | None:
    """Mémoire encore utilisable par le service : la plus petite de
    MemAvailable et de la marge de son cgroup (MemoryMax − mémoire anonyme)."""
    vals = []
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                vals.append(int(line.split()[1]) / 1e6)
    except OSError:
        pass
    try:
        cg = open("/proc/self/cgroup").read().strip().split("::")[-1]
        d = Path("/sys/fs/cgroup") / cg.lstrip("/")
        mx = (d / "memory.max").read_text().strip()
        if mx != "max":
            anon = next(int(l.split()[1]) for l in (d / "memory.stat").read_text().splitlines()
                        if l.startswith("anon "))
            vals.append((int(mx) - anon) / 1e9)
    except (OSError, StopIteration, ValueError):
        pass
    return min(vals) if vals else None


def _fit_codec(app, codec: str, w: int, h: int) -> str:
    """H265 → H264 quand le montage H265 ne tient pas en mémoire (4K sur
    l'A7S : x265 ≈ 1,9 Go + images 16 bits ; tué par MemoryMax le 01/11)."""
    if codec != "h265" or not w or not h:
        return codec
    need = app._encoder_mem_gb("h265", w, h) + 2 * _VIDEO_PY_BYTES_PX * w * h / 1e9
    room = _video_headroom_gb()
    if room is not None and need > 0.9 * room:
        log.warning("[allsky] H265 %dx%d : %.1f Go nécessaires, %.1f disponibles → H264",
                    w, h, need, room)
        return "h264"
    return codec


def _fits_instrument(f: Path) -> str:
    try:
        from astropy.io import fits
        return str(fits.getheader(f).get("INSTRUME", "")).strip()
    except Exception:
        return ""


def _video_size(files: list[Path], settings: dict) -> tuple[int, int]:
    """Taille de la vidéo (FITS : en-tête ; réduite par video_max_width)."""
    w = h = 0
    if files and files[0].suffix.lower() == ".fits":
        try:
            from astropy.io import fits
            hd = fits.getheader(files[0])
            w, h = int(hd["NAXIS1"]), int(hd["NAXIS2"])
        except Exception:
            return 0, 0
    mw = settings.get("video_max_width", "Native")
    if w and mw not in (None, "", "Native") and int(mw) < w:
        h, w = round(h * int(mw) / w), int(mw)
    return w, h


def _video_worker() -> None:
    global _app
    # nice 10 pour ce thread et ceux qu'il crée (pools d'AllskyStudio, ffmpeg)
    try:
        os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)
    except OSError:
        pass
    while True:
        session_dir, bayer, denoise, opts = _jobs.get()
        t0 = time.monotonic()
        model = None
        in_model = None
        tmp = None
        try:
            if _app is None:
                _app = engine.load(str(ALLSKY_APP))
            settings = json.loads(SETTINGS.read_text()) if SETTINGS.exists() else {}
            # l'ordre Bayer est celui du capteur branché, jamais celui des
            # réglages copiés du PC (faits pour un autre capteur peut-être)
            settings["fits_pattern"] = bayer
            settings["fits_bayer"] = True
            settings["fps"] = opts["fps"]
            settings["video_crf"] = opts["crf"]
            settings["video_codec"] = VIDEO_CODECS[opts["codec"]]
            settings["use_ema"] = opts["ema"] < 1.0
            settings["alpha"] = opts["ema"]
            # date et heure de chaque pose en bas à droite (heure d'écriture du fichier)
            settings["timestamp"] = opts.get("stamp", True)
            _update_info(session_dir, video="running")
            try:
                sinfo = json.loads((session_dir / "session_info.json").read_text())
            except Exception:
                sinfo = {}
            if opts.get("slow"):
                try:
                    streaks = json.loads((session_dir / "streaks.json").read_text())
                except (OSError, ValueError):
                    streaks = []
                settings["slow_repeats"] = slow_repeats(streaks, opts["fps"],
                                                        sinfo.get("exposure_ms", 1000.0) / 1000,
                                                        _frame_loader(session_dir),
                                                        SLOW_MIN_BRIGHTNESS if any(session_dir.glob("[0-9]*.fits"))
                                                        else SLOW_MIN_BRIGHTNESS_JPEG)
            if sinfo.get("tone_curve", "gamma") != "gamma":
                # JPEG/PNG déjà étirés à la capture : pas de second étirement
                # (ni saturation supplémentaire)
                settings["r_stretch"] = "Aucun (linéaire)"
                settings["r_saturation"] = 1.0
            src = engine.frames_dir(str(session_dir))
            fits_files = sorted(session_dir.glob("[0-9]*.fits"))
            tdenoise = denoise and npu_model_available(TDENOISE_MODEL)
            fix_rows = bool(fits_files) and rowfix.wanted(_fits_instrument(fits_files[0]))
            if fix_rows:
                _update_info(session_dir, rowfix=True)
            if fits_files and (tdenoise or opts["rem"] > 0 or fix_rows):
                # séquence RAW : bandes de lignes retirées (IMX678), débruitage
                # temporel des FITS (traînées protégées et accentuées) et/ou
                # rémanence, puis montage de ces FITS
                from minicam.allsky.npu import NbgModel
                from minicam.allsky.tdenoise import SequenceDenoiser
                tmp = session_dir / ".denoised"
                tmodel = NbgModel(str(TDENOISE_MODEL)) if tdenoise else None
                try:
                    def progress(k: int, n: int) -> None:
                        if k % 20 == 0 or k == n:
                            _update_info(session_dir, denoise_progress=f"{k}/{n}")
                    SequenceDenoiser(tmodel, fits_files, session_dir / "streaks.json",
                                     STREAK_ACCENT, rowfix=fix_rows).write_all(tmp, progress, opts["rem"])
                finally:
                    if tmodel is not None:
                        tmodel.close()
                src = str(tmp)
            elif denoise and not fits_files and npu_model_available(JPEG_MODEL):
                from minicam.allsky.npu import NbgModel
                in_model = NbgModel(str(JPEG_MODEL))
            elif denoise and npu_model_available():
                from minicam.allsky.npu import NbgModel
                model = NbgModel(str(NPU_MODEL))
            codec = _fit_codec(_app, opts["codec"], *_video_size(fits_files, settings))
            if codec != opts["codec"]:
                settings["video_codec"] = VIDEO_CODECS[codec]
                _update_info(session_dir, video_codec_used=codec)
            out = session_dir / "timelapse.mp4"
            # fichier temporaire : un montage interrompu ne détruit pas la vidéo précédente
            part = session_dir / "timelapse.part.mp4"
            engine.night_video(_app, src, str(part), settings, denoise=model, denoise_input=in_model)
            os.replace(part, out)
            _update_info(session_dir, video="done", video_s=round(time.monotonic() - t0, 1))
            log.info("[allsky] %s : vidéo en %.0f s", out, time.monotonic() - t0)
        except Exception as e:
            log.exception("[allsky] vidéo de %s", session_dir)
            _update_info(session_dir, video="error", video_error=str(e)[:300])
        finally:
            if model is not None:
                model.close()
            if in_model is not None:
                in_model.close()
            if tmp is not None:
                shutil.rmtree(tmp, ignore_errors=True)
