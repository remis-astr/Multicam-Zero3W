"""Orientation par libcamera (Transform) : ordre Bayer du RAW et sens de l'image.

Pour chaque Transform (0 aucun, 1 miroir H, 2 miroir V, 3 = 180°) : format
RAW annoncé par libcamera après configure(), image RAW (moyenne de N), puis
- sens : plan vert comparé à celui de la référence (Transform 0) passé par
  les quatre retournements numpy ; le meilleur doit être celui demandé ;
- Bayer : moyenne de chaque site 2×2 comparée à celles de la référence
  (moyennes globales inchangées par un retournement) : couleur du site (0,0).
Référence : ordre Bayer du profil Multicam (IMX477 : BGGR, vérifié contre
l'ISP). Scène fixe et colorée devant l'objectif (lumière chaude : R ≠ B).
Lancer sur le Pi, minicam-api arrêté :
  sudo systemctl stop minicam-api
  python3 flip_check.py [taille, ex. 1920x1080] [format, ex. SRGGB10_CSI2P]
  sudo systemctl start minicam-api
"""
import sys

import numpy as np
from libcamera import Transform
from picamera2 import Picamera2

sys.path.insert(0, "/opt/minicam/src")
from minicam.api.routes_capture import unpack_raw  # noqa: E402

SIZE = tuple(int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "1920x1080").split("x"))
FMT = sys.argv[2] if len(sys.argv) > 2 else "SRGGB10_CSI2P"
BITS = 10 if "10" in FMT else 12
N = 4
SITES = ("00", "01", "10", "11")
FLIPS = {0: lambda a: a, 1: lambda a: a[:, ::-1], 2: lambda a: a[::-1, :], 3: lambda a: a[::-1, ::-1]}


def grab(t):
    cam = Picamera2()
    cfg = cam.create_video_configuration(main={"size": (640, 360)}, raw={"format": FMT, "size": SIZE},
                                         display=None, buffer_count=4,
                                         transform=Transform(hflip=t & 1, vflip=(t >> 1) & 1))
    cam.configure(cfg)
    fmt = cam.camera_configuration()["raw"]["format"]
    cam.set_controls({"AeEnable": False, "ExposureTime": 20000, "AnalogueGain": 2.0})
    cam.start()
    for _ in range(6):
        cam.capture_arrays(["raw"])
    w, h = cam.camera_configuration()["raw"]["size"]
    acc = np.zeros((h, w), np.float64)
    for _ in range(N):
        acc += unpack_raw(cam.capture_arrays(["raw"])[0][0], BITS, w)
    cam.stop()
    cam.close()
    return fmt, acc / N


def sites(a):
    return np.array([a[0::2, 0::2].mean(), a[0::2, 1::2].mean(),
                     a[1::2, 0::2].mean(), a[1::2, 1::2].mean()])


def green(a):
    return (a[0::2, 1::2] + a[1::2, 0::2]) / 2


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


ref = ref_s = None
for t in range(4):
    fmt, raw = grab(t)
    g, s = green(raw), sites(raw)
    if ref is None:
        ref, ref_s = g, s
    best = max(FLIPS, key=lambda k: ncc(g, FLIPS[k](ref)))
    match = [SITES[int(np.argmin(np.abs(ref_s - v)))] for v in s]
    print(f"Transform {t}: format {fmt}  sites {np.round(s, 1)}  ~ ref {match}  "
          f"sens = retournement {best} ({ncc(g, FLIPS[best](ref)):.3f})")
print("référence (Transform 0) : sites", np.round(ref_s, 1))
