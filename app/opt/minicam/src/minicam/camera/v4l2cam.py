"""Capture RAW V4L2 directe sur la Radxa Zero 3W (RK3566, rkcif), sans libcamera.

Chaîne : capteur -> csi2-dphy0 -> mipi-csi2 -> rkcif (stream_cif_mipi_id0,
/dev/video0), sans ISP. Adapté de la capture de Multicam A7S (VIN Allwinner).

Séquence :
  1. format du capteur sur son subdev (VIDIOC_SUBDEV_S_FMT : taille + code
     Bayer 10 ou 12 bits) : rkcif lit le format du capteur, pas l'inverse ;
  2. RKCIF_CMD_SET_CSI_MEMORY_MODE = WORD_LOW_ALIGN : chaque pixel sur
     16 bits aligné à droite (0..4095 en 12 bits). Par défaut rkcif empaquette
     les pixels (« compact »), ce qui demanderait un dépaquetage logiciel ;
  3. S_FMT MPLANE -> REQBUFS/QBUF -> STREAMON -> DQBUF/QBUF.

Chaque image est copiée dans un tableau numpy et le tampon rendu tout de
suite au driver : les appelants peuvent garder l'image aussi longtemps
qu'ils veulent.

Pose et gain se règlent sur le subdev du capteur (/dev/v4l-subdevN).
Tailles et numéros d'ioctl : aarch64 (linux/videodev2.h, v4l2-subdev.h,
rkcif-config.h du noyau 6.1 vendor).
"""
from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import select
import struct
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VIDIOC_G_FMT = 0xC0D05604
VIDIOC_S_FMT = 0xC0D05605
VIDIOC_REQBUFS = 0xC0145608
VIDIOC_QUERYBUF = 0xC0585609
VIDIOC_QBUF = 0xC058560F
VIDIOC_DQBUF = 0xC0585611
VIDIOC_STREAMON = 0x40045612
VIDIOC_STREAMOFF = 0x40045613
VIDIOC_G_CTRL = 0xC008561B
VIDIOC_S_CTRL = 0xC008561C
VIDIOC_QUERYCTRL = 0xC0445624
VIDIOC_G_EXT_CTRLS = 0xC0205647
VIDIOC_SUBDEV_G_FMT = 0xC0585604
VIDIOC_SUBDEV_S_FMT = 0xC0585605
# _IOW('V', BASE_VIDIOC_PRIVATE + 1, int), BASE_VIDIOC_PRIVATE = 192
RKCIF_CMD_SET_CSI_MEMORY_MODE = 0x400456C1
CSI_LVDS_MEM_WORD_LOW_ALIGN = 1

V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE = 9
V4L2_MEMORY_MMAP = 1
V4L2_MEMORY_USERPTR = 2
V4L2_FIELD_NONE = 1
V4L2_SUBDEV_FORMAT_ACTIVE = 1

V4L2_CID_EXPOSURE = 0x00980911
V4L2_CID_HFLIP = 0x00980914
V4L2_CID_VFLIP = 0x00980915
V4L2_CID_VBLANK = 0x009E0901
V4L2_CID_HBLANK = 0x009E0902
V4L2_CID_ANALOGUE_GAIN = 0x009E0903
V4L2_CID_TEST_PATTERN = 0x009F0903

FOURCC = {
    12: {"RGGB": 0x32314752, "BGGR": 0x32314742,   # 'RG12' 'BG12'
         "GRBG": 0x32314142, "GBRG": 0x32314247},  # 'BA12' 'GB12'
    10: {"RGGB": 0x30314752, "BGGR": 0x30314742,   # 'RG10' 'BG10'
         "GRBG": 0x30314142, "GBRG": 0x30314247},  # 'BA10' 'GB10'
}
# MEDIA_BUS_FMT_S????1x_1X1x (linux/media-bus-format.h)
MBUS = {
    12: {"RGGB": 0x3012, "BGGR": 0x3008, "GRBG": 0x3011, "GBRG": 0x3010},
    10: {"RGGB": 0x300F, "BGGR": 0x3007, "GRBG": 0x300A, "GBRG": 0x300E},
}

_FMT_SIZE = 208
_SUBDEV_FMT_SIZE = 88
_BUF_SIZE = 88
_PLANE_SIZE = 64
_PAGE = 4096


def find_subdev(prefix: str) -> str | None:
    """/dev/v4l-subdevN dont le nom commence par `prefix` (ex. "imx327")."""
    for name in sorted(Path("/sys/class/video4linux").glob("v4l-subdev*/name")):
        try:
            if name.read_text().startswith(prefix):
                return "/dev/" + name.parent.name
        except OSError:
            pass
    return None


def find_video(name: str = "stream_cif_mipi_id0") -> str:
    for p in sorted(Path("/sys/class/video4linux").glob("video*/name")):
        try:
            if p.read_text().strip() == name:
                return "/dev/" + p.parent.name
        except OSError:
            pass
    return "/dev/video0"


def _ioctl(fd: int, req: int, buf) -> None:
    while True:
        try:
            fcntl.ioctl(fd, req, buf)
            return
        except InterruptedError:
            continue


def set_subdev_ctrl(subdev: str, cid: int, value: int) -> None:
    fd = os.open(subdev, os.O_RDWR)
    try:
        _ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("<Ii", cid, value)))
    finally:
        os.close(fd)


def get_subdev_code(subdev_fd: int) -> int:
    """Code du format actif du pad 0 du capteur."""
    f = bytearray(_SUBDEV_FMT_SIZE)
    struct.pack_into("<II", f, 0, V4L2_SUBDEV_FORMAT_ACTIVE, 0)
    _ioctl(subdev_fd, VIDIOC_SUBDEV_G_FMT, f)
    return struct.unpack_from("<I", f, 16)[0]


def set_subdev_format(subdev: str, width: int, height: int, code: int) -> tuple[int, int, int]:
    """Format actif du pad 0 du capteur ; renvoie (largeur, hauteur, code)
    retenus par le driver."""
    fd = os.open(subdev, os.O_RDWR)
    try:
        f = bytearray(_SUBDEV_FMT_SIZE)
        struct.pack_into("<IIIIII", f, 0, V4L2_SUBDEV_FORMAT_ACTIVE, 0,
                         width, height, code, V4L2_FIELD_NONE)
        _ioctl(fd, VIDIOC_SUBDEV_S_FMT, f)
        return struct.unpack_from("<III", f, 8)
    finally:
        os.close(fd)


@dataclass
class Frame:
    array: np.ndarray | None  # (height, width) uint16, 0..2**bits-1 ; None si non copiée
    sequence: int           # compteur du driver (trous = images perdues)
    timestamp: float        # horodatage du driver, secondes (CLOCK_MONOTONIC)
    exposure_us: int        # pose demandée au moment de la capture
    gain: float             # gain demandé au moment de la capture


class V4L2Camera:
    def __init__(self, width: int, height: int, bayer: str = "RGGB",
                 device: str | None = None, subdev: str | None = None,
                 sensor_prefix: str = "imx327", buffers: int = 4,
                 bits: int = 12) -> None:
        self.width = width
        self.height = height
        self.bayer = bayer
        self.bayer_actual = bayer
        self.bits = bits
        self.device = device or find_video()
        self.subdev = subdev or find_subdev(sensor_prefix)
        self.nbuffers = buffers
        self.fd = -1
        self.sfd = -1
        self.stride = 0
        self.memory = V4L2_MEMORY_MMAP
        self._maps: list[mmap.mmap] = []
        self._plane_bufs: list[ctypes.Array] = []
        self._streaming = False

    # --- ouverture / fermeture -------------------------------------------
    def start(self, ctrls: dict[int, int] | None = None, prepare=None) -> None:
        """ctrls : contrôles du capteur écrits juste avant STREAMON ;
        prepare() : appelée juste avant STREAMON (format et tampons en place,
        bornes des contrôles du mode lisibles)."""
        if not self.subdev:
            raise RuntimeError("subdev du capteur introuvable")
        w, h, code = set_subdev_format(self.subdev, self.width, self.height,
                                       MBUS[self.bits][self.bayer])
        if (w, h) != (self.width, self.height):
            raise RuntimeError(f"capteur : {w}x{h} au lieu de {self.width}x{self.height}")
        self.fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK)
        try:
            self.sfd = os.open(self.subdev, os.O_RDWR)
            # blanking au minimum du mode : le driver ne fait que borner la
            # valeur précédente au changement de mode (le 1080p gardait la
            # ligne du 720p, cadence divisée par 1,8)
            for cid in (V4L2_CID_HBLANK, V4L2_CID_VBLANK):
                try:
                    self.set_ctrl(cid, self.ctrl_range(cid)[0])
                except OSError:
                    pass
            _ioctl(self.fd, RKCIF_CMD_SET_CSI_MEMORY_MODE,
                   ctypes.c_int(CSI_LVDS_MEM_WORD_LOW_ALIGN))

            fmt = bytearray(_FMT_SIZE)
            struct.pack_into("<I", fmt, 0, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE)
            struct.pack_into("<IIII", fmt, 8, self.width, self.height,
                             FOURCC[self.bits][self.bayer], V4L2_FIELD_NONE)
            _ioctl(self.fd, VIDIOC_S_FMT, fmt)
            _ioctl(self.fd, VIDIOC_G_FMT, fmt)
            w, h = struct.unpack_from("<II", fmt, 8)
            sizeimage, self.stride = struct.unpack_from("<II", fmt, 28)
            num_planes = fmt[188]
            if (w, h) != (self.width, self.height) or num_planes != 1:
                raise RuntimeError(f"format négocié {w}x{h}, {num_planes} plan(s) "
                                   f"au lieu de {self.width}x{self.height}")
            if self.stride < self.width * 2:
                raise RuntimeError(f"pas de ligne {self.stride} : pixels encore empaquetés")

            count = self._reqbufs(self.nbuffers, V4L2_MEMORY_MMAP)
            if count < 2:
                raise RuntimeError(f"REQBUFS : {count} tampon(s)")
            for i in range(count):
                buf, planes = self._buffer(i)
                _ioctl(self.fd, VIDIOC_QUERYBUF, buf)
                length, offset = struct.unpack_from("<II", planes, 4)
                self._maps.append(mmap.mmap(self.fd, length, mmap.MAP_SHARED,
                                            mmap.PROT_READ | mmap.PROT_WRITE,
                                            offset=offset))
                self._qbuf(i)

            for cid, value in (ctrls or {}).items():
                self.set_ctrl(cid, value)
            # ordre Bayer réel, retournements compris : le driver imx477 change
            # de code avec eux (imx290/327 : décale la fenêtre, code fixe)
            code = get_subdev_code(self.sfd)
            self.bayer_actual = next((b for b, c in MBUS[self.bits].items() if c == code),
                                     self.bayer)
            if prepare is not None:
                prepare()
            _ioctl(self.fd, VIDIOC_STREAMON,
                   ctypes.c_int(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE))
            self._streaming = True
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        if self._streaming:
            try:
                _ioctl(self.fd, VIDIOC_STREAMOFF,
                       ctypes.c_int(V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE))
            except OSError:
                pass
            self._streaming = False
        for m in self._maps:
            m.close()
        self._maps.clear()
        self._plane_bufs.clear()
        if self.fd >= 0:
            try:
                self._reqbufs(0, self.memory)
            except OSError:
                pass
            os.close(self.fd)
            self.fd = -1
        if self.sfd >= 0:
            os.close(self.sfd)
            self.sfd = -1

    def _reqbufs(self, count: int, memory: int) -> int:
        req = bytearray(20)
        struct.pack_into("<III", req, 0, count, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE, memory)
        _ioctl(self.fd, VIDIOC_REQBUFS, req)
        return struct.unpack_from("<I", req, 0)[0]

    def _qbuf(self, index: int) -> None:
        buf, _ = self._buffer(index)
        _ioctl(self.fd, VIDIOC_QBUF, buf)

    def _buffer(self, index: int = 0) -> tuple[bytearray, ctypes.Array]:
        """struct v4l2_buffer MPLANE + son unique v4l2_plane (pointeur m.planes)."""
        planes = (ctypes.c_char * _PLANE_SIZE)()
        buf = bytearray(_BUF_SIZE)
        struct.pack_into("<II", buf, 0, index, V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE)
        struct.pack_into("<I", buf, 60, self.memory)             # memory
        struct.pack_into("<Q", buf, 64, ctypes.addressof(planes))  # m.planes
        struct.pack_into("<I", buf, 72, 1)                         # length = nb plans
        self._plane_bufs.append(planes)  # garder vivant pendant l'ioctl
        if len(self._plane_bufs) > 8:
            del self._plane_bufs[0]
        return buf, planes

    # --- images ----------------------------------------------------------
    def read(self, timeout: float, exposure_us: int = 0, gain: float = 0.0,
             copy: bool = True) -> Frame | None:
        """Image suivante ; None si rien avant `timeout` secondes. Avec
        copy=False, le tampon est rendu sans être lu (array = None)."""
        r, _, _ = select.select([self.fd], [], [], timeout)
        if not r:
            return None
        buf, _ = self._buffer()
        try:
            _ioctl(self.fd, VIDIOC_DQBUF, buf)
        except BlockingIOError:
            return None
        index = struct.unpack_from("<I", buf, 0)[0]
        sec, usec = struct.unpack_from("<qq", buf, 24)
        sequence = struct.unpack_from("<I", buf, 56)[0]
        arr = None
        try:
            if copy:
                raw = np.frombuffer(self._maps[index], dtype="<u2",
                                    count=self.height * self.stride // 2)
                arr = raw.reshape(self.height, self.stride // 2)[:, :self.width].copy()
        finally:
            self._qbuf(index)
        return Frame(arr, sequence, sec + usec / 1e6, exposure_us, gain)

    # --- contrôles du capteur ----------------------------------------------
    def set_ctrl(self, cid: int, value: int) -> None:
        _ioctl(self.sfd, VIDIOC_S_CTRL, bytearray(struct.pack("<Ii", cid, value)))

    def get_ctrl(self, cid: int) -> int:
        c = bytearray(struct.pack("<Ii", cid, 0))
        _ioctl(self.sfd, VIDIOC_G_CTRL, c)
        return struct.unpack_from("<i", c, 4)[0]

    def get_ctrl64(self, cid: int) -> int:
        """Contrôle 64 bits (V4L2_CID_PIXEL_RATE...) par VIDIOC_G_EXT_CTRLS."""
        ctrl = ctypes.create_string_buffer(20)          # v4l2_ext_control (packed)
        struct.pack_into("<II", ctrl, 0, cid, 0)
        ext = bytearray(32)                             # v4l2_ext_controls (arm64)
        struct.pack_into("<IIIiI4xQ", ext, 0, 0, 1, 0, 0, 0, ctypes.addressof(ctrl))
        _ioctl(self.sfd, VIDIOC_G_EXT_CTRLS, ext)
        return struct.unpack_from("<q", ctrl, 12)[0]

    def ctrl_range(self, cid: int) -> tuple[int, int]:
        """(minimum, maximum) actuels d'un contrôle du capteur (les bornes de
        VBLANK/EXPOSURE suivent le mode)."""
        q = bytearray(68)
        struct.pack_into("<I", q, 0, cid)
        _ioctl(self.sfd, VIDIOC_QUERYCTRL, q)
        return struct.unpack_from("<ii", q, 40)


if __name__ == "__main__":
    # Essai : python3 -m minicam.camera.v4l2cam [n] [exposure_lignes] [gain_0.3dB] [bits]
    import sys

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    exp = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    gain = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    bits = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    cam = V4L2Camera(1920, 1080, bits=bits)
    cam.start({V4L2_CID_EXPOSURE: exp, V4L2_CID_ANALOGUE_GAIN: gain})
    try:
        print(f"{cam.device} + {cam.subdev}, {bits} bits, pas {cam.stride}, "
              f"{len(cam._maps)} tampons")
        t0 = time.monotonic()
        cpu0 = time.process_time()
        last = None
        lost = 0
        f = None
        for i in range(n):
            f = cam.read(5.0)
            if f is None:
                print("timeout")
                break
            if last is not None and f.sequence != last + 1:
                lost += f.sequence - last - 1
            last = f.sequence
            if i % 20 == 0:
                print(f"#{f.sequence} moyenne {f.array.mean():.1f} max {f.array.max()}")
        dt = time.monotonic() - t0
        print(f"{n} images en {dt:.2f} s = {n / dt:.1f} i/s, perdues {lost}, "
              f"CPU {100 * (time.process_time() - cpu0) / dt:.0f} %")
        if f is not None and len(sys.argv) > 5:
            f.array.tofile(sys.argv[5])
    finally:
        cam.stop()
