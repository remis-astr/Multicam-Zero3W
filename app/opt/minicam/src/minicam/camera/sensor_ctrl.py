"""Contrôles V4L2 propres au capteur, posés directement sur son subdev.

libcamera ne connaît pas les contrôles maison du driver (position de la
fenêtre, taille de la zone libre) : on les écrit sur /dev/v4l-subdevN, que
libcamera garde ouvert de son côté — V4L2 accepte plusieurs ouvertures. Le
driver les applique tout de suite si le capteur est alimenté (déplacement de
la fenêtre pendant le flux), et dans tous les cas au démarrage du flux
suivant (v4l2_ctrl_handler_setup). Repris de Rpicamera3.
"""
from __future__ import annotations

import fcntl
import glob
import os
import struct

# _IOWR('V', 28, struct v4l2_control { __u32 id; __s32 value; })
VIDIOC_S_CTRL = 0xC008561C
# _IOWR('V', 36, struct v4l2_queryctrl) — 68 octets
VIDIOC_QUERYCTRL = 0xC0445624


def find_subdev(sensor: str) -> str | None:
    """Nœud /dev du subdev dont le nom commence par le capteur ("imx477 10-001a")."""
    for name_file in sorted(glob.glob("/sys/class/video4linux/v4l-subdev*/name")):
        with open(name_file) as f:
            if f.read().strip().startswith(sensor):
                return "/dev/" + name_file.split("/")[-2]
    return None


def set_ctrl(device: str, ctrl_id: int, value: int) -> None:
    fd = os.open(device, os.O_RDWR)
    try:
        fcntl.ioctl(fd, VIDIOC_S_CTRL, struct.pack("Ii", ctrl_id, int(value)))
    finally:
        os.close(fd)


def has_ctrl(device: str, ctrl_id: int) -> bool:
    """Le driver expose-t-il ce contrôle (driver d'origine sinon) ?"""
    fd = os.open(device, os.O_RDWR)
    try:
        fcntl.ioctl(fd, VIDIOC_QUERYCTRL, struct.pack("I64x", ctrl_id))
        return True
    except OSError:
        return False
    finally:
        os.close(fd)
