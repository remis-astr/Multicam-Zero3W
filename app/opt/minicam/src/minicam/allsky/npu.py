"""NPU de l'A733 depuis Python, sans compilation : appels directs à
libNBGlinker.so (VIPLite 2.0, paquet `npu-runtime` d'Allwinner) par ctypes.

Exécute un modèle NBG (`network_binary.nb`, produit par ACUITY — voir
npu/README.md du dépôt A7S) à une entrée et une sortie. La disposition de
vip_buffer_create_params_t et les valeurs d'énumération suivent l'ABI de
VIPLite 2.0 (vip_lite.h n'est pas redistribuable).

    m = NbgModel("/opt/minicam/npu/dncnn.nb")
    out = m.run(entree_uint8)          # numpy float32, forme du tenseur de sortie

Débruitage d'image entière par tuiles : `denoise_residual()`.
"""
from __future__ import annotations

import ctypes
import threading

import cv2

import numpy as np

# vip_buffer_format_e, vip_buffer_quantize_format_e, propriétés (vip_lite.h)
_FMT_FP32, _FMT_FP16, _FMT_UINT8, _FMT_INT8, _FMT_INT16 = 0, 1, 2, 3, 5
_Q_NONE, _Q_DFP, _Q_ASYMM = 0, 1, 2
_NET_INPUT_COUNT, _NET_OUTPUT_COUNT = 1, 2
_BUF_QUANT, _BUF_NDIM, _BUF_SIZES, _BUF_FORMAT, _BUF_FL, _BUF_SCALE, _BUF_ZP = 0, 1, 2, 3, 4, 5, 6
_FROM_FILE = 0x01
_FLUSH, _INVALIDATE = 1, 2
_DTYPE = {_FMT_FP32: np.float32, _FMT_FP16: np.float16, _FMT_UINT8: np.uint8,
          _FMT_INT8: np.int8, _FMT_INT16: np.int16}


class _Quant(ctypes.Union):
    class _Affine(ctypes.Structure):
        _fields_ = [("scale", ctypes.c_float), ("zero_point", ctypes.c_int32)]

    _fields_ = [("fixed_point_pos", ctypes.c_int32), ("affine", _Affine)]


class _Params(ctypes.Structure):
    _fields_ = [("num_of_dims", ctypes.c_uint32), ("sizes", ctypes.c_uint32 * 6),
                ("data_format", ctypes.c_int32), ("quant_format", ctypes.c_int32),
                ("quant", _Quant), ("memory_type", ctypes.c_uint32)]


_lib = None
_lib_lock = threading.Lock()
_users = 0
# une exécution à la fois, tous modèles confondus (détection des traînées
# pendant la séquence et débruitage du montage peuvent se chevaucher)
_run_lock = threading.Lock()


def _vip():
    global _lib
    if _lib is None:
        lib = ctypes.CDLL("libNBGlinker.so")
        vp, u32, i32 = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32
        for name, args in {
            "vip_init": [], "vip_destroy": [],
            "vip_create_network": [ctypes.c_char_p, u32, i32, ctypes.POINTER(vp)],
            "vip_query_network": [vp, i32, vp],
            "vip_query_input": [vp, u32, i32, vp], "vip_query_output": [vp, u32, i32, vp],
            "vip_create_buffer": [ctypes.POINTER(_Params), u32, ctypes.POINTER(vp)],
            "vip_prepare_network": [vp], "vip_finish_network": [vp],
            "vip_set_input": [vp, u32, vp], "vip_set_output": [vp, u32, vp],
            "vip_run_network": [vp], "vip_flush_buffer": [vp, i32],
            "vip_unmap_buffer": [vp], "vip_destroy_buffer": [vp], "vip_destroy_network": [vp],
        }.items():
            f = getattr(lib, name)
            f.argtypes, f.restype = args, ctypes.c_int
        lib.vip_map_buffer.argtypes, lib.vip_map_buffer.restype = [vp], vp
        lib.vip_get_buffer_size.argtypes, lib.vip_get_buffer_size.restype = [vp], u32
        _lib = lib
    return _lib


def _check(status: int, what: str) -> None:
    if status != 0:
        raise RuntimeError(f"VIPLite {what} : statut {status}")


class NbgModel:
    """Un modèle NBG chargé sur le NPU (une entrée, une sortie)."""

    def __init__(self, path: str) -> None:
        global _users
        vip = _vip()
        with _lib_lock:
            if _users == 0:
                _check(vip.vip_init(), "init")
            _users += 1
        self._lock = threading.Lock()
        self.net = ctypes.c_void_p()
        _check(vip.vip_create_network(path.encode(), 0, _FROM_FILE, ctypes.byref(self.net)),
               f"chargement de {path}")
        self.in_params, self.in_buf = self._make_buffer(vip.vip_query_input)
        self.out_params, self.out_buf = self._make_buffer(vip.vip_query_output)
        _check(vip.vip_prepare_network(self.net), "préparation")
        _check(vip.vip_set_input(self.net, 0, self.in_buf), "entrée")
        _check(vip.vip_set_output(self.net, 0, self.out_buf), "sortie")
        # dimensions VIPLite = ordre inverse de NCHW
        self.in_shape = tuple(reversed(self.in_params.sizes[:self.in_params.num_of_dims]))
        self.out_shape = tuple(reversed(self.out_params.sizes[:self.out_params.num_of_dims]))
        self.in_dtype = _DTYPE[self.in_params.data_format]
        self.out_dtype = _DTYPE[self.out_params.data_format]

    def _make_buffer(self, query):
        p = _Params()
        for prop, field in ((_BUF_FORMAT, "data_format"), (_BUF_NDIM, "num_of_dims"),
                            (_BUF_QUANT, "quant_format")):
            v = ctypes.c_int32()
            query(self.net, 0, prop, ctypes.byref(v))
            setattr(p, field, v.value)
        query(self.net, 0, _BUF_SIZES, ctypes.byref(p, _Params.sizes.offset))
        if p.quant_format == _Q_DFP:
            query(self.net, 0, _BUF_FL, ctypes.byref(p.quant, _Quant.fixed_point_pos.offset))
        elif p.quant_format == _Q_ASYMM:
            s, z = ctypes.c_float(), ctypes.c_int32()
            query(self.net, 0, _BUF_SCALE, ctypes.byref(s))
            query(self.net, 0, _BUF_ZP, ctypes.byref(z))
            p.quant.affine.scale, p.quant.affine.zero_point = s.value, z.value
        buf = ctypes.c_void_p()
        _check(_vip().vip_create_buffer(ctypes.byref(p), 0, ctypes.byref(buf)), "tampon")
        return p, buf

    def run(self, x: np.ndarray) -> np.ndarray:
        """x : entrée au format du tenseur (uint8 pour un modèle uint8 à
        l'échelle 1/255 : l'image 8 bits), forme in_shape (NCHW) ->
        sortie déquantifiée en float32, forme out_shape."""
        vip = _vip()
        x = np.ascontiguousarray(x, dtype=self.in_dtype)
        with self._lock, _run_lock:
            size = vip.vip_get_buffer_size(self.in_buf)
            dst = vip.vip_map_buffer(self.in_buf)
            ctypes.memmove(dst, x.ctypes.data, min(size, x.nbytes))
            vip.vip_unmap_buffer(self.in_buf)
            vip.vip_flush_buffer(self.in_buf, _FLUSH)
            _check(vip.vip_run_network(self.net), "exécution")
            vip.vip_flush_buffer(self.out_buf, _INVALIDATE)
            n = vip.vip_get_buffer_size(self.out_buf)
            src = vip.vip_map_buffer(self.out_buf)
            raw = np.frombuffer(ctypes.string_at(src, n), dtype=self.out_dtype).copy()
            vip.vip_unmap_buffer(self.out_buf)
        p = self.out_params
        if p.quant_format == _Q_ASYMM:
            out = (raw.astype(np.float32) - p.quant.affine.zero_point) * p.quant.affine.scale
        elif p.quant_format == _Q_DFP:
            out = raw.astype(np.float32) / float(2 ** p.quant.fixed_point_pos)
        else:
            out = raw.astype(np.float32)
        return out.reshape(self.out_shape)

    def close(self) -> None:
        global _users
        vip = _vip()
        if self.net:
            vip.vip_finish_network(self.net)
            vip.vip_destroy_buffer(self.in_buf)
            vip.vip_destroy_buffer(self.out_buf)
            vip.vip_destroy_network(self.net)
            self.net = ctypes.c_void_p()
            with _lib_lock:
                _users -= 1
                if _users == 0:
                    vip.vip_destroy()


def run_tiled(model, x: np.ndarray, margin: int = 64, pad_value: int | None = None) -> np.ndarray:
    """Modèle à entrée fixe (in_shape 1×C×h×w) sur une image C×H×W quelconque
    (uint8) -> sortie Cout×H×W float32. Image plus petite que l'entrée : une
    passe, complétée par pad_value (None = reflet). Plus grande : tuiles
    recouvrantes de `margin` px, seul le centre de chaque tuile est gardé."""
    _, H, W = x.shape
    th, tw = (int(v) for v in model.in_shape[-2:])
    mode = {"mode": "reflect"} if pad_value is None else {"mode": "constant", "constant_values": pad_value}
    if H <= th and W <= tw:
        y = model.run(np.pad(x, [(0, 0), (0, th - H), (0, tw - W)], **mode)[None])
        return np.asarray(y, np.float32).reshape(-1, th, tw)[:, :H, :W]
    sy, sx = th - 2 * margin, tw - 2 * margin
    if pad_value is None and x.dtype == np.uint8 and margin + th < H and margin + tw < W:
        # np.pad « reflect » = BORDER_REFLECT_101, plan par plan : même
        # résultat, 0,19 → 0,03 s pour 20 plans 4K
        xp = np.empty((x.shape[0], H + 2 * margin + th, W + 2 * margin + tw), np.uint8)
        for i in range(x.shape[0]):
            cv2.copyMakeBorder(x[i], margin, margin + th, margin, margin + tw,
                               cv2.BORDER_REFLECT_101, dst=xp[i])
    else:
        xp = np.pad(x, [(0, 0), (margin, margin + th), (margin, margin + tw)], **mode)
    out = None
    for yc in range(0, H, sy):
        for xc in range(0, W, sx):
            y = np.asarray(model.run(np.ascontiguousarray(xp[None, :, yc:yc + th, xc:xc + tw])),
                           np.float32).reshape(-1, th, tw)
            if out is None:
                out = np.empty((y.shape[0], H, W), np.float32)
            h, w = min(sy, H - yc), min(sx, W - xc)
            out[:, yc:yc + h, xc:xc + w] = y[:, margin:margin + h, margin:margin + w]
    return out


def denoise_residual(model: NbgModel, img: np.ndarray, margin: int = 16) -> np.ndarray:
    """Bruit estimé d'une image HxWx3 (BGR, float 0..1 ou uint8), par tuiles
    recouvrantes de la taille du modèle ; à soustraire de l'image (en float).
    Le modèle (DnCNN, « corps » seul : voir npu/README.md, la soustraction sur
    le NPU est fausse) attend du RGB uint8 NCHW."""
    t = model.in_shape[-1]
    step = t - 2 * margin
    u8 = img if img.dtype == np.uint8 else (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    rgb = u8[:, :, ::-1]
    h, w, _ = rgb.shape
    ph = t - h if h <= t else (-(h - 2 * margin)) % step
    pw = t - w if w <= t else (-(w - 2 * margin)) % step
    src = np.pad(rgb, ((margin, margin + ph), (margin, margin + pw), (0, 0)), mode="reflect")
    chw = np.ascontiguousarray(src.transpose(2, 0, 1))
    res = np.empty((h, w, 3), np.float32)
    for y in range(0, h, step):
        for x in range(0, w, step):
            r = model.run(chw[None, :, y:y + t, x:x + t])[0]
            hh, ww = min(step, h - y), min(step, w - x)
            res[y:y + hh, x:x + ww] = r[::-1, margin:margin + hh, margin:margin + ww].transpose(1, 2, 0)
    return res
