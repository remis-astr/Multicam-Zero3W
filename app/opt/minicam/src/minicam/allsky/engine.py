"""Moteur de traitement d'AllskyStudio (github.com/remis-astr/AllskyStudio,
`allsky_app.py`) chargé sans interface graphique, pour la carte.

AllskyStudio est une application de bureau (customtkinter) ; ses fonctions
de traitement (timelapse MP4, filé d'étoiles, satellites, stack aligné,
vidéo de stack) n'utilisent que numpy et OpenCV. Plutôt que de les copier,
on importe le fichier tel quel en remplaçant tkinter / customtkinter par des
modules factices : une seule source pour le PC et la carte.

    from minicam.allsky import engine
    app = engine.load("/opt/minicam/allsky/allsky_app.py")
    app.process_video(params, progress_cb, done_cb, error_cb)
"""
from __future__ import annotations

import importlib.util
import sys
import types


class _Meta(type):
    def __getattr__(cls, name):
        return _Dummy()


class _Dummy(metaclass=_Meta):
    """Remplace toute classe, fonction ou valeur de l'interface : s'utilise
    comme classe de base, s'appelle, s'indexe, et ne fait rien."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return _Dummy()

    def __getattr__(self, name):
        return _Dummy()

    def __getitem__(self, key):
        return _Dummy()

    def __setitem__(self, key, value):
        pass

    def __iter__(self):
        return iter(())


def _fake_module(name: str) -> types.ModuleType:
    def getattr_(attr):
        if attr.startswith("__"):   # __file__, __path__… : vrai module absent
            raise AttributeError(attr)
        return _Dummy

    m = types.ModuleType(name)
    m.__getattr__ = getattr_  # type: ignore[attr-defined]
    return m


def load(path: str):
    """Importe allsky_app.py sans interface et le renvoie comme module."""
    for name in ("tkinter", "tkinter.filedialog", "tkinter.messagebox",
                 "customtkinter", "PIL.ImageTk"):
        sys.modules.setdefault(name, _fake_module(name))
    tk = sys.modules["tkinter"]
    tk.filedialog = sys.modules["tkinter.filedialog"]
    tk.messagebox = sys.modules["tkinter.messagebox"]
    spec = importlib.util.spec_from_file_location("allsky_app", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # rendu des vidéos de nuit en Halide quand native/librender.so est là
    from minicam.allsky import fastrender
    if fastrender.available():
        mod._FAST_RENDER = lambda renderer, frame, p, bits: fastrender.render(mod, renderer, frame, p, bits)
        if fastrender.hw_h264_available():
            # H.264 des vidéos de nuit sur l'encodeur matériel (rkvenc, native/rk_venc)
            mod._HW_H264 = types.SimpleNamespace(cmd=fastrender.hw_h264_cmd, nv12=fastrender.nv12)
    return mod


# Réglages par défaut = ceux enregistrés par AllskyStudio sur le PC de Rémi
# (~/.config/allsky_app/settings.json du 12/10), mêmes clés : un fichier de
# réglages copié du PC les remplace.
DEFAULT_SETTINGS = {
    "fits_bayer": True, "fits_pattern": "RGGB", "fps": 25,
    "use_stack": False, "stack_n": 5, "use_ema": False, "alpha": 0.25,
    "use_sat_boost": False, "sat_boost": 1.5, "sat_thresh": 13, "hot_pixels": True,
    "r_stretch": "Automatique", "r_target": 0.12, "r_linearize": True,
    "r_ghs_SP": 0.0, "r_ghs_D": 50.0, "r_ghs_b": 0.0, "r_ghs_LP": 0.0, "r_ghs_HP": 1.0,
    "r_auto_wb": True, "r_rgb_r": 1.0, "r_rgb_g": 1.0, "r_rgb_b": 1.0,
    "r_saturation": 1.2, "r_chroma_nr": 2.0, "r_rm_green": False, "r_lce": 0.0,
    "r_hdr": 0.0, "r_denoise": 0.0, "r_detail": 0.0, "r_converge": True,
    "r_contrast": 1.0, "r_brightness": 0,
    "video_codec": "H.264 (compatible partout)", "video_crf": 23,
    "video_max_width": "Native", "orient": "Normale",
    "star_mode": "Progressif — vidéo animée (.mp4)", "star_decay": 0.99,
    "star_boost": 5.0, "star_thresh": 15,
    "sat_win_det": 5, "sat_thresh2": 13, "sat_hough_thresh": 17, "sat_hough_min_len": 17,
    "sat_hough_max_gap": 3, "sat_hough_tunnel": 7, "sat_decay": 0.8, "sat_win_bg": 15,
    "sat_bg_src": "Moyenne glissante (N images)", "sat_beta": 1.1,
    "sat_color": "Teinté (chrominance originale)", "sat_stretch_SP": 0.01,
    "sat_stretch_D": 11.0, "sat_use_mask": False, "sat_mask_radius": 0.45,
}


def params_from_settings(app, settings: dict | None = None) -> dict:
    """Paramètres de traitement à partir des réglages enregistrés d'AllskyStudio
    (même traduction que AllSkyApp._collect_params / _render_dict) — limités
    aux traitements de nuit : timelapse, filé d'étoiles, satellites."""
    s = dict(DEFAULT_SETTINGS)
    s.update(settings or {})
    max_w = s["video_max_width"]
    return dict(
        render=dict(
            stretch=app._STRETCHES.get(s["r_stretch"], "auto"), target=s["r_target"],
            linearize=s["r_linearize"],
            ghs=dict(SP=s["r_ghs_SP"], D=s["r_ghs_D"], b=s["r_ghs_b"],
                     LP=s["r_ghs_LP"], HP=s["r_ghs_HP"]),
            auto_wb=s["r_auto_wb"], rgb_r=s["r_rgb_r"], rgb_g=s["r_rgb_g"], rgb_b=s["r_rgb_b"],
            saturation=s["r_saturation"], chroma_nr=s["r_chroma_nr"], rm_green=s["r_rm_green"],
            lce=s["r_lce"], hdr=s["r_hdr"], denoise=s["r_denoise"], detail=s["r_detail"],
            converge=s["r_converge"], contrast=s["r_contrast"], brightness=s["r_brightness"],
        ),
        hot_pixels=s["hot_pixels"],
        timestamp=bool(s.get("timestamp", False)),
        slow_repeats=s.get("slow_repeats"),
        video_codec=app._CODECS.get(s["video_codec"], "h264"),
        video_crf=s["video_crf"],
        video_max_width=0 if max_w == "Native" else int(max_w),
        orient=app._ORIENTS.get(s["orient"], "none"),
        bayer_code=app._BAYER_MAP.get(s["fits_pattern"]) if s["fits_bayer"] else None,
        use_star=False, use_sat_enhanced=False,
        use_stack=s["use_stack"], stack_n=s["stack_n"], use_ema=s["use_ema"],
        alpha_ema=s["alpha"],
        sat_boost=s["sat_boost"] if s["use_sat_boost"] else 1.0, sat_thresh=float(s["sat_thresh"]),
        star_mode="final" if "png" in s["star_mode"].lower() else "progressive",
        star_decay=s["star_decay"], star_boost=s["star_boost"], star_thresh=float(s["star_thresh"]),
        sat_win_det=s["sat_win_det"], sat_thresh2=float(s["sat_thresh2"]),
        sat_hough_thresh=s["sat_hough_thresh"], sat_hough_min_len=s["sat_hough_min_len"],
        sat_hough_max_gap=s["sat_hough_max_gap"], sat_hough_tunnel=s["sat_hough_tunnel"],
        sat_decay=s["sat_decay"], sat_win_bg=s["sat_win_bg"],
        sat_bg_src=("mean" if "EMA" in s["sat_bg_src"] else
                    "rolling" if "Moyenne" in s["sat_bg_src"] else "current"),
        sat_beta=s["sat_beta"],
        sat_color="white" if s["sat_color"] == "Blanc" else "tinted",
        sat_stretch_SP=s["sat_stretch_SP"], sat_stretch_D=s["sat_stretch_D"],
        sat_use_mask=s["sat_use_mask"], sat_mask_radius=s["sat_mask_radius"],
        fps=s["fps"],
    )


def run(fn, params: dict, progress=None) -> str:
    """Exécute un traitement d'AllskyStudio (process_video…) de façon
    synchrone ; renvoie le chemin produit, lève l'erreur sinon."""
    result: dict = {}

    def done(*a):
        result["done"] = a

    def error(msg, *a):
        result["error"] = msg

    fn(params, progress or (lambda *a: None), done, error)
    if "error" in result:
        raise RuntimeError(result["error"])
    return params["out_path"]


def frames_dir(session_dir: str) -> str:
    """Dossier caché de liens vers les seules images numérotées de la session
    (00000001.fits…) : AllskyStudio prendrait sinon preview.jpg et les
    vignettes pour des images de la nuit."""
    import os
    d = os.path.join(session_dir, ".frames")
    os.makedirs(d, exist_ok=True)
    for name in os.listdir(session_dir):
        stem, ext = os.path.splitext(name)
        if stem.isdigit() and ext.lower() in (".fits", ".fit", ".jpg", ".png"):
            link = os.path.join(d, name)
            if not os.path.lexists(link):
                os.symlink(os.path.join("..", name), link)
    return d


def _with_input_denoise(app, model, fn):
    """Exécute fn() avec app._load_linear débruitant les JPEG/PNG lus (image
    8 bits telle qu'enregistrée, avant points chauds et réduction). Les
    lectures se font dans plusieurs fils : le NPU est pris sous verrou."""
    import os
    import threading

    import cv2
    import numpy as np

    from minicam.allsky.npu import denoise_residual

    original = app._load_linear
    lock = threading.Lock()

    def load(path, cfg):
        if os.path.splitext(path)[1].lower() in (".fit", ".fits"):
            return original(path, cfg)
        img = cv2.imread(path)
        if img is None:
            return None
        with lock:
            res = denoise_residual(model, img)
        # le modèle retire aussi la couleur à grande échelle (premier plan
        # éclairé, lueurs) : on rend la part de chrominance du résidu lissée
        # (σ 12 px, au quart de la résolution), sans le bruit de couleur fin
        h, w = img.shape[:2]
        r4 = cv2.resize(res, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        r4 -= (r4 @ np.array([0.114, 0.587, 0.299], np.float32))[..., None]
        r4 = cv2.GaussianBlur(r4, (0, 0), 3.0)
        res -= cv2.resize(r4, (w, h), interpolation=cv2.INTER_LINEAR)
        frame = img.astype(np.float32)
        frame -= res * np.float32(255.0)
        np.clip(frame, 0.0, 255.0, out=frame)
        if cfg.get("hot"):
            frame = app._remove_hot_pixels(frame)
        return app._resize_to_width(frame, cfg.get("max_width", 0))

    app._load_linear = load
    try:
        return fn()
    finally:
        app._load_linear = original


def night_video(app, src_dir: str, out_path: str, settings: dict | None = None,
                progress=None, denoise=None, denoise_input=None) -> str:
    """Timelapse MP4 d'un dossier d'images (FITS RAW ou JPEG/PNG). `denoise` :
    modèle NPU (minicam.allsky.npu.NbgModel) appliqué à chaque image rendue
    (étirée, avant encodage), en soustrayant le bruit estimé en float.
    `denoise_input` : modèle appliqué à la lecture de chaque JPEG/PNG, avant
    la détection et le rendu (DnCNN appris sur le domaine du JPEG développé à
    la capture, npu/denoise/train_jpeg.py) ; les FITS ne sont pas touchés."""
    p = params_from_settings(app, settings)
    p.update(src_dir=src_dir, out_path=out_path)
    if denoise_input is not None:
        return _with_input_denoise(app, denoise_input,
                                   lambda: night_video(app, src_dir, out_path, settings, progress, denoise))
    if denoise is None:
        return run(app.process_video, p, progress)
    from minicam.allsky.npu import denoise_residual

    cls = app._FrameRenderer
    original = cls.render

    def render(self, img, prm):
        out = original(self, img, prm)
        out -= denoise_residual(denoise, out)
        np_clip(out)
        return out

    def np_clip(out):
        import numpy as np
        np.clip(out, 0.0, 1.0, out=out)

    # rendu Halide : il contourne cls.render, le débruitage s'applique à sa
    # sortie quantifiée (le modèle prend de l'uint8 de toute façon)
    fast = getattr(app, "_FAST_RENDER", None)

    def fast_denoised(renderer, frame, prm, bits):
        q = fast(renderer, frame, prm, bits)
        if q is None:
            return None
        import numpy as np
        x = q.astype(np.float32) * np.float32(1.0 / (65535.0 if bits == 16 else 255.0))
        x -= denoise_residual(denoise, x)
        np_clip(x)
        return app._quantize(x, bits)

    cls.render = render
    if fast is not None:
        app._FAST_RENDER = fast_denoised
    try:
        return run(app.process_video, p, progress)
    finally:
        cls.render = original
        if fast is not None:
            app._FAST_RENDER = fast
