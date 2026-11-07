# Driver IMX585 de Rpicamera3

Driver V4L2 de [will127534/imx585-v4l2-driver](https://github.com/will127534/imx585-v4l2-driver)
(licence MIT, voir `LICENSE` et `README.upstream.md`), modifié pour Rpicamera3.
C'est la copie de référence de `/usr/src/imx585-0.0.1` (DKMS).

## Ajouts par rapport à l'original

| Contrôle V4L2 | Id | Rôle |
|---|---|---|
| Crop X/Y Offset | BASE+10/11 | position de la fenêtre des modes crop (depuis le centre, px natifs) |
| ROI Width/Height | BASE+12/13 | taille de la fenêtre libre (8e mode, pas 16×4, min 256×128) ; verrouillé pendant le flux |
| Crop Fast Readout | BASE+14 | durée de ligne des crops réduite avec la largeur (HMAX ≥ 396 au lieu de 660 fixe) |

`BASE` = `V4L2_CID_USER_BASE + 0x2000`. Modes : binning 2×2, natif, 5 crops fixes
(2880×2160 … 640×480) et la fenêtre libre. Le rectangle de crop réel est rapporté à
libcamera (`get_selection`). HCG (« HCG Enable ») et ClearHDR (`wide_dynamic_range`)
sont ceux de l'original.

libcamera relève les tailles du capteur à la création de son CameraManager : après
un changement de ROI Width/Height ou de `wide_dynamic_range`, rouvrir complètement
la caméra (c'est ce que fait `CameraController`).

Mesures (2026-10-20, `tools/test_imx585_roi.py`, `measure_imx585_hcg.py`,
`test_imx585_hdr.py`) : cadence réelle = estimation à ±1 % (256×128 : 639 i/s,
1065 i/s en lecture rapide) ; HCG ×5,85, bruit de lecture 1,0 e- ; ClearHDR 14,6 IL
contre 12,4 à gain 1, cadence ÷2.

## Installation

```bash
sudo cp imx585.c Makefile dkms.conf dkms.postinst imx585-overlay.dts /usr/src/imx585-0.0.1/
sudo dkms build imx585/0.0.1 --force && sudo dkms install imx585/0.0.1 --force
sync; ls -l /boot/firmware/overlays/imx585.dtbo   # doit être non vide
sudo reboot
```

**Ne jamais recharger le module à chaud** (`modprobe -r imx585`) : sur Pi 5, cela a
figé le système et laissé un `.dtbo` vide. `config.txt` : `camera_auto_detect=0`,
`dtoverlay=imx585` (4 voies).
