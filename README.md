# Multicam sur Radxa Zero 3W

Portage de **Multicam** (caméra astro / allsky pilotée depuis une page web) du
Raspberry Pi Zero 2 W vers la **Radxa Zero 3W** (Rockchip RK3566, 4× Cortex-A55,
2 Go, NPU 1 TOPS). Base : la version Pi (`~/minicam_program`, commit 7b21f63),
avec ce qui a été repris de Multicam A7S (`~/Multicam-A7S`).

Système : Armbian 26.8.1 trixie minimal, noyau 6.1.115-vendor-rk35xx.
Carte : `multicam-z3w`, 192.168.1.36 (Wi-Fi Livebox), SSH root/radxa.

## Arborescence

| Dossier | Contenu |
|---|---|
| `driver/imx327-rk/` | Pilote IMX327 (DKMS `imx327-rk`, version 0.5), dérivé du `imx290-crop` du Pi |
| `overlay/` | Overlays caméra `zero3w-<capteur>` (rkcif, sans ISP) et `zero3w-npu` ; `gen-starvis2-overlays.py` |
| `app/` | Application (copie de la version Pi + changements Zero 3W) |
| `app/zero3w/` | Installation propre à la Zero 3W : `install.sh`, service, sudoers, scripts restreints, réseau |
| `tools/npu-bench/` | Mesure du NPU (librknnrt) |
| `reference/` | Sources Rockchip et schéma de la carte (hors git) |

Installation de l'application : copier `app/` sur la carte puis
`sh zero3w/install.sh` en root (paquets Debian, `/opt/minicam`, service
`minicam-api`, sudoers, liaison USB). Page : `http://<carte>:8000`.

## Chaîne caméra

`imx327 2-001a → csi2-dphy0 → mipi-csi2 → rkcif (stream_cif_mipi_id0, /dev/video0)`,
sans ISP. La capture (`camera/v4l2cam.py`) choisit le format RAW12 sur le
capteur, demande à rkcif des pixels sur 16 bits non empaquetés
(`RKCIF_CMD_SET_CSI_MEMORY_MODE` = WORD_LOW_ALIGN) et remet le blanking au
minimum du mode à chaque ouverture. Le rendu couleur (aperçu, JPEG/PNG) est
logiciel (`camera/controller.py`).

Particularités du pilote (`driver/imx327-rk`) :

- `g_frame_interval` et `CROP_BOUNDS` = taille de sortie : exigés par rkcif ;
- nœud `multicam,rkcif-gate` + `multicam-gate-supply` dans l'overlay : rkcif
  (intégré au noyau) abandonne au `late_initcall` les capteurs pas encore
  sondés, fw_devlink le retarde jusqu'au chargement du module ;
- contrôle « Gain Register HCG » (0x00982907) : registre de gain + bit HCG
  écrits dans la même image (REGHOLD) ; gain jusqu'à 36 dB.

## Capteurs

| Capteur | Driver (DKMS) | Overlay | État |
|---|---|---|---|
| IMX327 | `imx327-rk` | 2 voies, quartz 74,25 MHz | validé |
| IMX462 | `imx327-rk` (sony,imx462lqr) | 2 voies, 74,25 MHz | prêt, pas essayé |
| IMX477 (caméra HQ) | `imx477-rk` | 2 voies, 24 MHz, 900 Mbit/s | image OK (08/11/2026) |
| IMX585 / IMX678 / IMX662 | `imx585-rk`, `imx678-rk`, `imx662-rk` | 4 voies, 24 MHz, 891 Mbit/s (valeurs de l'A7S) | prêts, pas essayés |

Drivers portés du Pi par `tools/port_sensor_driver.py` (API 6.1, ops exigées
par rkcif, format de l'image pour tous les pads : csi2-dphy demande le pad 1,
celui des métadonnées dans les drivers Pi). Changer de capteur :
`minicam-select-sensor <capteur>` (ou page Capteur), éteindre, brancher le
module, rallumer. L'ordre Bayer est lu sur le capteur au démarrage du flux.

## Mesures (IMX327 Innomaker, 2 voies, 891 Mb/s)

| | |
|---|---|
| Cadences | 1080p / 720p 60 i/s, 540p 112 i/s, 480p 125 i/s, aucune image perdue |
| Gain | ×1 à ×160 ; HCG automatique dès ×3 (×2,535), sans saut de luminosité |
| Pose | 0,1 ms à ~115 s (ligne allongée au-delà de 3,9 s), linéaire mesurée jusqu'à 15 s |
| Changement de pose pendant une pose longue | flux redémarré : 10 s → 500 ms en 2,3 s au lieu de ~9 s |
| Aperçu | rendu demi-résolution Halide 26 ms CPU (numpy : 45 ms) ; photo 1080p 93 ms |
| Flux `/ws/raw` (Wi-Fi 5 GHz) | ROI 640×480 8 bits : 60 i/s en 1080p, 91 i/s en 480p ; 16 bits 54 i/s ; 1080p plein 16 bits 8 i/s (limite Wi-Fi, 34 Mo/s) |
| SER sur la carte | 1080p 16 bits écrit à 47 Mo/s |
| Timelapse allsky | vidéo H.264 sur l'encodeur matériel (rkvenc, `native/rk_venc`, QP fixe) : 119 images 1080p en 86 s, rendu compris (x264 logiciel : 129 s ; sans Halide : 212 s) ; encodage seul ~20 ms par image 1080p |

## Repris de Multicam A7S

Balance des blancs automatique, courbe asinh de nuit, champs R/B dans le bon
ordre, borne de gain lue sur la caméra et pastille LCG/HCG, coupure des
poses longues, enregistrement SER, timelapse allsky (vidéo MP4 par le moteur
AllskyStudio, détection des traînées par règles, événements, mesure du gain
automatique), téléchargement par morceaux dans la galerie. Encodeur vidéo matériel
(`native/rk_venc`, même interface que l'`aw_venc` de l'A7S) sur Rockchip MPP
compilé par `zero3w/build-mpp.sh` (MPP 1.0.10 ; le dépôt GitHub n'a plus les
sources des décodeurs H.265/VP9/AV1, coupés). Rendus Halide (`app/opt/minicam/native`, compilés sur la carte
par `install.sh`, ~2 min). **Pas repris** : tout ce qui passe par le NPU
de l'A733 (modèles `.nb` à reconvertir en `.rknn`), encodeur vidéo
ClearHDR (IMX585).

## Réseau

- Wi-Fi client (Livebox) : netplan, `/etc/netplan/20-wifi-multicam.yaml`.
- Liaison USB Ethernet : gadget RNDIS + ECM sur le port **OTG**, qui est
  aussi la prise d'alimentation (`minicam-net-usb.service`), networkd :
  carte 192.168.7.3, hôte 192.168.7.1 par DHCP. 30 Mo/s en HTTP. Il faut un
  câble de données vers le PC : sur un chargeur, la carte voit « DCP » et
  aucune donnée ne passe. Même IP que le Pi : clé SSH différente dans
  `known_hosts`.
- Point d'accès `MULTICAM` (mot de passe `multicam`, comme sur le Pi) :
  `minicam-ap.service`, interface `ap0` à côté du client `wlan0` (la puce
  AIC8800 accepte un client et un AP sur deux canaux), 192.168.4.1, DHCP
  .10 à .100 (networkd). **5 GHz canal 36 en 80 MHz**, pas 2,4 GHz comme
  sur le Pi : en 2,4 GHz l'émission parasite la nappe caméra (123 erreurs
  CRC MIPI CSI en 30 s, image dégradée, contre 0 en 5 GHz et une vingtaine
  sans AP). Un téléphone uniquement 2,4 GHz ne le verra donc pas.
  Le partage du temps radio entre les deux canaux divise par deux le débit
  du client Livebox (HTTP 33 → 16 Mo/s) ; une box sur un canal 36-48
  permettrait de mettre l'AP sur le même canal.

## Pièges

- `systemctl reboot` reste parfois bloqué (2 fois sur ~5) : couper et remettre l'alimentation.
- Ne jamais délier/relier rkcif, mipi-csi2 ou csi2-dphy à chaud : BUG noyau (`media_gobj_create`).
- Nappe caméra non blindée : sensible au Wi-Fi 2,4 GHz (voir Réseau).
- Nappe caméra : vérifier l'alignement au pas de 0,5 mm (un décalage d'une
  broche donne SDA/SCL à 0 ou collées au 3,3 V).
