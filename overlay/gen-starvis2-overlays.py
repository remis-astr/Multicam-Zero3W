#!/usr/bin/env python3
"""Overlays Zero 3W des Starvis 2 (IMX585, IMX678, IMX662) générés depuis
zero3w-imx477.dts (validé le 08/11/2026) : même chaîne rkcif sans ISP, même
I2C2 m1 / 0x1a, même alimentation GPIO3_C6 ; changent le capteur, les
alimentations nommées par le driver, l'horloge et la liaison 4 voies.

Valeurs reprises de Multicam A7S (driver/starvis2, README) : quartz 24 MHz
(modules StarlightEye et Soho Enterprise, IMX585 et IMX678 validés), liaison
891 Mbit/s par voie (445,5 MHz, seule vitesse validée sur l'A7S ; 1188/1440
inutilisables là-bas), 4 voies par la nappe 22 broches.
"""
from pathlib import Path

here = Path(__file__).resolve().parent
src = (here / "zero3w-imx477.dts").read_text()
body = src[src.index("#include"):]

SENSORS = {
    # nom: (description, préfixe des alimentations, propriétés en plus)
    "imx585": ("Sony IMX585 (StarlightEye / Soho Enterprise)", "lower",
               '\t\tsony,sync-mode = "internal-leader";\n'),
    "imx678": ("Sony IMX678 (Soho Enterprise SE678MBD-C, StarlightEye)", "upper", ""),
    "imx662": ("Sony IMX662 (StarlightEye ou compatible)", "upper", ""),
}

for name, (desc, case, extra) in SENSORS.items():
    b = body.replace("imx477", name)
    b = b.replace(f'compatible = "sony,{name}";', f'compatible = "sony,{name}";\n' + extra.rstrip("\n") if extra else f'compatible = "sony,{name}";')
    if case == "lower":
        for s in ("VANA", "VDIG", "VDDL"):
            b = b.replace(f"{s}-supply", f"{s.lower()}-supply")
    b = b.replace('"rpi-hq-' + name + '"', f'"{name}"')
    b = b.replace("data-lanes = <1 2>;", "data-lanes = <1 2 3 4>;")
    b = b.replace("link-frequencies = /bits/ 64 <450000000>;",
                  "link-frequencies = /bits/ 64 <445500000>;\t/* 891 Mbit/s par voie */")
    assert b.count("<1 2 3 4>") == 5 and "445500000" in b and "24000000" in b, name
    hdr = f"""/dts-v1/;
/plugin/;

/*
 * Radxa Zero 3W (RK3566) : {desc}
 * sur le connecteur caméra 22 broches, nappe 22 broches, 4 voies MIPI.
 * GÉNÉRÉ par gen-starvis2-overlays.py depuis zero3w-imx477.dts. PAS ENCORE
 * ESSAYÉ avec ce capteur.
 *
 * Driver : {name}_rk (DKMS, porté du driver Multicam du Pi, Will Whang).
 * {name.upper()} -> csi2_dphy0 (4 voies) -> mipi_csi2 -> rkcif_mipi_lvds ->
 * /dev/videoN, sans ISP. I2C2 broches m1, adresse 0x1a.
 * GPIO3_C6 : activation du module. Module alimenté à part en 5 V si besoin
 * (IMX678 Soho sur l'A7S : jamais sur le 5 V du connecteur GPIO).
 * Horloge : quartz 24 MHz du module (déclaré, non généré) ; autre quartz
 * (37,125 / 74,25 MHz) : changer les deux clock-frequency.
 * Liaison : 445,5 MHz = 891 Mbit/s par voie (validé sur l'A7S).
 * Nœud multicam-rkcif-gate servi par le module imx327_rk (installé aussi).
 */

"""
    (here / f"zero3w-{name}.dts").write_text(hdr + b)
    print(f"zero3w-{name}.dts")
