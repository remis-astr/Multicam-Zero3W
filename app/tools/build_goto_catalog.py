#!/usr/bin/env python3
"""Génère le catalogue GoTo de la page Guidage (web/catalog/).

Sélection manuelle des objets les plus faciles (≤ 50 par catégorie), puis :
  - coordonnées J2000, magnitude, taille, constellation : OpenNGC (CC-BY-SA 4.0)
  - étoiles : SIMBAD (position J2000 ramenée à l'époque 2026 par le mouvement
    propre, magnitudes B/V, type spectral) ; vignette dessinée par la page
  - vignettes : image principale de l'article Wikipédia anglais, uniquement si
    elle est sur Wikimedia Commons (licence libre), avec auteur et licence.

La page convertit J2000 → JNow (précession) au moment du GoTo.

Système solaire : ephem.bin, positions apparentes tabulées sur 10 ans
(JPL Horizons), interpolées et corrigées de la parallaxe par la page.

Usage : python3 tools/build_goto_catalog.py [--cache DIR] [--skip-images]
Réseau requis ; les téléchargements sont mis en cache pour les relances.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "opt/minicam/web/catalog"
UA = "MiniCamGotoCatalogBuilder/1.0 (amateur astronomy, offline thumbnails)"
OPENNGC = "https://raw.githubusercontent.com/mattiaverga/OpenNGC/master/database_files/"
THUMB_PX = 240

# (désignation OpenNGC ou Messier, nom français, titre Wikipédia anglais si
# différent de « Messier N » / « NGC N » / « IC N »)
PN = [
    ("M57", "Nébuleuse de la Lyre (Anneau)", None),
    ("M27", "Nébuleuse de l'Haltère", None),
    ("M97", "Nébuleuse du Hibou", None),
    ("M76", "Petite Haltère", None),
    ("NGC7662", "Boule de neige bleue", None),
    ("NGC6543", "Œil de chat", None),
    ("NGC7009", "Nébuleuse Saturne", None),
    ("NGC6826", "Nébuleuse clignotante", None),
    ("NGC2392", "Nébuleuse de l'Esquimau", None),
    ("NGC7293", "Nébuleuse de l'Hélice", None),
    ("NGC3242", "Fantôme de Jupiter", None),
    ("NGC6210", "Nébuleuse de la Tortue", None),
    ("NGC6572", "Nébuleuse émeraude", None),
    ("NGC7027", "Nébuleuse du Chapeau magique", None),
    ("NGC1514", "Boule de cristal", None),
    ("NGC2022", None, None),
    ("NGC40", "Nœud papillon", None),
    ("NGC6781", None, None),
    ("NGC246", "Nébuleuse du Crâne", None),
    ("NGC1535", "Œil de Cléopâtre", None),
    ("NGC2440", None, None),
    ("NGC6818", "Petit joyau", None),
    ("IC418", "Nébuleuse du Spirographe", None),
    ("NGC6369", "Petit fantôme", None),
    ("NGC7008", "Nébuleuse du Fœtus", None),
    ("NGC2371", None, None),
    ("IC4593", "Œil blanc", None),
    ("NGC6302", "Nébuleuse de l'Insecte", None),
    ("NGC1501", "Nébuleuse de l'Huître", None),
    ("IC3568", "Tranche de citron", None),
    ("NGC6905", "Flash bleu", None),
    ("NGC7026", None, None),
]

GALAXIES = [
    ("M31", "Galaxie d'Andromède", None),
    ("M32", "Satellite d'Andromède", None),
    ("M110", "Satellite d'Andromède", None),
    ("M33", "Galaxie du Triangle", None),
    ("M51", "Galaxie du Tourbillon", None),
    ("M81", "Galaxie de Bode", None),
    ("M82", "Galaxie du Cigare", None),
    ("M101", "Galaxie du Moulinet", None),
    ("M104", "Galaxie du Sombrero", None),
    ("M63", "Galaxie du Tournesol", None),
    ("M64", "Galaxie de l'Œil noir", None),
    ("M94", None, None),
    ("M106", None, None),
    ("M65", "Triplet du Lion", None),
    ("M66", "Triplet du Lion", None),
    ("NGC3628", "Galaxie du Hamburger", None),
    ("M95", None, None),
    ("M96", None, None),
    ("M105", None, None),
    ("M74", "Galaxie fantôme", None),
    ("M77", "Cetus A", None),
    ("M83", "Galaxie du Moulinet austral", None),
    ("M87", "Virgo A", None),
    ("M84", "Chaîne de Markarian", None),
    ("M86", "Chaîne de Markarian", None),
    ("M49", None, None),
    ("M60", None, None),
    ("M58", None, None),
    ("M59", None, None),
    ("M88", None, None),
    ("M90", None, None),
    ("M91", None, None),
    ("M98", None, None),
    ("M99", None, None),
    ("M100", None, None),
    ("M61", None, None),
    ("M85", None, None),
    ("NGC5866", "Galaxie du Fuseau (M102)", None),
    ("M108", "Galaxie de la Planche de surf", None),
    ("M109", None, None),
    ("NGC253", "Galaxie du Sculpteur", None),
    ("NGC891", "Galaxie « Fil d'argent »", None),
    ("NGC4565", "Galaxie de l'Aiguille", None),
    ("NGC2403", None, None),
    ("NGC4631", "Galaxie de la Baleine", None),
    ("NGC7331", None, None),
    ("NGC6946", "Galaxie du Feu d'artifice", None),
    ("NGC4449", None, None),
    ("NGC2903", None, None),
    ("NGC4038", "Galaxies des Antennes", "Antennae Galaxies"),
]

GLOBULARS = [
    ("M13", "Grand amas d'Hercule", None),
    ("M92", None, None),
    ("M3", None, None),
    ("M5", None, None),
    ("M15", None, None),
    ("M2", None, None),
    ("M22", "Grand amas du Sagittaire", None),
    ("M4", None, None),
    ("M10", None, None),
    ("M12", None, None),
    ("M14", None, None),
    ("M9", None, None),
    ("M19", None, None),
    ("M28", None, None),
    ("M53", None, None),
    ("M54", None, None),
    ("M55", None, None),
    ("M56", None, None),
    ("M62", None, None),
    ("M68", None, None),
    ("M69", None, None),
    ("M70", None, None),
    ("M71", None, None),
    ("M72", None, None),
    ("M75", None, None),
    ("M79", None, None),
    ("M80", None, None),
    ("M107", None, None),
    ("M30", None, None),
    ("NGC2419", "Vagabond intergalactique", None),
    ("NGC5466", None, None),
    ("NGC6229", None, None),
    ("NGC6712", None, None),
    ("NGC5139", "Oméga du Centaure", "Omega Centauri"),
    ("NGC288", None, None),
]

OPEN_CLUSTERS = [
    ("M45", "Pléiades", None),
    ("C041", "Hyades", "Hyades (star cluster)"),
    ("M44", "Amas de la Ruche (Praesepe)", None),
    ("M7", "Amas de Ptolémée", None),
    ("M6", "Amas du Papillon", None),
    ("M11", "Amas du Canard sauvage", None),
    ("M35", None, None),
    ("M36", None, None),
    ("M37", None, None),
    ("M38", None, None),
    ("M41", None, None),
    ("M46", None, None),
    ("M47", None, None),
    ("M48", None, None),
    ("M50", None, None),
    ("M52", None, None),
    ("M67", None, None),
    ("M93", None, None),
    ("M103", None, None),
    ("M18", None, None),
    ("M21", None, None),
    ("M23", None, None),
    ("M25", None, None),
    ("M26", None, None),
    ("M29", None, None),
    ("M34", None, None),
    ("M39", None, None),
    ("NGC869", "Double amas de Persée (h)", "Double Cluster"),
    ("NGC884", "Double amas de Persée (χ)", "Double Cluster"),
    ("NGC457", "Amas de la Chouette (E.T.)", None),
    ("NGC7789", "Rose de Caroline", None),
    ("NGC752", None, None),
    ("NGC663", None, None),
    ("NGC2158", None, None),
    ("NGC1502", "Cascade de Kemble (extrémité)", None),
    ("Mel020", "Amas d'Alpha Persei", "Alpha Persei Cluster"),
    ("Mel111", "Amas de la Chevelure de Bérénice", "Coma Star Cluster"),
    ("Cl399", "Le Cintre (amas de Brocchi)", "Brocchi's Cluster"),
    ("NGC2169", "Amas « 37 »", None),
    ("NGC6633", None, None),
    ("IC4665", None, None),
    ("NGC2264", "Arbre de Noël et nébuleuse du Cône", None),
    ("NGC7243", None, None),
    ("NGC1528", None, None),
    ("NGC6871", None, None),
    ("NGC2362", "Amas de Tau Canis Majoris", None),
    ("NGC6940", None, None),
    ("NGC7160", None, None),
    ("NGC1647", None, None),
    ("NGC2301", None, None),
]

NEBULAE = [
    ("M42", "Grande nébuleuse d'Orion", None),
    ("M43", "Nébuleuse de De Mairan", None),
    ("M1", "Nébuleuse du Crabe", None),
    ("M8", "Nébuleuse de la Lagune", None),
    ("M16", "Nébuleuse de l'Aigle", None),
    ("M17", "Nébuleuse Oméga (du Cygne)", None),
    ("M20", "Nébuleuse Trifide", None),
    ("M78", None, None),
    ("NGC7000", "Nébuleuse de l'Amérique du Nord", None),
    ("IC5070", "Nébuleuse du Pélican", None),
    ("NGC6960", "Dentelles du Cygne (ouest)", "Veil Nebula"),
    ("NGC6992", "Dentelles du Cygne (est)", "Veil Nebula"),
    ("NGC2237", "Nébuleuse de la Rosette", "Rosette Nebula"),
    ("NGC281", "Nébuleuse Pacman", None),
    ("IC1805", "Nébuleuse du Cœur", None),
    ("IC1848", "Nébuleuse de l'Âme", None),
    ("NGC7635", "Nébuleuse de la Bulle", None),
    ("NGC6888", "Nébuleuse du Croissant", None),
    ("IC434", "Tête de Cheval", "Horsehead Nebula"),
    ("NGC2024", "Nébuleuse de la Flamme", None),
    ("NGC1499", "Nébuleuse de Californie", None),
    ("IC405", "Nébuleuse de l'Étoile flamboyante", None),
    ("IC410", "Nébuleuse des Têtards", None),
    ("NGC7023", "Nébuleuse de l'Iris", None),
    ("NGC1977", "Nébuleuse de l'Homme qui court", None),
    ("NGC2174", "Nébuleuse de la Tête de singe", None),
    ("IC1396", "Trompe d'éléphant", None),
    ("NGC7380", "Nébuleuse du Sorcier", None),
    ("IC2177", "Nébuleuse de la Mouette", None),
    ("NGC2359", "Casque de Thor", None),
    ("IC443", "Nébuleuse de la Méduse", None),
    ("NGC1333", None, None),
    ("NGC2261", "Nébuleuse variable de Hubble", None),
    ("IC5146", "Nébuleuse du Cocon", None),
    ("NGC7129", None, None),
]

# (nom français, identifiant SIMBAD)
STARS = [
    ("Sirius", "alf CMa"), ("Arcturus", "alf Boo"), ("Véga", "alf Lyr"),
    ("Capella", "alf Aur"), ("Rigel", "bet Ori"), ("Procyon", "alf CMi"),
    ("Bételgeuse", "alf Ori"), ("Altaïr", "alf Aql"), ("Aldébaran", "alf Tau"),
    ("Antarès", "alf Sco"), ("Spica (l'Épi)", "alf Vir"), ("Pollux", "bet Gem"),
    ("Fomalhaut", "alf PsA"), ("Deneb", "alf Cyg"), ("Régulus", "alf Leo"),
    ("Adhara", "eps CMa"), ("Castor", "alf Gem"), ("Shaula", "lam Sco"),
    ("Bellatrix", "gam Ori"), ("Elnath", "bet Tau"), ("Alnilam", "eps Ori"),
    ("Alnitak", "zet Ori"), ("Mintaka", "del Ori"), ("Alioth", "eps UMa"),
    ("Dubhe", "alf UMa"), ("Mirfak", "alf Per"), ("Wezen", "del CMa"),
    ("Alkaid", "eta UMa"), ("Menkalinan", "bet Aur"), ("Alhena", "gam Gem"),
    ("Polaris", "alf UMi"), ("Mirzam", "bet CMa"), ("Alphard", "alf Hya"),
    ("Hamal", "alf Ari"), ("Algieba", "gam Leo"), ("Diphda", "bet Cet"),
    ("Nunki", "sig Sgr"), ("Mizar", "zet UMa"), ("Saiph", "kap Ori"),
    ("Kochab", "bet UMi"), ("Rasalhague", "alf Oph"), ("Algol", "bet Per"),
    ("Almach", "gam And"), ("Dénébola", "bet Leo"), ("Sadr", "gam Cyg"),
    ("Schedar", "alf Cas"), ("Caph", "bet Cas"), ("Alphératz", "alf And"),
    ("Mirach", "bet And"), ("Albireo", "bet01 Cyg"),
]

# Système solaire : positions tabulées dans ephem.bin (le Soleil n'y sert qu'au
# calcul de phase/élongation et au blocage du GoTo, il n'est pas proposé)
# (clé astropy, nom français, titre Wikipédia)
SOLAR = [
    ("moon", "Lune", "Moon"), ("mercury", "Mercure", "Mercury (planet)"), ("venus", "Vénus", "Venus"),
    ("mars", "Mars", "Mars"), ("jupiter", "Jupiter", "Jupiter"), ("saturn", "Saturne", "Saturn"),
    ("uranus", "Uranus", "Uranus"), ("neptune", "Neptune", "Neptune"),
]
EPHEM_START = "2026-01-01T00:00:00"
EPHEM_YEARS = 10
MOON_STEP_D = 0.25   # la Lune avance de 13°/jour : pas de 6 h pour l'interpolation

CATEGORIES = [("pn", PN), ("galaxy", GALAXIES), ("globular", GLOBULARS),
              ("open", OPEN_CLUSTERS), ("nebula", NEBULAE)]

CONST_FR = {
    "And": "Andromède", "Aql": "Aigle", "Aqr": "Verseau", "Ari": "Bélier", "Aur": "Cocher",
    "Boo": "Bouvier", "Cam": "Girafe", "Cap": "Capricorne", "Cas": "Cassiopée",
    "Cen": "Centaure", "Cep": "Céphée", "Cet": "Baleine", "CMa": "Grand Chien",
    "CMi": "Petit Chien", "Cnc": "Cancer", "Col": "Colombe", "Com": "Chevelure de Bérénice",
    "CrB": "Couronne boréale", "Crv": "Corbeau", "CVn": "Chiens de chasse", "Cyg": "Cygne",
    "Del": "Dauphin", "Dra": "Dragon", "Eri": "Éridan", "Gem": "Gémeaux", "Her": "Hercule",
    "Hya": "Hydre", "Lac": "Lézard", "Leo": "Lion", "Lep": "Lièvre", "Lyn": "Lynx",
    "Lyr": "Lyre", "Mon": "Licorne", "Oph": "Serpentaire", "Ori": "Orion", "Peg": "Pégase",
    "Per": "Persée", "Psc": "Poissons", "PsA": "Poisson austral", "Pup": "Poupe",
    "Sge": "Flèche", "Sgr": "Sagittaire", "Sco": "Scorpion", "Scl": "Sculpteur",
    "Sct": "Écu de Sobieski", "Ser": "Serpent", "Sex": "Sextant", "Tau": "Taureau",
    "Tri": "Triangle", "UMa": "Grande Ourse", "UMi": "Petite Ourse", "Vir": "Vierge",
    "Vul": "Petit Renard", "Lib": "Balance", "Crt": "Coupe", "Se1": "Serpent", "Se2": "Serpent",
}

# Image principale de l'article remplacée (carte du ciel, mosaïque à coins
# noirs, image partagée par deux objets, article sans image libre)
IMAGE_FILE = {
    "NGC1502": "Kemble's Cascade and NGC 1502 (50733637058).jpg",
    "NGC6229": "NGC 6229.jpg",
    "NGC6712": "NGC 6712 PanS.jpg",
    "NGC3628": "NGC 3628 The Oddest Member of the Leo Triplet.jpg",
    "M65": "M65 Galaxy from the Mount Lemmon SkyCenter Schulman Telescope courtesy Adam Block.jpg",
    "NGC1333": "NGC 1333 (noao0706b).jpg",
    "NGC6992": "NGC6992 Veil Nebula Supernova Remnant from the Mount Lemmon SkyCenter Schulman Telescope courtesy Adam Block.jpg",
    "NGC4631": "NGC 4631- The Whale (noao-n4631vickery).jpg",
}

# Magnitudes V usuelles quand la source n'en donne pas
MAG_FIX = {
    "M22": 5.1, "M62": 6.5, "M69": 7.6, "M70": 7.9, "M71": 6.1, "M107": 7.9, "NGC6712": 8.1,
    "C041": 0.5, "M35": 5.1, "Mel111": 1.8, "NGC2362": 4.1,
    "gam Leo": 2.08, "zet UMa": 2.23,
}


def fetch(url: str, cache: Path, binary: bool = False, retries: int = 6):
    path = cache / hashlib.sha1(url.encode()).hexdigest()
    if path.exists():
        data = path.read_bytes()
    else:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                break
            except Exception as e:  # noqa: BLE001
                if attempt == retries - 1:
                    raise
                # 429 de Wikimedia : respecter Retry-After
                wait = 3 * (attempt + 1)
                if isinstance(e, urllib.error.HTTPError) and e.code == 429:
                    wait = max(int(e.headers.get("Retry-After") or 0), 20 * (attempt + 1))
                print(f"  attente {wait} s ({e})", file=sys.stderr)
                time.sleep(wait)
        path.write_bytes(data)
        time.sleep(0.5)   # politesse envers les API
    return data if binary else data.decode("utf-8")


def sexa(s: str) -> float:
    sign = -1 if s.strip().startswith("-") else 1
    parts = [float(p) for p in s.strip().lstrip("+-").split(":")]
    return sign * (parts[0] + parts[1] / 60 + (parts[2] if len(parts) > 2 else 0) / 3600)


def fnum(s: str):
    try:
        return round(float(s), 2)
    except (TypeError, ValueError):
        return None


def norm_id(d: str) -> str:
    """'NGC40' -> 'NGC0040' (format OpenNGC)."""
    m = re.fullmatch(r"(NGC|IC)(\d+)", d)
    return f"{m[1]}{int(m[2]):04d}" if m else d


def pretty(name: str) -> str:
    m = re.fullmatch(r"(NGC|IC|Mel|Cl|C)0*(\d+)", name)
    if not m:
        return name
    prefix = {"Mel": "Mel", "Cl": "Cr", "C": "Caldwell"}.get(m[1], m[1])
    return f"{prefix} {int(m[2])}"


# Objets absents d'OpenNGC (position SIMBAD)
EXTRA_ROWS = {
    "Mel020": {"Name": "Mel020", "Type": "OCl", "RA": "03:26:28.1", "Dec": "+48:58:30", "Const": "Per",
               "MajAx": "185", "MinAx": "", "V-Mag": "1.2", "B-Mag": "", "M": "", "NGC": "", "IC": "",
               "Common names": "Alpha Persei Cluster"},
}


def load_openngc(cache: Path):
    rows = {}
    by_m = {}
    for fname in ("NGC.csv", "addendum.csv"):
        text = fetch(OPENNGC + fname, cache)
        for r in csv.DictReader(io.StringIO(text), delimiter=";"):
            rows[r["Name"]] = r
    rows.update(EXTRA_ROWS)
    for r in rows.values():
        if r["M"] and r["Type"] != "Dup":
            by_m[int(r["M"])] = r
    return rows, by_m


def resolve(desig: str, rows, by_m):
    m = re.fullmatch(r"M(\d+)", desig)
    r = by_m.get(int(m[1])) if m else rows.get(norm_id(desig))
    if r is None:
        raise KeyError(desig)
    if r["Type"] == "Dup":   # renvoie vers l'entrée principale
        target = (r["NGC"] and f"NGC{int(r['NGC']):04d}") or (r["IC"] and f"IC{int(r['IC']):04d}")
        r = rows[target]
    return r


def designation(r) -> str:
    parts = []
    if r["M"]:
        parts.append(f"M {int(r['M'])}")
    parts.append(pretty(r["Name"]))
    return " · ".join(parts)


def default_title(desig: str) -> str:
    m = re.fullmatch(r"M(\d+)", desig)
    if m:
        return f"Messier {int(m[1])}"
    m = re.fullmatch(r"(NGC|IC)(\d+)", desig)
    return f"{m[1]} {int(m[2])}"


def strip_html(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()


def chunks(seq, n=50):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def wiki_images(titles: list[str], cache: Path) -> dict:
    """Image principale (libre, sur Commons) de chaque article : titre -> (url miniature, crédit).

    `pageimages` ne renvoie par défaut que des images sous licence libre ;
    on vérifie en plus qu'elles sont sur Commons pour en lire l'auteur."""
    files = {t[5:]: t[5:] for t in titles if t.startswith("File:")}   # image imposée
    files = {"File:" + k: v for k, v in files.items()}
    for group in chunks(sorted({t for t in titles if not t.startswith("File:")})):
        data = json.loads(fetch(
            "https://en.wikipedia.org/w/api.php?action=query&format=json&prop=pageimages"
            "&piprop=name&redirects=1&titles=" + urllib.parse.quote("|".join(group)), cache))["query"]
        alias = {}
        for kind in ("normalized", "redirects"):
            for a in data.get(kind, []):
                alias[a["from"]] = a["to"]
        page_img = {p["title"]: p.get("pageimage") for p in data["pages"].values()}
        for t in group:
            final = t
            while final in alias:
                final = alias[final]
            if page_img.get(final):
                files[t] = page_img[final]
    info = {}
    for group in chunks(sorted(set(files.values()))):
        data = json.loads(fetch(
            "https://commons.wikimedia.org/w/api.php?action=query&format=json&prop=imageinfo"
            f"&iiprop=url|extmetadata&iiurlwidth={THUMB_PX * 2}&titles="
            + urllib.parse.quote("|".join("File:" + f for f in group)), cache))["query"]
        norm = {a["to"]: a["from"] for a in data.get("normalized", [])}
        for p in data["pages"].values():
            if "imageinfo" not in p:   # fichier local à Wikipédia (non libre) : ignoré
                continue
            ii = p["imageinfo"][0]
            meta = ii.get("extmetadata", {})
            lic = strip_html(meta.get("LicenseShortName", {}).get("value", ""))
            if not lic:
                continue
            fname = norm.get(p["title"], p["title"]).split(":", 1)[1]
            info[fname.replace(" ", "_")] = (ii.get("thumburl") or ii["url"], {
                "author": strip_html(meta.get("Artist", {}).get("value", ""))[:120] or "inconnu",
                "license": lic,
                "source": ii["descriptionurl"],
            })
    return {t: info[f.replace(" ", "_")] for t, f in files.items() if f.replace(" ", "_") in info}


# Vignettes réduites entières sur fond noir au lieu d'être recadrées au carré
FIT_CONTAIN = {"saturn"}


def make_thumb(url: str, dest: Path, cache: Path, contain: bool = False):
    im = Image.open(io.BytesIO(fetch(url, cache, binary=True))).convert("RGB")
    w, h = im.size
    if contain:
        im.thumbnail((THUMB_PX, THUMB_PX), Image.LANCZOS)
        canvas = Image.new("RGB", (THUMB_PX, THUMB_PX), "black")
        canvas.paste(im, ((THUMB_PX - im.width) // 2, (THUMB_PX - im.height) // 2))
        im = canvas
    else:
        s = min(w, h)
        im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
        im = im.resize((THUMB_PX, THUMB_PX), Image.LANCZOS)
    im.save(dest, "WEBP", quality=72, method=6)


GREEK = {"alf": "α", "bet": "β", "gam": "γ", "del": "δ", "eps": "ε", "zet": "ζ", "eta": "η",
         "kap": "κ", "lam": "λ", "sig": "σ"}


def greek(bayer: str) -> str:
    """'bet01' -> 'β¹'."""
    m = re.fullmatch(r"([a-z]+)0*(\d*)", bayer)
    return GREEK.get(m[1], m[1]) + m[2].translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))


def simbad_stars(cache: Path):
    script = ('output console=off script=off\n'
              'format object "%IDLIST(1)|%COO(d;A D)|%PM(A D)|%FLUXLIST(B;F)|%FLUXLIST(V;F)|%SP(S)"\n'
              + "".join(f"query id {sid}\n" for _, sid in STARS))
    text = fetch("https://simbad.cds.unistra.fr/simbad/sim-script?script=" + urllib.parse.quote(script), cache)
    lines = [ln for ln in text.splitlines() if ln.count("|") == 5]
    if len(lines) != len(STARS):
        raise RuntimeError(f"SIMBAD : {len(lines)} réponses pour {len(STARS)} étoiles\n{text}")
    out = []
    years = 26.0   # J2000 → 2026 : mouvement propre (Arcturus ≈ 1″/an)
    for (name, sid), ln in zip(STARS, lines):
        _, coo, pm, b, v, sp = ln.split("|")
        ra, dec = (float(x) for x in coo.split())
        pmra, pmdec = (float(x) if x.strip() not in ("", "~") else 0.0 for x in pm.split())
        dec2 = dec + pmdec * years / 3.6e6
        ra2 = ra + pmra * years / 3.6e6 / math.cos(math.radians(dec))
        vm, bm = fnum(v), fnum(b)
        if vm is None:
            vm, bm = MAG_FIX.get(sid), None
        bayer, con = sid.split()
        out.append({
            "id": "star-" + sid.replace(" ", "-").lower(),
            "cat": "star", "name": name,
            "desig": f"{greek(bayer)} {con}",
            "ra": round(ra2, 5), "dec": round(dec2, 5), "mag": vm,
            "bv": round(bm - vm, 2) if (bm is not None and vm is not None) else None,
            "sp": sp.strip(), "con": CONST_FR.get(con, con),
        })
    return out


HORIZONS_ID = {"sun": "10", "moon": "301", "mercury": "199", "venus": "299", "mars": "499",
               "jupiter": "599", "saturn": "699", "uranus": "799", "neptune": "899"}


def horizons_table(key: str, start: str, stop: str, step: str, cache: Path):
    """Éphéméride JPL Horizons (DE441) : AD/Déc apparentes géocentriques
    (équateur et équinoxe vrais de la date, sans réfraction) et distance (UA)."""
    q = urllib.parse.urlencode({
        "format": "text", "COMMAND": f"'{HORIZONS_ID[key]}'", "EPHEM_TYPE": "OBSERVER",
        "CENTER": "'500@399'", "START_TIME": f"'{start}'", "STOP_TIME": f"'{stop}'",
        "STEP_SIZE": f"'{step}'", "QUANTITIES": "'2,20'", "ANG_FORMAT": "DEG",
        "CSV_FORMAT": "YES", "OBJ_DATA": "NO", "EXTRA_PREC": "YES",
    })
    text = fetch("https://ssd.jpl.nasa.gov/api/horizons.api?" + q, cache)
    if "$$SOE" not in text:
        raise RuntimeError(f"Horizons {key} : {text[:400]}")
    rows = []
    for line in text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        # date, (drapeaux soleil/lune), AD, Déc, delta, deldot
        nums = [x for x in f[1:] if re.fullmatch(r"-?\d+(\.\d+)?(E[-+]\d+)?", x)]
        rows.append((float(nums[0]), float(nums[1]), float(nums[2])))
    return rows


def build_ephem(dest: Path, cache: Path) -> dict:
    """[AD°, Déc°, distance UA] en float32 par pas, pour chaque astre."""
    import datetime as dt
    import struct

    t0 = dt.datetime.fromisoformat(EPHEM_START)
    days = int(round(365.25 * EPHEM_YEARS))
    t1 = t0 + dt.timedelta(days=days)
    fmt = "%Y-%m-%d %H:%M"
    blocks, bodies, offset = [], [], 0
    for key in ["sun"] + [k for k, _, _ in SOLAR]:
        step = MOON_STEP_D if key == "moon" else 1.0
        rows = horizons_table(key, t0.strftime(fmt), t1.strftime(fmt), f"{int(step * 24 * 60)}m", cache)
        n = int(days / step) + 1
        if len(rows) != n:
            raise RuntimeError(f"Horizons {key} : {len(rows)} lignes au lieu de {n}")
        data = b"".join(struct.pack("<3f", *r) for r in rows)
        blocks.append(data)
        bodies.append({"key": key, "step_d": step, "n": n, "offset": offset})
        offset += len(data)
        print(f"éphémérides {key:8s} {n} pas")
    dest.write_bytes(b"".join(blocks))
    # échelle de temps : dates UT de Horizons ; JD UTC du premier pas
    start_jd = (t0 - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400 + 2451545.0
    return {"file": dest.name, "start_jd": start_jd, "end_jd": start_jd + days,
            "frame": "apparent géocentrique, équateur et équinoxe vrais de la date (JPL Horizons DE441)",
            "bodies": bodies}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=ROOT / "tools/.catalog_cache")
    ap.add_argument("--skip-images", action="store_true")
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    (OUT / "img").mkdir(parents=True, exist_ok=True)

    rows, by_m = load_openngc(args.cache)
    objects = []
    missing_img = []
    for cat, items in CATEGORIES:
        assert len(items) <= 50, cat
        for desig, name_fr, title in items:
            r = resolve(desig, rows, by_m)
            common = r["Common names"].split(",")[0] if r["Common names"] else None
            maj, mnr = fnum(r["MajAx"]), fnum(r["MinAx"])
            mag = fnum(r["V-Mag"]) or fnum(r["B-Mag"]) or MAG_FIX.get(desig)
            oid = desig.lower()
            obj = {
                "id": oid, "cat": cat,
                "name": name_fr or common or designation(r),
                "desig": designation(r),
                "ra": round(sexa(r["RA"]) * 15, 5), "dec": round(sexa(r["Dec"]), 5),
                "mag": mag, "size": [maj, mnr or maj] if maj else None,
                "con": CONST_FR.get(r["Const"], r["Const"]),
            }
            obj["_title"] = ("File:" + IMAGE_FILE[desig]) if desig in IMAGE_FILE else (title or default_title(desig))
            objects.append(obj)
            print(f"{cat:9s} {desig:8s} {obj['name']}")

    for key, name_fr, title in SOLAR:
        objects.append({"id": key, "cat": "solar", "name": name_fr, "desig": "", "body": key, "_title": title})

    if not args.skip_images:
        images = wiki_images([o["_title"] for o in objects], args.cache)
        for o in objects:
            found = images.get(o["_title"])
            if not found:
                missing_img.append(o["desig"] or o["name"])
                continue
            dest = OUT / "img" / f"{o['id']}.webp"
            try:
                make_thumb(found[0], dest, args.cache, contain=o["id"] in FIT_CONTAIN)
            except Exception as e:  # noqa: BLE001
                print(f"  {o['desig']}: vignette impossible ({e})", file=sys.stderr)
                missing_img.append(o["desig"] or o["name"])
                continue
            o["img"] = f"img/{o['id']}.webp"
            o["credit"] = found[1]
    for o in objects:
        o.pop("_title")
    objects += simbad_stars(args.cache)
    ephem = build_ephem(OUT / "ephem.bin", args.cache)
    doc = {
        "version": 1,
        "epoch": "J2000",
        "sources": {
            "positions": "OpenNGC (Mattia Verga, CC-BY-SA 4.0) ; étoiles : SIMBAD (CDS, Strasbourg)",
            "images": "Wikimedia Commons, auteur et licence indiqués pour chaque vignette",
            "ephemerides": "JPL Horizons (NASA/JPL, DE441)",
        },
        "ephem": ephem,
        "objects": objects,
    }
    (OUT / "catalog.json").write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    kept = {o["img"].split("/")[1] for o in objects if "img" in o}
    for f in (OUT / "img").glob("*.webp"):
        if f.name not in kept:
            f.unlink()
    print(f"\n{len(objects)} objets, {len(kept)} vignettes ; sans image : {', '.join(missing_img) or 'aucun'}")


if __name__ == "__main__":
    main()
