"""Trames brutes pour l'autoguideur du M8S (projet « Mecoll M8S pro L »).

Le M8S fait tout le calcul (dépaquetage, détection d'étoiles, guidage,
plate solving) : ici on ne fait que livrer les octets RAW *packés* tels que
picamera2 les fournit — ni dépaquetage, ni compression, ni écriture sur la
SD — pour garder le RPi0 au repos.

Pourquoi HTTP et pas /ws/raw : mesuré le 24/09/2026 sur le lien gadget USB,
une trame de 4,3 Mo met ~1,3 s à partir par le WebSocket (≈3,4 Mo/s, limité
par la pile WebSocket Python) contre ~0,45 s en réponse HTTP, pour un lien
qui tient 20 Mo/s en HTTP brut.
"""
from __future__ import annotations

import asyncio
import ipaddress
import logging
import subprocess
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from minicam.config import read_state, write_state

router = APIRouter()

# Tant qu'une trame de guidage a été demandée dans cette fenêtre, la boucle
# d'aperçu JPEG (routes_preview._capture_loop) se met en pause : elle
# consommerait sinon le CPU du Pi à encoder des JPEG que personne ne regarde
# pendant une session de guidage.
GUIDE_HOLD_S = 10.0


def guide_active(state) -> bool:
    return time.monotonic() - getattr(state, "guide_last_request", -1e9) < GUIDE_HOLD_S


@router.get("/guide/frame")
async def guide_frame(request: Request) -> Response:
    """Une trame RAW packée, avec la pose et le gain courants. Le M8S règle
    la pose d'une session (guidage et solve) via les commandes habituelles
    de /ws/control (set_exposure, set_gain) : changer la pose le temps d'une
    seule trame s'est révélé lent et peu fiable, les trames longues déjà en
    file devant d'abord s'écouler (essais du 24/09/2026)."""
    app = request.app
    if app.state.indi_mode:
        return Response(status_code=409, content=b"INDI mode active")
    app.state.guide_last_request = time.monotonic()
    camera = app.state.camera
    raw, meta = await asyncio.get_event_loop().run_in_executor(None, camera.capture_raw)
    app.state.guide_last_request = time.monotonic()
    width, height = camera.raw_size
    headers = {
        # Géométrie du buffer packé : `stride` octets par ligne, dont seuls
        # les premiers (width*bits/8) portent des pixels (padding éventuel).
        "X-Width": str(width),
        "X-Height": str(height),
        "X-Stride": str(raw.shape[1]),
        "X-Bits": str(camera.raw_bits),
        "X-Bayer": camera.bayer_pattern,
        "X-Raw-Mode": camera.raw_mode,
        # binning 2×2 matériel du mode (RawMode.binned) : le nom ne suffit pas
        # à le déduire (ex. « fast_990 » est binné sans suffixe « _bin »)
        "X-Binned": "1" if camera.current_mode.binned else "0",
        "X-Sensor": camera.sensor,
        "X-Exposure-Us": str(meta.get("ExposureTime", camera.exposure_us)),
        "X-Gain": f"{meta.get('AnalogueGain', camera.gain):.4f}",
        "X-Sensor-Timestamp-Ns": str(meta.get("SensorTimestamp", 0)),
        "X-Wall-Time": f"{time.time():.3f}",
    }
    return Response(content=raw.tobytes(), media_type="application/octet-stream", headers=headers)


# Caméra de guidage vue par la page guidage.html : « » = cette carte (le M8S
# est relayé par son port 8080), sinon l'IP d'une autre carte sur le même
# WiFi (ex. la Minicam cliente du hotspot de la Multicam). Stockée ici et non
# dans le navigateur : téléphone et PC voient le même réglage.
#
# Cette carte relaie alors vers l'autre (nftables, aucun Python dans la
# boucle) : port 8080 -> <IP>:8080 (le M8S, relayé à son tour par l'autre
# carte) et port 8001 -> <IP>:8000 (son interface : /ws/control, flux de
# mise au point). La page ne parle donc qu'à la carte qui la sert, que le
# navigateur soit sur le WiFi ou sur le lien USB (le PC n'a pas de route vers
# 192.168.4.x).
GUIDE_RELAY_CAM_PORT = 8001
_RELAY_TABLE = "guide_relay"
log = logging.getLogger(__name__)


class _GuideSource(BaseModel):
    host: str = ""


def _run(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(args, input=stdin, capture_output=True, text=True, timeout=10)


def apply_guide_relay(host: str) -> None:
    """(Re)pose ou retire le relais vers la caméra de guidage distante.
    Appelé au démarrage de l'API et à chaque changement de /guide/source."""
    _run("sudo", "nft", "delete", "table", "ip", _RELAY_TABLE)
    if not host:
        return
    _run("sudo", "/usr/sbin/sysctl", "-qw", "net.ipv4.ip_forward=1")
    r = _run("sudo", "nft", "-f", "-", stdin=f"""
table ip {_RELAY_TABLE} {{
    chain prerouting {{
        type nat hook prerouting priority dstnat; policy accept;
        tcp dport 8080 dnat to {host}:8080
        tcp dport {GUIDE_RELAY_CAM_PORT} dnat to {host}:8000
    }}
    chain postrouting {{
        type nat hook postrouting priority srcnat; policy accept;
        ip daddr {host} tcp dport {{ 8000, 8080 }} masquerade
    }}
}}
""")
    if r.returncode != 0:
        log.error("relais vers la caméra guide %s : %s", host, r.stderr.strip())
    else:
        log.info("relais vers la caméra guide %s (8080, %d -> 8000)", host, GUIDE_RELAY_CAM_PORT)


def guide_source_host() -> str:
    return read_state().get("guide_source_host", "")


@router.get("/guide/source")
async def get_guide_source() -> dict:
    return {"host": guide_source_host(), "cam_port": GUIDE_RELAY_CAM_PORT}


@router.post("/guide/source")
async def set_guide_source(body: _GuideSource) -> dict:
    host = body.host.strip()
    if host:
        try:
            host = str(ipaddress.IPv4Address(host))
        except ValueError:
            raise HTTPException(400, f"adresse IPv4 invalide : {host!r}")
    state = read_state()
    state["guide_source_host"] = host
    write_state(state)
    await asyncio.get_event_loop().run_in_executor(None, apply_guide_relay, host)
    return {"host": host, "cam_port": GUIDE_RELAY_CAM_PORT}
