from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, Response

from minicam.api.routes_capture import _write_fits, cv2_bayer_code, fits_black_level, unpack_raw
from minicam.allsky import night, rowfix

log = logging.getLogger(__name__)
router = APIRouter()

# gain automatique des timelapses : écart relatif de luminosité à la cible au-delà
# duquel le gain change, poses ignorées ensuite (le capteur applique le gain
# 2 images plus tard)
AUTO_GAIN_STEP = 0.15
AUTO_GAIN_HOLD = 3
TIMELAPSE_DIR = Path("/timelapse")


def _mean_lum(camera, frame_data, raw: bool) -> float:
    """Luminosité mesurée par le gain automatique des timelapses : moyenne de
    toute l'image ramenée sur 8 bits (RAW linéaire, noir compris), la grandeur
    que vise « Luminosité cible »."""
    if raw and frame_data[0].dtype == np.uint16:
        # A7S : RAW déjà dépaqueté (uint16) — moyenne sous-échantillonnée
        # ramenée sur 8 bits, comme les autres modes.
        mean_lum = float(frame_data[0][::8, ::8].mean()) / 2 ** (camera.raw_bits - 8) + 1e-6
    elif raw:
        # Quick brightness estimate straight from the packed bytes,
        # skipping the sub-byte LSB group (last byte of each pack
        # group): those "coarse" bytes already approximate
        # pixel >> (bits - 8), so no need for a full unpack here.
        # Row stride can be padded beyond the tight packed width
        # (see unpack_raw docstring) — slice to the real width
        # first or padding bytes bleed into the average.
        width = camera.raw_size[0]
        if camera.raw_bits == 12:
            tight = frame_data[0][:, : (width // 2) * 3]
            flat = tight.reshape(-1)
            mean_lum = float((flat[0::3].mean() + flat[1::3].mean()) / 2) + 1e-6
        else:  # 10-bit packed: 4 coarse bytes per 5-byte group
            tight = frame_data[0][:, : (width // 4) * 5]
            flat = tight.reshape(-1)
            coarse = flat[: len(flat) // 5 * 5].reshape(-1, 5)[:, :4]
            mean_lum = float(coarse.mean()) + 1e-6
    else:
        # courbe asinh : l'image développée pose toujours le fond au même
        # niveau ; on prend le fond mesuré, rendu comme en gamma
        sky = camera.sky_lum()
        mean_lum = (sky if sky is not None else float(np.mean(frame_data))) + 1e-6
    return mean_lum


@router.get("/timelapse/auto_gain/measure")
async def auto_gain_measure(request: Request) -> JSONResponse:
    """Une pose RAW avec les réglages actuels de l'aperçu → luminosité dans
    l'échelle de « Luminosité cible » (bouton « Mesurer » de la page)."""
    if getattr(request.app.state, "tl_running", False):
        return JSONResponse({"error": "séquence en cours"}, status_code=409)
    camera = request.app.state.camera
    # même grandeur que la séquence : RAW pour raw_fits, image développée sinon
    raw = request.query_params.get("mode", "raw_fits") == "raw_fits"
    loop = asyncio.get_running_loop()
    try:
        frame_data = await loop.run_in_executor(None, camera.capture_raw if raw else camera.capture_frame)
        lum = _mean_lum(camera, frame_data, raw)
    except Exception as e:
        return JSONResponse({"error": str(e)[:200]}, status_code=500)
    return JSONResponse({"lum": round(lum, 1), "gain": round(float(camera.gain), 2),
                         "exposure_ms": round(camera.exposure_us / 1000, 1)})

@router.get("/timelapse/last.jpg")
async def timelapse_last_jpg(request: Request) -> Response:
    jpeg = getattr(request.app.state, "tl_last_jpeg", None)
    if jpeg is None:
        return Response(status_code=404)
    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.get("/timelapse/status")
async def timelapse_http_status(request: Request) -> JSONResponse:
    return JSONResponse({
        "running": getattr(request.app.state, "tl_running", False),
        "session": getattr(request.app.state, "tl_session", None),
    })


@router.get("/timelapse/sessions")
async def list_sessions() -> JSONResponse:
    sessions = []
    if TIMELAPSE_DIR.exists():
        for d in sorted(TIMELAPSE_DIR.iterdir(), reverse=True):
            if not d.is_dir():
                continue
            info_file = d / "session_info.json"
            info: dict = {}
            if info_file.exists():
                try:
                    info = json.loads(info_file.read_text())
                except Exception:
                    pass
            files = [f for f in d.iterdir() if f.suffix in (".jpg", ".png", ".fits")]
            total_size = sum(f.stat().st_size for f in files)
            sessions.append({
                "session_id": d.name,
                "mode": info.get("mode", "unknown"),
                "started_at": info.get("started_at", ""),
                "end_time": info.get("end_time", ""),
                "frame_count": len(files),
                "size_mb": round(total_size / 1_000_000, 1),
                "has_preview": (d / "preview.jpg").exists(),
                # Allsky (minicam.allsky.night) : vidéo et traînées
                "video": info.get("video"),
                "has_video": (d / "timelapse.mp4").exists(),
                "streak_counts": info.get("streak_counts"),
                "fixed_streaks": info.get("fixed_streaks"),
                "excluded_streaks": info.get("excluded_streaks"),
                "replay": info.get("replay"),
                "video_opts": info.get("video_opts"),
                "denoise_progress": info.get("denoise_progress"),
            })
    return JSONResponse(sessions)


@router.get("/timelapse/sessions/{sid}/preview.jpg")
async def session_preview(sid: str) -> Response:
    path = TIMELAPSE_DIR / sid / "preview.jpg"
    if not path.exists():
        return Response(status_code=404)
    return Response(
        content=path.read_bytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.delete("/timelapse/sessions/{sid}")
async def delete_session(sid: str) -> JSONResponse:
    # Sanitize: session_id must be a single directory name, no path traversal
    if "/" in sid or "\\" in sid or ".." in sid:
        return JSONResponse({"error": "invalid session_id"}, status_code=400)
    path = TIMELAPSE_DIR / sid
    if not path.is_dir():
        return JSONResponse({"error": "not found"}, status_code=404)
    shutil.rmtree(path)
    return JSONResponse({"deleted": sid})


@router.get("/timelapse/disk")
async def timelapse_disk() -> JSONResponse:
    usage = shutil.disk_usage(TIMELAPSE_DIR if TIMELAPSE_DIR.exists() else "/")
    return JSONResponse({
        "total_gb": round(usage.total / 1e9, 1),
        "free_gb":  round(usage.free  / 1e9, 1),
        "used_pct": round(usage.used  / usage.total * 100),
    })


@router.delete("/timelapse/sessions")
async def delete_all_sessions() -> JSONResponse:
    if not TIMELAPSE_DIR.exists():
        return JSONResponse({"deleted": 0})
    count = 0
    for d in TIMELAPSE_DIR.iterdir():
        if d.is_dir():
            shutil.rmtree(d)
            count += 1
    return JSONResponse({"deleted": count})


def _session_files(path: Path) -> list[Path]:
    """Return sorted list of image files (jpg/png/fits) in a session dir."""
    return sorted(
        f for f in path.iterdir()
        if f.suffix in (".jpg", ".png", ".fits") and f.stem.isdigit()
    )


def _fits_to_jpeg(filepath: Path) -> bytes:
    """Debayer a FITS file (written by _write_fits) and return JPEG bytes."""
    raw = filepath.read_bytes()
    naxis1, naxis2 = 0, 0
    bayer_pattern = "RGGB"
    header_end = 0
    for block_start in range(0, len(raw), 2880):
        block = raw[block_start:block_start + 2880]
        for card_start in range(0, 2880, 80):
            card = block[card_start:card_start + 80].decode("ascii", errors="replace")
            if card.startswith("NAXIS1"):
                naxis1 = int(card[10:30].strip())
            elif card.startswith("NAXIS2"):
                naxis2 = int(card[10:30].strip())
            elif card.startswith("BAYERPAT"):
                bayer_pattern = card[10:].strip().strip("'").strip()
            elif card.startswith("END "):
                header_end = block_start + 2880
                break
        if header_end:
            break
    if not (header_end and naxis1 and naxis2):
        raise ValueError("Cannot parse FITS header")
    data_bytes = raw[header_end:header_end + naxis2 * naxis1 * 2]
    data_u16 = (np.frombuffer(data_bytes, dtype=">i2").astype(np.int32) + 32768).astype(np.uint16)
    data_u16 = data_u16.reshape(naxis2, naxis1)
    scaled = np.clip(data_u16 >> 4, 0, 255).astype(np.uint8)
    # Dématriçage d'abord (réduire la mosaïque de Bayer mélangerait les
    # couleurs), puis RGB -> BGR : imencode attend du BGR.
    bgr = cv2.cvtColor(scaled, cv2_bayer_code(bayer_pattern))[:, :, ::-1]
    h, w = scaled.shape
    if w > 1280:
        bgr = cv2.resize(bgr, (1280, int(h * 1280 / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes()


@router.get("/timelapse/sessions/{sid}/frames")
async def session_frame_list(sid: str) -> JSONResponse:
    if "/" in sid or ".." in sid:
        return JSONResponse({"error": "invalid"}, status_code=400)
    path = TIMELAPSE_DIR / sid
    if not path.is_dir():
        return JSONResponse({"error": "not found"}, status_code=404)
    info: dict = {}
    info_file = path / "session_info.json"
    if info_file.exists():
        try:
            info = json.loads(info_file.read_text())
        except Exception:
            pass
    files = _session_files(path)
    # taille des poses (coordonnées des traînées), les JPEG servis étant réduits
    size = None
    if files:
        try:
            if files[0].suffix == ".fits":
                from astropy.io import fits
                hd = fits.getheader(files[0])
                size = [hd["NAXIS1"], hd["NAXIS2"]]
            else:
                img = cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED)
                size = [img.shape[1], img.shape[0]]
        except Exception:
            pass
    return JSONResponse({"count": len(files), "mode": info.get("mode", "unknown"), "size": size})


@router.get("/timelapse/sessions/{sid}/frame/{idx}")
async def session_frame_image(sid: str, idx: int) -> Response:
    if "/" in sid or ".." in sid:
        return Response(status_code=400)
    path = TIMELAPSE_DIR / sid
    if not path.is_dir():
        return Response(status_code=404)
    files = _session_files(path)
    if idx < 1 or idx > len(files):
        return Response(status_code=404)
    filepath = files[idx - 1]
    loop = asyncio.get_event_loop()
    try:
        if filepath.suffix == ".fits":
            jpeg = await loop.run_in_executor(None, _fits_to_jpeg, filepath)
        elif filepath.suffix == ".jpg":
            jpeg = await loop.run_in_executor(None, filepath.read_bytes)
        else:  # png → convert to jpeg for fast browser display
            def _png_to_jpeg(p: Path) -> bytes:
                img = cv2.imread(str(p))
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                return buf.tobytes() if ok else b""
            jpeg = await loop.run_in_executor(None, _png_to_jpeg, filepath)
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "max-age=3600"},
        )
    except Exception as e:
        log.error("frame serve error %s/%d: %s", sid, idx, e)
        return Response(status_code=500)


def _end_datetime(end_str: str) -> datetime:
    h, m = map(int, end_str.split(":"))
    now = datetime.now()
    end_dt = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if end_dt <= now:
        end_dt += timedelta(days=1)
    return end_dt


def _save_frame_sync(data: Any, idx: int, mode: str, session_dir: Path, app: Any) -> None:
    ns = getattr(app.state, "tl_night", None)

    def store(path: Path, encoded: bytes, **img) -> None:
        # séance allsky : traînées analysées, et en mode « événements » pose
        # écrite seulement autour d'une détection (night.NightSession.save)
        if ns is not None:
            ns.save(idx, path, encoded, **img)
        else:
            path.write_bytes(encoded)

    try:
        jpeg_bytes: bytes | None = None

        if mode == "isp_jpeg":
            ok, buf = cv2.imencode(".jpg", data, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                jpeg_bytes = buf.tobytes()
                store(session_dir / f"{idx:08d}.jpg", jpeg_bytes, bgr=data)

        elif mode == "isp_png":
            img = data
            ok, buf = cv2.imencode(".png", img)
            if ok:
                store(session_dir / f"{idx:08d}.png", buf.tobytes(), bgr=img)
            ok_j, j_buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok_j:
                jpeg_bytes = j_buf.tobytes()

        elif mode == "raw_fits":
            # data = (raw_array, metadata) — packed Bayer RAW, no ISP processing
            raw, meta = data
            camera = app.state.camera
            bits = camera.raw_bits
            unpacked = unpack_raw(raw, bits, camera.raw_size[0])
            bayer_pattern = camera.bayer_pattern
            fits_bytes = _write_fits(unpacked, meta, instrument=camera.sensor, bayer_pattern=bayer_pattern,
                                     black_level=fits_black_level(meta, bits, camera.profile), bit_depth=bits)
            store(session_dir / f"{idx:08d}.fits", fits_bytes, raw=unpacked)
            scaled = np.clip(unpacked >> (bits - 8), 0, 255).astype(np.uint8)
            h, w = scaled.shape
            preview = cv2.resize(scaled, (800, int(h * 800 / w))) if w > 800 else scaled
            rgb = cv2.cvtColor(preview, cv2_bayer_code(bayer_pattern))
            ok_j, j_buf = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok_j:
                jpeg_bytes = j_buf.tobytes()

        if jpeg_bytes is not None:
            app.state.tl_last_jpeg = jpeg_bytes
            # Persistent preview for gallery (overwritten each frame)
            (session_dir / "preview.jpg").write_bytes(jpeg_bytes)

    except Exception as e:
        log.error("timelapse save error frame %d: %s", idx, e)


async def _broadcast(app: Any, event: dict) -> None:
    for q in list(app.state.seq_subscribers):
        await q.put(event)


def _broadcast_nowait(app: Any, event: dict) -> None:
    """Synchronous broadcast — safe to call from finally/CancelledError handlers."""
    for q in list(app.state.seq_subscribers):
        try:
            q.put_nowait(event)
        except Exception:
            pass


async def run_timelapse(camera: Any, app: Any, params: dict) -> None:
    mode             = params.get("mode", "isp_jpeg")
    end_str          = params.get("end_time", "23:59")
    auto_gain        = bool(params.get("auto_gain", False))
    auto_gain_target = float(params.get("auto_gain_target", 30.0))
    auto_gain_max    = float(params.get("auto_gain_max", 16.0))
    interval_s       = max(0.0, float(params.get("interval_s", 0) or 0))

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = TIMELAPSE_DIR / session_id
    try:
        session_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        # sans cela la tâche échouait en silence (A7S : /timelapse absent)
        log.error("Timelapse : impossible de créer %s : %s", session_dir, e)
        _broadcast_nowait(app, {"cmd": "tl_error", "detail": f"dossier {session_dir} : {e}"})
        app.state.tl_task = None
        return
    end_dt = _end_datetime(end_str)

    session_info: dict = {
        "mode": mode,
        "started_at": datetime.now().isoformat(),
        "end_time": end_str,
        "gain": camera.gain,
        "exposure_ms": camera.exposure_us / 1000,
    }
    if auto_gain:
        session_info["auto_gain_target"] = auto_gain_target
        session_info["auto_gain_max"]    = auto_gain_max
    if interval_s > 0:
        session_info["interval_s"] = interval_s
    # JPEG/PNG de l'IMX678 : bandes de lignes retirées du RAW avant développement
    # (les FITS restent bruts, corrigés au montage)
    fix_rows = mode != "raw_fits" and rowfix.wanted(camera.sensor)
    if fix_rows:
        session_info["rowfix"] = True
    # JPEG/PNG déjà étirés à la capture (courbe asinh) : pas de réétirement au montage
    if mode != "raw_fits" and camera.tone_curve != "gamma":
        session_info["tone_curve"] = camera.tone_curve
        session_info["sky_level"] = camera.sky_level
        session_info["sky_pct"] = camera.sky_pct
    (session_dir / "session_info.json").write_text(json.dumps(session_info))

    # Allsky : traînées pendant la séquence, vidéo MP4 à la fin (options de la page)
    app.state.tl_night = None
    if any(params.get(k) for k in ("allsky_video", "allsky_streaks", "allsky_events_only")):
        app.state.tl_night = night.NightSession(session_dir, camera.bayer_pattern, params)

    app.state.tl_running = True
    app.state.tl_last_jpeg = None
    app.state.tl_session = {
        "session_id": session_id,
        "mode": mode,
        "dir": str(session_dir),
        "started_at": datetime.now().isoformat(),
        "end_time": end_str,
        "end_dt": end_dt.isoformat(),
        "frame_count": 0,
        "interval_s": interval_s,
    }

    loop = asyncio.get_event_loop()
    frame_count = 0
    last_broadcast = 0.0
    _sent_terminal = False
    tl_gain = camera.gain   # tracks current auto-gain value (separate from camera.gain)
    ag_hold = 0             # poses à ignorer après un changement (gain pas encore appliqué)

    try:
        # All modes (raw_fits and the ISP modes alike) capture at whatever
        # raw_mode is currently selected — no separate reconfigure needed.
        await loop.run_in_executor(None, camera.apply_timelapse_settings)

        await _broadcast(app, {
            "cmd": "tl_started",
            "session": session_id,
            "mode": mode,
            "end_time": end_str,
            "end_dt": end_dt.isoformat(),
        })
        log.info("Timelapse started: session=%s mode=%s end=%s dir=%s",
                 session_id, mode, end_str, session_dir)

        save_fut: asyncio.Future | None = None
        t_last_capture = time.monotonic()

        while app.state.tl_running:
            if datetime.now() >= end_dt:
                break

            # ISP modes use capture_frame() (hardware debayer + NR).
            # raw_fits uses capture_raw() to preserve the unprocessed Bayer data.
            if mode == "raw_fits":
                frame_data = await loop.run_in_executor(None, camera.capture_raw)
            else:
                frame_data = await loop.run_in_executor(None, camera.capture_frame, fix_rows)

            t_now = time.monotonic()
            interval_ms = int((t_now - t_last_capture) * 1000)
            t_last_capture = t_now
            frame_count += 1
            app.state.tl_session["frame_count"] = frame_count

            # Auto-gain: measure brightness of the just-captured frame and adjust
            # gain for the next one.
            # Sans attente : le capteur applique le gain 2 images plus tard,
            # aucune pose n'est perdue ; changé seulement quand la luminosité
            # s'écarte de plus de AUTO_GAIN_STEP de la cible (la nuit, rarement).
            if auto_gain:
                if ag_hold > 0:
                    ag_hold -= 1
                else:
                    mean_lum = _mean_lum(camera, frame_data, mode == "raw_fits")
                    new_gain = max(1.0, min(auto_gain_max, tl_gain * (auto_gain_target / mean_lum) ** 0.3))
                    if abs(auto_gain_target / mean_lum - 1) >= AUTO_GAIN_STEP and abs(new_gain - tl_gain) > 0.01:
                        tl_gain = await loop.run_in_executor(None, camera.set_gain_live, new_gain)
                        ag_hold = AUTO_GAIN_HOLD
                        log.info("TL auto-gain frame=%d lum=%.1f -> gain %.2f", frame_count, mean_lum, tl_gain)

            log.debug("TL frame %d interval=%dms", frame_count, interval_ms)

            # Wait for previous save only AFTER capture — if save is slower than
            # exposure the delay is (save_time - exposure_time), not save_time
            if save_fut is not None:
                await save_fut

            # Pipeline: kick off save in thread while camera captures next frame
            save_fut = loop.run_in_executor(
                None, _save_frame_sync, frame_data, frame_count, mode, session_dir, app
            )

            # Broadcast at most every 5 s
            if t_now - last_broadcast >= 5.0:
                remaining = max(0, int((end_dt - datetime.now()).total_seconds()))
                bcast: dict = {
                    "cmd": "tl_frame",
                    "frame": frame_count,
                    "session": session_id,
                    "remaining_s": remaining,
                    "interval_ms": interval_ms,
                }
                if auto_gain:
                    bcast["gain"] = round(tl_gain, 2)
                await _broadcast(app, bcast)
                last_broadcast = t_now

            # Pad out to the requested interval — subtract time already spent
            # on capture (t_now - t_last_capture) so the interval measures
            # start-to-start, not exposure-plus-sleep.
            if interval_s > 0:
                elapsed = time.monotonic() - t_now
                sleep_s = interval_s - elapsed
                if sleep_s > 0:
                    await asyncio.sleep(sleep_s)

        if save_fut is not None:
            await save_fut

        await _broadcast(app, {
            "cmd": "tl_done",
            "session": session_id,
            "frames": frame_count,
        })
        _sent_terminal = True
        log.info("Timelapse done: %d frames saved to %s", frame_count, session_dir)

    except asyncio.CancelledError:
        log.info("Timelapse cancelled after %d frames", frame_count)
        if save_fut is not None:
            try:
                await asyncio.shield(save_fut)
            except BaseException:
                pass
    except Exception as e:
        log.error("Timelapse error: %s", e)
        _broadcast_nowait(app, {"cmd": "tl_error", "detail": str(e)})
        _sent_terminal = True
    finally:
        app.state.tl_running = False
        app.state.tl_task = None
        if getattr(app.state, "tl_night", None) is not None:
            try:
                app.state.tl_night.finish()
            except Exception:
                log.exception("allsky : fin de session")
            app.state.tl_night = None
        if not _sent_terminal:
            _broadcast_nowait(app, {"cmd": "tl_done", "session": session_id, "frames": frame_count})
        await loop.run_in_executor(None, camera.restore_preview_settings)


# --- Allsky : vidéo et traînées d'une session ---------------------------------
def _session_dir(sid: str) -> Path | None:
    if "/" in sid or "\\" in sid or ".." in sid:
        return None
    path = TIMELAPSE_DIR / sid
    return path if path.is_dir() else None


@router.get("/timelapse/sessions/{sid}/video.mp4")
async def session_video(sid: str) -> Response:
    path = _session_dir(sid)
    if path is None or not (path / "timelapse.mp4").exists():
        return Response(status_code=404)
    return FileResponse(path / "timelapse.mp4", media_type="video/mp4",
                        filename=f"timelapse_{sid}.mp4")


@router.post("/timelapse/sessions/{sid}/video")
async def session_make_video(request: Request, sid: str) -> JSONResponse:
    """(Re)monte la vidéo d'une session terminée. Corps JSON : {"denoise": bool,
    "video_fps", "video_crf", "video_codec"}."""
    path = _session_dir(sid)
    if path is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    tl = getattr(request.app.state, "tl_session", None)
    if getattr(request.app.state, "tl_running", False) and tl and tl.get("session_id") == sid:
        return JSONResponse({"error": "séquence en cours"}, status_code=409)
    try:
        body = await request.json()
    except Exception:
        body = {}
    denoise = bool(body.get("denoise")) and _denoise_available()
    opts = night.video_opts(body)
    bayer = night.session_bayer(path, _camera_bayer(request))
    # FITS débruités sans détection enregistrée : les traînées ne seraient pas
    # protégées → rejeu (détection puis vidéo) à la place
    if denoise and not (path / "streaks.json").exists() and next(path.glob("[0-9]*.fits"), None):
        if not night.replay_session(path, bayer, denoise, {f"video_{k}": v for k, v in opts.items()}):
            return JSONResponse({"error": "un rejeu est déjà en cours"}, status_code=409)
        return JSONResponse({"queued": sid, "denoise": denoise, "video": opts, "replay": True})
    night.queue_video(path, bayer, denoise, opts)
    return JSONResponse({"queued": sid, "denoise": denoise, "video": opts})


def _denoise_available() -> bool:
    return night.npu_model_available() or night.npu_model_available(night.TDENOISE_MODEL)


def _camera_bayer(request: Request) -> str:
    return getattr(request.app.state.camera, "bayer_pattern", None) or "RGGB"


@router.post("/timelapse/sessions/{sid}/replay")
async def session_replay(request: Request, sid: str) -> JSONResponse:
    """Rejoue une session enregistrée : détection des traînées par le
    détecteur actuel (StreakNet sur le NPU), puis vidéo. Corps JSON :
    {"denoise": bool, "video_fps", "video_crf", "video_codec"}."""
    path = _session_dir(sid)
    if path is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    tl = getattr(request.app.state, "tl_session", None)
    if getattr(request.app.state, "tl_running", False) and tl and tl.get("session_id") == sid:
        return JSONResponse({"error": "séquence en cours"}, status_code=409)
    try:
        body = await request.json()
    except Exception:
        body = {}
    denoise = bool(body.get("denoise")) and _denoise_available()
    # options brutes de la page (video_fps…) : replay_session les valide lui-même
    if not night.replay_session(path, night.session_bayer(path, _camera_bayer(request)), denoise, body):
        return JSONResponse({"error": "un rejeu est déjà en cours"}, status_code=409)
    return JSONResponse({"replay": sid, "denoise": denoise})


@router.get("/timelapse/sessions/{sid}/streaks")
async def session_streaks(sid: str) -> JSONResponse:
    path = _session_dir(sid)
    if path is None:
        return JSONResponse({"error": "not found"}, status_code=404)
    f = path / "streaks.json"
    return JSONResponse(json.loads(f.read_text()) if f.exists() else [])


@router.get("/timelapse/sessions/{sid}/streaks/{name}")
async def session_streak_crop(sid: str, name: str) -> Response:
    path = _session_dir(sid)
    if path is None or "/" in name or ".." in name or not name.endswith(".jpg"):
        return Response(status_code=404)
    f = path / "streaks" / name
    if not f.exists():
        return Response(status_code=404)
    return Response(content=f.read_bytes(), media_type="image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


@router.get("/allsky/exclusion.png")
async def allsky_exclusion_get() -> Response:
    if not night.EXCLUSION.exists():
        return Response(status_code=404)
    return Response(content=night.EXCLUSION.read_bytes(), media_type="image/png",
                    headers={"Cache-Control": "no-store"})


@router.put("/allsky/exclusion")
async def allsky_exclusion_put(request: Request) -> JSONResponse:
    """Corps : PNG (blanc = exclu), ramené à EXCLUSION_GRID ; vide = zone retirée."""
    m = cv2.imdecode(np.frombuffer(await request.body(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return JSONResponse({"error": "PNG illisible"}, status_code=400)
    m = cv2.resize(m, night.EXCLUSION_GRID, interpolation=cv2.INTER_NEAREST) > 127
    if not m.any():
        night.EXCLUSION.unlink(missing_ok=True)
        return JSONResponse({"coverage": 0.0})
    night.EXCLUSION.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(night.EXCLUSION), m.astype(np.uint8) * 255)
    return JSONResponse({"coverage": round(float(m.mean()), 4)})


@router.delete("/allsky/exclusion")
async def allsky_exclusion_delete() -> JSONResponse:
    night.EXCLUSION.unlink(missing_ok=True)
    return JSONResponse({"coverage": 0.0})


@router.get("/allsky/capabilities")
async def allsky_capabilities() -> JSONResponse:
    return JSONResponse({"npu_denoise": _denoise_available(),
                         "streaknet": night.npu_model_available(night.STREAK_MODEL),
                         "engine": night.ALLSKY_APP.exists(),
                         "settings": night.SETTINGS.exists()})
