'use strict';

const WS_URL = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/control`;

let ws = null;
let reconnectTimer = null;

const elStatus      = document.getElementById('ws-status');
const elGainInput   = document.getElementById('gain-input');
const elGainHint    = document.getElementById('gain-hint');
const elExpoInput   = document.getElementById('expo-input');
const elWbRedInput       = document.getElementById('wb-red-input');
const elWbBlueInput      = document.getElementById('wb-blue-input');
const elContrastInput    = document.getElementById('contrast-input');
const elSharpnessInput   = document.getElementById('sharpness-input');
const elSaturationInput  = document.getElementById('saturation-input');
const elToneCurveSelect  = document.getElementById('tone-curve-select');
const elSkyLevelRow      = document.getElementById('sky-level-row');
const elSkyLevelInput    = document.getElementById('sky-level-input');
const elSkyLevelVal      = document.getElementById('sky-level-val');
const elSkyPctRow        = document.getElementById('sky-pct-row');
const elSkyPctInput      = document.getElementById('sky-pct-input');
const elSkyPctVal        = document.getElementById('sky-pct-val');
const elBrightnessInput  = document.getElementById('brightness-input');
const elWbAutoInput      = document.getElementById('wb-auto-input');
const elResSelect        = document.getElementById('res-select');
const elCameraErrorBanner = document.getElementById('camera-error-banner');
const elReconnect   = document.getElementById('btn-reconnect');
const elStatusBar   = document.getElementById('status-bar');

function setStatus(msg) { elStatusBar.textContent = msg; }


function setControls(enabled) {
  elGainInput.disabled       = !enabled;
  elExpoInput.disabled       = !enabled;
  elWbAutoInput.disabled     = !enabled;
  updateWbInputs();
  elContrastInput.disabled   = !enabled;
  elSharpnessInput.disabled  = !enabled;
  elSaturationInput.disabled = !enabled;
  elToneCurveSelect.disabled = !enabled;
  elSkyLevelInput.disabled = !enabled;
  elSkyPctInput.disabled = !enabled;
  elBrightnessInput.disabled = !enabled;
  elResSelect.disabled       = !enabled;
  if (document.getElementById('btn-tl-start'))
    document.getElementById('btn-tl-start').disabled = !enabled;
}

// --- WebSocket ---

function connect() {
  clearTimeout(reconnectTimer);
  if (ws) {
    // Détacher l'ancien socket avant de le fermer : sinon son onclose
    // replanifie un connect() qui fermera le nouveau, et ainsi de suite
    // (reconnexion toutes les 5 s, avec une boucle d'aperçu de plus à
    // chaque indi_status reçu).
    ws.onopen = ws.onmessage = ws.onclose = ws.onerror = null;
    ws.close();
  }
  elStatus.className  = 'badge connecting';
  elStatus.textContent = 'Connexion…';
  setControls(false);

  const sock = new WebSocket(WS_URL);
  ws = sock;

  ws.onopen = () => {
    elStatus.className  = 'badge connected';
    elStatus.textContent = 'Connecté';
    setStatus('Connecté');
    syncClock();
    send({ cmd: 'status' });
    send({ cmd: 'indi_status' });
    send({ cmd: 'timelapse_status' });
  };

  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);

    if (msg.cmd === 'status' || msg.cmd === 'ack') {
      if (msg.camera_error !== undefined) {
        if (msg.camera_error) {
          elCameraErrorBanner.textContent = 'Caméra indisponible : ' + msg.camera_error;
          elCameraErrorBanner.classList.remove('hidden');
        } else {
          elCameraErrorBanner.classList.add('hidden');
        }
      }
      if (msg.gain_max !== undefined) {
        elGainInput.max = msg.gain_max;
        elGainHint.textContent = `(1 – ${msg.gain_max})`;
      }
      if (msg.gain !== undefined) {
        elGainInput.value = parseFloat(msg.gain).toFixed(1);
        elGainInput.classList.remove('input-error');
      }
      if (msg.open !== undefined) setControls(msg.open);
      if (msg.exposure_ms !== undefined) {
        elExpoInput.value = parseFloat(msg.exposure_ms).toFixed(1);
        elExpoInput.classList.remove('input-error');
      }
      if (msg.raw_modes_info) {
        // libellés « nom — L×H (binning) », comme Lucky/Live Stack
        msg.raw_modes_info.forEach((m, i) => {
          const label = `${m.name} — ${m.width}×${m.height}${m.binned ? ' (binning)' : ''}`;
          if (elResSelect.options[i]?.value === m.name) elResSelect.options[i].textContent = label;
          else if (elResSelect.options.length === i) elResSelect.add(new Option(label, m.name));
        });
      } else if (msg.raw_modes && elResSelect.options.length === 0) {
        msg.raw_modes.forEach(r => {
          const o = document.createElement('option');
          o.value = o.textContent = r;
          elResSelect.appendChild(o);
        });
      }
      if (msg.raw_mode !== undefined) elResSelect.value = msg.raw_mode;
      if (msg.wb_red !== undefined) {
        elWbRedInput.value = parseFloat(msg.wb_red).toFixed(2);
        elWbRedInput.classList.remove('input-error');
      }
      if (msg.wb_blue !== undefined) {
        elWbBlueInput.value = parseFloat(msg.wb_blue).toFixed(2);
        elWbBlueInput.classList.remove('input-error');
      }
      if (msg.wb_auto !== undefined) {
        elWbAutoInput.checked = !!msg.wb_auto;
        updateWbInputs();
      }
      if (msg.contrast !== undefined)       elContrastInput.value   = parseFloat(msg.contrast).toFixed(1);
      if (msg.sharpness !== undefined)      elSharpnessInput.value  = parseFloat(msg.sharpness).toFixed(1);
      if (msg.saturation !== undefined)     elSaturationInput.value = parseFloat(msg.saturation).toFixed(1);
      if (msg.brightness !== undefined)     elBrightnessInput.value = parseFloat(msg.brightness).toFixed(2);
      if (msg.tone_curve !== undefined) {
        elToneCurveSelect.value = msg.tone_curve;
        updateSkyLevelRow();
      }
      if (msg.sky_level !== undefined) {
        elSkyLevelInput.value = Math.round(msg.sky_level * 100);
        elSkyLevelVal.textContent = elSkyLevelInput.value + ' %';
      }
      if (msg.sky_pct !== undefined) {
        elSkyPctInput.value = Math.round(msg.sky_pct);
        elSkyPctVal.textContent = elSkyPctInput.value + ' %';
      }
    }

    if (msg.cmd === 'error')        setStatus('Erreur : ' + msg.detail);
    if (msg.cmd === 'indi_started') _onIndiStarted();
    if (msg.cmd === 'indi_stopped') _onIndiStopped();
    if (msg.cmd === 'indi_status')  _onIndiStatus(msg);
    if (msg.cmd === 'indi_error')   _onIndiError(msg);
    if (msg.cmd === 'tl_started')   _onTlStarted(msg);
    if (msg.cmd === 'tl_frame')     _onTlFrame(msg);
    if (msg.cmd === 'tl_done')      _onTlDone(msg);
    if (msg.cmd === 'tl_error')     _onTlError(msg);
    if (msg.cmd === 'tl_status')    _onTlStatus(msg);
  };

  ws.onclose = () => {
    elStatus.className  = 'badge disconnected';
    elStatus.textContent = 'Déconnecté';
    setControls(false);
    setStatus('Déconnecté — reconnexion dans 5 s…');
    reconnectTimer = setTimeout(connect, 5000);
  };

  ws.onerror = () => sock.close();
}

function send(obj) {
  if (ws && ws.readyState === WebSocket.OPEN)
    ws.send(JSON.stringify(obj));
}

// Le minicam n'a pas d'horloge temps réel matérielle : en mode hotspot il
// n'a jamais d'accès Internet pour se synchroniser en NTP. Le navigateur a
// en général l'heure correcte, donc on la lui transmet à chaque connexion.
function syncClock() {
  fetch('/system/time', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ epoch_ms: Date.now() }),
  }).catch(() => {});
}

// --- Champs de saisie avec validation ---

function attachValueInput(el, min, max, onValid) {
  function commit() {
    const v = parseFloat(el.value);
    const hi = typeof max === 'function' ? max() : max;
    if (isNaN(v) || v < min || v > hi) {
      el.classList.add('input-error');
    } else {
      el.classList.remove('input-error');
      onValid(v);
    }
  }
  el.addEventListener('change', commit);
  el.addEventListener('keydown', e => { if (e.key === 'Enter') { commit(); el.blur(); } });
}

// plafond du capteur (gain_max du statut, posé dans le champ)
attachValueInput(elGainInput, 1, () => parseFloat(elGainInput.max) || 64, v => send({ cmd: 'set_gain', value: v }));

attachValueInput(elExpoInput, 0.1, 120000, v => send({ cmd: 'set_exposure', value_ms: v }));

function sendWb() {
  send({ cmd: 'set_wb', red: parseFloat(elWbRedInput.value), blue: parseFloat(elWbBlueInput.value) });
}

// Balance auto : les gains R/B sont calculés par la caméra, champs en lecture seule.
function updateWbInputs() {
  const locked = elWbAutoInput.disabled || elWbAutoInput.checked;
  elWbRedInput.disabled  = locked;
  elWbBlueInput.disabled = locked;
}

elWbAutoInput.addEventListener('change', () => {
  updateWbInputs();
  send({ cmd: 'set_wb_auto', value: elWbAutoInput.checked });
});

attachValueInput(elWbRedInput,  0.1, 8, sendWb);
attachValueInput(elWbBlueInput, 0.1, 8, sendWb);

function sendIsp() {
  send({
    cmd: 'set_isp',
    contrast:       parseFloat(elContrastInput.value),
    sharpness:      parseFloat(elSharpnessInput.value),
    saturation:     parseFloat(elSaturationInput.value),
    brightness:     parseFloat(elBrightnessInput.value),
  });
}

attachValueInput(elContrastInput,   0,  32, () => sendIsp());
attachValueInput(elSharpnessInput,  0,  16, () => sendIsp());
attachValueInput(elSaturationInput, 0,  32, () => sendIsp());
attachValueInput(elBrightnessInput, -1,  1, () => sendIsp());
function updateSkyLevelRow() {
  const off = elToneCurveSelect.value !== 'asinh';
  elSkyLevelRow.classList.toggle('hidden', off);
  elSkyPctRow.classList.toggle('hidden', off);
}
elToneCurveSelect.addEventListener('change', () => {
  updateSkyLevelRow();
  send({ cmd: 'set_tone_curve', value: elToneCurveSelect.value });
});
elSkyLevelInput.addEventListener('input', () => { elSkyLevelVal.textContent = elSkyLevelInput.value + ' %'; });
elSkyLevelInput.addEventListener('change', () => send({ cmd: 'set_sky_level', value: elSkyLevelInput.value / 100 }));
elSkyPctInput.addEventListener('input', () => { elSkyPctVal.textContent = elSkyPctInput.value + ' %'; });
elSkyPctInput.addEventListener('change', () => send({ cmd: 'set_sky_pct', value: Number(elSkyPctInput.value) }));

elResSelect.addEventListener('change', () => {
  send({ cmd: 'set_mode', value: elResSelect.value });
  setStatus('Changement de mode…');
});

// --- Fullscreen ---

const elPreviewBox  = document.getElementById('preview-box');
const elFullscreen  = document.getElementById('btn-fullscreen');

function toggleFullscreen() {
  if (!document.fullscreenElement) elPreviewBox.requestFullscreen();
  else document.exitFullscreen();
}

elFullscreen.addEventListener('click', toggleFullscreen);
elPreviewBox.addEventListener('dblclick', toggleFullscreen);

document.addEventListener('fullscreenchange', () => {
  elFullscreen.setAttribute('aria-pressed', document.fullscreenElement ? 'true' : 'false');
});

elReconnect.addEventListener('click', () => {
  clearTimeout(reconnectTimer);
  connect();
});

// --- Canvas preview (remplace <img> MJPEG — fonctionne sur tous les navigateurs) ---

const elPreviewCanvas = document.getElementById('preview-canvas');
const previewCtx      = elPreviewCanvas.getContext('2d');
let   previewRunning  = false;
let   previewLoopActive = false;  // une seule boucle à la fois

// La scène (#preview-stage) prend le rapport de l'image reçue et tient dans
// la zone d'affichage (ui.css) : le canvas la remplit, l'image n'est jamais
// déformée et les clics de l'aide à la mise au point restent exacts.
const elPreviewStage = document.getElementById('preview-stage');
let previewAspect = 0;

function resizePreviewCanvas() {
  const w = elPreviewStage.clientWidth;
  const h = elPreviewStage.clientHeight;
  if (w > 0 && h > 0 && (elPreviewCanvas.width !== w || elPreviewCanvas.height !== h)) {
    elPreviewCanvas.width  = w;
    elPreviewCanvas.height = h;
  }
}

async function runPreview() {
  previewRunning = true;
  if (previewLoopActive) return;  // la boucle en cours reprend d'elle-même
  previewLoopActive = true;
  try {
    await previewLoop();
  } finally {
    previewLoopActive = false;
  }
}

async function previewLoop() {
  while (previewRunning) {
    const t0 = performance.now();
    let period = 100;  // cible ~10 fps
    try {
      const resp = await fetch('/preview_frame.jpg');
      if (!resp.ok) {
        period = 1000;  // 503 = pas encore d'image (caméra indisponible)
      } else {
        const blob = await resp.blob();
        const bmp  = await createImageBitmap(blob);
        const ar = bmp.width / bmp.height;
        if (Math.abs(ar - previewAspect) > 1e-3) {
          previewAspect = ar;
          elPreviewStage.style.setProperty('--ar', ar.toFixed(4));
        }
        resizePreviewCanvas();
        previewCtx.drawImage(bmp, 0, 0, elPreviewCanvas.width, elPreviewCanvas.height);
        bmp.close();
      }
    } catch (e) { period = 1000; }
    const wait = Math.max(0, period - (performance.now() - t0));
    if (wait > 0) await new Promise(r => setTimeout(r, wait));
  }
}

// --- Histogram (client-side only, never in captured files) ---

const elHistCanvas = document.getElementById('hist-canvas');
const elHistBtn    = document.getElementById('btn-histogram');

let histEnabled = false;
let histTimer   = null;

const offCanvas = document.createElement('canvas');
offCanvas.width  = 320;
offCanvas.height = 180;
const offCtx = offCanvas.getContext('2d', { willReadFrequently: true });

function resizeHistCanvas() {
  elHistCanvas.width  = elPreviewStage.clientWidth;
  elHistCanvas.height = elPreviewStage.clientHeight;
}

function _drawHistFromImageData(data) {
  resizeHistCanvas();
  const r = new Uint32Array(256);
  const g = new Uint32Array(256);
  const b = new Uint32Array(256);
  for (let i = 0; i < data.length; i += 4) {
    r[data[i]]++; g[data[i + 1]]++; b[data[i + 2]]++;
  }
  let maxV = 1;
  for (let i = 0; i < 256; i++) {
    if (r[i] > maxV) maxV = r[i];
    if (g[i] > maxV) maxV = g[i];
    if (b[i] > maxV) maxV = b[i];
  }
  const ctx = elHistCanvas.getContext('2d');
  const W = elHistCanvas.width, H = elHistCanvas.height;
  ctx.clearRect(0, 0, W, H);
  const hw = Math.floor(W * 0.32);
  const hh = Math.floor(H * 0.26);
  const hx = Math.floor((W - hw) / 2);
  const hy = H - hh - 10;
  ctx.fillStyle = 'rgba(0,0,0,0.58)';
  ctx.fillRect(hx - 3, hy - 3, hw + 6, hh + 6);
  function drawCh(hist, color) {
    ctx.beginPath();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    for (let i = 0; i < 256; i++) {
      const x = hx + (i / 255) * hw;
      const y = hy + hh - (hist[i] / maxV) * hh;
      i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
  drawCh(b, 'rgba(80,130,255,0.85)');
  drawCh(g, 'rgba(80,220,80,0.85)');
  drawCh(r, 'rgba(255,80,80,0.85)');
}

async function updateHistogram() {
  if (!histEnabled) return;
  try {
    if (elPreviewCanvas.width > 0 && elPreviewCanvas.height > 0) {
      // Lire depuis le canvas preview déjà à jour — zéro fetch supplémentaire
      offCtx.drawImage(elPreviewCanvas, 0, 0, offCanvas.width, offCanvas.height);
      _drawHistFromImageData(offCtx.getImageData(0, 0, offCanvas.width, offCanvas.height).data);
    }
  } catch (e) {
    console.error('Histogram error:', e);
  } finally {
    if (histEnabled) histTimer = setTimeout(updateHistogram, 500);
  }
}

function toggleHistogram() {
  histEnabled = !histEnabled;
  elHistBtn.classList.toggle('active', histEnabled);
  if (histEnabled) {
    elHistCanvas.classList.remove('hidden');
    updateHistogram();  // schedule itself via setTimeout
  } else {
    clearTimeout(histTimer);
    elHistCanvas.classList.add('hidden');
    elHistCanvas.getContext('2d').clearRect(0, 0, elHistCanvas.width, elHistCanvas.height);
  }
}

elHistBtn.addEventListener('click', toggleHistogram);

// --- Focus assist (client-side only) ---
// Score = énergie de gradient moyenne dans une zone recadrée/zoomée, en ne
// comptant que les pixels au-dessus d'un seuil de luminance — ignore le
// bruit de fond du ciel nocturne pour ne suivre que la netteté de l'étoile
// (ou du sujet) ciblée. Fonctionne identiquement sur les deux capteurs
// puisqu'il n'analyse que l'image ISP déjà affichée, jamais le RAW.

const elFocusBtn         = document.getElementById('btn-focus');
const elFocusPanel       = document.getElementById('focus-panel');
const elFocusZoomCanvas  = document.getElementById('focus-zoom-canvas');
const focusZoomCtx       = elFocusZoomCanvas.getContext('2d');
const elFocusReticle     = document.getElementById('focus-reticle-canvas');
const elFocusScore       = document.getElementById('focus-score');
const elFocusPeak        = document.getElementById('focus-peak');
const elFocusBarFill     = document.getElementById('focus-bar-fill');
const elBtnFocusReset    = document.getElementById('btn-focus-reset');

let focusEnabled  = false;
let focusTimer    = null;
let focusPeak     = 0;
let focusRoi      = { x: 0.5, y: 0.5 };  // fraction du canvas, 0-1
const FOCUS_LUMA_THRESHOLD = 40;         // ignore le bruit de fond noir du ciel
const FOCUS_CROP_FRACTION  = 0.12;       // taille de la zone recadrée (% du plus petit côté)

function _cropRect() {
  const w = elPreviewCanvas.width, h = elPreviewCanvas.height;
  const size = Math.max(8, Math.round(Math.min(w, h) * FOCUS_CROP_FRACTION));
  const cx = focusRoi.x * w, cy = focusRoi.y * h;
  const x = Math.max(0, Math.min(w - size, Math.round(cx - size / 2)));
  const y = Math.max(0, Math.min(h - size, Math.round(cy - size / 2)));
  return { x, y, size };
}

function _sharpnessScore(data, w, h) {
  let sum = 0, count = 0;
  for (let y = 0; y < h - 1; y++) {
    for (let x = 0; x < w - 1; x++) {
      const i = (y * w + x) * 4;
      const lum = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2];
      if (lum < FOCUS_LUMA_THRESHOLD) continue;
      const iR = i + 4, iD = i + w * 4;
      const lumR = 0.299 * data[iR] + 0.587 * data[iR + 1] + 0.114 * data[iR + 2];
      const lumD = 0.299 * data[iD] + 0.587 * data[iD + 1] + 0.114 * data[iD + 2];
      const gx = lum - lumR, gy = lum - lumD;
      sum += gx * gx + gy * gy;
      count++;
    }
  }
  return count > 0 ? sum / count : 0;
}

function _drawReticle() {
  elFocusReticle.width  = elPreviewCanvas.width;
  elFocusReticle.height = elPreviewCanvas.height;
  const ctx = elFocusReticle.getContext('2d');
  ctx.clearRect(0, 0, elFocusReticle.width, elFocusReticle.height);
  const { x, y, size } = _cropRect();
  ctx.strokeStyle = 'rgba(255,179,0,0.9)';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(x + 0.5, y + 0.5, size, size);
}

function updateFocus() {
  if (!focusEnabled) return;
  try {
    if (elPreviewCanvas.width > 0 && elPreviewCanvas.height > 0) {
      const { x, y, size } = _cropRect();
      const imgData = previewCtx.getImageData(x, y, size, size);
      const score = _sharpnessScore(imgData.data, size, size);
      focusPeak = Math.max(focusPeak, score);

      focusZoomCtx.imageSmoothingEnabled = false;
      focusZoomCtx.clearRect(0, 0, elFocusZoomCanvas.width, elFocusZoomCanvas.height);
      focusZoomCtx.drawImage(
        elPreviewCanvas, x, y, size, size,
        0, 0, elFocusZoomCanvas.width, elFocusZoomCanvas.height
      );

      elFocusScore.textContent = score.toFixed(1);
      elFocusPeak.textContent = 'pic ' + focusPeak.toFixed(1);
      const fillPct = focusPeak > 0 ? Math.min(100, (score / focusPeak) * 100) : 0;
      elFocusBarFill.style.width = fillPct + '%';
      elFocusBarFill.style.background = score >= focusPeak && focusPeak > 0 ? '#ffb300' : '#4caf50';
      _drawReticle();
    }
  } catch (e) {
    console.error('Focus assist error:', e);
  } finally {
    if (focusEnabled) focusTimer = setTimeout(updateFocus, 150);
  }
}

function toggleFocus() {
  focusEnabled = !focusEnabled;
  elFocusBtn.classList.toggle('active', focusEnabled);
  if (focusEnabled) {
    focusPeak = 0;
    elFocusPanel.classList.remove('hidden');
    elFocusReticle.classList.remove('hidden');
    updateFocus();  // se replanifie via setTimeout
  } else {
    clearTimeout(focusTimer);
    elFocusPanel.classList.add('hidden');
    elFocusReticle.classList.add('hidden');
    elFocusReticle.getContext('2d').clearRect(0, 0, elFocusReticle.width, elFocusReticle.height);
  }
}

elFocusBtn.addEventListener('click', toggleFocus);

elBtnFocusReset.addEventListener('click', () => { focusPeak = 0; });

elPreviewCanvas.addEventListener('click', (e) => {
  if (!focusEnabled) return;
  const rect = elPreviewCanvas.getBoundingClientRect();
  focusRoi = {
    x: (e.clientX - rect.left) / rect.width,
    y: (e.clientY - rect.top) / rect.height,
  };
  focusPeak = 0;
});

window.addEventListener('resize', resizePreviewCanvas);

// --- INDI mode ---

const elBtnIndiStart = document.getElementById('btn-indi-start');
const elBtnIndiStop  = document.getElementById('btn-indi-stop');
const elIndiStatus   = document.getElementById('indi-status');

function _onIndiStarted() {
  elBtnIndiStart.classList.add('hidden');
  elBtnIndiStop.classList.remove('hidden');
  elIndiStatus.textContent = 'INDI actif — port 7624 (preview suspendu)';
  elIndiStatus.className = 'indi-status indi-active';
  previewRunning = false;  // suspend preview loop
  setStatus('Mode INDI actif');
}

function _onIndiStopped() {
  elBtnIndiStop.classList.add('hidden');
  elBtnIndiStart.classList.remove('hidden');
  elIndiStatus.textContent = 'Mode API actif';
  elIndiStatus.className = 'indi-status';
  runPreview();  // resume preview loop
  setStatus('Mode API actif');
  send({ cmd: 'status' });
}

function _onIndiStatus(msg) {
  if (msg.running) _onIndiStarted(); else _onIndiStopped();
}

function _onIndiError(msg) {
  elIndiStatus.textContent = 'Erreur INDI : ' + msg.detail;
  elIndiStatus.className = 'indi-status indi-error';
  elBtnIndiStop.classList.add('hidden');
  elBtnIndiStart.classList.remove('hidden');
  if (!previewRunning) runPreview();
}

elBtnIndiStart.addEventListener('click', () => {
  elIndiStatus.textContent = 'Démarrage INDI…';
  send({ cmd: 'start_indi' });
});

elBtnIndiStop.addEventListener('click', () => {
  elIndiStatus.textContent = 'Arrêt INDI…';
  send({ cmd: 'stop_indi' });
});

// --- System (reboot / shutdown) ---

const elBtnReboot   = document.getElementById('btn-reboot');
const elBtnShutdown = document.getElementById('btn-shutdown');
const elSysStatus   = document.getElementById('sys-status');

async function sysAction(action, label) {
  if (!confirm(`Confirmer : ${label} du Pi0 ?`)) return;
  elSysStatus.textContent = `${label} en cours…`;
  elBtnReboot.disabled   = true;
  elBtnShutdown.disabled = true;
  try {
    const r = await fetch(`/system/${action}`, { method: 'POST' });
    const j = await r.json();
    elSysStatus.textContent = j.ok
      ? `${label} demandé — la connexion va se couper.`
      : `Erreur : ${JSON.stringify(j)}`;
  } catch (e) {
    elSysStatus.textContent = `Erreur : ${e}`;
    elBtnReboot.disabled   = false;
    elBtnShutdown.disabled = false;
  }
}

elBtnReboot.addEventListener('click',   () => sysAction('reboot',   'Redémarrage'));
elBtnShutdown.addEventListener('click', () => sysAction('shutdown', 'Arrêt'));

// --- Capteur ---

const elSensorSelect    = document.getElementById('sensor-select');
const elBtnSensorApply  = document.getElementById('btn-sensor-apply');
const elSensorStatus    = document.getElementById('sensor-status');

const elSensorCurrent   = document.getElementById('sensor-current');
const elOrientBox       = document.getElementById('orientation-box');
const elOrientSelect    = document.getElementById('orientation-select');
const elOrientStatus    = document.getElementById('orientation-status');

async function _sensorRefresh() {
  try {
    const r = await fetch('/system/sensor');
    const j = await r.json();
    if (!j.ok) { elSensorCurrent.textContent = `Capteur : ${j.detail || 'état indisponible'}`; return; }
    const label = s => (j.labels && j.labels[s]) || s;
    elSensorSelect.innerHTML = '';
    j.sensors.forEach(s => {
      const o = document.createElement('option');
      o.value = s;
      o.textContent = label(s);
      elSensorSelect.appendChild(o);
    });
    elSensorSelect.value = j.overlay || j.sensor || '';
    elSensorCurrent.textContent = `En service : ${j.sensor ? label(j.sensor) : 'aucun capteur détecté'}`
      + (j.overlay && j.overlay !== j.sensor ? ` — overlay actif : ${label(j.overlay)}` : '');
    elOrientBox.hidden = j.orientation == null;
    if (j.orientation != null) elOrientSelect.value = String(j.orientation);
  } catch (_) {}
}

elOrientSelect.addEventListener('change', async () => {
  const orientation = Number(elOrientSelect.value);
  elOrientSelect.disabled = true;
  elOrientStatus.textContent = 'Changement en cours…';
  try {
    const r = await fetch('/system/orientation', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ orientation }),
    });
    const j = await r.json();
    elOrientStatus.textContent = j.ok
      ? `Orientation : ${elOrientSelect.selectedOptions[0].textContent}`
      : `Erreur : ${j.detail}`;
    if (!j.ok) _sensorRefresh();
  } catch (e) {
    elOrientStatus.textContent = `Erreur : ${e}`;
    _sensorRefresh();
  }
  elOrientSelect.disabled = false;
});

elBtnSensorApply.addEventListener('click', async () => {
  const sensor = elSensorSelect.value;
  const name = elSensorSelect.selectedOptions[0]?.textContent || sensor;
  if (!confirm(
    `Passer au capteur ${name} ?\n` +
    `La carte va redémarrer. Le capteur choisi doit déjà être branché.`
  )) return;
  elBtnSensorApply.disabled = true;
  elSensorStatus.textContent = 'Changement en cours…';
  try {
    const r = await fetch('/system/sensor', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sensor }),
    });
    const j = await r.json();
    elSensorStatus.textContent = j.ok
      ? `${name} choisi — redémarrage en cours.`
      : `Erreur : ${j.detail}`;
    if (!j.ok) elBtnSensorApply.disabled = false;
  } catch (e) {
    elSensorStatus.textContent = `Erreur : ${e}`;
    elBtnSensorApply.disabled = false;
  }
});

_sensorRefresh();

// --- Timelapse ---

const elTlMode       = document.getElementById('tl-mode');
const elTlEndTime    = document.getElementById('tl-end-time');
const elTlInterval   = document.getElementById('tl-interval');
const elBtnTlStart   = document.getElementById('btn-tl-start');
const elBtnTlStop    = document.getElementById('btn-tl-stop');
const elTlStatus     = document.getElementById('tl-status');
const elTlPreviewBox = document.getElementById('tl-preview-box');
const elTlPreviewImg = document.getElementById('tl-preview-img');
const elTlAutoGain   = document.getElementById('tl-auto-gain');
const elTlAutoGainOpts = document.getElementById('tl-auto-gain-opts');
const elTlAgTarget   = document.getElementById('tl-ag-target');
const elTlAgMax      = document.getElementById('tl-ag-max');

elTlAutoGain.addEventListener('change', () => {
  elTlAutoGainOpts.classList.toggle('hidden', !elTlAutoGain.checked);
});

// « Mesurer » : luminosité d'une pose avec les réglages actuels, dans l'échelle
// de la cible (RAW linéaire ramené sur 8 bits pour les FITS), puis « Utiliser »
const elTlAgMeasure = document.getElementById('tl-ag-measure');
const elTlAgResult  = document.getElementById('tl-ag-result');
const elTlAgUse     = document.getElementById('tl-ag-use');
let tlAgMeasured = null;
elTlAgMeasure.addEventListener('click', async () => {
  elTlAgMeasure.disabled = true;
  elTlAgUse.classList.add('hidden');
  elTlAgResult.textContent = 'mesure…';
  try {
    const r = await fetch('/timelapse/auto_gain/measure?mode=' + encodeURIComponent(elTlMode.value));
    const j = await r.json();
    if (!r.ok || j.error) throw new Error(j.error || r.status);
    tlAgMeasured = Math.max(1, Math.round(j.lum));
    elTlAgResult.textContent = `actuelle : ${j.lum} (gain ×${j.gain}, pose ${j.exposure_ms} ms)`;
    elTlAgUse.classList.remove('hidden');
  } catch (e) {
    elTlAgResult.textContent = 'échec : ' + e.message;
  } finally {
    elTlAgMeasure.disabled = false;
  }
});
elTlAgUse.addEventListener('click', () => {
  if (tlAgMeasured != null) elTlAgTarget.value = tlAgMeasured;
});

let tlPreviewTimer = null;

// Options allsky : cochées comme la dernière fois ; débruitage grisé sans NPU/modèle
for (const id of ['tl-allsky-video', 'tl-allsky-denoise', 'tl-allsky-streaks', 'tl-allsky-events']) {
  try { document.getElementById(id).checked = localStorage.getItem(id) === '1'; } catch {}
}
// « Événements seulement » : détection des traînées forcée, choix des types affiché
{
  const ev = document.getElementById('tl-allsky-events');
  const st = document.getElementById('tl-allsky-streaks');
  const sync = () => {
    document.getElementById('tl-events-kinds').classList.toggle('hidden', !ev.checked);
    if (ev.checked) st.checked = true;
  };
  ev.addEventListener('change', sync);
  // débruitage temporel : il protège les traînées repérées par la détection ;
  // sans elle, un satellite est fondu sur 5 poses (« soucoupe »)
  const dn = document.getElementById('tl-allsky-denoise');
  dn.addEventListener('change', () => { if (dn.checked) st.checked = true; });
  st.addEventListener('change', () => { if (!st.checked) { ev.checked = false; dn.checked = false; sync(); } });
  if (dn.checked) st.checked = true;
  sync();
}
fetch('/allsky/capabilities').then(r => r.json()).then(c => {
  const el = document.getElementById('tl-allsky-denoise');
  if (!c.npu_denoise) { el.checked = false; el.disabled = true; el.title = 'NPU ou modèle absent'; }
  if (!c.engine) for (const id of ['tl-allsky-video', 'tl-allsky-denoise']) document.getElementById(id).disabled = true;
}).catch(() => {});

// Options vidéo : mémorisées, envoyées au départ, à « Refaire la vidéo » et à « Rejouer »
const _VIDEO_OPTS = [['tl-video-fps', 'video_fps'], ['tl-video-crf', 'video_crf'], ['tl-video-codec', 'video_codec'],
                     ['tl-video-trail', 'trail'], ['tl-video-stamp', 'video_stamp'], ['tl-video-slow', 'video_slow']];
for (const [id] of _VIDEO_OPTS) {
  const el = document.getElementById(id);
  try { const v = localStorage.getItem(id); if (v !== null) el.value = v; } catch {}
  el.addEventListener('change', () => { try { localStorage.setItem(id, el.value); } catch {} });
}
function _videoOpts() {
  const o = {};
  for (const [id, key] of _VIDEO_OPTS) {
    const v = document.getElementById(id).value;
    if (key === 'trail') {
      // « rem:0.85 » / « ema:0.4 » / « none »
      const [kind, x] = v.split(':');
      o.video_ema = kind === 'ema' ? parseFloat(x) : 1;
      o.video_rem = kind === 'rem' ? parseFloat(x) : 0;
    } else o[key] = key === 'video_codec' ? v : parseInt(v, 10);
  }
  return o;
}

const _KIND_ICON = { 'satellite': '🛰', 'météore': '☄', 'avion': '✈' };
function _allskyLine(s) {
  const parts = [];
  if (s.has_video && s.video !== 'running' && s.video !== 'queued')
    parts.push(`<a class="tl-video-link" href="/timelapse/sessions/${s.session_id}/video.mp4" target="_blank">▶ Vidéo</a>` +
      (s.video_opts ? ` (${s.video_opts.fps} i/s, ${{23: 'standard', 18: 'haute', 14: 'maximale'}[s.video_opts.crf] || 'CRF ' + s.video_opts.crf}, ${s.video_opts.codec === 'h265' ? 'H.265' : 'H.264'}` +
       (s.video_opts.ema && s.video_opts.ema < 1 ? `, EMA α ${s.video_opts.ema}` : '') +
       (s.video_opts.rem > 0 ? `, rémanence ${s.video_opts.rem}` : '') + ')' : ''));
  else if (s.video === 'running') {
    const [k, n] = (s.denoise_progress || '').split('/');
    parts.push(k && k !== n ? `Vidéo : traitement des poses ${s.denoise_progress}…` : 'Vidéo : montage en cours…');
  }
  else if (s.video === 'queued') parts.push('Vidéo : en attente');
  else if (s.video === 'error') parts.push('Vidéo : erreur');
  const c = s.streak_counts || {};
  const n = Object.values(c).reduce((a, b) => a + b, 0);
  const rejected = [s.fixed_streaks ? `${s.fixed_streaks} au même endroit (objet fixe)` : '',
                    s.excluded_streaks ? `${s.excluded_streaks} dans la zone d'exclusion` : '']
    .filter(Boolean).join(', ');
  if (n) parts.push(`<button class="tl-streaks-btn" data-sid="${s.session_id}"` +
    (rejected ? ` title="Non retenues : ${rejected}"` : '') + `>Traînées : ` +
    Object.entries(c).map(([k, v]) => `${_KIND_ICON[k] || ''}${v}`).join(' ') + '</button>');
  const replaying = s.replay && s.replay !== 'done' && s.replay !== 'error';
  if (replaying) parts.push(`Rejeu : traînées ${s.replay}…`);
  else if (s.replay === 'error') parts.push('Rejeu : erreur');
  if (s.frame_count > 0 && s.video !== 'running' && s.video !== 'queued' && !replaying) {
    parts.push(`<button class="tl-mkvideo-btn" data-sid="${s.session_id}">${s.has_video ? 'Refaire' : 'Monter'} la vidéo</button>`);
    parts.push(`<button class="tl-replay-btn" data-sid="${s.session_id}" title="Détection des traînées refaite sur les images enregistrées (détecteur actuel), puis vidéo">Rejouer (traînées + vidéo)</button>`);
  }
  return parts.length ? `<div class="gallery-info-meta tl-allsky">${parts.join(' &bull; ')}</div>` : '';
}

async function _toggleStreaks(card, sid) {
  let box = card.querySelector('.tl-streaks');
  if (box) { box.remove(); return; }
  box = document.createElement('div');
  box.className = 'tl-streaks';
  box.style.cssText = 'display:flex;flex-wrap:wrap;gap:4px;margin-top:6px;width:100%;';
  box.addEventListener('click', e => e.stopPropagation());
  const list = await (await fetch(`/timelapse/sessions/${sid}/streaks`)).json();
  // les plus brillantes d'abord : les vrais objets avant le bruit
  list.sort((a, b) => (b.brightness || 0) - (a.brightness || 0));
  for (const st of list.slice(0, 200)) {
    const fig = document.createElement('figure');
    fig.style.cssText = 'margin:0;font-size:11px;text-align:center;';
    fig.innerHTML = `<img src="/timelapse/sessions/${sid}/streaks/${st.crop}" width="96" height="96" alt="" loading="lazy" ` +
      `title="image ${st.frame}, ${st.length} px, profil ${st.profile_cv}, trous ${st.gaps}">` +
      `<figcaption>${_KIND_ICON[st.kind] || ''} n°${st.frame}</figcaption>`;
    box.appendChild(fig);
  }
  card.appendChild(box);
}

elBtnTlStart.addEventListener('click', () => {
  const msg = { cmd: 'start_timelapse', mode: elTlMode.value, end_time: elTlEndTime.value, ..._videoOpts() };
  const intervalS = parseFloat(elTlInterval.value) || 0;
  if (intervalS > 0) msg.interval_s = intervalS;
  for (const [id, key] of [['tl-allsky-video', 'allsky_video'],
                           ['tl-allsky-denoise', 'allsky_denoise'],
                           ['tl-allsky-streaks', 'allsky_streaks'],
                           ['tl-allsky-events', 'allsky_events_only']]) {
    const el = document.getElementById(id);
    if (el.checked && !el.disabled) msg[key] = true;
    try { localStorage.setItem(id, el.checked ? '1' : '0'); } catch {}
  }
  if (msg.allsky_events_only) {
    msg.allsky_event_kinds = [...document.querySelectorAll('.tl-event-kind:checked')].map(e => e.value);
    if (!msg.allsky_event_kinds.length) {
      elTlStatus.textContent = 'Choisir au moins un type d\'événement';
      return;
    }
  }
  if (elTlAutoGain.checked) {
    msg.auto_gain        = true;
    msg.auto_gain_target = parseFloat(elTlAgTarget.value) || 30;
    msg.auto_gain_max    = parseFloat(elTlAgMax.value)    || 16;
  }
  send(msg);
});

elBtnTlStop.addEventListener('click', () => {
  send({ cmd: 'stop_timelapse' });
  elTlStatus.textContent = 'Arrêt en cours — fin de l\'exposition…';
  elBtnTlStop.disabled = true;
});

function _tlSetRunning(running) {
  elBtnTlStart.classList.toggle('hidden', running);
  elBtnTlStop.classList.toggle('hidden', !running);
  elBtnTlStop.disabled = false;
  // ISP controls disabled during timelapse (settings apply at start)
  elContrastInput.disabled   = running;
  elSharpnessInput.disabled  = running;
  elSaturationInput.disabled = running;
  elToneCurveSelect.disabled = running;
  elSkyLevelInput.disabled = running;
  elSkyPctInput.disabled = running;
  elBrightnessInput.disabled = running;
  if (running) {
    elTlPreviewBox.classList.remove('hidden');
    _startTlPreview();
  }
}

function _onTlStarted(msg) {
  _tlSetRunning(true);
  elTlStatus.textContent = `En cours (${msg.mode}) — fin a ${msg.end_time} | 0 image`;
}

function _onTlFrame(msg) {
  const rem = msg.remaining_s || 0;
  const h = Math.floor(rem / 3600);
  const m = Math.floor((rem % 3600) / 60);
  const gainInfo = msg.gain !== undefined ? ` | gain ${msg.gain}` : '';
  elTlStatus.textContent =
    `En cours — ${msg.frame} images | fin dans ${h}h${String(m).padStart(2,'0')} | ` +
    `intervalle ${msg.interval_ms} ms${gainInfo}`;
}

function _onTlDone(msg) {
  _tlSetRunning(false);
  elTlStatus.textContent = `Termine — ${msg.frames} images sauvegardees`;
  _stopTlPreview();
  if (typeof _loadGallery === 'function') _loadGallery();
}

function _onTlError(msg) {
  _tlSetRunning(false);
  elTlStatus.textContent = `Erreur : ${msg.detail}`;
  _stopTlPreview();
}

function _onTlStatus(msg) {
  if (msg.running) {
    _tlSetRunning(true);
    const s = msg.session;
    if (s) {
      elTlStatus.textContent =
        `En cours (${s.mode}) — ${s.frame_count} images | fin a ${s.end_time}`;
    }
  }
  elBtnTlStart.disabled = !msg.running && elBtnTlStart.disabled;
}

function _startTlPreview() {
  _stopTlPreview();
  _refreshTlPreview();
  tlPreviewTimer = setInterval(_refreshTlPreview, 5000);
}

function _stopTlPreview() {
  if (tlPreviewTimer) { clearInterval(tlPreviewTimer); tlPreviewTimer = null; }
}

function _refreshTlPreview() {
  elTlPreviewImg.src = `/timelapse/last.jpg?t=${Date.now()}`;
}

// --- Gallery ---

const elGalleryList    = document.getElementById('gallery-list');
const elGalleryEmpty   = document.getElementById('gallery-empty');
const elGalleryDisk    = document.getElementById('gallery-disk');
const elBtnRefresh     = document.getElementById('btn-gallery-refresh');
const elBtnPurge       = document.getElementById('btn-gallery-purge');

function _fmtDate(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return d.toLocaleDateString('fr-FR') + ' ' + d.toLocaleTimeString('fr-FR', {hour:'2-digit', minute:'2-digit'});
}

function _modeLabel(m) {
  return m === 'isp_jpeg' ? 'JPEG' : m === 'isp_png' ? 'PNG' : m === 'raw_fits' ? 'FITS' : m;
}

let _galleryTimer = null;
// Mise à jour pendant un montage : la galerie est reconstruite entièrement,
// ce qui fermerait les vignettes de détection ouvertes : on attend leur fermeture.
function _galleryTick() {
  if (document.querySelector('.tl-streaks')) _galleryTimer = setTimeout(_galleryTick, 3000);
  else _loadGallery();
}
async function _loadGallery() {
  try {
    const [resp, diskResp] = await Promise.all([
      fetch('/timelapse/sessions'),
      fetch('/timelapse/disk'),
    ]);
    const sessions = await resp.json();

    if (diskResp.ok) {
      const d = await diskResp.json();
      const freePct = 100 - d.used_pct;
      elGalleryDisk.textContent = `Carte SD : ${d.free_gb} Go libres / ${d.total_gb} Go (${freePct}% libre)`;
      elGalleryDisk.className = 'gallery-disk' + (freePct < 5 ? ' disk-crit' : freePct < 15 ? ' disk-warn' : '');
    }
    elGalleryList.innerHTML = '';
    if (sessions.length === 0) {
      elGalleryEmpty.classList.remove('hidden');
      return;
    }
    elGalleryEmpty.classList.add('hidden');
    sessions.forEach(s => {
      const card = document.createElement('div');
      card.className = 'gallery-card';

      const thumb = s.has_preview
        ? `<img class="gallery-thumb" src="/timelapse/sessions/${s.session_id}/preview.jpg" alt="">`
        : `<div class="gallery-thumb-placeholder">&#128247;</div>`;

      card.innerHTML = `
        ${thumb}
        <div class="gallery-info">
          <div class="gallery-info-title">${s.session_id}</div>
          <div class="gallery-info-meta">
            ${_modeLabel(s.mode)} &bull; ${s.frame_count} images &bull; ${s.size_mb} Mo<br>
            Debut : ${_fmtDate(s.started_at)} &bull; Fin prog. : ${s.end_time || '—'}
          </div>
          ${_allskyLine(s)}
        </div>
        <button class="gallery-del" data-sid="${s.session_id}" title="Supprimer">&#10005;</button>
      `;
      elGalleryList.appendChild(card);
    });

    // Allsky : ces éléments n'ouvrent pas la visionneuse de la carte
    elGalleryList.querySelectorAll('.tl-video-link').forEach(a =>
      a.addEventListener('click', e => e.stopPropagation()));
    elGalleryList.querySelectorAll('.tl-streaks-btn').forEach(btn =>
      btn.addEventListener('click', e => { e.stopPropagation(); _toggleStreaks(btn.closest('.gallery-card'), btn.dataset.sid); }));
    elGalleryList.querySelectorAll('.tl-mkvideo-btn').forEach(btn =>
      btn.addEventListener('click', async e => {
        e.stopPropagation();
        const denoise = document.getElementById('tl-allsky-denoise');
        btn.disabled = true;
        await fetch(`/timelapse/sessions/${btn.dataset.sid}/video`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ denoise: denoise.checked && !denoise.disabled, ..._videoOpts() }) });
        _loadGallery();
      }));

    elGalleryList.querySelectorAll('.tl-replay-btn').forEach(btn =>
      btn.addEventListener('click', async e => {
        e.stopPropagation();
        const denoise = document.getElementById('tl-allsky-denoise');
        btn.disabled = true;
        const r = await fetch(`/timelapse/sessions/${btn.dataset.sid}/replay`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ denoise: denoise.checked && !denoise.disabled, ..._videoOpts() }) });
        if (!r.ok) alert((await r.json()).error || 'Rejeu impossible');
        _loadGallery();
      }));
    // rejeu, débruitage ou montage en cours : la galerie se met à jour seule
    clearTimeout(_galleryTimer);
    if (sessions.some(s => (s.replay && s.replay !== 'done' && s.replay !== 'error')
                           || s.video === 'running' || s.video === 'queued'))
      _galleryTimer = setTimeout(_galleryTick, 3000);

    elGalleryList.querySelectorAll('.gallery-del').forEach(btn => {
      btn.addEventListener('click', async () => {
        const sid = btn.dataset.sid;
        if (!confirm(`Supprimer la session ${sid} ?`)) return;
        const r = await fetch(`/timelapse/sessions/${sid}`, { method: 'DELETE' });
        if (r.ok) _loadGallery();
      });
    });
  } catch (e) {
    elGalleryEmpty.textContent = 'Erreur de chargement.';
    elGalleryEmpty.classList.remove('hidden');
  }
}

elBtnRefresh.addEventListener('click', _loadGallery);

elBtnPurge.addEventListener('click', async () => {
  if (!confirm('Supprimer toutes les sessions timelapse ?')) return;
  await fetch('/timelapse/sessions', { method: 'DELETE' });
  _loadGallery();
});

_loadGallery();

// --- Viewer ---

const elViewerOverlay = document.getElementById('viewer-overlay');
const elViewerImg     = document.getElementById('viewer-img');
const elViewerCounter = document.getElementById('viewer-counter');
const elViewerTitle   = document.getElementById('viewer-title');
const elBtnViewerPrev = document.getElementById('btn-viewer-prev');
const elBtnViewerNext = document.getElementById('btn-viewer-next');
const elBtnViewerClose = document.getElementById('btn-viewer-close');

let _viewerSid   = null;
let _viewerIdx   = 1;
let _viewerCount = 0;

async function _openViewer(sid, startIdx) {
  const resp = await fetch(`/timelapse/sessions/${sid}/frames`);
  if (!resp.ok) return;
  const { count, mode } = await resp.json();
  if (count === 0) return;
  _viewerSid   = sid;
  _viewerCount = count;
  _viewerIdx   = Math.min(Math.max(startIdx || 1, 1), count);
  elViewerTitle.textContent = `${sid}  [${_modeLabel(mode)}]`;
  elViewerOverlay.classList.remove('hidden');
  document.body.style.overflow = 'hidden';
  _viewerLoad();
}

function _viewerLoad() {
  elViewerImg.src = `/timelapse/sessions/${_viewerSid}/frame/${_viewerIdx}`;
  elViewerCounter.textContent = `${_viewerIdx} / ${_viewerCount}`;
  elBtnViewerPrev.disabled = (_viewerIdx <= 1);
  elBtnViewerNext.disabled = (_viewerIdx >= _viewerCount);
  // Prefetch next
  if (_viewerIdx < _viewerCount) new Image().src = `/timelapse/sessions/${_viewerSid}/frame/${_viewerIdx + 1}`;
}

function _closeViewer() {
  elViewerOverlay.classList.add('hidden');
  elViewerImg.src = '';
  document.body.style.overflow = '';
}

elBtnViewerClose.addEventListener('click', _closeViewer);
elBtnViewerPrev.addEventListener('click', () => { if (_viewerIdx > 1) { _viewerIdx--; _viewerLoad(); } });
elBtnViewerNext.addEventListener('click', () => { if (_viewerIdx < _viewerCount) { _viewerIdx++; _viewerLoad(); } });

elViewerOverlay.addEventListener('click', e => {
  if (e.target === elViewerOverlay) _closeViewer();
});

document.addEventListener('keydown', e => {
  if (elViewerOverlay.classList.contains('hidden')) return;
  if (e.key === 'Escape') _closeViewer();
  if (e.key === 'ArrowLeft'  && _viewerIdx > 1)             { _viewerIdx--; _viewerLoad(); }
  if (e.key === 'ArrowRight' && _viewerIdx < _viewerCount)  { _viewerIdx++; _viewerLoad(); }
});

// Attach viewer open to gallery cards (called after render)
function _attachViewerToCards() {
  elGalleryList.querySelectorAll('.gallery-card').forEach(card => {
    const sid = card.querySelector('.gallery-del')?.dataset.sid;
    if (!sid) return;
    card.style.cursor = 'pointer';
    card.addEventListener('click', e => {
      if (e.target.classList.contains('gallery-del')) return;
      _openViewer(sid, 1);
    });
  });
}

new MutationObserver(_attachViewerToCards).observe(elGalleryList, { childList: true });

// --- LED verte RPi ---

const elBtnLedOn  = document.getElementById('btn-led-on');
const elBtnLedOff = document.getElementById('btn-led-off');
const elLedStatus = document.getElementById('led-status');

function _ledSetUI(on) {
  elBtnLedOn.disabled  = on === true;
  elBtnLedOff.disabled = on === false;
  elLedStatus.textContent = on === null ? '' : on ? 'LED allumee' : 'LED eteinte';
}

async function _ledAction(state) {
  elBtnLedOn.disabled  = true;
  elBtnLedOff.disabled = true;
  elLedStatus.textContent = '…';
  try {
    const r = await fetch(`/system/led/${state}`, { method: 'POST' });
    const j = await r.json();
    if (j.ok) _ledSetUI(j.on);
    else elLedStatus.textContent = 'Erreur : ' + j.detail;
  } catch (e) {
    elLedStatus.textContent = 'Erreur : ' + e;
    _ledSetUI(null);
  }
}

elBtnLedOn.addEventListener('click',  () => _ledAction('on'));
elBtnLedOff.addEventListener('click', () => _ledAction('off'));

fetch('/system/led').then(r => r.json()).then(j => { if (j.ok) _ledSetUI(j.on); }).catch(() => {});

// --- WiFi / Hotspot ---

const elWifiState         = document.getElementById('wifi-state');
const elWifiIpRow         = document.getElementById('wifi-ip-row');
const elWifiIpBar         = document.getElementById('wifi-ip-bar');
const elBtnWifiCopy       = document.getElementById('btn-wifi-copy');
const elBtnWifiFixip      = document.getElementById('btn-wifi-fixip');
const elWifiProfileSelect = document.getElementById('wifi-profile-select');
const elWifiNewFields     = document.getElementById('wifi-new-fields');
const elWifiSsid          = document.getElementById('wifi-ssid');
const elWifiPass          = document.getElementById('wifi-pass');
const elBtnWifiConn       = document.getElementById('btn-wifi-connect');
const elBtnWifiDisc       = document.getElementById('btn-wifi-disconnect');

function _wifiSetUI(st) {
  if (st.connected && st.ip) {
    const label = st.ip_method === 'static' ? `IP fixe — ${st.ssid}` : `Connecte — ${st.ssid}`;
    elWifiState.textContent = label;
    elWifiState.className = 'wifi-state wifi-ok';
    elWifiIpBar.textContent = `http://${st.ip}:8000/`;
    elWifiIpRow.classList.remove('hidden');
    const fixed = st.ip_method === 'static';
    elBtnWifiFixip.disabled = fixed;
    elBtnWifiFixip.textContent = fixed ? 'IP fixee' : 'Fixer cette IP';
    elBtnWifiFixip.className = fixed ? 'btn-wifi-fixip fixed' : 'btn-wifi-fixip';
  } else if (st.connected) {
    elWifiState.textContent = `Connecte — ${st.ssid}`;
    elWifiState.className = 'wifi-state wifi-ok';
    elWifiIpRow.classList.add('hidden');
  } else if (st.enabled) {
    elWifiState.textContent = 'WiFi actif, non connecte';
    elWifiState.className = 'wifi-state';
    elWifiIpRow.classList.add('hidden');
  } else {
    elWifiState.textContent = 'WiFi desactive';
    elWifiState.className = 'wifi-state';
    elWifiIpRow.classList.add('hidden');
  }
}

async function _wifiRefreshProfiles() {
  try {
    const r = await fetch('/system/wifi/profiles');
    const j = await r.json();
    if (!j.ok) return;
    const current = elWifiProfileSelect.value;
    while (elWifiProfileSelect.options.length > 1) elWifiProfileSelect.remove(1);
    for (const name of j.profiles) {
      const opt = document.createElement('option');
      opt.value = name;
      opt.textContent = name;
      elWifiProfileSelect.appendChild(opt);
    }
    if (j.profiles.includes(current)) elWifiProfileSelect.value = current;
  } catch (_) {}
}

async function _wifiRefresh() {
  try {
    const r = await fetch('/system/wifi');
    const j = await r.json();
    if (j.ok) _wifiSetUI(j);
  } catch (_) {}
}

elBtnWifiCopy.addEventListener('click', () => {
  const url = elWifiIpBar.textContent;
  if (!url) return;
  navigator.clipboard.writeText(url).then(() => {
    const prev = elBtnWifiCopy.textContent;
    elBtnWifiCopy.textContent = '✓';
    setTimeout(() => { elBtnWifiCopy.textContent = prev; }, 1500);
  }).catch(() => {});
});

elBtnWifiFixip.addEventListener('click', async () => {
  elBtnWifiFixip.disabled = true;
  elBtnWifiFixip.textContent = 'En cours…';
  try {
    const r = await fetch('/system/wifi/fixip', { method: 'POST' });
    const j = await r.json();
    if (j.ok) {
      await _wifiRefresh();
    } else {
      elWifiState.textContent = 'Erreur fixip : ' + j.detail;
      elWifiState.className = 'wifi-state wifi-err';
      elBtnWifiFixip.disabled = false;
      elBtnWifiFixip.textContent = 'Fixer cette IP';
    }
  } catch (e) {
    elWifiState.textContent = 'Erreur : ' + e;
    elWifiState.className = 'wifi-state wifi-err';
    elBtnWifiFixip.disabled = false;
    elBtnWifiFixip.textContent = 'Fixer cette IP';
  }
});

elWifiProfileSelect.addEventListener('change', () => {
  const isNew = elWifiProfileSelect.value === '';
  elWifiNewFields.classList.toggle('hidden', !isNew);
});

elBtnWifiConn.addEventListener('click', async () => {
  const profile = elWifiProfileSelect.value;
  const ssid = profile || elWifiSsid.value.trim();
  if (!ssid) {
    elWifiState.textContent = 'Entrez un nom de reseau (SSID)';
    elWifiState.className = 'wifi-state wifi-err';
    return;
  }
  elBtnWifiConn.disabled = true;
  elBtnWifiDisc.disabled = true;
  elWifiState.textContent = 'Connexion en cours…';
  elWifiState.className = 'wifi-state wifi-busy';
  try {
    const r = await fetch('/system/wifi/connect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ssid, password: profile ? '' : elWifiPass.value }),
    });
    const j = await r.json();
    if (j.ok) {
      await _wifiRefresh();
    } else {
      elWifiState.textContent = 'Erreur : ' + j.detail;
      elWifiState.className = 'wifi-state wifi-err';
    }
  } catch (e) {
    elWifiState.textContent = 'Erreur : ' + e;
    elWifiState.className = 'wifi-state wifi-err';
  } finally {
    elBtnWifiConn.disabled = false;
    elBtnWifiDisc.disabled = false;
  }
});

elBtnWifiDisc.addEventListener('click', async () => {
  elBtnWifiConn.disabled = true;
  elBtnWifiDisc.disabled = true;
  elWifiState.textContent = 'Deconnexion…';
  elWifiState.className = 'wifi-state wifi-busy';
  try {
    await fetch('/system/wifi/disconnect', { method: 'POST' });
    await _wifiRefresh();
  } catch (e) {
    elWifiState.textContent = 'Erreur : ' + e;
    elWifiState.className = 'wifi-state wifi-err';
  } finally {
    elBtnWifiConn.disabled = false;
    elBtnWifiDisc.disabled = false;
  }
});

_wifiRefreshProfiles();
_wifiRefresh();
setInterval(_wifiRefresh, 10_000);

connect();
runPreview();
