// Zone d'exclusion des traînées (page Timelapse, sous « Détection des
// traînées ») : on peint sur une image du ciel les endroits à ignorer
// (arbre, toit, antenne) ; une traînée dont au moins la moitié du tracé est
// dans la zone n'est pas retenue (minicam.allsky.streaks, _outside_zone).
// Complète la carte de fréquentation automatique : la zone agit dès la
// première pose, mais se redessine si la caméra change de place.
// Fond : l'aperçu en direct (scène actuelle, par défaut) ou une pose du
// milieu d'une séance enregistrée, avec, en option, les traînées détectées
// sur cette séance (en jaune).
// Zone enregistrée sur la carte (/allsky/exclusion, grille 192×108) ;
// elle sert aux nouvelles séquences et aux rejeux.
(() => {
  const GW = 192, GH = 108;
  const mask = new Uint8Array(GW * GH);
  let dirty = false;

  const html = `
    <div class="field">
      <button id="sz-open" class="btn-small" type="button"
        title="Peindre les endroits du ciel où les traînées doivent être ignorées (arbre, toit, antenne). Une traînée dont au moins la moitié du tracé est dans la zone n'est pas retenue.">Zone d'exclusion…</button>
      <span id="sz-state" class="hint"></span>
    </div>
    <div class="hint">Zone de la scène actuelle : elle sert à toutes les séquences suivantes (et aux rejeux de séances).</div>
    <div id="sz-panel" class="hidden" style="display:flex;flex-direction:column;gap:6px;">
      <div class="field">
        <label for="sz-bg">Fond</label>
        <select id="sz-bg" class="value-input"><option value="live">Aperçu en direct (scène actuelle)</option></select>
      </div>
      <button id="sz-refresh" class="btn-small" type="button">Rafraîchir l'aperçu</button>
      <div class="field check">
        <label for="sz-show-streaks">Traînées de la séance</label>
        <input type="checkbox" id="sz-show-streaks" checked>
      </div>
      <div class="field">
        <label for="sz-bright">Luminosité du fond</label>
        <input type="range" id="sz-bright" min="1" max="12" step="0.5" value="4">
      </div>
      <div style="position:relative;width:100%;line-height:0;background:#000;">
        <img id="sz-img" alt="" style="width:100%;display:block;">
        <canvas id="sz-lines" style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none;"></canvas>
        <canvas id="sz-mask" width="${GW}" height="${GH}"
          style="position:absolute;inset:0;width:100%;height:100%;image-rendering:pixelated;touch-action:none;cursor:crosshair;"></canvas>
      </div>
      <div class="field">
        <label for="sz-brush">Pinceau</label>
        <select id="sz-brush" class="value-input">
          <option value="2">Fin</option><option value="5" selected>Moyen</option><option value="10">Gros</option>
        </select>
      </div>
      <div class="field">
        <label for="sz-tool">Outil</label>
        <select id="sz-tool" class="value-input">
          <option value="1" selected>Peindre (exclure)</option><option value="0">Gommer</option>
        </select>
      </div>
      <div class="button-pair">
        <button id="sz-clear" class="btn-small" type="button">Tout effacer</button>
        <button id="sz-save" class="btn-primary" type="button">Enregistrer</button>
      </div>
    </div>`;

  const $ = (id) => document.getElementById(id);
  const coverage = () => mask.reduce((a, v) => a + v, 0) / mask.length;

  function showState(msg) {
    const c = coverage();
    $('sz-state').textContent = msg || (c ? `${(c * 100).toFixed(1)} % de l'image exclus` : 'aucune zone');
  }

  function drawMask() {
    const cv = $('sz-mask'), ctx = cv.getContext('2d');
    const im = ctx.createImageData(GW, GH);
    for (let i = 0; i < mask.length; i++) {
      if (!mask[i]) continue;
      im.data.set([255, 40, 40, 120], i * 4);
    }
    ctx.putImageData(im, 0, 0);
  }

  async function loadMask() {
    mask.fill(0);
    const r = await fetch('/allsky/exclusion.png', { cache: 'no-store' }).catch(() => null);
    if (r && r.ok) {
      const bmp = await createImageBitmap(await r.blob());
      const c = new OffscreenCanvas(GW, GH), ctx = c.getContext('2d');
      ctx.drawImage(bmp, 0, 0, GW, GH);
      const d = ctx.getImageData(0, 0, GW, GH).data;
      for (let i = 0; i < mask.length; i++) mask[i] = d[i * 4] > 127 ? 1 : 0;
    }
    dirty = false;
    drawMask();
    showState();
  }

  async function loadSessions() {
    const sel = $('sz-bg');
    const list = await fetch('/timelapse/sessions').then((r) => r.json()).catch(() => []);
    sel.length = 1;
    for (const s of list) {
      if (!(s.frame_count > 0)) continue;
      const o = document.createElement('option');
      o.value = s.session_id;
      o.textContent = `Séance ${s.session_id}`;
      sel.appendChild(o);
    }
  }

  async function loadBackground() {
    const sid = $('sz-bg').value;
    const img = $('sz-img'), lines = $('sz-lines');
    lines.getContext('2d').clearRect(0, 0, lines.width, lines.height);
    $('sz-refresh').classList.toggle('hidden', sid !== 'live');
    if (sid === 'live') {
      // l'aperçu ne repart qu'à la première demande (503 le temps d'avoir une image)
      for (let i = 0; i < 20; i++) {
        const r = await fetch(`/preview_frame.jpg?t=${Date.now()}`, { cache: 'no-store' }).catch(() => null);
        if (r && r.ok) {
          if (img.src.startsWith('blob:')) URL.revokeObjectURL(img.src);
          img.src = URL.createObjectURL(await r.blob());
          return;
        }
        await new Promise((ok) => setTimeout(ok, 500));
      }
      showState("pas d'aperçu : caméra arrêtée ?");
      return;
    }
    const fr = await fetch(`/timelapse/sessions/${sid}/frames`).then((r) => r.json()).catch(() => null);
    if (!fr || !fr.count) return;
    img.src = `/timelapse/sessions/${sid}/frame/${Math.max(1, Math.round(fr.count / 2))}`;
    if (!$('sz-show-streaks').checked || !fr.size) return;
    const st = await fetch(`/timelapse/sessions/${sid}/streaks`).then((r) => r.json()).catch(() => []);
    // traînées en coordonnées de la pose entière, tracées sur une toile de même taille
    lines.width = fr.size[0];
    lines.height = fr.size[1];
    const ctx = lines.getContext('2d');
    ctx.strokeStyle = 'rgba(255,220,0,0.5)';
    ctx.lineWidth = Math.max(2, fr.size[0] / 640);
    ctx.beginPath();
    for (const s of st) { ctx.moveTo(s.x1, s.y1); ctx.lineTo(s.x2, s.y2); }
    ctx.stroke();
  }

  function paint(e) {
    const r = $('sz-mask').getBoundingClientRect();
    const cx = (e.clientX - r.left) / r.width * GW, cy = (e.clientY - r.top) / r.height * GH;
    const rad = Number($('sz-brush').value), v = Number($('sz-tool').value);
    for (let y = Math.max(0, Math.floor(cy - rad)); y <= Math.min(GH - 1, cy + rad); y++)
      for (let x = Math.max(0, Math.floor(cx - rad)); x <= Math.min(GW - 1, cx + rad); x++)
        if ((x + 0.5 - cx) ** 2 + (y + 0.5 - cy) ** 2 <= rad * rad) mask[y * GW + x] = v;
    dirty = true;
    drawMask();
    showState();
  }

  async function save() {
    const c = new OffscreenCanvas(GW, GH), ctx = c.getContext('2d');
    const im = ctx.createImageData(GW, GH);
    for (let i = 0; i < mask.length; i++) {
      const g = mask[i] ? 255 : 0;
      im.data.set([g, g, g, 255], i * 4);
    }
    ctx.putImageData(im, 0, 0);
    const blob = await c.convertToBlob({ type: 'image/png' });
    const r = await fetch('/allsky/exclusion', { method: 'PUT', body: blob })
      .then((x) => x.json()).catch((e) => ({ error: String(e) }));
    if (r.error) { showState(`Erreur : ${r.error}`); return; }
    dirty = false;
    showState(r.coverage ? `enregistrée (${(r.coverage * 100).toFixed(1)} % exclus)` : 'zone retirée');
  }

  addEventListener('DOMContentLoaded', () => {
    const field = $('tl-allsky-streaks')?.closest('.field');
    if (!field) return;
    field.insertAdjacentHTML('afterend', html);
    const panel = $('sz-panel');
    $('sz-open').addEventListener('click', async () => {
      const open = panel.classList.toggle('hidden') === false;
      $('sz-open').textContent = open ? 'Fermer la zone' : "Zone d'exclusion…";
      if (!open) {
        if (dirty) showState('modifications non enregistrées');
        return;
      }
      await Promise.all([loadMask(), loadSessions()]);
      await loadBackground();
    });
    $('sz-bg').addEventListener('change', loadBackground);
    $('sz-refresh').addEventListener('click', loadBackground);
    $('sz-show-streaks').addEventListener('change', loadBackground);
    $('sz-bright').addEventListener('input', (e) => {
      $('sz-img').style.filter = `brightness(${e.target.value})`;
    });
    $('sz-img').style.filter = `brightness(${$('sz-bright').value})`;
    const cv = $('sz-mask');
    cv.addEventListener('pointerdown', (e) => { cv.setPointerCapture(e.pointerId); paint(e); });
    cv.addEventListener('pointermove', (e) => { if (e.buttons) paint(e); });
    $('sz-clear').addEventListener('click', () => { mask.fill(0); dirty = true; drawMask(); showState(); });
    $('sz-save').addEventListener('click', save);
    loadMask();
  });
})();
