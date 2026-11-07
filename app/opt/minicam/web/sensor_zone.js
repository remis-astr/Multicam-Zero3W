// Fenêtre lue par le capteur (drivers à fenêtre déplaçable : imx477 de
// usr/src/imx477-planetary…), tracée directement sur l'aperçu de la page,
// comme l'onglet Capture de Rpicamera3 et la Multicam A7S. À la
// différence du menu « ROI » (recadrage logiciel centré, le capteur lit tout
// le mode), la fenêtre se place sur le capteur lui-même.
// Bouton « ✛ Tracer » (ou touche Échap pour en sortir), puis sur l'aperçu :
//  - clic : la fenêtre du mode courant est recentrée sur ce point, pendant
//    le flux (pas de réouverture, effet en 2 images) ; flèches du clavier :
//    pas de 16 px natifs (Maj : 128) ;
//  - rectangle : fenêtre libre de cette taille (mode « zone »), d'où la
//    cadence (moins de lignes et de pixels par ligne) ; caméra rouverte,
//    page rechargée.
// « Recentrer » : fenêtre au centre ; « Plein champ » : mode binné le plus
// léger lisant tout le capteur, pour choisir une zone.
// Aperçu utilisé : #preview-canvas (page principale : le mode entier, réduit) ;
// sur Lucky/Live Stack, pas d'aperçu du capteur : boutons seulement, le tracé
// se fait depuis la page principale. Rien n'apparaît si le driver n'a pas de
// fenêtre déplaçable (/api/sensor_zone renvoie null).
(() => {
  const post = (path, body) => fetch(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  }).then((r) => r.json()).catch((e) => ({ error: String(e) }));
  // null aussi si le serveur n'a pas la route (pages servies par Rpicamera3)
  const getZone = () => fetch('/api/sensor_zone').then((r) => (r.ok ? r.json() : null)).catch(() => null);

  // Taille alignée comme le fera le serveur, et cadence estimée (formule du driver)
  function zonePreview(z, w, h) {
    const al = (v, lo, s, hi) => Math.min(lo + Math.round((Math.max(lo, Math.min(hi, v)) - lo) / s) * s, hi - (hi - lo) % s);
    const rw = al(w, z.roi_min[0], z.roi_step[0], z.roi_max[0]);
    const rh = al(h, z.roi_min[1], z.roi_step[1], z.roi_max[1]);
    const t = z.timing;
    const line = Math.max(rw * t.bits * t.line_clk_per_bit + t.line_extra, t.line_min);
    return { w: rw, h: rh, fps: t.clock_hz / (line * (rh + t.vblank) * (t.frame_mult || 1)) };
  }
  const offText = (z) => (z.crop_offset[0] || z.crop_offset[1] ? ` · décalage ${z.crop_offset[0]}, ${z.crop_offset[1]}` : ' · centrée');
  const zoneText = (z) => `${z.mode} ${z.size[0]}×${z.size[1]}${z.binned ? ' (binning)' : ''}${offText(z)}`;

  // Partie du mode (pixels de sortie) montrée par l'aperçu visible, et son
  // rectangle à l'écran ; null si l'aperçu ne montre pas l'image du capteur.
  function view(z) {
    const main = document.getElementById('preview-canvas');
    const live = document.getElementById('live-canvas');
    let el = null, box = [0, 0, z.size[0], z.size[1]];
    if (main && main.offsetParent) el = main;
    else if (live && !live.hidden && live.offsetParent) {
      el = live;
      const v = document.getElementById('roi-select')?.value;
      if (v && v !== 'full') {
        const [rw, rh] = v.split('x').map(Number);
        const w = Math.min(rw, z.size[0]), h = Math.min(rh, z.size[1]);
        box = [((z.size[0] - w) / 2) & ~1, ((z.size[1] - h) / 2) & ~1, w, h];
      }
    }
    if (!el || !el.width) return null;
    return { el, rect: el.getBoundingClientRect(), box };
  }

  addEventListener('DOMContentLoaded', async () => {
    let z = await getZone();
    if (!z || !z.array) return;
    const pbox = document.getElementById('preview-box');
    // sous le menu « ROI » (Lucky / Live Stack) ou « Mode » (page principale)
    const anchor = (document.getElementById('roi-select') || document.getElementById('res-select'))?.closest('.field');
    if (!anchor || !pbox) return;
    const f = document.createElement('div');
    f.className = 'field';
    f.innerHTML = `<label title="Fenêtre lue par le capteur : placée sur le capteur lui-même (le menu ROI ne fait que recadrer après lecture) ; une petite zone lit plus vite">Zone capteur</label>
      <div style="display:flex;flex-direction:column;gap:4px;min-width:0">
        <span class="sz-info hint" style="white-space:normal"></span>
        <div style="display:flex;gap:4px;flex-wrap:wrap">
          <button type="button" class="sz-draw" aria-pressed="false" title="Puis sur l'aperçu : clic = recentrer la fenêtre sur ce point, rectangle = ne lire que cette zone (Échap pour finir)">✛ Tracer</button>
          <button type="button" class="sz-center">Recentrer</button>
          <button type="button" class="sz-full">Plein champ</button>
        </div>
      </div>`;
    anchor.insertAdjacentElement('afterend', f);
    const $ = (s) => f.querySelector(s);
    const info = $('.sz-info'), btnDraw = $('.sz-draw');
    const show = () => { info.textContent = zoneText(z); };
    show();

    const rect = document.createElement('div');
    rect.style.cssText = 'position:fixed;display:none;border:2px solid #fc3;pointer-events:none;z-index:1000';
    document.body.appendChild(rect);

    // une réouverture ou un déplacement pendant un empilement le gâcherait
    const stacking = () => { const s = document.getElementById('btn-stop'); return s && !s.classList.contains('hidden'); };
    let busy = false;
    async function move(x, y) {
      if (busy) return;
      if (stacking()) { info.textContent = "Arrêter l'empilement avant de déplacer la zone"; return; }
      busy = true;
      const r = await post('/api/sensor_zone/crop', { x, y });
      busy = false;
      if (r.error) { info.textContent = '⚠ ' + r.error; return; }
      z = r;
      show();
      if (!z.crop_range[0] && !z.crop_range[1]) info.textContent += ' · fenêtre fixe dans ce mode (tracer un rectangle)';
    }
    async function reopen(body) {
      if (busy) return;
      if (stacking()) { info.textContent = "Arrêter l'empilement avant de changer de zone"; return; }
      busy = true;
      info.textContent = 'Réouverture de la caméra…';
      const r = await post('/api/sensor_zone/roi', body);
      busy = false;
      if (r.error) { info.textContent = '⚠ ' + r.error; return; }
      location.reload();   // mode, dimensions et menus de la page à jour
    }
    $('.sz-center').onclick = () => move(0, 0);
    $('.sz-full').onclick = () => reopen({ mode: z.full_mode });

    let drawing = false;
    const setDrawing = (on) => {
      drawing = on;
      btnDraw.setAttribute('aria-pressed', on ? 'true' : 'false');
      btnDraw.classList.toggle('btn-primary', on);
      pbox.style.cursor = on ? 'crosshair' : '';
      pbox.style.touchAction = on ? 'none' : '';
      if (on && !view(z)) info.textContent = document.getElementById('preview-canvas')
        ? 'Pas d’aperçu' : 'Tracer depuis la page principale (aperçu du capteur)';
      else show();
    };
    btnDraw.onclick = () => setDrawing(!drawing);
    addEventListener('keydown', (e) => {
      if (!drawing) return;
      if (e.key === 'Escape') { setDrawing(false); return; }
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
      if (!d || e.target.closest?.('input, select, textarea')) return;
      e.preventDefault();
      const step = e.shiftKey ? 128 : 16;
      move(z.crop_offset[0] + d[0] * step, z.crop_offset[1] + d[1] * step);
    });

    // écran → pixels de sortie du mode → décalage natif depuis le centre du
    // capteur (= décalage de la fenêtre + écart au centre du mode)
    const toMode = (v, e) => {
      const r = v.rect, [bx, by, bw, bh] = v.box;
      return { x: bx + (e.clientX - r.left) / r.width * bw, y: by + (e.clientY - r.top) / r.height * bh };
    };
    const native = () => (z.analog || z.size)[0] / z.size[0];   // 2 en binning
    let start = null;
    // phase de capture : la page (zoom, plein écran au double-clic) ne voit
    // pas ces gestes pendant le tracé
    const grab = (e) => { e.stopPropagation(); e.preventDefault(); };
    pbox.addEventListener('pointerdown', (e) => {
      if (!drawing) return;
      grab(e);
      const v = view(z);
      if (!v) return;
      pbox.setPointerCapture(e.pointerId);
      start = { e: { clientX: e.clientX, clientY: e.clientY }, v };
    }, true);
    pbox.addEventListener('pointermove', (e) => {
      if (!drawing || !start) return;
      grab(e);
      const a = start.e;
      Object.assign(rect.style, { display: 'block', left: Math.min(a.clientX, e.clientX) + 'px', top: Math.min(a.clientY, e.clientY) + 'px',
        width: Math.abs(e.clientX - a.clientX) + 'px', height: Math.abs(e.clientY - a.clientY) + 'px' });
      const p = toMode(start.v, a), q = toMode(start.v, e), s = native();
      const r = zonePreview(z, Math.abs(q.x - p.x) * s, Math.abs(q.y - p.y) * s);
      info.textContent = `Zone ${r.w}×${r.h} · ≈ ${Math.round(r.fps)} i/s`;
    }, true);
    pbox.addEventListener('pointerup', (e) => {
      if (!drawing || !start) return;
      grab(e);
      const a = start.e, v = start.v;
      start = null;
      rect.style.display = 'none';
      const p = toMode(v, a), q = toMode(v, e), s = native();
      const off = { x: Math.round(z.crop_offset[0] + ((p.x + q.x) / 2 - z.size[0] / 2) * s),
                    y: Math.round(z.crop_offset[1] + ((p.y + q.y) / 2 - z.size[1] / 2) * s) };
      if (Math.abs(e.clientX - a.clientX) < 8 && Math.abs(e.clientY - a.clientY) < 8) {
        move(off.x, off.y);
        return;
      }
      reopen({ x: off.x, y: off.y, width: Math.round(Math.abs(q.x - p.x) * s), height: Math.round(Math.abs(q.y - p.y) * s) });
    }, true);
    for (const t of ['click', 'dblclick']) pbox.addEventListener(t, (e) => { if (drawing) grab(e); }, true);
  });
})();
