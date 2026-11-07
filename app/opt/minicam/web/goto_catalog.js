// Catalogue GoTo de la page Guidage : objets faciles par catégorie
// (catalog/catalog.json, généré par tools/build_goto_catalog.py), filtrés
// sur leur hauteur actuelle au-dessus de l'horizon du site de la monture.
//
// Positions du catalogue en J2000 ; la monture attend du JNow : précession
// IAU 1976 au moment du choix (≈ 0,35° d'écart en 2026, plus que le champ à
// longue focale). Nutation et aberration (< 30″) sont laissées au centrage.
// La hauteur utilise le temps sidéral et la latitude lus sur la monture
// (événement « mount-site » de la page), pour être cohérente avec son pointage.
//
// Système solaire : catalog/ephem.bin (JPL Horizons, positions apparentes
// géocentriques de la date, déjà « JNow ») interpolé, puis corrigé de la
// parallaxe pour le site (jusqu'à 1° pour la Lune). Tout GoTo à moins de 20°
// du Soleil est refusé quand il fait jour (ou si le site est inconnu).

const CATS = [
  ['solar', 'Planètes et Lune'],
  ['pn', 'Nébuleuses planétaires'],
  ['galaxy', 'Galaxies'],
  ['globular', 'Amas globulaires'],
  ['open', 'Amas ouverts'],
  ['nebula', 'Nébuleuses'],
  ['star', 'Étoiles brillantes'],
];
const RAD = Math.PI / 180;
const SIDEREAL_RATE = 1.00273790935;   // jours sidéraux par jour solaire
const PREF_KEY = 'guide.catalog';

let objects = null;
let ephem = null;         // { start_jd, bodies: { clé: { step_d, n, data: Float32Array } } }
let site = null;          // { lat, lst0, t0 } — temps sidéral local (h) à l'instant t0 (ms)
let prefs = { cat: 'galaxy', minAlt: '20', sort: 'alt' };
let els = {};

// ------------------------------------------------------------ astronomie --
function precessToDate(raDeg, decDeg, date = new Date()) {
  const T = (date.getTime() / 86400000 + 2440587.5 - 2451545.0) / 36525;
  const as = RAD / 3600;
  const zeta = (2306.2181 * T + 0.30188 * T * T + 0.017998 * T ** 3) * as;
  const z = (2306.2181 * T + 1.09468 * T * T + 0.018203 * T ** 3) * as;
  const th = (2004.3109 * T - 0.42665 * T * T - 0.041833 * T ** 3) * as;
  const a0 = raDeg * RAD, d0 = decDeg * RAD;
  const A = Math.cos(d0) * Math.sin(a0 + zeta);
  const B = Math.cos(th) * Math.cos(d0) * Math.cos(a0 + zeta) - Math.sin(th) * Math.sin(d0);
  const C = Math.sin(th) * Math.cos(d0) * Math.cos(a0 + zeta) + Math.cos(th) * Math.sin(d0);
  const ra = ((Math.atan2(A, B) + z) / RAD + 360) % 360;
  return { ra_h: ra / 15, dec_deg: Math.asin(Math.max(-1, Math.min(1, C))) / RAD };
}

const jdNow = () => Date.now() / 86400000 + 2440587.5;

// Interpolation de Lagrange sur 4 pas : [AD°, Déc°, distance UA]
function ephemAt(key, jd) {
  const b = ephem && ephem.bodies[key];
  if (!b) return null;
  const x = (jd - ephem.start_jd) / b.step_d;
  if (!(x >= 0 && x <= b.n - 1)) return null;   // hors de la table : éphémérides à régénérer
  const i = Math.max(0, Math.min(b.n - 4, Math.floor(x) - 1)), t = x - i;
  const L = [-(t - 1) * (t - 2) * (t - 3) / 6, t * (t - 2) * (t - 3) / 2, -t * (t - 1) * (t - 3) / 2, t * (t - 1) * (t - 2) / 6];
  const d = b.data, ra0 = d[i * 3];
  let ra = 0, dec = 0, dist = 0;
  for (let k = 0; k < 4; k++) {
    const j = (i + k) * 3;
    ra += L[k] * ((d[j] - ra0 + 540) % 360 - 180);   // AD déroulée autour de 0/360
    dec += L[k] * d[j + 1]; dist += L[k] * d[j + 2];
  }
  return { ra: ((ra + ra0) % 360 + 360) % 360, dec, dist };
}

function unitVec(raDeg, decDeg) {
  const a = raDeg * RAD, d = decDeg * RAD;
  return [Math.cos(d) * Math.cos(a), Math.cos(d) * Math.sin(a), Math.sin(d)];
}
const angleDeg = (u, v) => Math.acos(Math.max(-1, Math.min(1, u[0] * v[0] + u[1] * v[1] + u[2] * v[2]))) / RAD;

// Diamètre équatorial à 1 UA (″) et magnitude selon l'angle de phase i (°)
// (Astronomical Almanac, d'après Meeus ; Saturne sans les anneaux)
const PLANETS = {
  mercury: [6.74, i => -0.42 + 0.0380 * i - 0.000273 * i * i + 0.000002 * i ** 3],
  venus: [16.92, i => -4.40 + 0.0009 * i + 0.000239 * i * i - 0.00000065 * i ** 3],
  mars: [9.36, i => -1.52 + 0.016 * i],
  jupiter: [196.94, i => -9.40 + 0.005 * i],
  saturn: [165.6, () => -8.88],
  uranus: [70.48, () => -7.19],
  neptune: [68.30, () => -6.87],
};

// Position géocentrique et aspect physique d'un astre du système solaire
function solarState(key, jd) {
  const p = ephemAt(key, jd), s = ephemAt('sun', jd);
  if (!p || !s) return null;
  const up = unitVec(p.ra, p.dec), us = unitVec(s.ra, s.dec);
  const P = up.map(c => c * p.dist), S = us.map(c => c * s.dist);
  const r = Math.hypot(P[0] - S[0], P[1] - S[1], P[2] - S[2]);   // astre–Soleil
  const i = Math.acos(Math.max(-1, Math.min(1, (r * r + p.dist * p.dist - s.dist * s.dist) / (2 * r * p.dist)))) / RAD;
  const st = {
    ra_h: p.ra / 15, dec_deg: p.dec, dist: p.dist,
    elong: angleDeg(up, us), phase: i, illum: (1 + Math.cos(i * RAD)) / 2,
    waxing: (p.ra - s.ra + 360) % 360 < 180,   // à l'est du Soleil : croissant
  };
  if (key === 'moon') {
    st.mag = -12.73 + 0.026 * i + 4e-9 * i ** 4;
    st.diam = 2 * Math.asin(1737.4 / (p.dist * 149597870.7)) / RAD * 3600;
  } else {
    st.mag = PLANETS[key][1](i) + 5 * Math.log10(r * p.dist);
    st.diam = PLANETS[key][0] / p.dist;
  }
  return st;
}

// Parallaxe : position vue du site (Meeus, chap. 40 ; altitude du site négligée)
function topocentric(raH, decDeg, distAU, lst) {
  const phi = site.lat * RAD, u = Math.atan(0.99664719 * Math.tan(phi));
  const rs = 0.99664719 * Math.sin(u), rc = Math.cos(u);
  const sinPi = Math.sin(8.794 / 3600 * RAD) / distAU;
  const H = (lst - raH) * 15 * RAD, d = decDeg * RAD;
  const den = Math.cos(d) - rc * sinPi * Math.cos(H);
  const dA = Math.atan2(-rc * sinPi * Math.sin(H), den);
  const dec = Math.atan2((Math.sin(d) - rs * sinPi) * Math.cos(dA), den);
  return { ra_h: ((raH + dA / RAD / 15) % 24 + 24) % 24, dec_deg: dec / RAD };
}

// Coordonnées JNow d'un objet du catalogue à l'instant présent (null : hors éphémérides)
function position(o, lst = lstNow()) {
  if (o.cat !== 'solar') return precessToDate(o.ra, o.dec);
  const st = solarState(o.body, jdNow());
  if (!st) return null;
  const topo = lst != null ? topocentric(st.ra_h, st.dec_deg, st.dist, lst) : st;
  return { ra_h: topo.ra_h, dec_deg: topo.dec_deg, solar: st };
}

// Garde-fou : refuse de pointer près du Soleil quand il est levé (ou site inconnu)
const SUN_GUARD_DEG = 20;
function sunGuard(now, lst = lstNow()) {
  const s = ephemAt('sun', jdNow());
  if (!s) return null;
  const elong = angleDeg(unitVec(now.ra_h * 15, now.dec_deg), unitVec(s.ra, s.dec));
  if (elong >= SUN_GUARD_DEG) return null;
  if (lst != null && horizontal(s.ra / 15, s.dec, lst).alt < -6) return null;   // nuit (après le crépuscule civil)
  return `À ${Math.round(elong)}° du Soleil${lst != null ? ' levé' : ''} : GoTo refusé (risque de pointer le Soleil).`;
}

function moonPhaseName(st) {
  const k = st.illum;
  if (k < 0.03) return 'Nouvelle lune';
  if (k > 0.97) return 'Pleine lune';
  if (Math.abs(k - 0.5) < 0.07) return st.waxing ? 'Premier quartier' : 'Dernier quartier';
  return k < 0.5 ? (st.waxing ? 'Premier croissant' : 'Dernier croissant') : (st.waxing ? 'Gibbeuse croissante' : 'Gibbeuse décroissante');
}

function lstNow() {
  return site ? (site.lst0 + (Date.now() - site.t0) / 3600000 * SIDEREAL_RATE) % 24 : null;
}

// Hauteur, azimut (depuis le nord, vers l'est) et angle horaire (h, −12..12)
function horizontal(raH, decDeg, lst) {
  const H = (((lst - raH) % 24) + 36) % 24 - 12;
  const h = H * 15 * RAD, d = decDeg * RAD, phi = site.lat * RAD;
  const alt = Math.asin(Math.sin(phi) * Math.sin(d) + Math.cos(phi) * Math.cos(d) * Math.cos(h)) / RAD;
  const az = (Math.atan2(-Math.cos(d) * Math.sin(h), Math.sin(d) * Math.cos(phi) - Math.cos(d) * Math.sin(phi) * Math.cos(h)) / RAD + 360) % 360;
  return { alt, az, H };
}

function parseLatitude(s) {   // OnStep « :Gt# » : sDD*MM, sDD*MM:SS, sDD*MM'SS
  const m = String(s || '').trim().match(/^([+-]?)(\d+)\D(\d+)(?:\D(\d+(?:\.\d+)?))?/);
  if (!m) return null;
  const v = +m[2] + +m[3] / 60 + (m[4] ? +m[4] / 3600 : 0);
  return m[1] === '-' ? -v : v;
}

// --------------------------------------------------------------- formats --
const POINTS = ['N', 'NE', 'E', 'SE', 'S', 'SO', 'O', 'NO'];
const compass = az => POINTS[Math.round(az / 45) % 8];
function fmtSize(size) {
  if (!size || !size[0]) return '';
  const f = v => v >= 60 ? (v / 60).toFixed(1).replace('.0', '') + '°' : (v >= 10 ? Math.round(v) : v.toFixed(1)) + '′';
  return size[1] && Math.abs(size[1] - size[0]) > 0.05 * size[0] ? `${f(size[0])}×${f(size[1])}` : f(size[0]);
}
function fmtIn(hours) {   // délai avant culmination
  const m = Math.round(hours * 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, '0')}`;
}

// Couleur approximative d'une étoile selon son indice B−V
const BV_COLORS = [[-0.3, [155, 178, 255]], [0, [202, 216, 255]], [0.3, [248, 247, 255]], [0.6, [255, 244, 232]],
  [0.9, [255, 227, 192]], [1.2, [255, 210, 161]], [1.5, [255, 189, 111]], [1.9, [255, 160, 70]]];
function starColor(bv) {
  if (bv == null) return 'rgb(255,250,240)';
  const x = Math.max(-0.3, Math.min(1.9, bv));
  let i = 0; while (i < BV_COLORS.length - 2 && x > BV_COLORS[i + 1][0]) i++;
  const [x0, c0] = BV_COLORS[i], [x1, c1] = BV_COLORS[i + 1], t = (x - x0) / (x1 - x0);
  return `rgb(${c0.map((c, k) => Math.round(c + (c1[k] - c) * t)).join(',')})`;
}

// Ombre de la phase sur la photo de la pleine Lune (côté éclairé tourné vers le Soleil)
let maskId = 0;
function phaseShadow(st) {
  const r = 47, c = 50, rx = Math.abs(2 * st.illum - 1) * r, sweep = st.illum > 0.5 ? 1 : 0, id = 'catm' + (++maskId);
  const lit = `M${c} ${c - r}A${r} ${r} 0 0 1 ${c} ${c + r}A${rx} ${r} 0 0 ${sweep} ${c} ${c - r}Z`;
  const NS = 'http://www.w3.org/2000/svg', svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('viewBox', '0 0 100 100'); svg.setAttribute('class', 'cat-phase');
  svg.innerHTML = `<defs><mask id="${id}"><rect width="100" height="100" fill="#fff"/><path d="${lit}" fill="#000"/></mask></defs>`
    + `<circle cx="${c}" cy="${c}" r="${r + 1}" fill="rgba(0,0,0,0.88)" mask="url(#${id})"/>`;
  if (!st.waxing) svg.style.transform = 'scaleX(-1)';
  return svg;
}

function thumb(o, now) {
  const box = document.createElement('div');
  box.className = 'cat-thumb';
  if (o.img) {
    const img = document.createElement('img');
    img.src = 'catalog/' + o.img; img.alt = ''; img.loading = 'lazy'; img.decoding = 'async';
    box.append(img);
    if (o.body === 'moon' && now && now.solar) box.append(phaseShadow(now.solar));
  } else if (o.cat === 'star') {
    const r = Math.round(46 - 7 * Math.max(-1.5, Math.min(2.5, o.mag ?? 2)));   // plus brillante = plus grosse
    box.classList.add('cat-star');
    box.style.setProperty('--c', starColor(o.bv));
    box.style.setProperty('--r', r + '%');
  } else {
    box.classList.add('cat-noimg'); box.textContent = o.desig.split(' · ')[0];
  }
  return box;
}

// ---------------------------------------------------------------- rendu --
function visibleList() {
  const lst = lstNow();
  const q = els.search.value.trim().toLowerCase();
  const minAlt = prefs.minAlt === 'all' ? null : +prefs.minAlt;
  let list = objects.filter(o => q
    ? (o.name + ' ' + o.desig + ' ' + (o.con || '')).toLowerCase().replace(/\s+/g, ' ').includes(q)
      || o.desig.toLowerCase().replace(/\s+/g, '').includes(q.replace(/\s+/g, ''))
    : o.cat === prefs.cat);
  list = list.map(o => {
    const now = position(o, lst);
    if (!now) return null;
    return { o, now, mag: o.mag ?? now.solar?.mag, hz: lst != null ? horizontal(now.ra_h, now.dec_deg, lst) : null };
  }).filter(Boolean);
  // une recherche par nom montre l'objet même trop bas (carte grisée)
  if (minAlt != null && lst != null && !q) list = list.filter(e => e.hz.alt >= minAlt);
  const byName = (a, b) => a.o.name.localeCompare(b.o.name, 'fr');
  const sorts = {
    alt: (a, b) => (a.hz && b.hz ? b.hz.alt - a.hz.alt : 0) || byName(a, b),
    mag: (a, b) => (a.mag ?? 99) - (b.mag ?? 99),
    name: byName,
    ra: (a, b) => a.now.ra_h - b.now.ra_h,
  };
  return list.sort(sorts[prefs.sort] || sorts.alt);
}

function render() {
  if (!objects) return;
  const lst = lstNow();
  for (const b of els.tabs.children) b.setAttribute('aria-selected', String(b.dataset.cat === prefs.cat && !els.search.value.trim()));
  els.siteInfo.textContent = site
    ? `Site de la monture ${Math.abs(site.lat).toFixed(2)}° ${site.lat >= 0 ? 'N' : 'S'} · temps sidéral ${Math.floor(lst)}h${String(Math.floor(lst % 1 * 60)).padStart(2, '0')}`
    : 'Site de la monture inconnu (monture non connectée) : pas de filtre de hauteur.';
  els.siteInfo.classList.toggle('g-warn', !site);
  const list = visibleList();
  els.grid.replaceChildren();
  for (const { o, now, mag, hz } of list) {
    const guard = sunGuard(now, lst);
    const card = document.createElement('button');
    card.type = 'button';
    card.className = 'cat-card' + ((hz && hz.alt < 0) || guard ? ' below' : '');
    const info = document.createElement('div'); info.className = 'cat-info';
    const name = document.createElement('div'); name.className = 'cat-name'; name.textContent = o.name;
    const des = document.createElement('div'); des.className = 'cat-meta'; des.textContent = describe(o, now);
    const meta = document.createElement('div'); meta.className = 'cat-meta';
    meta.textContent = [mag != null ? 'mag ' + fmtMag(mag) : '', now.solar ? fmtArcsec(now.solar.diam) : fmtSize(o.size), o.con].filter(Boolean).join(' · ');
    info.append(name);
    if (des.textContent && des.textContent !== o.name) info.append(des);
    info.append(meta);
    if (guard) {
      const w = document.createElement('div'); w.className = 'cat-alt cat-low'; w.textContent = '☀ trop près du Soleil';
      info.append(w);
    } else if (hz) {
      const alt = document.createElement('div'); alt.className = 'cat-alt';
      alt.textContent = hz.alt < 0 ? `sous l'horizon (${Math.round(hz.alt)}°)`
        : `${hz.H < 0 ? '↗' : '↘'} ${Math.round(hz.alt)}° ${compass(hz.az)}` + (hz.H < 0 ? ` · culmine dans ${fmtIn(-hz.H / SIDEREAL_RATE)}` : '');
      info.append(alt);
    }
    card.append(thumb(o, now), info);
    card.onclick = () => pick(o);
    els.grid.append(card);
  }
  if (objects.some(o => o.cat === 'solar') && !ephemAt('sun', jdNow()) && (prefs.cat === 'solar' || els.search.value.trim()))
    els.count.textContent = 'Éphémérides des planètes absentes ou expirées : relancer tools/build_goto_catalog.py.';
  else els.count.textContent = list.length
    ? `${list.length} objet${list.length > 1 ? 's' : ''}`
    : (site && prefs.minAlt !== 'all' && !els.search.value.trim() ? 'Aucun objet assez haut dans cette catégorie en ce moment.' : 'Aucun objet.');
}

// ----------------------------------------------------------------- choix --
const fmtRa = h => { const t = Math.round(h * 3600) % 86400; return `${String(Math.floor(t / 3600)).padStart(2, '0')}:${String(Math.floor(t / 60) % 60).padStart(2, '0')}:${String(t % 60).padStart(2, '0')}`; };
const fmtDec = d => { const t = Math.round(Math.abs(d) * 3600); return `${d < 0 ? '-' : '+'}${String(Math.floor(t / 3600)).padStart(2, '0')}:${String(Math.floor(t / 60) % 60).padStart(2, '0')}:${String(t % 60).padStart(2, '0')}`; };

let picked = null, pickError = null;
function pick(o) {
  // position recalculée au moment du choix : coordonnées JNow de l'instant
  const now = position(o);
  picked = o;
  pickError = now ? sunGuard(now) : 'Éphémérides expirées.';
  els.ra.value = pickError ? '' : fmtRa(now.ra_h);
  els.dec.value = pickError ? '' : fmtDec(now.dec_deg);
  showPick();
  close();
}

function describe(o, now) {
  const st = now && now.solar;
  if (!st) return o.desig;
  const parts = [o.body === 'moon' ? moonPhaseName(st) : '', st.illum < 0.995 ? `éclairée à ${Math.round(st.illum * 100)} %` : ''];
  parts.push(`${Math.round(st.elong)}° du Soleil`);
  return parts.filter(Boolean).join(' · ');
}
const fmtMag = m => (m < -0.05 ? '−' : '') + Math.abs(m).toFixed(1);
const fmtArcsec = a => a >= 120 ? (a / 60).toFixed(1) + '′' : Math.round(a) + '″';

function showPick() {
  const o = picked, box = els.pick;
  box.replaceChildren();
  show(box, !!o);
  if (!o) return;
  const info = document.createElement('div'); info.className = 'cat-info';
  const name = document.createElement('div'); name.className = 'cat-name'; name.textContent = o.name;
  const now = position(o), mag = o.mag ?? now?.solar?.mag;
  const des = document.createElement('div'); des.className = 'cat-meta';
  des.textContent = [describe(o, now), mag != null ? 'mag ' + fmtMag(mag) : '',
    now?.solar ? fmtArcsec(now.solar.diam) : fmtSize(o.size), o.sp].filter(Boolean).join(' · ');
  info.append(name, des);
  if (pickError) {
    const w = document.createElement('div'); w.className = 'cat-alt cat-low'; w.textContent = pickError;
    info.append(w);
  } else if (site && now) {
    const hz = horizontal(now.ra_h, now.dec_deg, lstNow());
    const alt = document.createElement('div'); alt.className = 'cat-alt';
    alt.textContent = hz.alt < 0 ? `Sous l'horizon (${Math.round(hz.alt)}°)` : `Hauteur ${Math.round(hz.alt)}° ${compass(hz.az)}`;
    if (hz.alt < 10) alt.classList.add('cat-low');
    info.append(alt);
    if (o.body === 'moon') {
      const n = document.createElement('div'); n.className = 'cat-meta';
      n.textContent = 'La Lune se déplace de ½° par heure : la reprendre dans le catalogue juste avant le GoTo.';
      info.append(n);
    }
  }
  if (o.credit) {
    const c = document.createElement('a'); c.className = 'cat-credit';
    c.href = o.credit.source; c.target = '_blank'; c.rel = 'noopener';
    c.textContent = `Image : ${o.credit.author} — ${o.credit.license}`;
    info.append(c);
  }
  box.append(thumb(o, now), info);
}

function show(el, on) { el.classList.toggle('hidden', !on); }
function savePrefs() { try { localStorage.setItem(PREF_KEY, JSON.stringify(prefs)); } catch {} }

let renderTimer = null;
function open() {
  show(els.overlay, true);
  document.body.style.overflow = 'hidden';
  render();
  renderTimer = setInterval(render, 60000);   // les hauteurs bougent de ¼° par minute
  if (!matchMedia('(pointer: coarse)').matches) els.search.focus();
}
function close() {
  show(els.overlay, false);
  document.body.style.overflow = '';
  clearInterval(renderTimer);
}

async function load() {
  if (objects) return;
  els.count.textContent = 'Chargement…';
  try {
    const r = await fetch('catalog/catalog.json');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const doc = await r.json();
    objects = doc.objects;
    if (doc.ephem) {
      const buf = await (await fetch('catalog/' + doc.ephem.file)).arrayBuffer();
      const bodies = {};
      for (const b of doc.ephem.bodies) bodies[b.key] = { ...b, data: new Float32Array(buf, b.offset, b.n * 3) };
      ephem = { start_jd: doc.ephem.start_jd, bodies };
    }
  } catch (e) {
    els.count.textContent = 'Catalogue introuvable : ' + e.message;
  }
}

function buildOverlay() {
  const ov = document.createElement('div');
  ov.className = 'viewer-overlay cat-overlay hidden';
  ov.setAttribute('role', 'dialog'); ov.setAttribute('aria-label', 'Catalogue GoTo');
  ov.innerHTML = `
    <div class="viewer-topbar">
      <div class="viewer-title">Catalogue GoTo</div>
      <button type="button" class="btn-ghost" data-close aria-label="Fermer">✕</button>
    </div>
    <div class="cat-controls">
      <div class="cat-tabs" role="tablist"></div>
      <div class="cat-filters">
        <input type="text" class="cat-search" placeholder="Rechercher (M 57, Véga, Orion…)" aria-label="Rechercher">
        <select class="cat-minalt" aria-label="Hauteur minimale">
          <option value="10">Hauteur ≥ 10°</option><option value="20">Hauteur ≥ 20°</option>
          <option value="30">Hauteur ≥ 30°</option><option value="45">Hauteur ≥ 45°</option>
          <option value="all">Tout le ciel</option>
        </select>
        <select class="cat-sort" aria-label="Tri">
          <option value="alt">Tri : hauteur</option><option value="mag">Tri : magnitude</option>
          <option value="name">Tri : nom</option><option value="ra">Tri : ascension droite</option>
        </select>
      </div>
      <div class="cat-site note"></div>
    </div>
    <div class="cat-scroll">
      <div class="cat-grid"></div>
      <p class="cat-count note"></p>
      <p class="note cat-sources">Positions : OpenNGC (CC-BY-SA 4.0), SIMBAD (CDS), JPL Horizons (planètes). Vignettes : Wikimedia Commons, auteur et licence affichés à la sélection.</p>
    </div>`;
  document.body.append(ov);
  return ov;
}

export function initGotoCatalog() {
  try { Object.assign(prefs, JSON.parse(localStorage.getItem(PREF_KEY) || '{}')); } catch {}
  const ov = buildOverlay();
  const q = sel => ov.querySelector(sel);
  els = {
    overlay: ov, tabs: q('.cat-tabs'), search: q('.cat-search'), minAlt: q('.cat-minalt'), sort: q('.cat-sort'),
    siteInfo: q('.cat-site'), grid: q('.cat-grid'), count: q('.cat-count'),
    ra: document.getElementById('goto-ra'), dec: document.getElementById('goto-dec'),
    pick: document.getElementById('cat-pick'),
  };
  for (const [key, label] of CATS) {
    const b = document.createElement('button');
    b.type = 'button'; b.role = 'tab'; b.dataset.cat = key; b.textContent = label;
    b.onclick = () => { prefs.cat = key; els.search.value = ''; savePrefs(); render(); els.grid.parentElement.scrollTop = 0; };
    els.tabs.append(b);
  }
  els.minAlt.value = prefs.minAlt; els.sort.value = prefs.sort;
  els.minAlt.onchange = () => { prefs.minAlt = els.minAlt.value; savePrefs(); render(); };
  els.sort.onchange = () => { prefs.sort = els.sort.value; savePrefs(); render(); };
  els.search.oninput = render;
  q('[data-close]').onclick = close;
  ov.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
  document.getElementById('btn-catalog').onclick = async () => { open(); await load(); render(); };
  // saisie manuelle : l'objet choisi ne correspond plus aux coordonnées
  for (const inp of [els.ra, els.dec]) inp.addEventListener('input', () => { picked = null; showPick(); });

  const setSite = s => {
    const lat = s && parseLatitude(s.latitude);
    site = lat != null && s.sidereal_mount_h != null ? { lat, lst0: s.sidereal_mount_h, t0: Date.now() } : null;
    if (!els.overlay.classList.contains('hidden')) render();
    if (picked) showPick();
  };
  if (window.mountSite) setSite(window.mountSite);   // réponse arrivée avant le chargement du module
  document.addEventListener('mount-site', e => setSite(e.detail));
}
