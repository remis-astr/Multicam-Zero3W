'use strict';
/**
 * star_shape.js — carte de forme des étoiles du stack affiché (diagnostic
 * optique : coma, tilt, backfocus, suivi), dessinée par-dessus l'aperçu.
 *
 * Sur la luminance binnée 2×2 (R+G+B) de l'image RGBA du stack :
 *   - étoiles : detectStarsCPU (star_align.js), 1 500 au plus, non saturées ;
 *   - par étoile, dans un disque de rayon 6 px binnés, fond = médiane de
 *     l'anneau 7–9 px : barycentre, moments du 2e ordre (ellipticité e1, e2 ;
 *     taille √(Ixx+Iyy)) et **décalage barycentre − cœur** (pic lissé
 *     σ 0,7 px, sous-pixel par parabole) : la queue de la coma déplace le
 *     barycentre loin du cœur, vers l'extérieur du champ ;
 *   - lignes parasites et pixels chauds écartés (moment min(Ixx, Iyy) < 0,5) ;
 *   - médianes par zone (grille 8×5, au moins 3 étoiles) ;
 *   - modèle de coma : décalage = a · (position − centre optique), moindres
 *     carrés sur les étoiles (centre et a libres) ; décalage aux bords =
 *     a × demi-diagonale.
 * Décalages et tailles rendus en pixels pleine résolution de l'image.
 */
import { detectStarsCPU } from './star_align.js';

const R = 6, R_IN = 7, R_OUT = 9;

/** Luminance binnée 2×2 d'une image RGBA float (R+G+B), et carte de saturation vide. */
function lumBin2(rgba, w, h) {
    const bw = w >> 1, bh = h >> 1;
    const L = new Float32Array(bw * bh);
    for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
            let s = 0;
            for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
                const i = 4 * ((2 * y + dy) * w + 2 * x + dx);
                s += rgba[i] + rgba[i + 1] + rgba[i + 2];
            }
            L[y * bw + x] = s;
        }
    }
    repairRows(L, bw, bh);
    return { L, bw, bh };
}

/**
 * Lignes parasites (pointillés clairs sur toute la largeur, lecture du
 * capteur) : lignes dont une part anormale des pixels dépasse de 3 σ la
 * moyenne des lignes à ±2, remplacées (avec leurs voisines) par la moyenne
 * des lignes saines les plus proches. Sinon elles passent pour des étoiles
 * très allongées horizontalement.
 */
function repairRows(L, bw, bh) {
    const d = new Float32Array(bw * (bh - 4));
    for (let y = 2; y < bh - 2; y++) for (let x = 0; x < bw; x++)
        d[(y - 2) * bw + x] = L[y * bw + x] - 0.5 * (L[(y - 2) * bw + x] + L[(y + 2) * bw + x]);
    const sample = [];
    for (let i = 0; i < d.length; i += 97) sample.push(Math.abs(d[i]));
    const sig = 1.4826 * median(sample);
    const frac = new Float32Array(bh);
    for (let y = 2; y < bh - 2; y++) {
        let n = 0;
        for (let x = 0; x < bw; x++) if (d[(y - 2) * bw + x] > 3 * sig) n++;
        frac[y] = n / bw;
    }
    const inner = Array.from(frac.subarray(2, bh - 2));
    const m = median(inner), mad = 1.4826 * median(inner.map((v) => Math.abs(v - m)));
    const bad = new Uint8Array(bh);
    for (let y = 2; y < bh - 2; y++) if (frac[y] > m + Math.max(5 * mad, 0.02)) bad[y - 1] = bad[y] = bad[y + 1] = 1;
    for (let y = 0; y < bh; y++) {
        if (!bad[y]) continue;
        let a = y - 1, b = y + 1;
        while (a >= 0 && bad[a]) a--;
        while (b < bh && bad[b]) b++;
        if (a < 0 && b >= bh) return;
        const ra = a >= 0 ? a : b, rb = b < bh ? b : a;
        for (let x = 0; x < bw; x++) L[y * bw + x] = 0.5 * (L[ra * bw + x] + L[rb * bw + x]);
    }
}

function median(a) {
    const s = Float64Array.from(a).sort();
    const n = s.length;
    return n ? (n % 2 ? s[n >> 1] : 0.5 * (s[n / 2 - 1] + s[n / 2])) : NaN;
}

/** Mesures d'une étoile (coordonnées binnées entières xi, yi) ou null. */
function measureStar(L, bw, bh, xi, yi) {
    if (xi < R_OUT || yi < R_OUT || xi >= bw - R_OUT || yi >= bh - R_OUT) return null;
    const ring = [];
    for (let dy = -R_OUT; dy <= R_OUT; dy++) for (let dx = -R_OUT; dx <= R_OUT; dx++) {
        const r2 = dx * dx + dy * dy;
        if (r2 >= R_IN * R_IN && r2 <= R_OUT * R_OUT) ring.push(L[(yi + dy) * bw + xi + dx]);
    }
    const bg = median(ring);
    const n = 2 * R + 1, c = new Float32Array(n * n);
    let f = 0, sx = 0, sy = 0;
    for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
        if (dx * dx + dy * dy > R * R) continue;
        const v = Math.max(0, L[(yi + dy) * bw + xi + dx] - bg);
        c[(dy + R) * n + dx + R] = v;
        f += v; sx += v * dx; sy += v * dy;
    }
    if (!(f > 0)) return null;
    const mx = sx / f, my = sy / f;
    let ixx = 0, iyy = 0, ixy = 0;
    for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
        const v = c[(dy + R) * n + dx + R];
        if (!v) continue;
        const u = dx - mx, w = dy - my;
        ixx += v * u * u; iyy += v * w * w; ixy += v * u * w;
    }
    ixx /= f; iyy /= f; ixy /= f;
    if (Math.min(ixx, iyy) < 0.5) return null;          // ligne parasite, pixel chaud
    const tr = ixx + iyy;
    // cœur : maximum du disque lissé (gaussienne σ 0,7, noyau 3×3), sous-pixel
    const g = [0.2, 0.6, 0.2];
    const q = (x, y) => {
        let s = 0;
        for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) s += g[j + 1] * g[i + 1] * c[(y + j) * n + x + i];
        return s;
    };
    let best = -1, px = R, py = R;
    for (let y = 2; y < n - 2; y++) for (let x = 2; x < n - 2; x++) {
        if ((x - R) ** 2 + (y - R) ** 2 > (R - 2) ** 2) continue;
        const v = q(x, y);
        if (v > best) { best = v; px = x; py = y; }
    }
    const para = (a, b, d) => { const den = a - 2 * b + d; return den < 0 ? 0.5 * (a - d) / den : 0; };
    const ox = px + para(q(px - 1, py), best, q(px + 1, py)) - R;
    const oy = py + para(q(px, py - 1), best, q(px, py + 1)) - R;
    return { x: xi + mx, y: yi + my, flux: f, size: Math.sqrt(tr), e1: (ixx - iyy) / tr, e2: 2 * ixy / tr,
             ox: mx - ox, oy: my - oy };
}

/**
 * Carte de forme du stack (RGBA float, w×h) :
 * { stars, cells: [{ i, j, n, size, e, angle, ox, oy }], nx, ny, coma: { a, cx, cy, edge } | null,
 *   center: { size, e, off }, edge: { size, e, off }, ms }.
 * Tailles et décalages en pixels pleine résolution ; angles en radians (image, y vers le bas).
 */
export function measureShapeMap(rgba, w, h, { nx = 8, ny = 5 } = {}) {
    const t0 = performance.now();
    const { L, bw, bh } = lumBin2(rgba, w, h);
    const det = detectStarsCPU(L, new Uint8Array(bw * bh), bw, bh, { maxStars: 1500 });
    // cœurs saturés : plateau au sommet, mesure faussée
    let peakMax = 0;
    for (const s of det.stars) peakMax = Math.max(peakMax, s.peak);
    const stars = [];
    for (const s of det.stars) {
        if (s.peak > 0.9 * peakMax) continue;
        const m = measureStar(L, bw, bh, Math.round((s.x - 0.5) / 2), Math.round((s.y - 0.5) / 2));
        // S/B ≥ 15 dans le disque de mesure (≈ 113 px) : les étoiles plus faibles ne donnent que du bruit
        if (m && m.flux > 15 * det.sigma * Math.sqrt(113)) stars.push(m);
    }
    // grille de zones
    const cells = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const sel = stars.filter((s) => s.x >= i * bw / nx && s.x < (i + 1) * bw / nx
                                      && s.y >= j * bh / ny && s.y < (j + 1) * bh / ny);
        if (sel.length < 3) continue;
        const e1 = median(sel.map((s) => s.e1)), e2 = median(sel.map((s) => s.e2));
        cells.push({ i, j, n: sel.length, size: 2 * median(sel.map((s) => s.size)),
                     e: Math.hypot(e1, e2), angle: 0.5 * Math.atan2(e2, e1),
                     ox: 2 * median(sel.map((s) => s.ox)), oy: 2 * median(sel.map((s) => s.oy)) });
    }
    // modèle radial de la coma : (ox, oy) = a·(x − cx, y − cy) = a·x − b, b = a·c
    // inconnues (a, bx, by), équations ox = a·x − bx, oy = a·y − by
    let coma = null;
    if (stars.length >= 30) {
        let Sxx = 0, Sx = 0, Sy = 0, Sxo = 0, Sox = 0, Soy = 0, n = 0;
        for (const s of stars) {
            Sxx += s.x * s.x + s.y * s.y; Sx += s.x; Sy += s.y;
            Sxo += s.x * s.ox + s.y * s.oy; Sox += s.ox; Soy += s.oy; n++;
        }
        // normales : [Sxx −Sx −Sy; −Sx n 0; −Sy 0 n] [a bx by] = [Sxo −Sox −Soy]
        const den = Sxx - (Sx * Sx + Sy * Sy) / n;
        if (den > 0) {
            const a = (Sxo - (Sx * Sox + Sy * Soy) / n) / den;
            const bx = (a * Sx - Sox) / n, by = (a * Sy - Soy) / n;
            if (Math.abs(a) > 1e-6) {
                const cx = bx / a, cy = by / a;
                coma = { a, cx: 2 * cx, cy: 2 * cy, edge: Math.abs(a) * Math.hypot(w, h) / 2 };   // a sans unité
            }
        }
    }
    // centre / bords du champ (distance au centre de l'image < 25 % / > 75 % de la demi-diagonale)
    const zone = (lo, hi) => {
        const sel = stars.filter((s) => {
            const r = Math.hypot(s.x - bw / 2, s.y - bh / 2) / Math.hypot(bw / 2, bh / 2);
            return r >= lo && r < hi;
        });
        if (sel.length < 3) return null;
        return { n: sel.length, size: 2 * median(sel.map((s) => s.size)),
                 e: median(sel.map((s) => Math.hypot(s.e1, s.e2))),
                 // composante radiale (vers l'extérieur) : la norme serait biaisée par le bruit
                 off: 2 * median(sel.map((s) => {
                     const dx = s.x - bw / 2, dy = s.y - bh / 2, r = Math.hypot(dx, dy) || 1;
                     return (s.ox * dx + s.oy * dy) / r;
                 })) };
    };
    return { stars: stars.length, cells, nx, ny, w, h, coma, center: zone(0, 0.35), edge: zone(0.7, 1.01),
             ms: Math.round(performance.now() - t0) };
}

/**
 * Dessine la carte sur un canevas transparent de la taille de l'image :
 * traits jaunes = allongement (longueur ∝ ellipticité, orientation du grand
 * axe), flèches magenta = décalage du barycentre (queue de coma, ×40),
 * croix = centre optique estimé.
 */
export function drawShapeMap(canvas, map) {
    const { w, h } = map;
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);
    const cw = w / map.nx, ch = h / map.ny, u = Math.min(cw, ch);
    ctx.lineCap = 'round';
    ctx.font = `${Math.round(u * 0.11)}px system-ui, sans-serif`;
    ctx.textAlign = 'center';
    for (const c of map.cells) {
        const cx = (c.i + 0.5) * cw, cy = (c.j + 0.5) * ch;
        // allongement
        const L = Math.min(0.45 * u, c.e * 1.5 * u);
        ctx.strokeStyle = 'rgba(255, 220, 40, 0.9)';
        ctx.lineWidth = Math.max(2, u * 0.02);
        ctx.beginPath();
        ctx.moveTo(cx - L * Math.cos(c.angle), cy - L * Math.sin(c.angle));
        ctx.lineTo(cx + L * Math.cos(c.angle), cy + L * Math.sin(c.angle));
        ctx.stroke();
        // coma
        const k = 40, tx = cx + c.ox * k, ty = cy + c.oy * k;
        const len = Math.hypot(tx - cx, ty - cy);
        if (len > 2) {
            ctx.strokeStyle = ctx.fillStyle = 'rgba(255, 70, 255, 0.95)';
            ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(tx, ty); ctx.stroke();
            const a = Math.atan2(ty - cy, tx - cx), hd = Math.min(len * 0.4, u * 0.06);
            ctx.beginPath();
            ctx.moveTo(tx, ty);
            ctx.lineTo(tx - hd * Math.cos(a - 0.45), ty - hd * Math.sin(a - 0.45));
            ctx.lineTo(tx - hd * Math.cos(a + 0.45), ty - hd * Math.sin(a + 0.45));
            ctx.fill();
        }
        ctx.fillStyle = 'rgba(120, 255, 120, 0.95)';
        ctx.fillText(`${c.size.toFixed(1)}`, cx, cy + u * 0.2);
    }
    if (map.coma && map.coma.cx > -w && map.coma.cx < 2 * w && map.coma.cy > -h && map.coma.cy < 2 * h) {
        const s = u * 0.08;
        ctx.strokeStyle = 'rgba(255, 70, 255, 0.95)';
        ctx.lineWidth = Math.max(2, u * 0.015);
        ctx.beginPath();
        ctx.moveTo(map.coma.cx - s, map.coma.cy); ctx.lineTo(map.coma.cx + s, map.coma.cy);
        ctx.moveTo(map.coma.cx, map.coma.cy - s); ctx.lineTo(map.coma.cx, map.coma.cy + s);
        ctx.stroke();
    }
}

/** Résumé d'une ligne pour la page. */
export function describeShapeMap(map) {
    if (!map.cells.length) return `Trop peu d'étoiles mesurables (${map.stars}).`;
    const f = (v, d = 1) => v.toFixed(d).replace('.', ',');
    const parts = [`${map.stars} étoiles`];
    if (map.center && map.edge)
        parts.push(`taille centre ${f(map.center.size)} px / bords ${f(map.edge.size)} px`,
                   `allongement centre ${f(map.center.e, 2)} / bords ${f(map.edge.e, 2)}`,
                   `queue vers l'extérieur centre ${f(map.center.off, 2)} px / bords ${f(map.edge.off, 2)} px`);
    if (map.coma && map.coma.a > 0)
        parts.push(`coma radiale : ${f(map.coma.edge, 2)} px aux bords, centre optique à (${Math.round(map.coma.cx)}, ${Math.round(map.coma.cy)})`);
    return parts.join(' ; ') + '.';
}
