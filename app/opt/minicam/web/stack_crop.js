'use strict';
/**
 * stack_crop.js — recadrage de l'empilement affiché (Live Stack), avant toute
 * la chaîne de traitement (déconvolution, rendu, FITS).
 *
 * Les bords d'un empilement ne sont couverts que par une partie des images
 * (dérive, dithering, séances de plusieurs nuits cadrées différemment) : plus
 * bruités, d'un autre fond, ils faussent l'étirement automatique. Le recadrage automatique garde le plus grand
 * rectangle bien couvert (alpha de l'aperçu = couverture relative aux pixels
 * les mieux couverts, poids des images compris : 0,9 = 90 % des images).
 *
 * Rectangles en pixels de l'image entière, { x, y, w, h }, x et y pairs (la
 * mosaïque Bayer garde son motif), w et h pairs.
 */

const STEP = 8;          // grille de recherche du rectangle (px)

const even = (v) => v & ~1;

/** Rectangle borné à l'image et aligné sur 2 px, ou null s'il est trop petit. */
export function clampRect(r, W, H) {
    if (!r) return null;
    let x = even(Math.max(0, Math.min(W - 2, Math.round(r.x))));
    let y = even(Math.max(0, Math.min(H - 2, Math.round(r.y))));
    const w = even(Math.min(W - x, Math.round(r.w)));
    const h = even(Math.min(H - y, Math.round(r.h)));
    return w >= 64 && h >= 64 ? { x, y, w, h } : null;
}

/**
 * Plus grand rectangle dont toutes les cases de la grille (8 px) ont une
 * couverture ≥ thr (médianes de l'alpha, voir ci-dessous), en
 * retirant une case de marge -> { rect, reason } : rect null quand l'image
 * entière (à une case près) convient déjà (reason 'full') ou quand la zone
 * bien couverte fait moins du quart de l'image (reason 'small' : quelques
 * images seulement, de poids très différents, ou cadrages trop différents).
 * @param {Float32Array} data RGBA
 */
export function autoCropRect(data, W, H, thr = 0.9) {
    const gw = Math.floor(W / STEP), gh = Math.floor(H / STEP);
    if (gw < 8 || gh < 8) return { rect: null, reason: 'small' };
    // médiane d'un échantillon 3×3 par case, puis médiane 3×3 des cases : les
    // petits creux de couverture (pixels écartés par le rejet σ autour des
    // étoiles et des cœurs brillants) ne comptent pas, les bords si
    const cell = new Float32Array(gw * gh), smp = new Float32Array(9);
    for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
        let k = 0;
        for (let dy = 1; dy < STEP; dy += 3) for (let dx = 1; dx < STEP; dx += 3)
            smp[k++] = data[4 * ((gy * STEP + dy) * W + gx * STEP + dx) + 3];
        cell[gy * gw + gx] = smp.sort()[4];
    }
    const ok = new Uint8Array(gw * gh);
    for (let gy = 0; gy < gh; gy++) for (let gx = 0; gx < gw; gx++) {
        let k = 0;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
            const x = Math.max(0, Math.min(gw - 1, gx + dx)), y = Math.max(0, Math.min(gh - 1, gy + dy));
            smp[k++] = cell[y * gw + x];
        }
        ok[gy * gw + gx] = smp.sort()[4] >= thr ? 1 : 0;
    }
    // plus grand rectangle de 1 : histogramme des hauteurs ligne par ligne + pile
    const hgt = new Int32Array(gw);
    let best = { area: 0 };
    for (let gy = 0; gy < gh; gy++) {
        for (let gx = 0; gx < gw; gx++) hgt[gx] = ok[gy * gw + gx] ? hgt[gx] + 1 : 0;
        const st = [];
        for (let gx = 0; gx <= gw; gx++) {
            const hv = gx < gw ? hgt[gx] : 0;
            while (st.length && hgt[st[st.length - 1]] >= hv) {
                const top = st.pop(), ht = hgt[top];
                const left = st.length ? st[st.length - 1] + 1 : 0, wd = gx - left;
                if (ht * wd > best.area) best = { area: ht * wd, gx: left, gy: gy - ht + 1, gw: wd, gh: ht };
            }
            st.push(gx);
        }
    }
    if (best.area < 0.25 * gw * gh) return { rect: null, reason: 'small' };
    if (best.gw >= gw - 1 && best.gh >= gh - 1) return { rect: null, reason: 'full' };
    // une case de marge vers l'intérieur, sauf contre le bord de l'image
    const x0 = best.gx + (best.gx > 0 ? 1 : 0), y0 = best.gy + (best.gy > 0 ? 1 : 0);
    const x1 = best.gx + best.gw - (best.gx + best.gw < gw ? 1 : 0);
    const y1 = best.gy + best.gh - (best.gy + best.gh < gh ? 1 : 0);
    const r = { x: x0 * STEP, y: y0 * STEP, w: (x1 - x0) * STEP, h: (y1 - y0) * STEP };
    if (x1 >= gw) r.w = W - r.x;
    if (y1 >= gh) r.h = H - r.y;
    return { rect: clampRect(r, W, H), reason: null };
}

/** Le rectangle a reste-t-il valable (bien couvert) d'après la couverture actuelle ? */
export function rectStillCovered(data, W, H, r, thr = 0.9) {
    // bord par bord : la médiane de la couverture le long de chaque côté
    const side = (pts) => { pts.sort((a, b) => a - b); return pts[pts.length >> 1] >= thr; };
    const a = (x, y) => data[4 * (y * W + x) + 3];
    const top = [], bot = [], lef = [], rig = [];
    for (let x = r.x + 4; x < r.x + r.w - 4; x += STEP) { top.push(a(x, r.y + 4)); bot.push(a(x, r.y + r.h - 5)); }
    for (let y = r.y + 4; y < r.y + r.h - 4; y += STEP) { lef.push(a(r.x + 4, y)); rig.push(a(r.x + r.w - 5, y)); }
    return side(top) && side(bot) && side(lef) && side(rig);
}

/** Découpe un plan de c canaux entrelacés. */
export function cropPlane(src, W, r, c = 1) {
    const out = new Float32Array(r.w * r.h * c);
    for (let y = 0; y < r.h; y++)
        out.set(src.subarray(((r.y + y) * W + r.x) * c, ((r.y + y) * W + r.x + r.w) * c), y * r.w * c);
    return out;
}

/** Aperçu recadré { data RGBA, mosaic?, … , crop, fullWidth, fullHeight }. */
export function cropSnap(snap, r) {
    const W = snap.width;
    return {
        ...snap,
        data: cropPlane(snap.data, W, r, 4),
        ...(snap.mosaic ? { mosaic: cropPlane(snap.mosaic, W, r, 1) } : {}),
        width: r.w, height: r.h,
        crop: r, fullWidth: W, fullHeight: snap.height,
    };
}
