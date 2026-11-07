// Nettoyage des résidus d'étoiles de l'image sans étoiles, dans le navigateur :
// même calcul que minicam/residue.py de la Multicam A7S (voir ce fichier pour
// la méthode : creux et liserés laissés par le réseau, restes de halo des
// étoiles brillantes, pixels chauds isolés), sur les plans R G1 G2 B. Seul le
// bruit ajouté dans les zones remplacées vient d'un autre générateur
// (même loi : gaussienne de 0,9 σ).

import { boxSum3, gaussianBlur, medianFar, morph, percentile, resizeArea, resizeLinear,
         roundHalfEven } from './image_filters.js';

/** Flou gaussien σ s ; au-delà de 6 px, calculé au quart de la résolution. */
function blur(a, w, h, s) {
    if (s < 6) return gaussianBlur(a, w, h, s);
    const sw = Math.floor(w / 4), sh = Math.floor(h / 4);
    const small = gaussianBlur(resizeArea(a, w, h, sw, sh), sw, sh, s / 4);
    return resizeLinear(small, sw, sh, w, h);
}

/** Moyenne gaussienne (σ s) de p sur les pixels keep ; échelles 2 s et 4 s
 *  là où les alentours sont presque tous couverts. */
function fill(p, keep, w, h, s, cache) {
    const n = w * h, pk = new Float32Array(n);
    for (let i = 0; i < n; i++) pk[i] = p[i] * keep[i];
    let out = null, ok = null;
    for (const k of [1, 2, 4]) {
        // poids (keep lissé) communs aux 4 plans : calculés une fois
        const wt = (cache[s * k] ??= blur(keep, w, h, s * k)).slice(), f = blur(pk, w, h, s * k);
        for (let i = 0; i < n; i++) f[i] /= Math.max(wt[i], 1e-6);
        if (!out) { out = f; ok = wt; continue; }
        for (let i = 0; i < n; i++) {
            const a = Math.min(1, Math.max(0, ok[i] / 0.15));
            out[i] = out[i] * a + f[i] * (1 - a);
            if (wt[i] > ok[i]) ok[i] = wt[i];
        }
    }
    return out;
}

/** Pixels chauds / froids isolés (> 6 σ de la médiane 3×3) -> médiane 3×3. */
function hotPixels(planes, sig, w, h) {
    const n = w * h;
    let count = 0;
    const out = planes.map((q, c) => {
        const o = new Float32Array(q), { far, med } = medianFar(o, w, h, 3, 6 * sig[c]), bad = Float32Array.from(far);
        const nb = boxSum3(bad, w, h);
        for (let i = 0; i < n; i++) if (bad[i] && nb[i] <= 1.5) { o[i] = med[i]; count++; }
        return o;
    });
    return { out, count };
}

/** Gaussienne centrée réduite (Box-Muller sur un générateur à graine). */
function gaussRng(seed) {
    let s = seed >>> 0 || 1, spare = null;
    const u = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return (((t ^ (t >>> 14)) >>> 0) + 0.5) / 4294967296; };
    return () => {
        if (spare !== null) { const v = spare; spare = null; return v; }
        const r = Math.sqrt(-2 * Math.log(u())), a = 2 * Math.PI * u();
        spare = r * Math.sin(a);
        return r * Math.cos(a);
    };
}

/**
 * starless, stars : plans (4 × Float32Array w×h) ; sigma : bruit par plan ->
 * { planes (nettoyés), info { stars, pixels (% remplacés), hot, ms } }.
 * noise = false : sans le bruit ajouté (comparaison avec residue.py).
 */
export function cleanResidues(starless, stars, sigma, w, h, { kStar = 10, seed = 0, noise = true } = {}) {
    const t0 = performance.now(), n = w * h, sig = sigma;
    const { out: sl, count: nhot } = hotPixels(starless, sig, w, h);
    const L = new Float32Array(n), tot = new Float32Array(n);
    for (let c = 0; c < 4; c++) {
        const st = stars[c], q = starless[c], is = 1 / sig[c];
        for (let i = 0; i < n; i++) { L[i] += st[i] * is / 4; tot[i] += (q[i] + st[i]) * is / 4; }
    }
    const s = gaussianBlur(L, w, h, 1);
    // l'étoile doit dominer le signal local (au-dessus du fond à grande échelle)
    const p60 = percentile(tot.slice(), 60), capped = new Float32Array(n);
    for (let i = 0; i < n; i++) capped[i] = Math.min(tot[i], p60);
    const sky = morph(blur(capped, w, h, 30), w, h, 5, false);
    const d0 = new Float32Array(n);
    for (let i = 0; i < n; i++) d0[i] = tot[i] - sky[i];
    const sigTot = gaussianBlur(d0, w, h, 1);
    const smax = morph(s, w, h, 5, true);
    const small = new Uint8Array(n), big = new Uint8Array(n);
    let nst = 0;
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const i = y * w + x, v = s[i];
            if (!(v > kStar && v > 0.5 * Math.max(sigTot[i], 1e-6) && v >= smax[i])) continue;
            nst++;
            const rf = 2 + 3 * Math.log2(v / kStar + 1), r = roundHalfEven(rf), m = rf > 7 ? big : small;
            for (let dy = -r; dy <= r; dy++) {                // cv2.circle plein : dx² + dy² ≤ r²
                const yy = y + dy;
                if (yy < 0 || yy >= h) continue;
                const dx = Math.floor(Math.sqrt(r * r - dy * dy));
                for (let xx = Math.max(0, x - dx); xx <= Math.min(w - 1, x + dx); xx++) m[yy * w + xx] = 1;
            }
        }
    }
    const disks = new Float32Array(n);
    for (let i = 0; i < n; i++) disks[i] = small[i] | big[i];
    const keep = morph(disks, w, h, 3, true);
    for (let i = 0; i < n; i++) keep[i] = 1 - keep[i];
    // pixels aberrants (grappes de pixels chauds) hors des moyennes
    const odd = new Float32Array(n);
    sl.forEach((q, c) => {
        const { far } = medianFar(q, w, h, 5, 4 * sig[c]);
        for (let i = 0; i < n; i++) if (far[i]) odd[i] = 1;
    });
    const oddD = morph(odd, w, h, 3, true);
    for (let i = 0; i < n; i++) keep[i] *= 1 - oddD[i];
    const cache = {};
    const fSmall = sl.map((q) => fill(q, keep, w, h, 3, cache));
    const fBig = sl.map((q) => fill(q, keep, w, h, 8, cache));
    const bigF = gaussianBlur(Float32Array.from(big), w, h, 2);
    // vrai résidu seulement (creux ou bosse par rapport au fond de remplacement)
    const a1 = new Float32Array(n), a2 = new Float32Array(n);
    for (let c = 0; c < 4; c++) {
        const q = sl[c], is = 1 / sig[c], f1 = fSmall[c], f2 = fBig[c];
        for (let i = 0; i < n; i++) { a1[i] += (q[i] - f1[i]) * is / 4; a2[i] += (q[i] - f2[i]) * is / 4; }
    }
    const r1 = gaussianBlur(a1, w, h, 1.5), r2 = gaussianBlur(a2, w, h, 4);
    for (let i = 0; i < n; i++) { r1[i] = Math.abs(r1[i]) > 1 ? 1 : 0; r2[i] = Math.abs(r2[i]) > 0.4 ? 1 : 0; }
    const g1 = morph(r1, w, h, 5, true), g2 = morph(r2, w, h, 9, true), g = new Float32Array(n);
    for (let i = 0; i < n; i++) g[i] = (g1[i] && small[i]) || (g2[i] && big[i]) ? 1 : 0;
    const m = gaussianBlur(g, w, h, 1);
    const rnd = gaussRng(seed + 1);
    let replaced = 0;
    for (let i = 0; i < n; i++) if (m[i] > 0.5) replaced++;
    const out = sl.map((q, c) => {
        const o = new Float32Array(n), f1 = fSmall[c], f2 = fBig[c], ns = 0.9 * sig[c];
        for (let i = 0; i < n; i++) {
            const fl = f1[i] * (1 - bigF[i]) + f2[i] * bigF[i];
            const mi = m[i];
            o[i] = mi > 0 ? q[i] * (1 - mi) + (fl + (noise ? rnd() * ns : 0)) * mi : q[i];
        }
        return o;
    });
    return { planes: out, info: { stars: nst, pixels: Math.round(1000 * replaced / n) / 10, hot: nhot,
                                  ms: Math.round(performance.now() - t0) } };
}
