'use strict';
/**
 * render_fx.js — finition de l'aperçu ciel profond (Live Stack), portée
 * d'Allsky Studio (allsky_app.py : _hdr_compress, _wavelet_denoise,
 * _micro_contrast, _star_mask, _star_reduce) :
 *  - HDR : couche de base lissée sans étoiles (filtre guidé sur l'image ÷4),
 *    compressée au-dessus d'un seuil ; le rapport détail / base est gardé — le
 *    cœur d'une galaxie retrouve ses bandes de poussière sans assombrir le halo ;
 *  - débruitage du fond (dans l'esprit de VeraLux Silentium) : plans
 *    d'ondelettes à trous seuillés à ~3 σ de leur bruit, seuil effacé là où un
 *    signal dépasse le fond ;
 *  - finesse des détails (dans l'esprit de VeraLux Revela) : plans fins et
 *    moyens renforcés sur le signal étendu seulement, loin des étoiles ;
 *  - réduction des étoiles : petites sources brillantes (chapeau haut-de-forme
 *    blanc de la luminance étirée) atténuées et désaturées, halo bleu ramené
 *    au neutre (la couleur est traitée par composeRender, auto_stretch.js).
 * Tout agit sur la luminance normalisée d'auto_stretch.js (noir 0, blanc 1).
 *
 * Ondelettes, flous et morphologie sur GPU (WebGPU, classe FxGpu) ou CPU,
 * mêmes algorithmes ; le HDR (image ÷4) et le contraste local restent sur
 * CPU. Module autonome (worker ou page).
 */

import { curveLum, localContrastLum } from './auto_stretch.js';

const B3 = new Float32Array([1, 4, 6, 4, 1].map((v) => v / 16));
// σ de chaque plan d'ondelettes pour un bruit blanc gaussien unité
const STARLET_NOISE = [0.889, 0.200, 0.086, 0.041, 0.020, 0.010];
const DENOISE_LEVELS = 4, DETAIL_LEVELS = 5;
const DENOISE_RADIUS = 4, DETAIL_RADIUS = 12;   // rayon de la carte de signal (px)
const SQRT_PI = Math.sqrt(Math.PI);

/** Réglages de finition : 0 = désactivé. */
export const FX_DEFAULTS = { hdr: 0, converge: 0, denoise: 0, detail: 0, stars: 0 };

/** Traitements lourds (ondelettes, morphologie) : calcul dans un worker. */
export const fxHeavy = (fx) => !!fx && (fx.denoise > 0 || fx.detail > 0 || fx.stars > 0);

// ---------------------------------------------------------------------------
// Primitives CPU (bords en miroir avec répétition du bord, comme BORDER_REFLECT)
// ---------------------------------------------------------------------------

const mirror = (i, n) => {
    if (i < 0) i = -i - 1;
    if (i >= n) i = 2 * n - i - 1;
    return i < 0 ? 0 : i >= n ? n - 1 : i;
};
const clamp01 = (v) => v < 0 ? 0 : v > 1 ? 1 : v;

/** Noyau gaussien normalisé, rayon 3σ. */
function gaussTaps(sigma) {
    const r = Math.max(1, Math.ceil(3 * sigma)), k = new Float32Array(2 * r + 1);
    let s = 0;
    for (let i = -r; i <= r; i++) { k[i + r] = Math.exp(-(i * i) / (2 * sigma * sigma)); s += k[i + r]; }
    for (let i = 0; i < k.length; i++) k[i] /= s;
    return k;
}

// Au-delà de σ = 4 : trois flous boîte (≈ gaussienne, coût indépendant du rayon)
const BOX_FROM = 4;
const boxRadius = (sigma) => Math.max(1, Math.round((Math.sqrt(4 * sigma * sigma + 1) - 1) / 2));

/** Convolution séparable à pas `step` (ondelettes à trous) : taps centrés. */
function sepConv(src, w, h, taps, step = 1) {
    const n = w * h, K = taps.length, r = (K - 1) >> 1, R = r * step;
    const tmp = new Float32Array(n), dst = new Float32Array(n);
    for (let y = 0; y < h; y++) {
        const o = y * w;
        for (let x = 0; x < w; x++) {
            let s = 0;
            if (x >= R && x < w - R) {
                for (let t = 0, xx = o + x - R; t < K; t++, xx += step) s += taps[t] * src[xx];
            } else {
                for (let t = 0; t < K; t++) s += taps[t] * src[o + mirror(x + (t - r) * step, w)];
            }
            tmp[o + x] = s;
        }
    }
    const acc = new Float32Array(w);
    for (let y = 0; y < h; y++) {
        acc.fill(0);
        for (let t = 0; t < K; t++) {
            const ro = mirror(y + (t - r) * step, h) * w, k = taps[t];
            for (let x = 0; x < w; x++) acc[x] += k * tmp[ro + x];
        }
        dst.set(acc, y * w);
    }
    return dst;
}

/** Flou boîte séparable de rayon r, bords en miroir, O(n) quel que soit r. */
function boxMirror(src, w, h, r) {
    const n = w * h, tmp = new Float32Array(n), dst = new Float32Array(n), k = 1 / (2 * r + 1);
    for (let y = 0; y < h; y++) {
        const o = y * w;
        let acc = 0;
        for (let x = -r; x <= r; x++) acc += src[o + mirror(x, w)];
        for (let x = 0; x < w; x++) {
            tmp[o + x] = acc * k;
            acc += src[o + mirror(x + r + 1, w)] - src[o + mirror(x - r, w)];
        }
    }
    const acc = new Float64Array(w);
    for (let y = -r; y <= r; y++) { const ro = mirror(y, h) * w; for (let x = 0; x < w; x++) acc[x] += tmp[ro + x]; }
    for (let y = 0; y < h; y++) {
        const o = y * w, add = mirror(y + r + 1, h) * w, sub = mirror(y - r, h) * w;
        for (let x = 0; x < w; x++) {
            dst[o + x] = acc[x] * k;
            acc[x] += tmp[add + x] - tmp[sub + x];
        }
    }
    return dst;
}

/** Flou ≈ gaussien de σ donné (gaussienne exacte jusqu'à σ = 4, trois boîtes au-delà). */
function blurSig(src, w, h, sigma) {
    if (sigma <= BOX_FROM) return sepConv(src, w, h, gaussTaps(sigma));
    const r = boxRadius(sigma);
    return boxMirror(boxMirror(boxMirror(src, w, h, r), w, h, r), w, h, r);
}

/** Érosion (min) ou dilatation (max) carrée séparable de rayon r, bords répétés. */
function minMax(src, w, h, r, isMax) {
    const n = w * h, tmp = new Float32Array(n), dst = new Float32Array(n);
    for (let y = 0; y < h; y++) {
        const o = y * w;
        for (let x = 0; x < w; x++) {
            const a = Math.max(0, x - r), b = Math.min(w - 1, x + r);
            let m = src[o + a];
            for (let xx = a + 1; xx <= b; xx++) { const v = src[o + xx]; if (isMax ? v > m : v < m) m = v; }
            tmp[o + x] = m;
        }
    }
    for (let y = 0; y < h; y++) {
        const a = Math.max(0, y - r), b = Math.min(h - 1, y + r), o = y * w;
        dst.set(tmp.subarray(a * w, a * w + w), o);
        for (let yy = a + 1; yy <= b; yy++) {
            const ro = yy * w;
            for (let x = 0; x < w; x++) {
                const v = tmp[ro + x];
                if (isMax ? v > dst[o + x] : v < dst[o + x]) dst[o + x] = v;
            }
        }
    }
    return dst;
}

// Pas d'échantillonnage : ≈ 60 000 points (statistiques robustes du fond)
const sampleStep = (n) => Math.max(3, Math.ceil(Math.sqrt(n / 60000)));

/** Médiane (sélection rapide, ordre de `a` modifié). */
function medianOf(a) {
    const n = a.length;
    if (!n) return 0;
    let lo = 0, hi = n - 1;
    const k = n >> 1;
    while (lo < hi) {
        const pivot = a[(lo + hi) >> 1];
        let i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) { const t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (k <= j) hi = j; else if (k >= i) lo = i; else break;
    }
    return a[k];
}

/** Médiane d'un échantillon régulier. */
function sampleMedian(x, w, h) {
    const st = sampleStep(w * h) + 1, v = [];
    for (let y = 0; y < h; y += st) for (let i = y * w; i < y * w + w; i += st) v.push(x[i]);
    return medianOf(Float32Array.from(v));
}

/**
 * Bruit σ de l'image d'après son premier plan d'ondelettes (MAD robuste),
 * calculé aux seuls points de l'échantillon : même valeur sur CPU et GPU.
 */
function planeNoise(x, w, h) {
    const st = sampleStep(w * h), d = [];
    for (let y = 0; y < h; y += st) {
        for (let xx = 0; xx < w; xx += st) {
            let s = 0;
            for (let ty = 0; ty < 5; ty++) {
                const ro = mirror(y + ty - 2, h) * w;
                let r = 0;
                for (let tx = 0; tx < 5; tx++) r += B3[tx] * x[ro + mirror(xx + tx - 2, w)];
                s += B3[ty] * r;
            }
            d.push(x[y * w + xx] - s);
        }
    }
    const a = Float32Array.from(d), m = medianOf(a);
    for (let i = 0; i < a.length; i++) a[i] = Math.abs(a[i] - m);
    return Math.max(1.4826 * medianOf(a) / STARLET_NOISE[0], 1e-7);
}

// ---------------------------------------------------------------------------
// Traitements (CPU)
// ---------------------------------------------------------------------------

/**
 * Compression HDR des grandes échelles de la luminance étirée fI (renvoie un
 * nouveau tableau) : couche de base = filtre guidé (rayon ≈ 1/48 de l'image)
 * de l'image ÷4 sans étoiles (médiane 5×5), compressée au-dessus de `knee`
 * par x / (1 + strength·x) ; fI multiplié par nouvelle base / base.
 */
export function hdrCompress(fI, w, h, strength, knee = 0.35) {
    const F = 4, sw = Math.max(4, Math.floor(w / F)), sh = Math.max(4, Math.floor(h / F)), ns = sw * sh;
    // réduction par moyenne de zones (INTER_AREA)
    let sm = new Float32Array(ns);
    const colOf = new Int32Array(w), colCnt = new Float32Array(sw), rowCnt = new Float32Array(sh);
    for (let x = 0; x < w; x++) { colOf[x] = Math.min(sw - 1, Math.floor(x * sw / w)); colCnt[colOf[x]]++; }
    for (let y = 0; y < h; y++) {
        const ys = Math.min(sh - 1, Math.floor(y * sh / h)), o = ys * sw, row = y * w;
        rowCnt[ys]++;
        for (let x = 0; x < w; x++) sm[o + colOf[x]] += fI[row + x];
    }
    for (let y = 0; y < sh; y++) for (let x = 0; x < sw; x++) sm[y * sw + x] /= rowCnt[y] * colCnt[x];
    sm = median5(sm, sw, sh);
    const r = Math.max(2, Math.round(Math.max(w, h) / 48 / F));
    const sq = sm.map((v) => v * v);
    const mI = boxMirror(sm, sw, sh, r), mII = boxMirror(sq, sw, sh, r);
    const a = new Float32Array(ns), b = new Float32Array(ns);
    for (let i = 0; i < ns; i++) {
        const v = mII[i] - mI[i] * mI[i];
        a[i] = v / (v + 1e-3); b[i] = mI[i] - a[i] * mI[i];
    }
    const ma = boxMirror(a, sw, sh, r), mb = boxMirror(b, sw, sh, r);
    let base = new Float32Array(ns);
    for (let i = 0; i < ns; i++) base[i] = ma[i] * sm[i] + mb[i];
    base = blurSig(base, sw, sh, r / 2);
    // compression appliquée à l'échelle réduite : gain nouvelle base / base
    const gain = new Float32Array(ns), inv = 1 / (1 - knee);
    for (let i = 0; i < ns; i++) {
        const bs = Math.max(base[i], 1e-4);
        const ex = Math.max(bs - knee, 0) * inv;
        gain[i] = bs > knee ? (knee + (1 - knee) * ex / (1 + strength * ex)) / bs : 1;
    }
    // gain bilinéaire à pleine résolution
    const out = new Float32Array(w * h);
    const X0 = new Int32Array(w), TX = new Float32Array(w);
    for (let x = 0; x < w; x++) {
        const fx = Math.min(sw - 1, Math.max(0, (x + 0.5) * sw / w - 0.5));
        X0[x] = Math.min(sw - 2, fx | 0); TX[x] = fx - X0[x];
    }
    const rowG = new Float32Array(sw);
    for (let y = 0; y < h; y++) {
        const fy = Math.min(sh - 1, Math.max(0, (y + 0.5) * sh / h - 0.5));
        const y0 = Math.min(sh - 2, fy | 0), ty = fy - y0, o0 = y0 * sw, o1 = o0 + sw;
        for (let s = 0; s < sw; s++) rowG[s] = gain[o0 + s] * (1 - ty) + gain[o1 + s] * ty;
        const row = y * w;
        for (let x = 0; x < w; x++) {
            const x0 = X0[x], tx = TX[x];
            out[row + x] = fI[row + x] * (rowG[x0] + (rowG[x0 + 1] - rowG[x0]) * tx);
        }
    }
    return out;
}

// Médiane de 5 valeurs en 6 comparaisons
function med5(a, b, c, d, e) {
    let t;
    if (b < a) { t = a; a = b; b = t; }
    if (d < c) { t = c; c = d; d = t; }
    if (c < a) { t = b; b = d; d = t; c = a; }   // le plus petit des quatre est écarté
    a = e;
    if (b < a) { t = a; a = b; b = t; }
    if (a < c) { t = b; b = d; d = t; a = c; }
    return d < a ? d : a;
}

/**
 * Médiane 5×5 approchée, séparable (médiane 5 en ligne puis en colonne,
 * bords répétés) : retire les étoiles de la couche de base comme la vraie.
 */
function median5(src, w, h) {
    const tmp = new Float32Array(w * h), dst = new Float32Array(w * h);
    const cx = (x) => x < 0 ? 0 : x >= w ? w - 1 : x, cy = (y) => y < 0 ? 0 : y >= h ? h - 1 : y;
    for (let y = 0; y < h; y++) {
        const o = y * w;
        for (let x = 0; x < w; x++)
            tmp[o + x] = med5(src[o + cx(x - 2)], src[o + cx(x - 1)], src[o + x], src[o + cx(x + 1)], src[o + cx(x + 2)]);
    }
    for (let y = 0; y < h; y++) {
        const r0 = cy(y - 2) * w, r1 = cy(y - 1) * w, r2 = y * w, r3 = cy(y + 1) * w, r4 = cy(y + 2) * w;
        for (let x = 0; x < w; x++) dst[r2 + x] = med5(tmp[r0 + x], tmp[r1 + x], tmp[r2 + x], tmp[r3 + x], tmp[r4 + x]);
    }
    return dst;
}

/** Scalaires du débruitage, communs CPU / GPU. */
function denoiseScalars(I, w, h) {
    const sig = planeNoise(I, w, h);
    return { sig, bg: sampleMedian(I, w, h), K: 2 * SQRT_PI * DENOISE_RADIUS / sig };
}

/**
 * Débruitage du fond de la luminance linéaire I (renvoie un nouveau tableau) :
 * plans à trous seuillés en douceur à 3·strength σ de leur bruit, seuil
 * multiplié par une porte = 1 sur le fond, 0 à partir de 6 σ de signal
 * (moyenne sur 4 px) — le fond est nettoyé, l'objet intact.
 */
export function waveletDenoise(I, w, h, strength) {
    const n = w * h, { sig, bg, K } = denoiseScalars(I, w, h);
    const gate = blurSig(I, w, h, DENOISE_RADIUS);
    for (let i = 0; i < n; i++) gate[i] = clamp01(1 - ((gate[i] - bg) * K - 2) / 4);
    const out = new Float32Array(n);
    let c = I;
    for (let j = 0; j < DENOISE_LEVELS; j++) {
        const s = sepConv(c, w, h, B3, 1 << j), T = 3 * strength * sig * STARLET_NOISE[j];
        for (let i = 0; i < n; i++) {
            const d = c[i] - s[i], a = Math.abs(d) - T * gate[i];
            if (a > 0) out[i] += d > 0 ? a : -a;
        }
        c = s;
    }
    for (let i = 0; i < n; i++) out[i] += c[i];
    return out;
}

/** Taille des structures d'étoiles : impaire, ≈ largeur / 300. */
const starK = (w) => 2 * Math.max(1, Math.round(w / 600)) + 1;

/**
 * Masque d'étoiles de la luminance étirée : chapeau haut-de-forme blanc
 * (fI − ouverture carrée de côté k) et, si `withStar`, masque doux 0–1
 * (top × 6, dilaté, adouci). L'ouverture est carrée (élément elliptique
 * d'Allsky Studio) : séparable, même résultat à un pixel près sur une étoile.
 */
export function starMask(fI, w, h, withStar = true) {
    const k = starK(w), rk = (k - 1) >> 1, n = w * h;
    const open = minMax(minMax(fI, w, h, rk, false), w, h, rk, true);
    const top = new Float32Array(n);
    for (let i = 0; i < n; i++) top[i] = Math.max(fI[i] - open[i], 0);
    let star = null;
    if (withStar) {
        const s6 = new Float32Array(n);
        for (let i = 0; i < n; i++) s6[i] = clamp01(top[i] * 6);
        star = blurSig(minMax(s6, w, h, rk, true), w, h, k / 3);
    }
    return { top, star, k };
}

/** Scalaires de la finesse des détails, communs CPU / GPU. */
function detailScalars(fI, w, h) {
    const sig = planeNoise(fI, w, h);
    return { sig, bg: sampleMedian(fI, w, h), K: 2 * SQRT_PI * DETAIL_RADIUS / sig };
}

/**
 * Finesse des détails de la luminance étirée (renvoie un nouveau tableau) :
 * plans à trous 1–2 (texture) × (1 + 1,5·a), 3–5 (structure) × (1 + a), là
 * seulement où le signal étendu (moyenne sur 12 px) dépasse 3 σ du bruit et
 * loin des étoiles, même faibles — pas d'anneaux, pas de grain amplifié.
 */
export function microContrast(fI, w, h, amount, top, k) {
    const n = w * h, { bg, K } = detailScalars(fI, w, h);
    const s40 = new Float32Array(n);
    for (let i = 0; i < n; i++) s40[i] = clamp01(top[i] * 40);
    const st = blurSig(minMax(s40, w, h, k, true), w, h, k / 2);
    const act = blurSig(fI, w, h, DETAIL_RADIUS);
    for (let i = 0; i < n; i++) act[i] = clamp01(((act[i] - bg) * K - 3) / 6) * (1 - Math.min(st[i], 1));
    const out = new Float32Array(n);
    let c = fI;
    for (let j = 0; j < DETAIL_LEVELS; j++) {
        const s = sepConv(c, w, h, B3, 1 << j), g = (j < 2 ? 1.5 : 1) * amount;
        for (let i = 0; i < n; i++) out[i] += (c[i] - s[i]) * (1 + g * act[i]);
        c = s;
    }
    for (let i = 0; i < n; i++) out[i] = Math.max(out[i] + c[i], 0);
    return out;
}

/** Halo bleu des étoiles brillantes : (top > 0,15) dilaté de 1,5·k, flou σ = k. */
export function haloMap(top, w, h, k) {
    const n = w * h, m = new Float32Array(n);
    for (let i = 0; i < n; i++) m[i] = top[i] > 0.15 ? 1 : 0;
    return blurSig(minMax(m, w, h, (3 * k) >> 1, true), w, h, k);
}

// ---------------------------------------------------------------------------
// Chaîne complète de la luminance
// ---------------------------------------------------------------------------

/**
 * Luminance linéaire normalisée I → courbe arcsinh et finition, dans l'ordre
 * d'Allsky Studio (_tone_map) : débruitage (linéaire), courbe, HDR, masque
 * d'étoiles, détails, contraste local, réduction des étoiles.
 * @param {object} o { beta, localContrast, lceRadiusFrac, hdr, denoise, detail, stars }
 * @param {FxGpu|null} gpu  moteur GPU, ou null : tout sur CPU
 * @returns { I2 (luminance débruitée), Ig, fI, star, halo, backend }
 */
export async function computeFx(I, w, h, o, gpu = null) {
    let backend = 'cpu';
    let I2 = I;
    if (o.denoise > 0) {
        if (gpu) { I2 = await gpu.denoise(I, w, h, o.denoise, denoiseScalars(I, w, h)); backend = 'gpu'; }
        else I2 = waveletDenoise(I, w, h, o.denoise);
    }
    let { Ig, fI } = curveLum(I2, w, h, o.beta);
    if (o.hdr > 0) fI = hdrCompress(fI, w, h, o.hdr);
    let top = null, star = null, halo = null;
    if (o.detail > 0 || o.stars > 0) {
        if (gpu) {
            const r = await gpu.starsDetail(fI, w, h, {
                k: starK(w), detail: o.detail, stars: o.stars,
                scal: o.detail > 0 ? detailScalars(fI, w, h) : null,
            });
            ({ top, star, halo } = r);
            if (r.fI) fI = r.fI;
            backend = 'gpu';
        } else {
            const m = starMask(fI, w, h, o.stars > 0);
            top = m.top; star = m.star;
            if (o.detail > 0) fI = microContrast(fI, w, h, o.detail, top, m.k);
            if (o.stars > 0) halo = haloMap(top, w, h, m.k);
        }
    }
    if (o.localContrast > 0) fI = localContrastLum(fI, w, h, o.localContrast, { lceRadiusFrac: o.lceRadiusFrac });
    if (o.stars > 0) for (let i = 0; i < fI.length; i++) fI[i] -= o.stars * top[i];
    return { I2: I2 === I ? null : I2, Ig, fI, star: o.stars > 0 ? star : null, halo, backend };
}

// ---------------------------------------------------------------------------
// GPU (WebGPU)
// ---------------------------------------------------------------------------

// Convolution séparable à pas (taps k, axe P.axis) et min / max séparables
const SEP_WGSL = /* wgsl */ `
struct P { w: u32, h: u32, n: u32, step: u32, axis: u32, op: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> src: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

fn mirror(i: i32, n: i32) -> i32 {
    var j = i;
    if (j < 0) { j = -j - 1; }
    if (j >= n) { j = 2 * n - j - 1; }
    return clamp(j, 0, n - 1);
}

// p.n taps centrés, espacés de p.step ; bords en miroir
@compute @workgroup_size(16, 16)
fn conv(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let r = i32(p.n - 1u) / 2;
    let st = i32(p.step);
    var s = 0.0;
    if (p.axis == 0u) {
        let row = g.y * p.w;
        for (var t = 0; t < i32(p.n); t++) {
            s += k[t] * src[row + u32(mirror(i32(g.x) + (t - r) * st, i32(p.w)))];
        }
    } else {
        for (var t = 0; t < i32(p.n); t++) {
            s += k[t] * src[u32(mirror(i32(g.y) + (t - r) * st, i32(p.h))) * p.w + g.x];
        }
    }
    dst[g.y * p.w + g.x] = s;
}

// p.n = rayon ; p.op = 0 min (érosion), 1 max (dilatation) ; bords répétés
@compute @workgroup_size(16, 16)
fn minmax(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let r = i32(p.n);
    var m = src[g.y * p.w + g.x];
    for (var t = -r; t <= r; t++) {
        var v: f32;
        if (p.axis == 0u) {
            v = src[g.y * p.w + u32(clamp(i32(g.x) + t, 0, i32(p.w) - 1))];
        } else {
            v = src[u32(clamp(i32(g.y) + t, 0, i32(p.h) - 1)) * p.w + g.x];
        }
        if (p.op == 1u) { m = max(m, v); } else { m = min(m, v); }
    }
    dst[g.y * p.w + g.x] = m;
}
`;

// Opérations pixel à pixel : d (lecture-écriture) à partir de a, b, c
const EW = { GATE: 0, SOFT_ACC: 1, ACT: 2, GAIN_ACC: 3, ADD_MAX0: 4, TOPHAT: 5, CLAMPMUL: 6, THRESH: 7, ADD: 8 };
const EW_WGSL = /* wgsl */ `
struct P { w: u32, h: u32, op: u32, _p: u32, f0: f32, f1: f32, f2: f32, f3: f32 }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read> c: array<f32>;
@group(0) @binding(4) var<storage, read_write> d: array<f32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let i = g.y * p.w + g.x;
    switch p.op {
        // porte du débruitage : 1 sur le fond, 0 à partir de 6 σ (d = signal lissé)
        case 0u: { d[i] = clamp(1.0 - ((d[i] - p.f0) * p.f1 - 2.0) / 4.0, 0.0, 1.0); }
        // seuillage doux du plan a − b, seuil f0 × porte c, cumulé dans d
        case 1u: {
            let x = a[i] - b[i];
            d[i] += sign(x) * max(abs(x) - p.f0 * c[i], 0.0);
        }
        // activité des détails : signal étendu a, hors étoiles b
        case 2u: { d[i] = clamp(((a[i] - p.f0) * p.f1 - 3.0) / 6.0, 0.0, 1.0) * (1.0 - min(b[i], 1.0)); }
        // plan a − b renforcé de f0 × activité c, cumulé dans d
        case 3u: { d[i] += (a[i] - b[i]) * (1.0 + p.f0 * c[i]); }
        case 4u: { d[i] = max(d[i] + a[i], 0.0); }
        case 5u: { d[i] = max(a[i] - b[i], 0.0); }
        case 6u: { d[i] = clamp(a[i] * p.f0, 0.0, 1.0); }
        case 7u: { d[i] = select(0.0, 1.0, a[i] > p.f0); }
        case 8u: { d[i] += a[i]; }
        default: {}
    }
}
`;

/**
 * Moteur GPU : tampons de la taille de l'image gardés d'un calcul à l'autre
 * (re-créés si la taille change). Chaque traitement est encodé en un seul
 * envoi, lu en fin d'envoi.
 */
export class FxGpu {
    static async create(device) {
        const g = new FxGpu();
        g.device = device;
        const S = GPUShaderStage.COMPUTE;
        g.sepLayout = device.createBindGroupLayout({ entries: [
            { binding: 0, visibility: S, buffer: { type: 'uniform' } },
            { binding: 1, visibility: S, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: S, buffer: { type: 'read-only-storage' } },
            { binding: 3, visibility: S, buffer: { type: 'storage' } },
        ] });
        g.ewLayout = device.createBindGroupLayout({ entries: [
            { binding: 0, visibility: S, buffer: { type: 'uniform' } },
            { binding: 1, visibility: S, buffer: { type: 'read-only-storage' } },
            { binding: 2, visibility: S, buffer: { type: 'read-only-storage' } },
            { binding: 3, visibility: S, buffer: { type: 'read-only-storage' } },
            { binding: 4, visibility: S, buffer: { type: 'storage' } },
        ] });
        const sepMod = device.createShaderModule({ code: SEP_WGSL, label: 'fx-sep' });
        const ewMod = device.createShaderModule({ code: EW_WGSL, label: 'fx-ew' });
        const sepPl = device.createPipelineLayout({ bindGroupLayouts: [g.sepLayout] });
        const ewPl = device.createPipelineLayout({ bindGroupLayouts: [g.ewLayout] });
        [g.convP, g.minmaxP, g.ewP] = await Promise.all([
            device.createComputePipelineAsync({ layout: sepPl, compute: { module: sepMod, entryPoint: 'conv' } }),
            device.createComputePipelineAsync({ layout: sepPl, compute: { module: sepMod, entryPoint: 'minmax' } }),
            device.createComputePipelineAsync({ layout: ewPl, compute: { module: ewMod, entryPoint: 'main' } }),
        ]);
        g.dummy = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
        g.taps = new Map();   // noyaux par clé, gardés
        g.pool = null;        // { w, h, bufs: Map }
        return g;
    }

    destroy() {
        this._freePool();
        for (const b of this.taps.values()) b.destroy();
        this.taps.clear();
        this.dummy.destroy();
    }

    _freePool() {
        if (this.pool) for (const b of this.pool.bufs.values()) b.destroy();
        this.pool = null;
    }

    /** Tampon de l'image, nommé (même nom = même tampon d'un appel à l'autre). */
    _buf(name, w, h) {
        if (!this.pool || this.pool.w !== w || this.pool.h !== h) {
            this._freePool();
            this.pool = { w, h, bufs: new Map() };
        }
        let b = this.pool.bufs.get(name);
        if (!b) {
            const U = GPUBufferUsage;
            b = this.device.createBuffer({ size: w * h * 4, usage: U.STORAGE | U.COPY_DST | U.COPY_SRC, label: 'fx-' + name });
            this.pool.bufs.set(name, b);
        }
        return b;
    }

    _tapBuf(key, taps) {
        let b = this.taps.get(key);
        if (!b) {
            b = this.device.createBuffer({ size: taps.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            this.device.queue.writeBuffer(b, 0, taps);
            this.taps.set(key, b);
        }
        return b;
    }

    _uniform(job, u32s, f32s = null) {
        const data = new ArrayBuffer(32);
        new Uint32Array(data, 0, u32s.length).set(u32s);
        if (f32s) new Float32Array(data, 16, f32s.length).set(f32s);
        const b = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        this.device.queue.writeBuffer(b, 0, data);
        job.temp.push(b);
        return b;
    }

    _dispatch(job, pipeline, layout, buffers) {
        const group = this.device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
        const pass = job.enc.beginComputePass();
        pass.setPipeline(pipeline); pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(job.w / 16), Math.ceil(job.h / 16));
        pass.end();
    }

    // src → dst par convolution séparable (passe horizontale dans 'tmp')
    _conv(job, src, dst, key, taps, step = 1) {
        const { w, h } = job, kb = this._tapBuf(key, taps), tmp = this._buf('tmp', w, h);
        for (const [axis, s, d] of [[0, src, tmp], [1, tmp, dst]])
            this._dispatch(job, this.convP, this.sepLayout,
                           [this._uniform(job, [w, h, taps.length, step, axis]), kb, s, d]);
    }

    _blurSig(job, src, dst, sigma) {
        if (sigma <= BOX_FROM) { this._conv(job, src, dst, 'g' + sigma.toFixed(4), gaussTaps(sigma)); return; }
        const r = boxRadius(sigma), taps = new Float32Array(2 * r + 1).fill(1 / (2 * r + 1));
        const t2 = this._buf('tmp2', job.w, job.h), key = 'b' + r;
        this._conv(job, src, dst, key, taps);
        this._conv(job, dst, t2, key, taps);
        this._conv(job, t2, dst, key, taps);
    }

    _minMax(job, src, dst, r, isMax) {
        const { w, h } = job, tmp = this._buf('tmp', w, h);
        for (const [axis, s, d] of [[0, src, tmp], [1, tmp, dst]])
            this._dispatch(job, this.minmaxP, this.sepLayout,
                           [this._uniform(job, [w, h, r, 1, axis, isMax ? 1 : 0]), this.dummy, s, d]);
    }

    _ew(job, op, d, { a = null, b = null, c = null, f = [] } = {}) {
        const dm = this.dummy;
        this._dispatch(job, this.ewP, this.ewLayout,
                       [this._uniform(job, [job.w, job.h, op], f), a ?? dm, b ?? dm, c ?? dm, d]);
    }

    _begin(w, h) {
        return { w, h, enc: this.device.createCommandEncoder(), temp: [] };
    }

    /** Envoie le travail encodé et lit les tampons demandés ({ nom: tampon }). */
    async _finish(job, reads) {
        const n = job.w * job.h, U = GPUBufferUsage, staging = {};
        for (const [name, src] of Object.entries(reads)) {
            const st = this.device.createBuffer({ size: n * 4, usage: U.MAP_READ | U.COPY_DST });
            job.enc.copyBufferToBuffer(src, 0, st, 0, n * 4);
            staging[name] = st;
            job.temp.push(st);
        }
        this.device.queue.submit([job.enc.finish()]);
        try {
            const out = {};
            await Promise.all(Object.entries(staging).map(async ([name, st]) => {
                await st.mapAsync(GPUMapMode.READ);
                out[name] = new Float32Array(st.getMappedRange().slice(0));
                st.unmap();
            }));
            return out;
        } finally {
            for (const b of job.temp) b.destroy();
        }
    }

    /** Débruitage du fond (voir waveletDenoise), scalaires calculés sur CPU. */
    async denoise(I, w, h, strength, { sig, bg, K }) {
        const job = this._begin(w, h), B = (nm) => this._buf(nm, w, h);
        const In = B('in'), gate = B('gate'), acc = B('acc'), X = B('x'), Y = B('y');
        this.device.queue.writeBuffer(In, 0, I);
        this._blurSig(job, In, gate, DENOISE_RADIUS);
        this._ew(job, EW.GATE, gate, { f: [bg, K] });
        job.enc.clearBuffer(acc);
        let c = In;
        for (let j = 0; j < DENOISE_LEVELS; j++) {
            const s = j & 1 ? Y : X;
            this._conv(job, c, s, 'b3', B3, 1 << j);
            this._ew(job, EW.SOFT_ACC, acc, { a: c, b: s, c: gate, f: [3 * strength * sig * STARLET_NOISE[j]] });
            c = s;
        }
        this._ew(job, EW.ADD, acc, { a: c });
        return (await this._finish(job, { out: acc })).out;
    }

    /**
     * Masque d'étoiles, puis finesse des détails et / ou halo (voir starMask,
     * microContrast, haloMap). Renvoie { top, star, halo, fI }.
     */
    async starsDetail(fI, w, h, { k, detail, stars, scal }) {
        const job = this._begin(w, h), B = (nm) => this._buf(nm, w, h), rk = (k - 1) >> 1;
        const In = B('in'), top = B('top'), X = B('x'), Y = B('y');
        this.device.queue.writeBuffer(In, 0, fI);
        // chapeau haut-de-forme : fI − ouverture
        this._minMax(job, In, X, rk, false);
        this._minMax(job, X, Y, rk, true);
        this._ew(job, EW.TOPHAT, top, { a: In, b: Y });
        const reads = { top };
        if (stars > 0) {
            const star = B('star'), halo = B('halo');
            this._ew(job, EW.CLAMPMUL, X, { a: top, f: [6] });
            this._minMax(job, X, Y, rk, true);
            this._blurSig(job, Y, star, k / 3);
            this._ew(job, EW.THRESH, X, { a: top, f: [0.15] });
            this._minMax(job, X, Y, (3 * k) >> 1, true);
            this._blurSig(job, Y, halo, k);
            Object.assign(reads, { star, halo });
        }
        if (detail > 0) {
            const act = B('act'), acc = B('acc');
            this._ew(job, EW.CLAMPMUL, X, { a: top, f: [40] });
            this._minMax(job, X, Y, k, true);
            this._blurSig(job, Y, X, k / 2);            // X = étoiles, même faibles
            this._blurSig(job, In, Y, DETAIL_RADIUS);   // Y = signal étendu
            this._ew(job, EW.ACT, act, { a: Y, b: X, f: [scal.bg, scal.K] });
            job.enc.clearBuffer(acc);
            let c = In;
            for (let j = 0; j < DETAIL_LEVELS; j++) {
                const s = j & 1 ? Y : X;
                this._conv(job, c, s, 'b3', B3, 1 << j);
                this._ew(job, EW.GAIN_ACC, acc, { a: c, b: s, c: act, f: [(j < 2 ? 1.5 : 1) * detail] });
                c = s;
            }
            this._ew(job, EW.ADD_MAX0, acc, { a: c });
            reads.fI = acc;
        }
        return this._finish(job, reads);
    }
}

/** Périphérique WebGPU (adaptateur matériel), ou null. */
export async function fxGpuDevice() {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu) return null;
    const ad = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!ad || ad.info?.isFallbackAdapter) return null;
    return ad.requestDevice({ requiredLimits: {
        maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize,
        maxBufferSize: ad.limits.maxBufferSize,
    } });
}
