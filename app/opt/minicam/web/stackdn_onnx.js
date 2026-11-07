// Live Stack : réseaux de l'empilement affiché calculés dans le navigateur
// (onnxruntime-web, voir lucky_onnx.js), mêmes réseaux et même chaîne que la
// route /npu/stackdn de la Multicam A7S (minicam/stackdn.py, starless.py,
// residue.py ; NPU) : mosaïque empilée float32 w×h (noir retiré) ->
// correction w×h à lui ajouter, et couche d'étoiles avec le retrait des étoiles.
//
// Débruitage (identique à StackDenoiser.denoise) : 4 plans R G1 G2 B, fond
// local (médianes par blocs de 64, médiane 3×3, interpolation bilinéaire), en
// σ du bruit de l'empilement, compressé c = 4·asinh(x/4), réseau (correction de
// c, tuiles 544×960 recouvrantes de 64), c⁻¹, correction gardée seulement là où
// l'entrée ressemble à l'apprentissage (in_domain), flux et couleur des sources
// remis à ceux des données (restore_flux).
// Retrait des étoiles (StarRemover.remove) : même entrée écrêtée, sortie =
// entrée + correction ; puis nettoyage des résidus (residue.js) ; couche
// d'étoiles = empilement − image nettoyée ; débruitage de l'image sans étoiles.
// Retrait du gradient (GradientRemover, minicam/gradient.py), en premier :
// image réduite à 144×256 par médianes de blocs, en unités du ciel compressées
// 0,05·asinh(x/0,05), réseau (fond sans les objets étendus faibles), polynôme
// 2D de degré 3 ajusté par moindres carrés, évalué en pleine résolution.
// Coma (ComaCorrector, minicam/coma.py) : sur la couche d'étoiles, coma.js.
// Modèles : /static/onnx/stackdn.onnx (v2), starnet.onnx (v7), gradnet.onnx (v1), float32.

import { createSession, hasFile, hasOrt, runTiled } from './lucky_onnx.js';
import { gaussianBlur, median, medianBlur, morph, resizeLinear } from './image_filters.js';
import { cleanResidues } from './residue.js';
import { correctComa } from './coma.js';

const S = 4, CLIP_LO = -8, CLIP_HI = 23.875, MARGIN = 64, KEEP_FLUX = 1;
// indices de [p00, p01, p10, p11] (case de la cellule 2×2) pour R, G1, G2, B
export const ORDER = { RGGB: [0, 1, 2, 3], BGGR: [3, 1, 2, 0], GRBG: [1, 0, 3, 2], GBRG: [2, 0, 3, 1] };
const POS = [[0, 0], [0, 1], [1, 0], [1, 1]];
const MODELS = {
    stackdn: new URL('./onnx/stackdn.onnx', import.meta.url).href,
    starnet: new URL('./onnx/starnet.onnx', import.meta.url).href,
    gradnet: new URL('./onnx/gradnet.onnx', import.meta.url).href,
};
const LH = 144, LW = 256, CS = 0.05, DEG = 3;
// termes u^i v^j (i + j ≤ 3), dans l'ordre de gradient.py
const TERMS = [];
for (let i = 0; i <= DEG; i++) for (let j = 0; j <= DEG - i; j++) TERMS.push([i, j]);

/** Bornes de blocs comme np.linspace(0, n, m + 1).astype(int). */
function linspaceInt(n, m) {
    const step = n / m, b = new Int32Array(m + 1);
    for (let i = 0; i < m; i++) b[i] = Math.trunc(i * step);
    b[m] = n;
    return b;
}

/** Plan (h×w) -> LH×LW par médiane de blocs (gradient.reduce). */
function reduceMedian(q, w, h) {
    const ys = linspaceInt(h, LH), xs = linspaceInt(w, LW), out = new Float32Array(LH * LW);
    let buf = new Float32Array(0);
    for (let by = 0; by < LH; by++) {
        for (let bx = 0; bx < LW; bx++) {
            const n = (ys[by + 1] - ys[by]) * (xs[bx + 1] - xs[bx]);
            if (buf.length !== n) buf = new Float32Array(n);
            let k = 0;
            for (let y = ys[by]; y < ys[by + 1]; y++) {
                const r = y * w;
                for (let x = xs[bx]; x < xs[bx + 1]; x++) buf[k++] = q[r + x];
            }
            out[by * LW + bx] = median(buf);
        }
    }
    return out;
}

/** Moindres carrés : coefficients c (nt) minimisant |A c − y|, équations normales en float64. */
function lstsq(A, y, nt) {
    const M = new Float64Array(nt * nt), b = new Float64Array(nt), n = y.length;
    for (let r = 0; r < n; r++) {
        const o = r * nt;
        for (let i = 0; i < nt; i++) {
            const ai = A[o + i];
            b[i] += ai * y[r];
            for (let j = i; j < nt; j++) M[i * nt + j] += ai * A[o + j];
        }
    }
    for (let i = 0; i < nt; i++) for (let j = 0; j < i; j++) M[i * nt + j] = M[j * nt + i];
    // élimination de Gauss avec pivot partiel
    for (let c = 0; c < nt; c++) {
        let p = c;
        for (let r = c + 1; r < nt; r++) if (Math.abs(M[r * nt + c]) > Math.abs(M[p * nt + c])) p = r;
        if (p !== c) {
            for (let j = 0; j < nt; j++) { const t = M[c * nt + j]; M[c * nt + j] = M[p * nt + j]; M[p * nt + j] = t; }
            const t = b[c]; b[c] = b[p]; b[p] = t;
        }
        for (let r = c + 1; r < nt; r++) {
            const f = M[r * nt + c] / M[c * nt + c];
            for (let j = c; j < nt; j++) M[r * nt + j] -= f * M[c * nt + j];
            b[r] -= f * b[c];
        }
    }
    const x = new Float64Array(nt);
    for (let r = nt - 1; r >= 0; r--) {
        let v = b[r];
        for (let j = r + 1; j < nt; j++) v -= M[r * nt + j] * x[j];
        x[r] = v / M[r * nt + r];
    }
    return x;
}

// matrice des termes aux centres des blocs réduits (LH·LW × termes)
const GRAD_A = (() => {
    const nt = TERMS.length, A = new Float64Array(LH * LW * nt);
    for (let y = 0; y < LH; y++) {
        const v = (y + 0.5) / LH - 0.5;
        for (let x = 0; x < LW; x++) {
            const u = (x + 0.5) / LW - 0.5, o = (y * LW + x) * nt;
            TERMS.forEach(([i, j], t) => { A[o + t] = u ** i * v ** j; });
        }
    }
    return A;
})();

/** Fond lisse d'un plan (h×w) : médiane par blocs de 64, médiane 3×3, bilinéaire. */
export function background(q, w, h, cell = 64) {
    const gh = Math.max(Math.floor(h / cell), 1), gw = Math.max(Math.floor(w / cell), 1);
    const bh = Math.min(cell, h), bw = Math.min(cell, w);
    let med = new Float32Array(gh * gw);
    const blk = new Float32Array(bh * bw);
    for (let by = 0; by < gh; by++) {
        for (let bx = 0; bx < gw; bx++) {
            let k = 0;
            for (let y = 0; y < bh; y++) {
                const r = (by * cell + y) * w + bx * cell;
                for (let x = 0; x < bw; x++) blk[k++] = q[r + x];
            }
            med[by * gw + bx] = median(blk);
        }
    }
    if (Math.min(gh, gw) >= 3) med = medianBlur(med, gw, gh, 3);
    return resizeLinear(med, gw, gh, w, h);
}

/** Bruit d'un plan : MAD de l'écart à la moyenne des 4 voisins, ÷ √1,25. */
export function noiseSigma(q, w, h) {
    const lap = new Float32Array((w - 2) * (h - 2));
    let k = 0;
    for (let y = 1; y < h - 1; y++) {
        for (let x = 1; x < w - 1; x++) {
            const p = y * w + x;
            lap[k++] = q[p] - (q[p - w] + q[p + w] + q[p - 1] + q[p + 1]) / 4;
        }
    }
    const m = median(lap.slice());
    for (let i = 0; i < lap.length; i++) lap[i] = Math.abs(lap[i] - m);
    return 1.4826 * median(lap) / Math.sqrt(1.25);
}

/** Luminance en σ, (Σ (p − fond)/σ)/4, lissée par une gaussienne de r. */
function lumSigma(planes, bg, s, w, h, r) {
    const n = w * h, lum = new Float32Array(n);
    for (let k = 0; k < 4; k++) {
        const p = planes[k], b = bg[k], is = 1 / s[k];
        for (let i = 0; i < n; i++) lum[i] += (p[i] - b[i]) * is / 4;
    }
    return gaussianBlur(lum, w, h, r);
}

/** Entrée des réseaux : c = 4·asinh((p − fond)/σ) (4 plans à la suite), et c écrêté. */
function encode(planes, bg, s, n) {
    const c = new Float32Array(4 * n), x = new Float32Array(4 * n);
    for (let k = 0; k < 4; k++) {
        const p = planes[k], b = bg[k], is = 1 / s[k];
        for (let i = 0; i < n; i++) {
            const v = S * Math.asinh((p[i] - b[i]) * is / S);
            c[k * n + i] = v;
            x[k * n + i] = v < CLIP_LO ? CLIP_LO : v > CLIP_HI ? CLIP_HI : v;
        }
    }
    return { c, x };
}

export class StackDnOnnx {
    /** ep : 'webgpu' ou 'wasm' imposé ; par défaut WebGPU si possible. */
    constructor({ ep = null } = {}) {
        this.ep = ep;
        this._sessions = {};
        this._queue = Promise.resolve();
    }

    /** Modèles et moteur présents sur le serveur : { available (débruitage), starless, gradient }. */
    static async probe() {
        const [d, s, g, ort] = await Promise.all([hasFile(MODELS.stackdn), hasFile(MODELS.starnet),
                                                  hasFile(MODELS.gradnet), hasOrt()]);
        return { available: d && ort, starless: s && ort, gradient: g && ort };
    }

    /** Plans -> plans sans gradient (GradientRemover.remove), info (comme gradient.py). */
    async removeGradient(planes, w, h) {
        const t0 = performance.now(), n = w * h;
        const low = planes.map((q) => reduceMedian(q, w, h));
        const s = low.map((l) => median(l.slice()));
        if (!s.every((v) => v > 0)) return { planes, info: { ciel: s, ignore: true } };
        const x = new Float32Array(4 * LH * LW);
        low.forEach((l, k) => {
            for (let i = 0; i < l.length; i++) x[k * l.length + i] = CS * Math.asinh((l[i] / s[k] - 1) / CS);
        });
        const t1 = performance.now();
        const { run, ep } = await this._session('gradnet', [1, 4, LH, LW]);
        const y = await run(x);
        const t2 = performance.now();
        const nt = TERMS.length, Vp = new Float64Array(h * (DEG + 1)), Up = new Float64Array(w * (DEG + 1));
        for (let r = 0; r < h; r++) { const v = r / h - 0.5; for (let d = 0; d <= DEG; d++) Vp[r * (DEG + 1) + d] = v ** d; }
        for (let c = 0; c < w; c++) { const u = c / w - 0.5; for (let d = 0; d <= DEG; d++) Up[c * (DEG + 1) + d] = u ** d; }
        let amp = 0;
        const out = planes.map((q, k) => {
            const coef = lstsq(GRAD_A, y.subarray(k * LH * LW, (k + 1) * LH * LW), nt);
            // séparable : g(r, c) = Σ_j v^j · (Σ_i C[j][i] u^i)
            const Cm = new Float64Array((DEG + 1) * (DEG + 1));
            TERMS.forEach(([i, j], t) => { Cm[j * (DEG + 1) + i] = coef[t]; });
            const row = new Float64Array(w * (DEG + 1));          // Σ_i C[j][i] u^i par colonne et j
            for (let c = 0; c < w; c++) {
                for (let j = 0; j <= DEG; j++) {
                    let a = 0;
                    for (let i = 0; i <= DEG; i++) a += Cm[j * (DEG + 1) + i] * Up[c * (DEG + 1) + i];
                    row[c * (DEG + 1) + j] = a;
                }
            }
            const g = new Float64Array(n);
            let sum = 0;
            for (let r = 0; r < h; r++) {
                for (let c = 0; c < w; c++) {
                    let a = 0;
                    for (let j = 0; j <= DEG; j++) a += Vp[r * (DEG + 1) + j] * row[c * (DEG + 1) + j];
                    a *= s[k];
                    g[r * w + c] = a;
                    sum += a;
                }
            }
            const mean = sum / n;
            let lo = Infinity, hi = -Infinity;
            const o = new Float32Array(n);
            for (let i = 0; i < n; i++) {
                const v = g[i] - mean;
                if (v < lo) lo = v;
                if (v > hi) hi = v;
                o[i] = q[i] - v;
            }
            amp = Math.max(amp, hi - lo);
            return o;
        });
        const t3 = performance.now();
        return { planes: out, info: { ciel: s, amplitude: amp / Math.max(...s), engine: ep,
            ms: { reduction: Math.round(t1 - t0), reseau: Math.round(t2 - t1), polynome: Math.round(t3 - t2) } } };
    }

    async _session(k, def = [1, 4, 544, 960]) {
        this._sessions[k] ??= createSession(MODELS[k], this.ep, def);
        const r = await this._sessions[k];
        this.ep = r.ep;
        return r;
    }

    /**
     * Plans (4 × Float32Array w×h) R G1 G2 B -> plans débruités, info.
     * sigma : bruit de l'empilement par plan (4), sinon estimé sur l'image.
     */
    async denoise(planes, w, h, sigma = null) {
        const { th, tw, run, ep } = await this._session('stackdn');
        const t0 = performance.now(), n = w * h;
        const bg = planes.map((q) => background(q, w, h));
        const s = (sigma ?? planes.map((q) => noiseSigma(q, w, h))).map((v) => Math.max(v, 1e-12));
        const { c, x } = encode(planes, bg, s, n);
        const t1 = performance.now();
        const y = await runTiled(run, x, 4, h, w, th, tw, MARGIN);
        const t2 = performance.now();
        // in_domain : poids de la correction selon la luminance (−6 à −4 σ), érodé 5×5
        let wd = lumSigma(planes, bg, s, w, h, 1.5);
        for (let i = 0; i < n; i++) wd[i] = Math.min(1, Math.max(0, (wd[i] + 6) / 2));
        wd = morph(wd, w, h, 5, false);
        // restore_flux : masque des sources (RSB lissé), dilaté 3×3
        const r = KEEP_FLUX;
        let m = lumSigma(planes, bg, s, w, h, r);
        for (let i = 0; i < n; i++) m[i] = Math.min(1, Math.max(0, (m[i] * 2 * Math.sqrt(Math.PI) * r - 2) / 2));
        m = morph(m, w, h, 3, true);
        const out = [];
        for (let k = 0; k < 4; k++) {
            const p = planes[k], b = bg[k], sk = s[k], o = new Float32Array(n), d = new Float32Array(n);
            for (let i = 0; i < n; i++) {
                const dn = S * Math.sinh((c[k * n + i] + y[k * n + i]) / S) * sk + b[i];
                o[i] = p[i] + wd[i] * (dn - p[i]);
                d[i] = p[i] - o[i];
            }
            const bd = gaussianBlur(d, w, h, r);
            for (let i = 0; i < n; i++) o[i] += m[i] * bd[i];
            out.push(o);
        }
        const t3 = performance.now();
        return { planes: out, info: { sigma: s, engine: ep,
            ms: { cpu_avant: Math.round(t1 - t0), npu: Math.round(t2 - t1), cpu_apres: Math.round(t3 - t2) } } };
    }

    /** Plans -> plans sans étoiles (StarRemover.remove), info. */
    async removeStars(planes, w, h, sigma = null) {
        const { th, tw, run, ep } = await this._session('starnet');
        const t0 = performance.now(), n = w * h;
        const s = (sigma ?? planes.map((q) => noiseSigma(q, w, h))).map((v) => Math.max(v, 1e-12));
        const bg = planes.map((q) => background(q, w, h));
        const { x } = encode(planes, bg, s, n);
        const t1 = performance.now();
        const y = await runTiled(run, x, 4, h, w, th, tw, MARGIN);
        const t2 = performance.now();
        const out = planes.map((_, k) => {
            const o = new Float32Array(n), b = bg[k], sk = s[k];
            for (let i = 0; i < n; i++) o[i] = S * Math.sinh((x[k * n + i] + y[k * n + i]) / S) * sk + b[i];
            return o;
        });
        const t3 = performance.now();
        return { planes: out, info: { engine: ep, ms: { cpu_avant: Math.round(t1 - t0), npu: Math.round(t2 - t1),
                                                        cpu_apres: Math.round(t3 - t2) } } };
    }

    /**
     * Comme la route /npu/stackdn : mosaïque empilée float32 W×H ->
     * { delta (W×H, à lui ajouter), stars (W×H, couche d'étoiles linéaire, ou
     * null), info (mêmes champs que X-Stackdn-Info) }.
     * sigma : bruit de l'empilement pour les 4 cases de la cellule (y, x) = 00,
     * 01, 10, 11 (snapshot({ mosaic: true }).noise), ou null.
     * ops : { denoise, starless, clean, gradient, coma (force 0–1, avec starless) } ; cleanNoise = false : nettoyage sans
     * bruit ajouté (comparaison avec la référence Python).
     */
    process(mos, W, H, bayer, sigma, { denoise = true, starless = false, clean = false, gradient = false, coma = 0 } = {},
            { cleanNoise = true } = {}) {
        const job = this._queue.then(async () => {
            const w = W >> 1, h = H >> 1, ord = ORDER[bayer] ?? ORDER.RGGB;
            const p0 = ord.map((o) => {
                const [oy, ox] = POS[o], q = new Float32Array(w * h);
                for (let y = 0; y < h; y++) {
                    const src = (2 * y + oy) * W + ox, dst = y * w;
                    for (let x = 0; x < w; x++) q[dst + x] = mos[src + 2 * x];
                }
                return q;
            });
            const toMosaic = (planes) => {
                const m = new Float32Array(W * H);
                ord.forEach((o, k) => {
                    const [oy, ox] = POS[o], q = planes[k];
                    for (let y = 0; y < h; y++) {
                        const dst = (2 * y + oy) * W + ox, src = y * w;
                        for (let x = 0; x < w; x++) m[dst + 2 * x] = q[src + x];
                    }
                });
                return m;
            };
            const sg = sigma?.length === 4 && sigma.every((v) => v > 0) ? ord.map((o) => sigma[o]) : null;
            const info = {};
            let p = p0, stars = null;
            if (gradient) {
                const r = await this.removeGradient(p, w, h);
                p = r.planes;
                info.gradient = r.info;
            }
            if (starless) {
                const r = await this.removeStars(p, w, h, sg);
                let q = r.planes;
                info.starless = r.info;
                if (clean) {
                    const n = w * h, layer = p.map((a, k) => { const d = new Float32Array(n);
                        for (let i = 0; i < n; i++) d[i] = a[i] - q[k][i]; return d; });
                    const c = cleanResidues(q, layer, sg ?? p.map((a) => noiseSigma(a, w, h)), w, h, { noise: cleanNoise });
                    q = c.planes;
                    info.clean = c.info;
                }
                let layer = p.map((a, k) => { const d = new Float32Array(w * h);
                    for (let i = 0; i < d.length; i++) d[i] = a[i] - q[k][i]; return d; });
                if (coma > 0) {
                    // coma et couleurs des étoiles, sur la couche d'étoiles seule (coma.js)
                    const c = await correctComa(layer, sg ?? p.map((a) => noiseSigma(a, w, h)), w, h, Math.min(coma, 1), ord);
                    layer = c.planes;
                    info.coma = c.info;
                }
                stars = toMosaic(layer);
                p = q;
            }
            if (denoise) {
                const r = await this.denoise(p, w, h, sg);
                p = r.planes;
                Object.assign(info, r.info);
            }
            info.engine = this.ep;
            const delta = toMosaic(p.map((a, k) => { const d = new Float32Array(w * h);
                for (let i = 0; i < d.length; i++) d[i] = a[i] - p0[k][i]; return d; }));
            return { delta, stars, info };
        });
        this._queue = job.catch(() => {});
        return job;
    }

    /** Débruitage seul : { delta, info } (étape B). */
    async mosaicCorrection(mos, W, H, bayer, sigma = null) {
        const { delta, info } = await this.process(mos, W, H, bayer, sigma, { denoise: true });
        return { delta, info };
    }
}
