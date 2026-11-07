// Lucky Stack : débruitage, netteté apprise et détails inventés calculés dans
// le navigateur (onnxruntime-web 1.31.1, WebGPU, sinon WebAssembly), mêmes
// réseaux et même contrat que la route /npu/luckydn de la Multicam A7S
// (minicam/luckydn.py, NPU) : empilement RVB float32 h×w×3 -> corrections h×w×3.
//
// Modèles ONNX en float32 (exacts contre PyTorch, le NPU calcule en int16) :
// /static/onnx/luckydn.onnx, luckysharp.onnx (v3), luckysharp_gen.onnx (v5).
// Le moteur et les modèles (~35 Mo) sont gardés en cache par le navigateur.
// WebGPU demande une page en HTTPS (ou localhost) ; WebAssembly en un fil sans
// isolation cross-origin (en-têtes COOP/COEP), ≈ 1 à 4 s par tuile.

const SCALE = 16, CLIP_LO = -4, CLIP_HI = 28, MARGIN = 48;
const FILES = { dn: 'luckydn', sharp: 'luckysharp', gen: 'luckysharp_gen' };
const BASE = new URL('./onnx/', import.meta.url).href;

let ortP = null;
export function loadOrt() {
    ortP ??= import('./ort/ort.webgpu.min.mjs').then((ort) => {
        ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
        ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
        return ort;
    });
    return ortP;
}

export const hasOrt = () => hasFile(new URL('./ort/ort.webgpu.min.mjs', import.meta.url));

/** Centile comme numpy.percentile (interpolation linéaire) d'un tableau trié. */
function percentileSorted(a, q) {
    const p = (q / 100) * (a.length - 1), i = Math.floor(p), f = p - i;
    return i + 1 < a.length ? a[i] + f * (a[i + 1] - a[i]) : a[i];
}

/** Comme à l'apprentissage : fond = 5e centile par canal, échelle = 99,9e
 *  centile de la luminance au-dessus du fond (un pixel sur 7). */
export function normParams(rgb) {
    const n = Math.ceil(rgb.length / 3 / 7), ch = [0, 1, 2].map(() => new Float32Array(n));
    for (let j = 0, i = 0; j < n; j++, i += 21) { ch[0][j] = rgb[i]; ch[1][j] = rgb[i + 1]; ch[2][j] = rgb[i + 2]; }
    const bg = ch.map((c) => percentileSorted(c.slice().sort(), 5));
    const lum = new Float32Array(n);
    for (let j = 0; j < n; j++) lum[j] = ((ch[0][j] - bg[0]) + (ch[1][j] - bg[1]) + (ch[2][j] - bg[2])) / 3;
    return { bg, s: Math.max(percentileSorted(lum.sort(), 99.9), 1e-6) };
}

/** Indice replié comme numpy.pad(mode='reflect') (bord non répété). */
function reflect(i, n) {
    if (n === 1) return 0;
    const p = 2 * (n - 1);
    i = ((i % p) + p) % p;
    return i < n ? i : p - i;
}

/** Comme stackdn.run_tiled : réseau à entrée fixe (1, C, th, tw) sur des plans
 *  (C, H, W) quelconques, tuiles recouvrantes de `margin`, bords par reflet. */
export async function runTiled(run, x, C, H, W, th, tw, margin) {
    const tile = new Float32Array(C * th * tw), out = new Float32Array(C * H * W);
    const one = H <= th && W <= tw;
    const sy = one ? th : th - 2 * margin, sx = one ? tw : tw - 2 * margin, m = one ? 0 : margin;
    const rows = new Int32Array(th), cols = new Int32Array(tw);
    for (let yc = 0; yc < H; yc += sy) {
        for (let xc = 0; xc < W; xc += sx) {
            for (let i = 0; i < th; i++) rows[i] = reflect(yc - m + i, H);
            for (let i = 0; i < tw; i++) cols[i] = reflect(xc - m + i, W);
            for (let c = 0; c < C; c++) {
                for (let i = 0; i < th; i++) {
                    const src = (c * H + rows[i]) * W, dst = (c * th + i) * tw;
                    for (let k = 0; k < tw; k++) tile[dst + k] = x[src + cols[k]];
                }
            }
            const y = await run(tile);
            const h = Math.min(sy, H - yc), w = Math.min(sx, W - xc);
            for (let c = 0; c < C; c++) {
                for (let i = 0; i < h; i++) {
                    const src = (c * th + m + i) * tw + m, dst = (c * H + yc + i) * W + xc;
                    out.set(y.subarray(src, src + w), dst);
                }
            }
        }
    }
    return out;
}

/** Fichier présent sur le serveur (requête HEAD). */
export const hasFile = (url) => fetch(url, { method: 'HEAD' }).then((r) => r.ok, () => false);

/**
 * Session ONNX : moteur ep imposé, sinon WebGPU si possible puis WebAssembly.
 * -> { s, C, th, tw, ort, ep, run(tile) -> sortie float32 }, forme d'entrée
 * lue dans le modèle (def si absente).
 */
export async function createSession(url, ep, def) {
    const ort = await loadOrt();
    let s = null, used = null;
    for (const e of ep ? [ep] : (navigator.gpu ? ['webgpu', 'wasm'] : ['wasm'])) {
        try { s = await ort.InferenceSession.create(url, { executionProviders: [e] }); used = e; break; }
        catch (err) { if (e === 'wasm' || ep) throw err; }
    }
    const shape = s.inputMetadata?.[0]?.shape ?? def;
    const [, C, th, tw] = shape.map((v, i) => +v || def[i]);
    const run = async (tile) => {
        const r = await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', tile, [1, C, th, tw]) });
        return r[s.outputNames[0]].data;
    };
    return { s, C, th, tw, ort, ep: used, run };
}

export class LuckyOnnx {
    /** ep : 'webgpu' ou 'wasm' imposé ; par défaut WebGPU si possible. */
    constructor({ ep = null } = {}) {
        this._sessions = {};
        this._queue = Promise.resolve();
        this.ep = ep;                          // 'webgpu' | 'wasm' une fois chargé
    }

    /** Modèles présents sur le serveur : { available, sharp, gen }. */
    static async probe() {
        const has = (k) => hasFile(`${BASE}${FILES[k]}.onnx`);
        const [dn, sharp, gen, ort] = await Promise.all([has('dn'), has('sharp'), has('gen'), hasOrt()]);
        return { available: dn && ort, sharp: dn && ort && sharp, gen: dn && ort && gen };
    }

    async _session(k) {
        this._sessions[k] ??= createSession(`${BASE}${FILES[k]}.onnx`, this.ep, [1, 3, 512, 512]).then((r) => {
            this.ep = r.ep;
            return r;
        });
        return this._sessions[k];
    }

    /** Un réseau sur une image -> correction h×w×3, ms. */
    async _run(k, rgb, w, h) {
        const { C, th, tw, run } = await this._session(k);
        const n = w * h, { bg, s: sc } = normParams(rgb), g = SCALE / sc;
        const x = new Float32Array(C * n);
        for (let c = 0; c < 3; c++) {
            for (let i = 0; i < n; i++) {
                const v = g * (rgb[3 * i + c] - bg[c]);
                x[c * n + i] = v < CLIP_LO ? CLIP_LO : v > CLIP_HI ? CLIP_HI : v;
            }
        }
        const t = performance.now();
        const y = await runTiled(run, x, C, h, w, th, tw, MARGIN);
        const ms = Math.round(performance.now() - t), out = new Float32Array(3 * n), b = sc / SCALE;
        for (let c = 0; c < 3; c++) for (let i = 0; i < n; i++) out[3 * i + c] = y[c * n + i] * b;
        return { out, ms };
    }

    /**
     * Empilement RVB float32 h×w×3 -> { delta, layers: { sharp?, gen? }, info } :
     * correction du débruitage, puis corrections des couches demandées calculées
     * sur l'image débruitée (comme LuckyDenoiser.process).
     * info = { ms: { npu, npu_sharp?, npu_gen?, total }, engine } (noms des temps
     * de la route de la carte).
     */
    process(rgb, w, h, layers = []) {
        const job = this._queue.then(async () => {
            const t0 = performance.now();
            const dn = await this._run('dn', rgb, w, h), info = { ms: { npu: dn.ms }, engine: this.ep };
            const out = {};
            if (layers.length) {
                const den = new Float32Array(rgb.length);
                for (let i = 0; i < den.length; i++) den[i] = rgb[i] + dn.out[i];
                for (const k of layers) {
                    const r = await this._run(k, den, w, h);
                    out[k] = r.out; info.ms[`npu_${k}`] = r.ms;
                }
            }
            info.ms.total = Math.round(performance.now() - t0);
            return { delta: dn.out, layers: out, info };
        });
        this._queue = job.catch(() => {});
        return job;
    }
}
