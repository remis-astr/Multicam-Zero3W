'use strict';
/**
 * Worker de la finition (voir render_fx.js) : débruitage, finesse des
 * détails et réduction des étoiles hors du fil principal, sur GPU (moteur
 * gardé d'un rendu à l'autre) ou CPU en repli.
 *   { id, I (Float32Array), w, h, o } → { type: 'done', id, I2, Ig, fI, star, halo, backend, ms }
 *                                     → { type: 'error', id, error }
 */
import { computeFx, FxGpu, fxGpuDevice } from './render_fx.js';

let engine = null;   // Promise<FxGpu | null>

function getEngine() {
    engine ??= (async () => {
        try {
            const device = await fxGpuDevice();
            if (!device) return null;
            device.lost.then((info) => {
                console.warn('[Finition] GPU perdu :', info.message);
                engine = null;
            });
            return await FxGpu.create(device);
        } catch (e) {
            console.warn('[Finition] GPU indisponible, calcul sur processeur :', e.message);
            return null;
        }
    })();
    return engine;
}

self.onmessage = async ({ data }) => {
    const { id, I, w, h, o } = data;
    try {
        const t0 = performance.now();
        const gpu = await getEngine();
        let r;
        try {
            r = await computeFx(I, w, h, o, gpu);
        } catch (e) {
            if (!gpu) throw e;
            // mémoire GPU insuffisante (grande image), appareil perdu… : CPU
            console.warn('[Finition] échec GPU, repli processeur :', e.message);
            gpu.destroy();
            engine = Promise.resolve(null);
            r = await computeFx(I, w, h, o, null);
        }
        const msg = { type: 'done', id, ...r, ms: performance.now() - t0 };
        const transfer = [r.Ig, r.fI, r.I2, r.star, r.halo].filter(Boolean).map((a) => a.buffer);
        self.postMessage(msg, [...new Set(transfer)]);
    } catch (e) {
        self.postMessage({ type: 'error', id, error: e.message });
    }
};
