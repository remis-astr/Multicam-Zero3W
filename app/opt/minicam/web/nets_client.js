// Réseaux appris calculés dans un worker (nets_worker.js), mêmes interfaces
// que LuckyOnnx et StackDnOnnx : à passer au stacker (setNpuBackend). Un seul
// worker pour la page, créé au premier calcul ; les entrées sont copiées
// (le stacker les garde), les sorties transférées.

import { LuckyOnnx } from './lucky_onnx.js';
import { StackDnOnnx } from './stackdn_onnx.js';

let worker = null, seq = 0;
const pending = new Map();

function call(kind, args) {
    if (!worker) {
        worker = new Worker(new URL('./nets_worker.js', import.meta.url), { type: 'module' });
        worker.onmessage = ({ data }) => {
            const p = pending.get(data.id);
            pending.delete(data.id);
            if (data.error) p?.reject(new Error(data.error));
            else p?.resolve(data.r);
        };
        worker.onerror = (e) => {
            for (const p of pending.values()) p.reject(new Error(e.message || 'worker des réseaux arrêté'));
            pending.clear();
            worker = null;
        };
    }
    return new Promise((resolve, reject) => {
        const id = ++seq;
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, kind, args });
    });
}

/** Lucky Stack : process(rgb, w, h, layers) comme LuckyOnnx.process. */
export class LuckyNets {
    static probe() { return LuckyOnnx.probe(); }
    process(rgb, w, h, layers = []) { return call('lucky', [rgb, w, h, layers]); }
}

/** Live Stack : process(mos, W, H, bayer, sigma, ops, opts) comme StackDnOnnx.process,
 *  mais corrections déjà en RVBA : { corr, starsRgba, info }. */
export class StackNets {
    static probe() { return StackDnOnnx.probe(); }
    process(...args) { return call('stack', args); }
}
