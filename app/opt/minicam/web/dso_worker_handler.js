'use strict';
/**
 * Messages du mode « étoiles » (Live Stack ciel profond), partagés par
 * webgpu_stacking_worker.js et cpu_stacking_worker.js — voir dso_stacker.js.
 *
 *   init-stacking { starAlign: {…options}, width, height, bayer } → init-stacking-done
 *   stack-frame-stars { requestId, raw (Uint16Array : Bayer, mono ou 3 plans RGB), black }
 *                                                             → stack-stars-done { requestId, report }
 *   set-stars-options { options }  réglages modifiables en cours d'empilement (tri qualité)
 *   get-stack-snapshot { mosaic? } (mode étoiles actif)      → stack-snapshot-complete
 *       (mosaic : + mosaicBuffer, noise, bayer, pour le débruiteur NPU)
 *   cleanup                                                  → libère, puis traitement habituel
 *
 * handleDsoMessage() renvoie true si le message est traité ici.
 */

import { DsoStacker } from './dso_stacker.js';

let dso = null;

export async function handleDsoMessage(data, { forceCpu = false } = {}) {
    const { type } = data ?? {};

    if (type === 'init-stacking' && data.starAlign) {
        try {
            dso?.destroy();
            dso = null;
            dso = await DsoStacker.create({ width: data.width, height: data.height, bayer: data.bayer,
                                           layout: data.layout ?? 'bayer', forceCpu, ...data.starAlign });
            self.postMessage({ type: 'init-stacking-done', outWidth: data.width, outHeight: data.height,
                               backend: dso.backend });
        } catch (err) {
            self.postMessage({ type: 'init-stacking-error', error: err.message });
        }
        return true;
    }

    if (type === 'stack-frame-stars') {
        const { requestId } = data;
        if (!dso) {
            self.postMessage({ type: 'stack-frame-error', requestId, error: 'Empilement étoiles non initialisé' });
            return true;
        }
        try {
            const raw = data.raw instanceof Uint16Array ? data.raw : new Uint16Array(data.raw);
            const report = await dso.addFrame(raw, { black: data.black ?? 0 });
            delete report.M;
            self.postMessage({ type: 'stack-stars-done', requestId, report });
        } catch (err) {
            self.postMessage({ type: 'stack-frame-error', requestId, error: err.message });
        }
        return true;
    }

    if (type === 'set-stars-options') {
        if (dso) Object.assign(dso.opts, data.options);
        return true;
    }

    if (type === 'get-stack-snapshot' && dso) {
        try {
            const snap = await dso.snapshot({ mosaic: !!data.mosaic });
            const extra = snap.mosaic ? { mosaicBuffer: snap.mosaic.buffer, noise: snap.noise, bayer: snap.bayer } : {};
            self.postMessage({ type: 'stack-snapshot-complete', float32Buffer: snap.data.buffer,
                               width: snap.width, height: snap.height, count: snap.count, ...extra },
                             snap.mosaic ? [snap.data.buffer, snap.mosaic.buffer] : [snap.data.buffer]);
        } catch (err) {
            self.postMessage({ type: 'snapshot-error', error: err.message });
        }
        return true;
    }

    if (type === 'cleanup') {
        dso?.destroy();
        dso = null;
        return false;   // le worker fait aussi son nettoyage habituel (et répond cleanup-done)
    }

    return false;
}
