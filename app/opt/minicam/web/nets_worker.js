// Worker des réseaux appris (lucky_onnx.js, stackdn_onnx.js) : le calcul
// (préparation, réseau, nettoyage des résidus) ne bloque plus la page.
// Message { id, kind: 'lucky' | 'stack', args } -> { id, r } ou { id, error } ;
// args = ceux de LuckyOnnx.process / StackDnOnnx.process ; 'stack' renvoie les
// corrections déjà en RVB : { corr, starsRgba, info }. Client : nets_client.js.

import { LuckyOnnx } from './lucky_onnx.js';
import { StackDnOnnx } from './stackdn_onnx.js';
import { mosaicCorrection } from './dso_stacker.js';

let lucky = null, stack = null;

self.onmessage = async ({ data: { id, kind, args } }) => {
    try {
        let r, transfer;
        if (kind === 'lucky') {
            lucky ??= new LuckyOnnx();
            r = await lucky.process(...args);
            transfer = [r.delta.buffer, ...Object.values(r.layers).map((a) => a.buffer)];
        } else {
            stack ??= new StackDnOnnx();
            r = await stack.process(...args);
            // passage en RVB (mosaicCorrection, comme le rendu) ici plutôt que
            // dans la page : ≈ 1 s par couche en 4K de moins sur le fil principal
            const [, W, H, bayer] = args;
            r.corr = mosaicCorrection(r.delta, W, H, bayer);
            r.starsRgba = r.stars ? mosaicCorrection(r.stars, W, H, bayer) : null;
            delete r.delta; delete r.stars;
            transfer = r.starsRgba ? [r.corr.buffer, r.starsRgba.buffer] : [r.corr.buffer];
        }
        self.postMessage({ id, r }, transfer);
    } catch (e) {
        self.postMessage({ id, error: String(e?.message ?? e) });
    }
};
