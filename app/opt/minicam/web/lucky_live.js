'use strict';
/**
 * LivePreview — direct de la caméra dans la page Lucky Stack, avant le
 * lancement de l'empilement (cadrage, mise au point, réglage de la pose).
 *
 * Même flux /ws/raw et mêmes réglages que l'empilement (mode, ROI,
 * profondeur, format, compression, présélection) : on voit exactement les
 * images que la carte enverra au stack — seulement celles retenues par la
 * présélection de la carte si elle est active, toutes sinon.
 *
 * Rendu RAW : un pixel par carré de Bayer (R, moyenne des G, B), noir
 * retiré, en float RGBA demi-résolution (unités 0–1 sur 16 bits, comme le
 * stack), affiché avec les réglages d'affichage de la page :
 *  - stretch(échantillon) → paramètres de l'étirement manuel du stacker
 *    (percentiles, balance, LUT) calculés sur ~65 000 carrés, appliqués pixel
 *    par pixel en WebGPU (shader qui lit le RAW 8/16 bits tel que reçu,
 *    résultat relu et affiché dans un canevas 2D) ou sur le CPU sans GPU ;
 *  - sinon (réglage non reproduit par le shader, page Live Stack)
 *    render(image) : rendu complet du stacker sur le CPU.
 * Une image en cours de rendu à la fois (contrôle de flux par crédits).
 */
import { WsFrameReceiver } from './ws_frame_receiver.js';

// indices dans le carré 2×2 (0 haut gauche, 1 haut droite, 2 bas gauche, 3 bas droite)
// : R, premier G, second G, B
const BAYER_POS = {
    RGGB: [0, 1, 2, 3], BGGR: [3, 1, 2, 0], GRBG: [1, 0, 3, 2], GBRG: [2, 0, 3, 1],
};

const WGSL = /* wgsl */`
struct P {
    W: u32, H: u32, bits8: u32, ri: u32,
    g1: u32, g2: u32, bi: u32, pad0: u32,
    scale: f32, black: f32, lo: f32, k: f32,
    kr: f32, kg: f32, kb: f32, pad1: f32,
};
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read> lut: array<f32, 4096>;

fn px(i: u32) -> f32 {
    if (p.bits8 == 1u) {
        return f32((raw[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu);
    }
    return f32((raw[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu);
}
fn at(base: u32, k: u32) -> f32 {
    return px(base + (k >> 1u) * p.W + (k & 1u)) * p.scale - p.black;
}

struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    var xy = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    var o: V;
    o.pos = vec4f(xy[i], 0.0, 1.0);
    o.uv = vec2f(xy[i].x * 0.5 + 0.5, 0.5 - xy[i].y * 0.5);
    return o;
}
@fragment fn fs(v: V) -> @location(0) vec4f {
    let w = p.W / 2u;
    let h = p.H / 2u;
    let x = min(u32(v.uv.x * f32(w)), w - 1u);
    let y = min(u32(v.uv.y * f32(h)), h - 1u);
    let base = 2u * y * p.W + 2u * x;
    let r = max(at(base, p.ri), 0.0) * p.kr;
    let g = max(0.5 * (at(base, p.g1) + at(base, p.g2)), 0.0) * p.kg;
    let b = max(at(base, p.bi), 0.0) * p.kb;
    return vec4f(tone(r), tone(g), tone(b), 1.0);
}
// même indexation de LUT que stretchToCanvas (stacker.js)
fn tone(v: f32) -> f32 {
    return lut[u32(clamp(round((v - p.lo) * p.k), 0.0, 4095.0))];
}`;

export class LivePreview {
    /** canvas : où dessiner (réservé au direct) ; onStatus(text) : ligne d'état. */
    /** render(image) et stretch(échantillon) : voir l'en-tête ; au moins render. */
    constructor(canvas, onStatus, { render, stretch = null }) {
        this.canvas = canvas;
        this.onStatus = onStatus;
        this._renderHook = render;
        this._stretchHook = stretch;
        this._full = false;        // dernière image : rendu complet (render)
        this._refEg = null;        // pose × gain du dernier calage de l'étirement
        this._lock = false;
        this.rx = null;
        this._busy = false;
        this._rate = [];
        this._frames = 0;
        this._gpu = null;          // { device, ctx, pipeline, ubo, buf, bufSize }
        this._gpuTried = false;
        this._ctx2d = null;
    }

    get running() { return this.rx !== null; }
    /** 'WebGPU' ou 'CPU' une fois la première image rendue. */
    get backend() {
        if (this._full || !this._stretchHook) return 'CPU, rendu complet';
        return this._gpu ? 'WebGPU' : 'CPU';
    }

    async start({ wsUrl, roi, bitDepth, format, compression, preselect }) {
        this.stop();
        if (!this._gpuTried && this._stretchHook) { this._gpuTried = true; await this._initGpu(); }
        const rx = new WsFrameReceiver(wsUrl);
        rx.setFlowControl(2);
        rx.setPreselect?.(preselect);
        rx.setCompression?.(compression);
        rx.onFrame = (pixels, meta) => this._onFrame(pixels, meta);
        this.rx = rx;
        this._rate = [];
        this._refEg = null;
        await rx.start(0, roi, bitDepth, format, compression);
    }

    /**
     * Réglage d'affichage changé : l'étirement suit de nouveau chaque image.
     * Tant que pose et gain restent ceux du dernier calage, l'étirement
     * s'adapte à chaque image ; s'ils changent, il est gardé (unités
     * absolues) pour que l'image s'éclaircisse ou s'assombrisse vraiment.
     */
    relock() { this._refEg = null; }

    _locked(meta) {
        const eg = (meta.exposure_ms ?? 0) * (meta.gain ?? 1);
        if (this._refEg === null) this._refEg = eg;
        return Math.abs(eg - this._refEg) > 1e-3 * Math.max(this._refEg, 1e-9);
    }

    /** Réglages changés pendant le direct. */
    update({ roi, bitDepth, format, compression, preselect }) {
        const rx = this.rx;
        if (!rx) return;
        rx.setRoi(roi?.[0] ?? 0, roi?.[1] ?? 0);
        rx.setBitDepth(bitDepth);
        rx.setFormat(format);
        rx.setCompression?.(compression);
        rx.setPreselect?.(preselect);
        this._rate = [];
    }

    stop() {
        if (this.rx) { try { this.rx.stop(); } catch {} }
        this.rx = null;
        this._busy = false;
    }

    // --- WebGPU ---------------------------------------------------------------
    // Le GPU rend dans une texture relue ensuite (copyTextureToBuffer) et
    // affichée dans un canevas 2D : la présentation directe d'un canevas
    // WebGPU reste noire sous Chrome/Linux (essai du 17/10), comme le
    // stacker de Multicam, qui calcule en WebGPU mais affiche en 2D.
    async _initGpu() {
        try {
            if (!navigator.gpu) return;
            const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
            // un adaptateur de secours (rendu logiciel) n'apporterait rien
            if (!adapter || adapter.info?.isFallbackAdapter) return;
            const device = await adapter.requestDevice();
            const module = device.createShaderModule({ code: WGSL });
            const pipeline = device.createRenderPipeline({
                layout: 'auto',
                vertex: { module, entryPoint: 'vs' },
                fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
                primitive: { topology: 'triangle-list' },
            });
            const ubo = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            const lut = device.createBuffer({ size: 4096 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            this._gpu = { device, pipeline, ubo, lut, buf: null, bufSize: 0, bind: null,
                          tex: null, out: null, w: 0, h: 0, stride: 0 };
            device.lost.then(() => { this._gpu = null; });
        } catch (e) {
            console.warn('[Direct] WebGPU indisponible, rendu CPU :', e);
            this._gpu = null;
        }
    }

    async _drawGpu(px, meta, st) {
        const g = this._gpu, dev = g.device;
        const W = meta.width, H = meta.height, w = W >> 1, h = H >> 1;
        // writeBuffer veut une taille multiple de 4 octets
        let bytes = new Uint8Array(px.buffer, px.byteOffset, px.byteLength);
        const size = (bytes.byteLength + 3) & ~3;
        if (size !== bytes.byteLength) { const t = new Uint8Array(size); t.set(bytes); bytes = t; }
        if (!g.buf || g.bufSize < size) {
            g.buf?.destroy();
            g.buf = dev.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            g.bufSize = size;
            g.bind = dev.createBindGroup({
                layout: g.pipeline.getBindGroupLayout(0),
                entries: [{ binding: 0, resource: { buffer: g.ubo } }, { binding: 1, resource: { buffer: g.buf } },
                          { binding: 2, resource: { buffer: g.lut } }],
            });
        }
        if (g.w !== w || g.h !== h) {
            g.tex?.destroy(); g.out?.destroy();
            g.stride = (w * 4 + 255) & ~255;      // bytesPerRow aligné sur 256
            g.tex = dev.createTexture({ size: [w, h], format: 'rgba8unorm',
                usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
            g.out = dev.createBuffer({ size: g.stride * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
            g.w = w; g.h = h;
        }
        dev.queue.writeBuffer(g.buf, 0, bytes);
        const u = new ArrayBuffer(64), ui = new Uint32Array(u), uf = new Float32Array(u);
        const pos = BAYER_POS[meta.bayer] ?? BAYER_POS.RGGB, sc = this._scale(meta);
        ui.set([W, H, (meta.bit_depth ?? 16) === 8 ? 1 : 0, pos[0], pos[1], pos[2], pos[3], 0]);
        uf.set([sc.scale, sc.black, st.lo, st.scale, st.gains[0], st.gains[1], st.gains[2], 0], 8);
        dev.queue.writeBuffer(g.ubo, 0, u);
        dev.queue.writeBuffer(g.lut, 0, Float32Array.from(st.lut, (v) => v / 255));
        const enc = dev.createCommandEncoder();
        const pass = enc.beginRenderPass({ colorAttachments: [{
            view: g.tex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
        }] });
        pass.setPipeline(g.pipeline);
        pass.setBindGroup(0, g.bind);
        pass.draw(3);
        pass.end();
        enc.copyTextureToBuffer({ texture: g.tex }, { buffer: g.out, bytesPerRow: g.stride }, [w, h]);
        dev.queue.submit([enc.finish()]);
        await g.out.mapAsync(GPUMapMode.READ);
        const src = new Uint8Array(g.out.getMappedRange());
        const ctx = this._canvas2d(w, h);
        const img = ctx.createImageData(w, h);
        if (g.stride === w * 4) img.data.set(src.subarray(0, w * h * 4));
        else for (let y = 0; y < h; y++) img.data.set(src.subarray(y * g.stride, y * g.stride + w * 4), y * w * 4);
        g.out.unmap();
        ctx.putImageData(img, 0, 0);
    }

    _canvas2d(w, h) {
        this._ctx2d ??= this.canvas.getContext('2d');
        if (this.canvas.width !== w || this.canvas.height !== h) {
            this.canvas.width = w; this.canvas.height = h;
        }
        return this._ctx2d;
    }

    // --- rendu ----------------------------------------------------------------
    async _onFrame(pixels, meta) {
        const rx = this.rx;
        if (!rx || this._busy) return;
        this._busy = true;
        rx.setProcessing(true);
        try {
            if (meta.format === 'jpeg' || meta.format === 'png') {
                await this._drawEncoded(pixels, meta);
            } else {
                const lock = this._lock = this._locked(meta);
                const st = this._stretchHook?.(lock ? null : this._toFloat(pixels, meta, 65000), lock) ?? null;
                this._full = !st;
                if (!st) {
                    await this._renderHook(this._toFloat(pixels, meta), meta, lock);
                } else if (this._gpu) {
                    try { await this._drawGpu(pixels, meta, st); }
                    catch (e) { console.warn('[Direct] WebGPU en échec, rendu CPU :', e); this._gpu = null; }
                }
                if (st && !this._gpu) this._drawCpu(pixels, meta, st);
            }
            this._status(meta);
        } catch (e) {
            console.warn('[Direct]', e);
        } finally {
            this._busy = false;
            if (this.rx === rx) rx.setProcessing(false);
        }
    }

    _scale(meta) {
        return { scale: (meta.bit_depth ?? 16) === 8 ? 1 / 255 : 1 / 65535,
                 black: (meta.black_level ?? 0) / 65535 };
    }

    _drawCpu(px, meta, st) {
        const W = meta.width, w = W >> 1, h = meta.height >> 1;
        const ctx = this._canvas2d(w, h);
        const off = k => (k >> 1) * W + (k & 1);
        const [oR, oG1, oG2, oB] = (BAYER_POS[meta.bayer] ?? BAYER_POS.RGGB).map(off);
        const { scale, black } = this._scale(meta), { lo, lut, gains: [kr, kg, kb] } = st, k = st.scale;
        const q = v => lut[Math.max(0, Math.min(4095, Math.round((v - lo) * k)))];
        const img = ctx.createImageData(w, h), o = img.data;
        for (let y = 0, j = 0; y < h; y++) {
            for (let x = 0, s = 2 * y * W; x < w; x++, s += 2, j += 4) {
                o[j] = q(Math.max(0, px[s + oR] * scale - black) * kr);
                o[j + 1] = q(Math.max(0, 0.5 * (px[s + oG1] + px[s + oG2]) * scale - black) * kg);
                o[j + 2] = q(Math.max(0, px[s + oB] * scale - black) * kb);
                o[j + 3] = 255;
            }
        }
        ctx.putImageData(img, 0, 0);
    }

    /**
     * RAW → float RGBA demi-résolution, noir retiré (unités du stack) ; avec
     * maxPx, échantillon régulier d'au plus ~maxPx carrés (statistiques).
     */
    _toFloat(px, meta, maxPx = 0) {
        const W = meta.width, hw = W >> 1, hh = meta.height >> 1;
        const t = maxPx ? Math.max(1, Math.floor(Math.sqrt(hw * hh / maxPx))) : 1;
        const w = Math.floor(hw / t), h = Math.floor(hh / t);
        const { scale, black } = this._scale(meta);
        const off = k => (k >> 1) * W + (k & 1);
        const [oR, oG1, oG2, oB] = (BAYER_POS[meta.bayer] ?? BAYER_POS.RGGB).map(off);
        const data = new Float32Array(w * h * 4);
        for (let y = 0, j = 0; y < h; y++) {
            for (let x = 0, s = 2 * t * y * W; x < w; x++, s += 2 * t, j += 4) {
                data[j] = Math.max(0, px[s + oR] * scale - black);
                data[j + 1] = Math.max(0, 0.5 * (px[s + oG1] + px[s + oG2]) * scale - black);
                data[j + 2] = Math.max(0, px[s + oB] * scale - black);
                data[j + 3] = 1;
            }
        }
        return { data, width: w, height: h };
    }

    async _drawEncoded(bytes, meta) {
        // JPEG/PNG de l'ISP : décodé par le navigateur, affiché tel quel
        const bmp = await createImageBitmap(new Blob([bytes], { type: `image/${meta.format}` }));
        this._canvas2d(bmp.width, bmp.height).drawImage(bmp, 0, 0);
        bmp.close?.();
    }

    _status(meta) {
        const now = performance.now() / 1000;
        this._frames++;
        const rec = [now, meta.presel_analyzed ?? null, meta.presel_sent ?? this._frames];
        this._rate.push(rec);
        while (this._rate.length > 2 && now - this._rate[0][0] > 3) this._rate.shift();
        const a = this._rate[0], dt = rec[0] - a[0];
        const head = `Direct (${this.backend}) · ${meta.width}×${meta.height}`
            + (this._lock ? ' · étirement figé (pose/gain changés ; bouger un réglage d\'affichage le recale)' : '');
        if (dt < 0.5) { this.onStatus?.(head); return; }
        if (meta.presel_keep != null && rec[1] != null && a[1] != null) {
            const an = (rec[1] - a[1]) / dt, se = (rec[2] - a[2]) / dt;
            this.onStatus?.(`${head} · présélection Pi ${Math.round(meta.presel_keep * 100)} % : `
                + `${an.toFixed(0)} analysées/s → ${se.toFixed(1)} retenues/s`);
        } else {
            this.onStatus?.(`${head} · toutes les images · ${((this._rate.length - 1) / dt).toFixed(1)} i/s`);
        }
    }
}
