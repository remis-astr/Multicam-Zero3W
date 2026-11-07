'use strict';

import { WsFrameReceiver } from './ws_frame_receiver.js';
import { autoStretchParams, autoStretchRender, removeGreen8, localContrast8, stretchLum, curveLum,
         localContrastLum, composeRender, AUTO_STRETCH_DEFAULTS, DITHER } from './auto_stretch.js';
import { hdrCompress, fxHeavy, FX_DEFAULTS } from './render_fx.js';
import { applyDeconv } from './deconv.js';
import { mosaicCorrection } from './dso_stacker.js';
import { autoCropRect, rectStillCovered, cropSnap, cropPlane, clampRect } from './stack_crop.js';

// Bayer pattern string → integer (OpenCV inverted naming : BG=RGGB, RG=BGGR, ...)
const BAYER_INT = { RGGB: 0, BGGR: 1, GRBG: 2, GBRG: 3 };

// ---------------------------------------------------------------------------
// Helpers JS (portés depuis useStacker.js d'Eise, sans dépendances Vue)
// ---------------------------------------------------------------------------

function createAPGrid(width, height, searchRadius) {
    const patchSize = 20;
    const minDim    = Math.min(width, height);
    const spacing   = minDim < 500 ? 20 : Math.floor(patchSize / 2);
    const marginX   = Math.floor((width  % spacing) / 2) + patchSize / 2;
    const marginY   = Math.floor((height % spacing) / 2) + patchSize / 2;
    const points    = [];
    for (let y = marginY; y < height - patchSize / 2; y += spacing)
        for (let x = marginX; x < width  - patchSize / 2; x += spacing)
            points.push({ x, y });
    if (!points.length)
        points.push({ x: Math.floor(width / 2), y: Math.floor(height / 2) });
    return { alignmentPoints: points, patchSize, searchRadius };
}

function filterAPsByQuality(points, refGray, width, height, patchSize) {
    const half = Math.floor(patchSize / 2);
    const ok   = [];
    for (const ap of points) {
        const x0 = ap.x - half, y0 = ap.y - half;
        if (x0 < 0 || y0 < 0 || x0 + patchSize > width || y0 + patchSize > height) continue;
        let sum = 0, sumSq = 0;
        for (let py = 0; py < patchSize; py++)
            for (let px = 0; px < patchSize; px++) {
                const v = refGray[(y0 + py) * width + (x0 + px)];
                sum += v; sumSq += v * v;
            }
        const n    = patchSize * patchSize;
        const mean = sum / n;
        const std  = Math.sqrt(Math.max(0, sumSq / n - mean * mean));
        if (mean >= 5 && std / 255 >= 0.02) ok.push(ap);
    }
    return ok.length ? ok : points;
}

// float32 RGBA (0-1) → uint8 grayscale
function float32ToGray(float32Buf, w, h) {
    const rgba = new Float32Array(float32Buf);
    const gray = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++)
        gray[i] = Math.round((0.299 * rgba[i*4] + 0.587 * rgba[i*4+1] + 0.114 * rgba[i*4+2]) * 255);
    return gray;
}

// float32 RGBA → moyenne de luminance (0-255), sur 1 pixel / 8
function meanBrightness(float32Buf, w, h) {
    const rgba = new Float32Array(float32Buf);
    let sum = 0, n = 0;
    for (let i = 0; i < w * h; i += 8) {
        const lum = (rgba[i*4] + rgba[i*4+1] + rgba[i*4+2]) / 3 * 255;
        if (lum > 10) { sum += lum; n++; }
    }
    return n > 0 ? sum / n : 128;
}

// ---------------------------------------------------------------------------
// Balance des blancs auto (gray-world) — calculée sur l'image STACKÉE
// uniquement (jamais par frame brute), sur le même échantillon 1/16 que les
// percentiles ci-dessous : coût négligeable, appelée une fois par preview.
// ---------------------------------------------------------------------------

// black : niveau de noir du capteur (0–1), retiré avant les moyennes — sinon
// le piédestal, identique sur les 3 canaux, tire les gains vers 1.
function computeAWBGains(float32Buf, w, h, black = 0, step = 16) {
    const rgba = new Float32Array(float32Buf);
    const n    = w * h;
    let sumR = 0, sumG = 0, sumB = 0, count = 0;
    for (let i = 0; i < n; i += step) {
        const r = rgba[i*4] - black, g = rgba[i*4+1] - black, b = rgba[i*4+2] - black;
        // Ignore le fond quasi noir (bruit de lecture) pour ne pas biaiser
        // la moyenne — même seuil que meanBrightness().
        if ((r + g + b) / 3 > 10 / 255) { sumR += r; sumG += g; sumB += b; count++; }
    }
    if (count < 10 || sumR <= 0 || sumG <= 0 || sumB <= 0) return [1, 1, 1];
    const meanR = sumR / count, meanG = sumG / count, meanB = sumB / count;
    // G comme référence (2× plus de photosites verts sur un capteur Bayer,
    // donc canal le moins bruité) — gains bornés pour éviter tout emballement
    // sur un stack encore quasi vide ou très bruité.
    const clamp = (v) => Math.max(0.5, Math.min(3.0, v));
    return [clamp(meanG / meanR), 1, clamp(meanG / meanB)];
}

// ---------------------------------------------------------------------------
// Post-traitement de l'aperçu (ondelettes, contraste, CLAHE) — appliqué au
// rendu canvas (donc à l'export PNG), jamais aux données du stack (FITS brut).
// ---------------------------------------------------------------------------

// Flou B3-spline « à trous » séparable (noyau 1-4-6-4-1, pas 2^j), bords clampés.
function _atrousBlur(src, w, h, step, tmp, dst) {
    const k0 = 6 / 16, k1 = 4 / 16, k2 = 1 / 16;
    for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
            const xm1 = Math.max(0, x - step),     xp1 = Math.min(w - 1, x + step);
            const xm2 = Math.max(0, x - 2 * step), xp2 = Math.min(w - 1, x + 2 * step);
            tmp[row + x] = k0 * src[row + x] + k1 * (src[row + xm1] + src[row + xp1])
                         + k2 * (src[row + xm2] + src[row + xp2]);
        }
    }
    for (let y = 0; y < h; y++) {
        const ym1 = Math.max(0, y - step) * w,     yp1 = Math.min(h - 1, y + step) * w;
        const ym2 = Math.max(0, y - 2 * step) * w, yp2 = Math.min(h - 1, y + 2 * step) * w;
        const row = y * w;
        for (let x = 0; x < w; x++) {
            dst[row + x] = k0 * tmp[row + x] + k1 * (tmp[ym1 + x] + tmp[yp1 + x])
                         + k2 * (tmp[ym2 + x] + tmp[yp2 + x]);
        }
    }
}

/**
 * Accentuation par ondelettes à trous sur la luminance (comme les ondelettes
 * de Registax) : L' = L + Σ amounts[j]·détail_j. Le même ΔL est ajouté aux
 * trois canaux (couleur préservée, pas de bruit chromatique amplifié).
 * denoise : seuil doux de la couche 1 en multiples du bruit estimé (MAD).
 * Seul le cadre autour de l'objet est calculé. Retourne un nouveau buffer RGBA
 * float32, ou le buffer d'origine si rien à faire.
 */
function applyWavelets(rgba, w, h, amounts, denoise = 0) {
    if (!amounts.some((a) => a !== 0) && !(denoise > 0)) return rgba;
    const n = w * h;
    const lum = new Float32Array(n);
    let maxL = 0;
    for (let i = 0; i < n; i++) {
        const l = 0.299 * rgba[i*4] + 0.587 * rgba[i*4+1] + 0.114 * rgba[i*4+2];
        lum[i] = l;
        if (l > maxL) maxL = l;
    }
    // Cadre englobant l'objet (> 3 % du max) + marge couvrant le support des
    // 4 niveaux à trous : sur une planète, le ciel noir n'est pas calculé.
    const thr = 0.03 * maxL;
    let x0 = w, y0 = h, x1 = -1, y1 = -1;
    for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
            if (lum[row + x] > thr) {
                if (x < x0) x0 = x; if (x > x1) x1 = x;
                if (y < y0) y0 = y; if (y > y1) y1 = y;
            }
        }
    }
    if (x1 < 0) return rgba;
    const m = 4 << amounts.length;
    x0 = Math.max(0, x0 - m); y0 = Math.max(0, y0 - m);
    x1 = Math.min(w - 1, x1 + m); y1 = Math.min(h - 1, y1 + m);
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1, bn = bw * bh;

    let cur = new Float32Array(bn);
    for (let y = 0; y < bh; y++) cur.set(lum.subarray((y0 + y) * w + x0, (y0 + y) * w + x0 + bw), y * bw);
    const delta = new Float32Array(bn);
    const tmp = new Float32Array(bn);
    let next = new Float32Array(bn);
    for (let j = 0; j < amounts.length; j++) {
        _atrousBlur(cur, bw, bh, 1 << j, tmp, next);
        const a = amounts[j];
        let t = 0;
        if (j === 0 && denoise > 0) {
            // σ du bruit ≈ MAD(détail fin)/0.6745, échantillon 1/16
            const smp = [];
            for (let i = 0; i < bn; i += 16) smp.push(Math.abs(cur[i] - next[i]));
            smp.sort((p, q) => p - q);
            t = denoise * smp[smp.length >> 1] / 0.6745;
        }
        if (a !== 0 || t > 0) {
            for (let i = 0; i < bn; i++) {
                const d0 = cur[i] - next[i];
                const d  = t > 0 ? (d0 > t ? d0 - t : d0 < -t ? d0 + t : 0) : d0;
                delta[i] += (1 + a) * d - d0;   // gain (1 + a) sur la couche (débruitée)
            }
        }
        [cur, next] = [next, cur];
    }
    const out = new Float32Array(rgba);
    for (let y = 0; y < bh; y++) {
        for (let x = 0; x < bw; x++) {
            const dl = delta[y * bw + x], i = ((y0 + y) * w + x0 + x) * 4;
            out[i]   = Math.max(0, rgba[i]   + dl);
            out[i+1] = Math.max(0, rgba[i+1] + dl);
            out[i+2] = Math.max(0, rgba[i+2] + dl);
        }
    }
    return out;
}

/**
 * CLAHE sur la luminance d'une image RGBA 8 bits (en place) : histogrammes
 * écrêtés par tuile (grille tiles×tiles), interpolation bilinéaire entre
 * tuiles, puis mélange avec l'original selon strength (0–1). Les canaux sont
 * mis à l'échelle par Y'/Y (teinte conservée), facteur borné pour que le
 * canal le plus fort ne dépasse pas 255 : écrêté seul, il laissait monter
 * les deux autres et la couleur virait au blanc (couleurs délavées). Le fond
 * quasi noir (Y < 4) n'est pas touché, pour ne pas faire ressortir le bruit
 * du ciel.
 */
function applyClahe(d, w, h, strength, clipLimit = 3, tiles = 8) {
    if (strength <= 0) return;
    const n = w * h;
    const Y = new Uint8Array(n);
    for (let i = 0; i < n; i++)
        Y[i] = Math.min(255, Math.round(0.299 * d[i*4] + 0.587 * d[i*4+1] + 0.114 * d[i*4+2]));
    const tw = Math.ceil(w / tiles), th = Math.ceil(h / tiles);
    const maps = new Array(tiles * tiles);
    const hist = new Uint32Array(256);
    for (let ty = 0; ty < tiles; ty++) for (let tx = 0; tx < tiles; tx++) {
        hist.fill(0);
        const x0 = tx * tw, y0 = ty * th, x1 = Math.min(w, x0 + tw), y1 = Math.min(h, y0 + th);
        const cnt = Math.max(1, (x1 - x0) * (y1 - y0));
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) hist[Y[y * w + x]]++;
        const limit = Math.max(1, Math.floor(clipLimit * cnt / 256));
        let excess = 0;
        for (let v = 0; v < 256; v++) if (hist[v] > limit) { excess += hist[v] - limit; hist[v] = limit; }
        const add = excess / 256;
        const map = new Uint8Array(256);
        let cdf = 0;
        for (let v = 0; v < 256; v++) { cdf += hist[v] + add; map[v] = Math.min(255, Math.round(cdf * 255 / cnt)); }
        maps[ty * tiles + tx] = map;
    }
    for (let y = 0; y < h; y++) {
        const gy = Math.min(tiles - 1, Math.max(0, (y + 0.5) / th - 0.5));
        const ty0 = Math.floor(gy), ty1 = Math.min(tiles - 1, ty0 + 1), fy = gy - ty0;
        for (let x = 0; x < w; x++) {
            const i = y * w + x, v = Y[i];
            if (v < 4) continue;
            const gx = Math.min(tiles - 1, Math.max(0, (x + 0.5) / tw - 0.5));
            const tx0 = Math.floor(gx), tx1 = Math.min(tiles - 1, tx0 + 1), fx = gx - tx0;
            const top = maps[ty0 * tiles + tx0][v] * (1 - fx) + maps[ty0 * tiles + tx1][v] * fx;
            const bot = maps[ty1 * tiles + tx0][v] * (1 - fx) + maps[ty1 * tiles + tx1][v] * fx;
            const eq  = top * (1 - fy) + bot * fy;
            const mx  = Math.max(d[i*4], d[i*4+1], d[i*4+2]);
            const r   = Math.min((v + strength * (eq - v)) / v, 255 / mx);
            d[i*4]   = d[i*4]   * r;
            d[i*4+1] = d[i*4+1] * r;
            d[i*4+2] = d[i*4+2] * r;
        }
    }
}

/**
 * Saturation des couleurs d'une image RGBA 8 bits (en place) : chaque canal
 * est écarté de la luminance Y d'un facteur sat (1 = inchangé, 0 = gris).
 * Luminance et teinte conservées ; le facteur est réduit pixel par pixel
 * pour qu'aucun canal ne sorte de [0, 255] (pas d'écrêtage qui fausserait
 * la teinte).
 */
function applySaturation(d, n, sat) {
    if (sat === 1) return;
    for (let i = 0; i < n * 4; i += 4) {
        const r = d[i], g = d[i+1], b = d[i+2];
        const y = 0.299 * r + 0.587 * g + 0.114 * b;
        let k = sat;
        for (const c of [r, g, b]) {
            const dc = c - y;
            if (dc * k > 255 - y) k = (255 - y) / dc;
            else if (dc * k < -y) k = -y / dc;
        }
        d[i]   = y + k * (r - y);
        d[i+1] = y + k * (g - y);
        d[i+2] = y + k * (b - y);
    }
}

/**
 * Saturation sélective (RGBA 8 bits, en place) : la saturation n'augmente
 * que sur l'objet — pixels dont la luminance dépasse le seuil `thr` (0–1 de
 * l'affichage), transition douce sur 0,25 au-dessus — et laisse le fond et
 * son bruit coloré tels quels. amount = gain ajouté au facteur (0 = rien,
 * 1 = saturation ×2 sur l'objet). Même garde-fou que applySaturation.
 */
function applyObjectSaturation(d, n, amount, thr) {
    if (!(amount > 0)) return;
    const t0 = 255 * thr, t1 = 255 * Math.min(1, thr + 0.25);
    for (let i = 0; i < n * 4; i += 4) {
        const r = d[i], g = d[i+1], b = d[i+2];
        const y = 0.299 * r + 0.587 * g + 0.114 * b;
        if (y <= t0) continue;
        const t = Math.min(1, (y - t0) / Math.max(1, t1 - t0));
        let k = 1 + amount * t * t * (3 - 2 * t);
        for (const c of [r, g, b]) {
            const dc = c - y;
            if (dc * k > 255 - y) k = (255 - y) / dc;
            else if (dc * k < -y) k = -y / dc;
        }
        d[i]   = y + k * (r - y);
        d[i+1] = y + k * (g - y);
        d[i+2] = y + k * (b - y);
    }
}

// ---------------------------------------------------------------------------
// Preview stretch : percentiles sur échantillon 1/16, LUT arcsinh, rendu canvas
// ---------------------------------------------------------------------------

// Paramètres de l'étirement manuel : percentiles sur un pixel sur `step`,
// LUT 8 bits (arcsinh, gamma, contraste), gains de balance. Partagés par
// stretchToCanvas et le direct WebGPU de Lucky Stack (lucky_live.js).
function manualStretchParams(rgba, n, low, high, beta, awbGains, contrast, gamma, discWhite, black,
                             step = 16) {
    const [gR, gG, gB] = awbGains ?? [1, 1, 1];

    // Percentiles de luminance (échantillon 1/16 pour rapidité). Sans
    // discWhite, sur la luminance AVANT balance des blancs (historique, Live
    // Stack : gains proches de 1 sur des images déjà équilibrées).
    const all = new Float32Array(Math.ceil(n / step));
    // discWhite : point blanc sur le canal le plus haut APRÈS les gains de
    // balance des blancs. Sur un RAW (vert dominant, gains R/B nettement > 1),
    // un point blanc pris sur la luminance avant les gains laissait R et B
    // dépasser : les zones claires de la planète partaient au blanc.
    const peaks = discWhite ? new Float32Array(all.length) : null;
    let ns = 0;
    for (let i = 0; i < n; i += step) {
        const lum = 0.299 * rgba[i*4] + 0.587 * rgba[i*4+1] + 0.114 * rgba[i*4+2];
        if (lum <= 0) continue;
        if (peaks) {
            const r = (rgba[i*4] - black) * gR, g = (rgba[i*4+1] - black) * gG, b = (rgba[i*4+2] - black) * gB;
            all[ns] = 0.299 * r + 0.587 * g + 0.114 * b;
            peaks[ns] = r > g ? (r > b ? r : b) : (g > b ? g : b);
        } else {
            all[ns] = lum - black;
        }
        ns++;
    }
    if (!ns) return null;
    const samples = all.subarray(0, ns).sort();
    const lo  = samples[Math.max(0, Math.floor(low  * samples.length))];
    let   hi  = samples[Math.min(samples.length - 1, Math.floor(high * samples.length))];
    if (peaks) {
        // pixels de l'objet = queue de l'échantillon trié, au-dessus de 30 %
        // de (max robuste − fond) ; recherche dichotomique du début de la queue
        const pk  = peaks.subarray(0, ns).sort();
        const top = pk[Math.max(0, ns - 1 - Math.floor(ns * 1e-4))];
        const thr = lo + 0.3 * (top - lo);
        let a = 0, b = ns;
        while (a < b) { const m = (a + b) >> 1; if (pk[m] > thr) b = m; else a = m + 1; }
        const tail = ns - a;
        hi = tail >= 50 ? pk[a + Math.min(tail - 1, Math.floor(high * tail))]
                        : pk[Math.min(ns - 1, Math.floor(high * ns))];
    }
    const rng = Math.max(hi - lo, 1e-7);

    // LUT 4096 entrées : [lo, hi] → [0, 255] via arcsinh(β·x)/arcsinh(β)
    // β=0 → stretch linéaire (compatible ascendant) ; valeurs non arrondies,
    // l'arrondi en 8 bits se fait au rendu, après tramage (DITHER)
    const LUT    = 4096;
    const lut    = new Float32Array(LUT);
    const abeta  = beta > 0 ? Math.asinh(beta) : 1;
    // Contraste : sigmoïde centrée sur 0.5, normalisée pour garder 0→0 et 1→1
    // (contrast 0 → identité, 1 → pente ×~3 au milieu).
    const kS   = contrast * 8;
    const sig  = (x) => 1 / (1 + Math.exp(-kS * (x - 0.5)));
    const s0   = sig(0), s1 = sig(1);
    for (let i = 0; i < LUT; i++) {
        const norm = i / (LUT - 1);                                    // [0, 1]
        let s      = beta > 0 ? Math.asinh(beta * norm) / abeta : norm;
        if (gamma !== 1) s = Math.pow(s, gamma);
        if (kS > 0) s = (sig(s) - s0) / (s1 - s0);
        lut[i]     = Math.min(255, s * 255);
    }

    return { lo, scale: (LUT - 1) / rng, lut, gains: [gR, gG, gB] };
}

// gamma : exposant appliqué après l'étirement (> 1 assombrit les tons moyens
// et fait ressortir les détails d'une planète claire ; 1 = inchangé).
// discWhite : point blanc = percentile `high` des pixels de l'objet (> 30 %
// de son niveau max au-dessus du fond) et non de toute l'image — sinon, sur
// une petite planète, le 99,9 % de l'image tombe dans le disque et ses zones
// claires partent au blanc. black : niveau de noir du capteur (0–1), retiré
// avant la balance des blancs (le piédestal multiplié par les gains R/B
// teintait le fond).
// Fond neutre : décalage par canal qui ramène les médianes R, G, B à leur
// moyenne (pixels couverts, échantillon 1/16 ; tableaux typés : tri numérique
// natif, ~10× plus rapide qu'Array.sort)
function neutralShift(rgba, n) {
    const cap = Math.ceil(n / 16);
    const ch = [new Float32Array(cap), new Float32Array(cap), new Float32Array(cap)];
    let cnt = 0;
    for (let i = 0; i < n; i += 16) {
        if (rgba[i*4+3] <= 0) continue;   // pixel jamais couvert (stack ciel profond)
        ch[0][cnt] = rgba[i*4]; ch[1][cnt] = rgba[i*4+1]; ch[2][cnt] = rgba[i*4+2]; cnt++;
    }
    if (!cnt) return [0, 0, 0];
    const med = ch.map((a) => a.subarray(0, cnt).sort()[cnt >> 1]);
    const m = (med[0] + med[1] + med[2]) / 3;
    return [med[0] - m, med[1] - m, med[2] - m];
}

function applyShift(rgba, n, off) {
    for (let i = 0; i < n; i++) { rgba[i*4] -= off[0]; rgba[i*4+1] -= off[1]; rgba[i*4+2] -= off[2]; }
}

// Rendu 8 bits par la table de l'étirement manuel (sans tramage)
function manualRender(rgba, n, P, black, out) {
    const { lo, scale, lut, gains } = P, LUT = lut.length;
    for (let i = 0; i < n; i++) {
        for (let ch = 0; ch < 3; ch++) {
            const v = (rgba[i*4+ch] - black) * gains[ch];
            const u = Math.max(0, Math.min(LUT - 1, (v - lo) * scale)), k = u | 0;
            out[i*4+ch] = k + 1 < LUT ? lut[k] + (u - k) * (lut[k + 1] - lut[k]) : lut[k];
        }
        out[i*4+3] = 255;
    }
}

function stretchToCanvas(float32Buf, w, h, canvas, low, high, beta = 0, awbGains = null,
                         contrast = 0, clahe = 0, saturation = 1, bgNeutral = false,
                         removeGreen = false, localContrast = 0,
                         gamma = 1, discWhite = false, black = 0, objSat = null, fixed = null, stars = null,
                         hdr = 0) {
    const rgba = new Float32Array(float32Buf);
    const n    = w * h;
    // Fond neutre : médianes R, G, B ramenées à leur moyenne (retire la
    // dominante du ciel ; additif, n'affecte pas les rapports des étoiles)
    if (bgNeutral) applyShift(rgba, n, neutralShift(rgba, n));
    // fixed : paramètres d'un rendu précédent (direct, pose ou gain changés)
    const P = fixed ?? manualStretchParams(rgba, n, low, high, beta, awbGains, contrast, gamma, discWhite, black);
    if (!P) return null;
    const { lo, scale, lut, gains } = P;
    const LUT = lut.length;

    // Rendu via LUT (lookup seul par pixel — ~5 ms pour 1920×1080)
    canvas.width  = w;
    canvas.height = h;
    const idata = new ImageData(w, h);
    const d     = idata.data;
    // compression HDR (render_fx.hdrCompress, comme en étirement automatique) :
    // sur la valeur affichée du canal le plus haut, avant la quantification 8 bits
    // (pas de paliers) ; un même gain pour les trois canaux (couleurs gardées)
    let gain = null;
    if (hdr > 0) {
        const fI = new Float32Array(n);
        for (let i = 0; i < n; i++) {
            let m = 0;
            for (let ch = 0; ch < 3; ch++) {
                const u = Math.max(0, Math.min(LUT - 1, ((rgba[i*4+ch] - black) * gains[ch] - lo) * scale)), k = u | 0;
                const s = k + 1 < LUT ? lut[k] + (u - k) * (lut[k + 1] - lut[k]) : lut[k];
                if (s > m) m = s;
            }
            fI[i] = m / 255;
        }
        const fc = hdrCompress(fI, w, h, hdr);
        gain = new Float32Array(n);
        for (let i = 0; i < n; i++) gain[i] = fI[i] > 1e-4 ? fc[i] / fI[i] : 1;
    }
    for (let i = 0; i < n; i++) {
        const g = gain ? gain[i] : 1;
        for (let ch = 0; ch < 3; ch++) {
            const v      = (rgba[i*4+ch] - black) * gains[ch];
            // table interpolée puis tramée (DITHER) ; arrondi par le Uint8ClampedArray
            const u      = Math.max(0, Math.min(LUT - 1, (v - lo) * scale)), k = u | 0;
            const s      = k + 1 < LUT ? lut[k] + (u - k) * (lut[k + 1] - lut[k]) : lut[k];
            d[i*4 + ch]  = s * g + DITHER[(i * 4 + ch) & 0xffff];
        }
        d[i*4 + 3] = 255;
    }
    localContrast8(d, w, h, localContrast);
    // étoiles remises (retrait des étoiles) avant les retouches de couleur :
    // le vert retiré et la saturation s'appliquent aussi à elles
    if (stars) recomposeStarsData(d, stars.T, n, stars.amount);
    if (removeGreen) removeGreen8(d, w, h);
    applyClahe(d, w, h, clahe);
    applySaturation(d, n, saturation);
    if (objSat) applyObjectSaturation(d, n, objSat.amount, objSat.threshold);
    canvas.getContext('2d').putImageData(idata, 0, 0);
    return P;
}

// Recomposition des étoiles (retrait des étoiles NPU), dans l'espace
// affiché : l'image d'origine (sans étoiles + couche d'étoiles linéaire) et
// l'image sans étoiles sont rendues avec les mêmes paramètres, ceux de
// l'étirement automatique de l'image d'origine (β × facteur « Étirement des
// étoiles ») ou, en étirement manuel, ceux de l'image affichée ; la couche « écran » qui fait passer de l'une à l'autre,
// T = 1 − (1 − origine) / (1 − sans étoiles), est fondue en mode écran sur
// le rendu de l'image sans étoiles par la page (nébuleuse étirée fort). À ×1
// et même étirement, on retrouve exactement l'image d'origine : étoiles de
// même taille, même couleur, même balance des blancs.
function starScreenLayer(starless, stars, w, h, target, factor, manual = null) {
    const n = w * h, orig = new Float32Array(starless);
    for (let i = 0; i < n; i++) {
        orig[4 * i] += stars[4 * i]; orig[4 * i + 1] += stars[4 * i + 1]; orig[4 * i + 2] += stars[4 * i + 2];
    }
    const R0 = new Uint8ClampedArray(4 * n), S0 = new Uint8ClampedArray(4 * n);
    if (manual) {
        // étirement manuel de la page : mêmes paramètres que l'image affichée
        // (calculés sur l'image sans étoiles, fond neutre compris), β × facteur
        const sl = new Float32Array(starless);
        if (manual.bgNeutral) { const off = neutralShift(sl, n); applyShift(sl, n, off); applyShift(orig, n, off); }
        const m = manual;
        const P = m.fixed ?? manualStretchParams(sl, n, m.low, m.high, m.beta * factor, m.awbGains, m.contrast,
                                                 m.gamma, m.discWhite, m.black);
        if (!P) return null;
        manualRender(orig, n, P, m.black, R0);
        manualRender(sl, n, P, m.black, S0);
    } else {
        const p0 = autoStretchParams(orig, w, h, {}, 1, target);
        if (!p0) return null;
        const p = { ...p0, beta: p0.beta * factor };
        autoStretchRender(orig, w, h, p, R0);
        autoStretchRender(starless, w, h, p, S0);
    }
    const T = new Uint8ClampedArray(3 * n);
    for (let i = 0; i < n; i++) {
        for (let c = 0; c < 3; c++) {
            const r = R0[4 * i + c], s = S0[4 * i + c];
            T[3 * i + c] = r > s ? 255 * (r - s) / (255 - s || 1) : 0;
        }
        // cœur écrêté à l'affichage : après la balance des blancs, les canaux
        // saturés n'atteignent pas tous le blanc (cœurs violacés, M81) -> même
        // valeur pour les trois, la plus forte
        if (Math.max(R0[4 * i], R0[4 * i + 1], R0[4 * i + 2]) >= 250) {
            const t = Math.max(T[3 * i], T[3 * i + 1], T[3 * i + 2]);
            T[3 * i] = T[3 * i + 1] = T[3 * i + 2] = t;
        }
    }
    return T;
}

function recomposeStarsData(d, T, n, amount) {
    const a = amount / 255;
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) {
        const t = Math.min(1, a * T[3 * i + c]);
        if (t > 0) d[4 * i + c] = 255 - (255 - d[4 * i + c]) * (1 - t);
    }
}

// Étirement automatique (auto_stretch.js) : arcsinh à couleurs préservées,
// noir, balance des blancs et force déduits de l'image ; state = lissage
// entre aperçus, key = identité du snapshot. Renvoie les paramètres utilisés.
// fx : finition légère (render_fx.js) — HDR, cœurs blancs, bruit de couleur ;
// la finition lourde passe par le worker (StreamingStacker._fxRender).
function autoStretchToCanvas(float32Data, w, h, canvas, state, key,
                             { target = null, localContrast = 0, removeGreen = false,
                               count = 1, clahe = 0, saturation = 1, objSat = null, fx = null,
                               params = null, stars = null } = {}) {
    const rgba = float32Data instanceof Float32Array ? float32Data : new Float32Array(float32Data);
    const p = params ?? autoStretchParams(rgba, w, h, state, key, target, { count });
    if (!p) return null;
    const idata = new ImageData(w, h);
    if (fx && (fx.hdr > 0 || fx.converge > 0 || fx.chroma > 0)) {
        const I = stretchLum(rgba, w, h, p);
        let { Ig, fI } = curveLum(I, w, h, p.beta);
        if (fx.hdr > 0) fI = hdrCompress(fI, w, h, fx.hdr);
        if (localContrast > 0) fI = localContrastLum(fI, w, h, localContrast);
        composeRender(rgba, w, h, p, Ig, fI, idata.data, { I, converge: fx.converge, chroma: fx.chroma });
    } else {
        autoStretchRender(rgba, w, h, p, idata.data, { localContrast });
    }
    finishCanvas(idata, canvas, { removeGreen, clahe, saturation, objSat, stars });
    return p;
}

// Retouches 8 bits communes (étoiles remises, vert, CLAHE, saturations) puis affichage
function finishCanvas(idata, canvas, { removeGreen = false, clahe = 0, saturation = 1, objSat = null,
                                      stars = null } = {}) {
    const { width: w, height: h } = idata;
    // étoiles remises (retrait des étoiles) : après l'étirement, le contraste local et
    // les finitions, avant les retouches de couleur (vert, saturation) qui les concernent aussi
    if (stars) recomposeStarsData(idata.data, stars.T, w * h, stars.amount);
    if (removeGreen) removeGreen8(idata.data, w, h);
    applyClahe(idata.data, w, h, clahe);
    applySaturation(idata.data, w * h, saturation);
    if (objSat) applyObjectSaturation(idata.data, w * h, objSat.amount, objSat.threshold);
    canvas.width  = w;
    canvas.height = h;
    canvas.getContext('2d').putImageData(idata, 0, 0);
}

// Finition lourde (render_fx_worker.js) : un seul worker pour la page, gardé
// (moteur GPU et tampons réutilisés d'un rendu à l'autre)
let fxWorker = null, fxSeq = 0;
const fxWaiters = new Map();
function runFxWorker(I, w, h, o) {
    if (!fxWorker) {
        fxWorker = new Worker(new URL('./render_fx_worker.js', import.meta.url), { type: 'module' });
        fxWorker.onmessage = ({ data }) => {
            const cb = fxWaiters.get(data.id);
            fxWaiters.delete(data.id);
            cb?.(data);
        };
        fxWorker.onerror = (e) => {
            for (const cb of fxWaiters.values()) cb({ type: 'error', error: e.message || 'erreur du worker' });
            fxWaiters.clear();
            fxWorker?.terminate();
            fxWorker = null;
        };
    }
    const id = ++fxSeq;
    return new Promise((resolve, reject) => {
        fxWaiters.set(id, (d) => (d.type === 'done' ? resolve(d) : reject(new Error(d.error))));
        fxWorker.postMessage({ id, I, w, h, o }, [I.buffer]);
    });
}

// ---------------------------------------------------------------------------
// StreamingStacker
// ---------------------------------------------------------------------------

/**
 * Stacker live depuis /ws/raw.
 *
 * Events (addEventListener) :
 *   'frame'   → CustomEvent { detail: { frameIndex, score, accepted, stackedCount, droppedFrames } }
 *   'preview' → CustomEvent (après mise à jour canvas)
 *   'error'   → CustomEvent { detail: { message } }
 *
 * Usage :
 *   const s = new StreamingStacker({ mode: 'lucky', canvas, options: { qualityThreshold: 0.02 } });
 *   await s.start('ws://192.168.7.2/ws/raw');
 */
export class StreamingStacker extends EventTarget {

    constructor({ mode, canvas, options = {} }) {
        super();
        this._mode   = mode;
        this._canvas = canvas;

        this._qualityThreshold = options.qualityThreshold ?? 0.10;
        // Sélection (Lucky) : 'window' = X % meilleures d'une fenêtre glissante
        // de 50 images (historique) ; 'elite' = pool des N meilleures images de
        // toute la session, la pire remplacée (retirée exactement du stack).
        this._selection        = options.selection ?? 'window';
        this._poolSize         = Math.max(1, options.poolSize ?? 200);
        this._pool             = [];
        this._poolReplaced     = 0;
        this._alignMode        = options.alignMode ?? (mode === 'lucky' ? 'on' : 'on');
        // Rayon de recherche des points d'alignement autour de la position
        // prédite par le recentrage (barycentre du disque) : il ne couvre plus
        // la dérive du suivi, seulement la turbulence et l'erreur du barycentre.
        this._searchRadius     = options.searchRadius ?? 16;
        this._targetFps        = options.fps ?? null;
        this._initialRoi       = options.roi ?? null;
        this._initialBitDepth  = options.bitDepth ?? null;
        this._initialFormat    = options.format ?? 'raw';
        this._initialCompression = options.compression ?? null;
        // Présélection par netteté sur le Pi (fraction envoyée, 0 = aucune)
        this._preselect        = options.preselect ?? 0;
        this.lastMeta          = null;
        this._stretchLow       = options.stretchLow  ?? 0.001;
        this._stretchHigh      = options.stretchHigh ?? 0.999;
        this._stretchBeta      = options.stretchBeta ?? 0;
        this._previewEveryN    = options.previewEveryN ?? 1;
        // Buffer d'images avec contrôle de flux (voir WsFrameReceiver) ; 0 =
        // cadence fixe du serveur (comportement historique).
        this._flowCredits      = options.flowCredits ?? 0;
        // Aperçu au plus toutes les previewIntervalMs pendant l'empilement : la
        // relecture GPU + l'étirement bloquent le pipeline, un aperçu par image
        // acceptée donnait un traitement par à-coups. finish() force le dernier.
        this._previewIntervalMs = options.previewIntervalMs ?? 500;
        this._lastPreviewAt    = 0;
        // Prochain aperçu au plus tôt : intervalle compté depuis la FIN du
        // rendu et au moins 2× sa durée (l'aperçu bloque le pipeline ; en
        // 4K il prend plusieurs secondes et passait sinon après chaque image)
        this._nextPreviewAt    = 0;
        // Durées par étape (ms), résumées par timingSummary()
        this.timings = { analyze: [], align: [], stack: [], preview: [] };
        this._awbEnabled       = options.awb ?? false;
        // Post-traitement de l'aperçu (voir applyWavelets / applyClahe)
        this._wavelets         = options.wavelets ?? [0, 0, 0, 0];
        this._waveletDenoise   = options.waveletDenoise ?? 0;
        this._contrast         = options.contrast ?? 0;
        this._clahe            = options.clahe ?? 0;
        this._saturation       = options.saturation ?? 1;
        this._bgNeutral        = options.bgNeutral ?? false;
        // Étirement : 'manual' (percentiles + β, historique) | 'auto' (auto_stretch.js)
        this._stretchMode      = options.stretchMode ?? 'manual';
        this._stretchTarget    = options.stretchTarget ?? null;   // fond visé 0–1, null = automatique
        this._localContrast    = options.localContrast ?? 0;      // amplitude, 0 = désactivé (les deux modes)
        // Étirement manuel : gamma après étirement, point blanc pris sur le
        // disque de l'objet (voir stretchToCanvas)
        this._gamma            = options.gamma ?? 1;
        this._discWhite        = options.discWhite ?? false;
        // Niveau de noir du capteur (0–1) des images RAW reçues (métadonnée
        // black_level du Pi, échelle 16 bits) : retiré au rendu, pas dans le
        // stack (le FITS reste brut)
        this._blackLevel       = 0;
        // Niveau max et part de pixels saturés des 50 dernières images analysées
        this._exposureHist     = [];
        this._removeGreen      = options.removeGreen ?? false;    // les deux modes
        this._autoState        = {};
        this.lastAutoStretch   = null;   // derniers paramètres auto (affichage)
        // Finition de l'étirement auto (render_fx.js), 0 = désactivé
        this._fx               = { ...FX_DEFAULTS, ...(options.fx ?? {}) };
        this.lastFx            = null;   // { backend, ms } | { error } | null (pas de finition)
        // Mode alignMode 'stars' (ciel profond) : options de dso_stacker.js
        this._starAlign        = options.starAlign ?? {};
        // Ondelettes + CLAHE (CPU, ~0,1–0,3 s par aperçu) : par défaut
        // appliqués seulement une fois le stack terminé (setPostProcessing) —
        // pendant l'empilement, l'aperçu n'a que l'étirement et le contraste
        // (LUT, quasi gratuits). postLive : aussi pendant l'empilement.
        this._postLive         = options.postLive ?? false;
        this._postActive       = this._postLive;
        this._finished         = false;
        this._lastSnap         = null;   // dernier snapshot du stack, re-rendu sans le GPU
        this._renderPending    = false;
        // Débruitage NPU de l'empilement affiché (alignement étoiles, Bayer) :
        // correction RVB liée à un snapshot, ajoutée au rendu seulement
        this._npuOn            = false;   // au moins une opération NPU demandée
        this._npuOps           = { denoise: false, starless: false, gradient: false, coma: 0, clean: true, lucky: false, luckySharp: 0, luckyGen: 0 };
        // recadrage de l'aperçu avant toute la chaîne (stack_crop.js) : 'off' | 'auto' | 'manual'
        this._cropMode         = 'off';
        this._cropManual       = null;   // { x, y, w, h } en pixels de l'image entière
        this._cropAuto         = null;
        this._fullSnap         = null;   // dernier aperçu entier (avant recadrage)
        this._npuDn            = null;   // { src: snapshot, corr: RGBA float32, stars: RGBA float32 | null }
        // recomposition des étoiles sur l'image sans étoiles étirée : part
        // (0 = sans étoiles, 1 = toutes) et facteur de β de leur étirement
        // (1 = celui de l'image d'origine, < 1 = plus linéaire)
        this._starMix          = { amount: 1, stretch: 1 };
        this._npuBusy          = false;
        this.npuInfo           = null;   // { ms, sigma, transferMs } | { error }
        // Réseaux calculés dans le navigateur (Multicam Pi, sans NPU) : null =
        // routes /npu/* de la carte ; sinon { lucky: LuckyOnnx, stack: StackDnOnnx }
        // (nets_client.js : lucky_onnx.js, stackdn_onnx.js dans un worker), même contrat que les routes
        this._npuBackend       = null;

        // Workers (créés dans start())
        this._analyzeWorker = null;
        this._stackWorker   = null;
        this._receiver      = null;
        this._gpuOk         = false;

        // État stacking
        this._stackedCount = 0;
        this._totalExpMs   = 0;
        this._gainSum      = 0;
        this._frameIndex   = 0;
        this._initialized  = false;

        // Données de référence (première frame acceptée)
        this._refGrayData     = null;
        this._alignmentPoints = null;
        this._patchSize       = 0;
        // (_searchRadius : déjà fixé plus haut depuis options.searchRadius — le
        // remettre à 0 ici désactivait l'alignement tant que le curseur n'avait
        // pas été touché.)
        this._cropW           = 0;
        this._cropH           = 0;
        this._refBrightness   = 0;
        // Recentrage : barycentre du disque dans la référence, et dernier
        // décalage connu (image − référence), réutilisé quand le disque touche
        // le bord et que son barycentre n'est plus fiable
        this._refCenter       = null;
        this._lastOffset      = { dx: 0, dy: 0 };
        // Cible : 'disc' = planète entière dans le champ (recentrage sur le
        // barycentre du disque) ; 'surface' = Lune/Soleil en gros plan ou
        // disque partiel (zone éclairée au bord : décalage par corrélation de
        // phase avec la référence, calculé dans le worker d'analyse)
        this._target          = options.target === 'surface' ? 'surface' : 'disc';

        // Qualité adaptative (fenêtre glissante)
        this._sharpnessBuffer     = [];
        this._sharpnessBufferSize = 50;
        this._lastSharpness       = 0;

        this._paused  = false;
        this._stopped = false;
        this._reqId   = 0;
    }

    // -------------------------------------------------------------------------
    // API publique
    // -------------------------------------------------------------------------

    async start(wsUrl) {
        this._stopped = false;
        this._paused  = false;

        // Détection WebGPU : seulement un vrai GPU. L'adaptateur de secours
        // (SwiftShader, émulé sur le CPU) est bien plus lent que les workers
        // CPU : ~2,4 s d'alignement par image contre ~0,2 s (mesuré sur un
        // SER 640×480) — il donnait un traitement par à-coups.
        let gpuOk = false;
        let gpuName = 'aucun';
        if (typeof navigator !== 'undefined' && navigator.gpu) {
            try {
                const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
                const info = a?.info ?? {};
                gpuName = a ? (info.description || `${info.vendor} ${info.architecture}`.trim() || 'inconnu') : 'aucun';
                gpuOk = !!a && !info.isFallbackAdapter && info.architecture !== 'swiftshader';
            } catch { gpuOk = false; }
        }
        this._gpuOk   = gpuOk;
        this._gpuName = gpuName;

        // Analyse toujours en CPU (plein champ 1920×1080 — GPU analyze worker est square-only).
        // Accumulation en GPU si disponible (worker Eise supporte dimensions rectangulaires).
        const base = new URL('.', import.meta.url).href;
        const analyzeFile = 'cpu_analyze_worker.js';
        const stackFile   = gpuOk ? 'webgpu_stacking_worker.js' : 'cpu_stacking_worker.js';
        console.log(`[Stacker] GPU=${gpuOk} (${gpuName}) → ${analyzeFile} + ${stackFile}`);
        this._analyzeWorker = new Worker(`${base}${analyzeFile}`, { type: 'module' });
        this._stackWorker   = new Worker(`${base}${stackFile}`,   { type: 'module' });

        await Promise.all([
            this._workerInit(this._analyzeWorker, 'analyze'),
            this._workerInit(this._stackWorker,   'stack'),
        ]);

        // wsUrl peut aussi être une source déjà construite ayant l'interface de
        // WsFrameReceiver (ex. SerFileSource pour rejouer un fichier SER).
        this._receiver = typeof wsUrl === 'string' ? new WsFrameReceiver(wsUrl) : wsUrl;
        this._fileSource = typeof wsUrl !== 'string';   // rejeu de fichiers : la pause retient l'image
        if (typeof wsUrl === 'string') this._receiver.setFlowControl(this._flowCredits);
        this._receiver.onFrame = (pixels, meta) => this._onFrame(pixels, meta);
        this._receiver.setPreselect?.(this._preselect);   // sources fichier : sans objet
        await this._receiver.start(this._targetFps, this._initialRoi, this._initialBitDepth, this._initialFormat,
                                   this._initialCompression);
    }

    /**
     * Pause : plus aucune image empilée, le stack et tous les réglages
     * d'affichage restent actifs (re-rendu du dernier snapshot). Caméra : les
     * images reçues sont ignorées (leur crédit de flux est rendu) ; rejeu de
     * fichiers : l'image reçue est retenue et la source attend la reprise.
     */
    pause()  { this._paused = true; }
    get paused() { return this._paused; }

    /**
     * Reprise ; flush : nombre d'images à ignorer d'abord (pose, gain ou mode
     * changés pendant la pause : le capteur met quelques images à les
     * appliquer).
     */
    resume({ flush = 0 } = {}) {
        this._paused = false;
        if (flush > 0 && !this._fileSource) this.flush(flush);
        const held = this._held;
        this._held = null;
        if (held && !this._stopped) this._onFrame(...held);
    }

    stop() {
        this._stopped = true;
        this._receiver?.stop();
        this._analyzeWorker?.terminate();
        this._stackWorker?.terminate();
        this._receiver = this._analyzeWorker = this._stackWorker = null;
    }

    reset() {
        this._sensor          = null;
        this._stackedCount    = 0;
        this._totalExpMs      = 0;
        this._gainSum         = 0;
        this._frameIndex      = 0;
        this._initialized     = false;
        this._refGrayData     = null;
        this._alignmentPoints = null;
        this._cropW           = 0;
        this._cropH           = 0;
        this._refCenter       = null;
        this._lastOffset      = { dx: 0, dy: 0 };
        this._sharpnessBuffer = [];
        this._lastSharpness   = 0;
        this._exposureHist    = [];
        this._lastSnap        = null;
        this._fullSnap        = null;
        this._cropAuto        = null;
        this._deconv          = null;   // déconvolution liée à l'ancien stack
        this._npuDn           = null;
        this._autoState       = {};
        this.lastAutoStretch  = null;
        this._finished        = false;
        this._pool            = [];
        this._poolReplaced    = 0;
        this._postActive      = this._postLive;
        if (this._stackWorker) this._stackWorker.postMessage({ type: 'cleanup' });
        this._analyzeWorker?.postMessage({ type: 'set-shift-reference', gray: null });
        if (this._canvas) {
            const ctx = this._canvas.getContext('2d');
            ctx.clearRect(0, 0, this._canvas.width, this._canvas.height);
        }
    }

    setStretch(low, high, beta) {
        this._stretchLow  = low;
        this._stretchHigh = high;
        if (beta !== undefined) this._stretchBeta = beta;
        this._scheduleRender();
    }

    setStretchBeta(beta) { this._stretchBeta = beta; this._scheduleRender(); }

    setAWB(enabled) { this._awbEnabled = enabled; this._scheduleRender(); }

    /** amounts : gains par couche [fin, moyen, large, très large] (0 = neutre). */
    setWavelets(amounts, denoise = 0) {
        this._wavelets = amounts;
        this._waveletDenoise = denoise;
        this._scheduleRender();
    }

    setContrast(c) { this._contrast = c; this._scheduleRender(); }

    setClahe(strength) { this._clahe = strength; this._scheduleRender(); }
    /** Saturation des couleurs (1 = inchangée), appliquée à l'aperçu en direct. */
    setSaturation(sat) { this._saturation = sat; this._scheduleRender(); }
    /** Fond de ciel neutre à l'affichage (médianes R, G, B égalisées). */
    setBgNeutral(on) { this._bgNeutral = on; this._scheduleRender(); }
    /** 'manual' | 'auto' */
    setStretchMode(mode) { this._stretchMode = mode; this._scheduleRender(); }
    /** Fond visé en mode auto (0–1), null = automatique selon le bruit du stack. */
    setStretchTarget(t) { this._stretchTarget = t; this._scheduleRender(); }
    /** Contraste local grande échelle : amplitude (0,8 = réglage par défaut de la page), 0 = désactivé. */
    setLocalContrast(amount) { this._localContrast = amount; this._scheduleRender(); }
    setRemoveGreen(on) { this._removeGreen = on; this._scheduleRender(); }
    /**
     * Finition de l'étirement auto (render_fx.js) : { hdr, converge, chroma,
     * denoise, detail, stars }, 0 = désactivé. Débruitage, détails et étoiles
     * sont calculés dans un worker (GPU si possible) : l'aperçu suit dès le
     * résultat reçu.
     */
    setRenderFx(fx) { this._fx = { ...FX_DEFAULTS, ...fx }; this._scheduleRender(); }
    /** Saturation sélective de l'objet : { amount (0 = désactivée), threshold (0–1) }. */
    setObjectSaturation(o) { this._objSat = o; this._scheduleRender(); }

    /**
     * Déconvolution du stack affiché (bouton) : calcul dans un worker
     * (deconv_worker.js), résultat lié à ce snapshot — un nouvel aperçu le
     * rend obsolète (deconvState 'stale') et l'affichage revient au stack brut.
     * @param {object} params { iterations, psfScale }
     * @param {function} [onProgress] (fait, total)
     */
    async deconvolve(params, onProgress) {
        const snap = this._lastSnap;
        if (!snap) throw new Error('Aucun stack à déconvoluer');
        this.cancelDeconvolve();
        const wk = new Worker(new URL('./deconv_worker.js', import.meta.url), { type: 'module' });
        this._deconvWorker = wk;
        try {
            const result = await new Promise((resolve, reject) => {
                this._deconvReject = reject;
                wk.onmessage = ({ data }) => {
                    if (data.type === 'progress') onProgress?.(data.done, data.total);
                    else if (data.type === 'done') resolve(data.result);
                    else reject(new Error(data.error));
                };
                wk.onerror = (e) => reject(new Error(e.message || 'erreur du worker'));
                wk.postMessage({ rgba: new Float32Array(snap.data), w: snap.width, h: snap.height, params });
            });
            result.masks = new Map();
            this._deconv = { d: result, src: snap };
            this._scheduleRender();
            return result;
        } finally {
            wk.terminate();
            if (this._deconvWorker === wk) { this._deconvWorker = null; this._deconvReject = null; }
        }
    }

    cancelDeconvolve() {
        this._deconvWorker?.terminate();
        this._deconvWorker = null;
        this._deconvReject?.(new Error('annulée'));
        this._deconvReject = null;
    }

    /**
     * Débruitage de l'empilement affiché par le NPU de la carte (route
     * /npu/stackdn, minicam/stackdn.py) : le dernier snapshot est envoyé
     * sous forme de mosaïque, la correction revient et s'ajoute au rendu ;
     * chaque nouvel aperçu est redébruité (un envoi à la fois, le plus
     * récent d'abord). Le FITS reste brut. Événement 'npu' à chaque
     * changement d'état (npuState, npuInfo).
     */
    setNpuDenoise(on) { this._setNpu({ denoise: !!on }); }

    /**
     * Réseaux calculés dans le navigateur au lieu du NPU de la carte :
     * { lucky?: LuckyOnnx, stack?: StackDnOnnx } ou null (routes /npu/*).
     */
    setNpuBackend(b) {
        if (b === this._npuBackend) return;
        this._npuBackend = b;
        this._npuDn = null;
        this.npuInfo = null;
        this._setNpu({});
    }

    /** Débruitage de l'empilement RVB du Lucky Stack (NPU, minicam/luckydn.py), avant l'accentuation. */
    setNpuLucky(on) { this._setNpu({ lucky: !!on }); }

    /** Netteté apprise du Lucky Stack (luckysharp.nb, sur l'image débruitée), dose 0–1,5 ;
     *  recalcul seulement quand elle passe de 0 à > 0 (couche gardée, dosée au rendu). */
    setNpuLuckySharp(v) {
        const a = Math.max(0, Math.min(1.5, +v || 0));
        if ((a > 0) === (this._npuOps.luckySharp > 0)) {
            this._npuOps.luckySharp = a;
            this._luckyCompose(this._npuDn);
            this._scheduleRender();
            return;
        }
        this._setNpu({ luckySharp: a });
    }

    /** Détails inventés du Lucky Stack (luckysharp_gen.nb, génératif), dose 0–1,5 ; comme la netteté. */
    setNpuLuckyGen(v) {
        const a = Math.max(0, Math.min(1.5, +v || 0));
        if ((a > 0) === (this._npuOps.luckyGen > 0)) {
            this._npuOps.luckyGen = a;
            this._luckyCompose(this._npuDn);
            this._scheduleRender();
            return;
        }
        this._setNpu({ luckyGen: a });
    }

    // correction affichée du Lucky Stack = débruitage (si demandé) + doses × couches de netteté
    _luckyCompose(d) {
        if (!d?.luckyDn) return;
        const o = this._npuOps, a = o.luckySharp, g = o.luckyGen ?? 0, c = d.corr, dn = d.luckyDn;
        const sh = d.luckyLayers?.sharp, gn = d.luckyLayers?.gen;
        for (let i = 0; i < c.length; i++) c[i] = (o.lucky ? dn[i] : 0) + (sh ? a * sh[i] : 0) + (gn ? g * gn[i] : 0);
    }

    /** Aperçu que la carte peut traiter : mosaïque (Live Stack) ou RVB (Lucky Stack). */
    _npuCan(snap) {
        return !!(snap?.mosaic || ((this._npuOps.lucky || this._npuOps.luckySharp > 0 || this._npuOps.luckyGen > 0) && snap?.data && snap.data.length === 4 * snap.width * snap.height));
    }

    /** Retrait des étoiles de l'empilement affiché (NPU, minicam/starless.py), même mécanisme. */
    setNpuStarless(on) { this._setNpu({ starless: !!on }); }

    /** Retrait du gradient de l'empilement affiché (CPU de la carte, minicam/gradient.py), même mécanisme. */
    setNpuGradient(on) { this._setNpu({ gradient: !!on }); }

    /** Correction de la coma sur la couche d'étoiles (minicam/coma.py), force 0–1 ; seulement avec le retrait des étoiles. */
    /** Nettoyage des résidus d'étoiles de l'image sans étoiles (minicam/residue.py) ; avec le retrait des étoiles. */
    setNpuClean(on) { this._setNpu({ clean: !!on }); }

    setNpuComa(v) { this._setNpu({ coma: Math.max(0, Math.min(1, +v || 0)) }); }

    /** Recomposition des étoiles : { amount 0–1,5, stretch = facteur de β } (sans recalcul NPU). */
    setStarMix(o) { Object.assign(this._starMix, o); this._scheduleRender(); }

    // Correction de la carte applicable à l'aperçu courant : la sienne, ou en
    // attendant la précédente (même stack, même taille ; il change peu d'un
    // aperçu à l'autre) : les étoiles ne reviennent plus le temps du calcul
    get _npuApplied() {
        const d = this._npuDn, snap = this._lastSnap;
        return this._npuOn && d && snap && d.key === this._npuKey
            && d.src.width === snap.width && d.src.height === snap.height ? d : null;
    }

    /** L'aperçu affiché est l'image sans étoiles de la carte (couche d'étoiles disponible). */
    get _starlessShown() {
        return !!(this._npuOps.starless && this._npuApplied?.stars);
    }

    /**
     * Image linéaire pour la carte de forme des étoiles : avec le retrait des
     * étoiles, l'image recomposée (sans étoiles + couche d'étoiles corrigée de
     * la coma) ; sinon le dernier aperçu. Même objet tant qu'elle ne change pas.
     */
    get shapeSource() {
        const snap = this._lastSnap;
        if (!snap || !this._starlessShown) return snap ?? null;
        const d = this._npuApplied;
        if (d.shapeSrc?.snap !== snap) {
            const data = new Float32Array(snap.data), c = d.corr, st = d.stars;
            for (let i = 0; i < data.length; i++) data[i] += c[i] + st[i];
            d.shapeSrc = { snap, data, width: snap.width, height: snap.height };
        }
        return d.shapeSrc;
    }

    // Finitions effectives : « Réduction des étoiles » neutralisée avec le retrait
    // des étoiles (elle travaillerait sur une image sans étoiles et entamerait la
    // nébuleuse ; « Étoiles remises » joue ce rôle)
    get _fxEff() {
        return this._npuOn && this._npuOps.starless && this._fx.stars > 0 ? { ...this._fx, stars: 0 } : this._fx;
    }

    // Couche « écran » des étoiles (8 bits RVB) à fondre dans le rendu
    // courant, ou null ; calculée une fois par aperçu et réglage d'étirement.
    // Déconvolution affichée : appliquée à la couche d'étoiles (part de
    // l'écart déconvolué proportionnelle à la part des étoiles dans le pixel).
    get _starLayer() {
        const d = this._npuApplied, snap = this._lastSnap;
        if (!this._starlessShown || this._starMix.amount <= 0) return null;
        const target = this._stretchTarget ?? this.lastAutoStretch?.target ?? 0.15;
        const dc = this._deconvOpts, dcOn = !!(dc?.enabled && this._deconv?.src === snap);
        const manual = this._stretchMode === 'manual' ? {
            low: this._stretchLow, high: this._stretchHigh, beta: this._stretchBeta, contrast: this._contrast,
            gamma: this._gamma, discWhite: this._discWhite, black: this._blackLevel, bgNeutral: this._bgNeutral,
            awbGains: this._awbEnabled ? computeAWBGains(snap.data, snap.width, snap.height, this._blackLevel) : null,
            fixed: this._fixed?.manual ?? null,
        } : null;
        const key = `${this._starMix.stretch}|${target.toFixed(3)}|`
            + (dcOn ? `${dc.antiRing}|${dc.noiseK}|${dc.starFrac}` : '-')
            + (manual ? `|m${JSON.stringify({ ...manual, fixed: !!manual.fixed })}` : '');
        if (d.T === undefined || d.Tkey !== key || d.Tsnap !== snap) {
            const { width: w, height: h } = snap, n = w * h;
            const sl = new Float32Array(snap.data), c = d.corr;
            for (let i = 0; i < sl.length; i++) sl[i] += c[i];
            let st = d.stars;
            if (dcOn) {
                const dec = applyDeconv(snap.data, w, h, this._deconv.d, dc), o = snap.data;
                st = new Float32Array(d.stars);
                const bg = this._deconv.d.bgc ?? [0, 0, 0], bgm = (bg[0] + bg[1] + bg[2]) / 3;
                const k3 = 3 * (this._deconv.d.sigma ?? 0);       // au-dessus du bruit seulement
                for (let i = 0; i < n; i++) {
                    const j = 4 * i;
                    const ls = (d.stars[j] + d.stars[j + 1] + d.stars[j + 2]) / 3;
                    const lo = (o[j] + o[j + 1] + o[j + 2]) / 3 - bgm;
                    const f = lo > k3 && ls > k3 ? Math.min(1, ls / lo) : 0;
                    if (f > 0) for (let ch = 0; ch < 3; ch++) st[j + ch] += f * (dec[j + ch] - o[j + ch]);
                }
            }
            d.T = starScreenLayer(sl, st, w, h, target, this._starMix.stretch, manual);
            d.Tkey = key;
            d.Tsnap = snap;
        }
        return d.T;
    }

    get _npuKey() { const o = this._npuOps; return `${+o.denoise}${+o.starless}${+o.gradient}${+o.lucky}${+(o.luckySharp > 0)}${+(o.luckyGen > 0)}|${o.starless ? `${o.coma ?? 0}${+o.clean}` : 0}`; }

    _setNpu(ops) {
        Object.assign(this._npuOps, ops);
        this._npuOn = this._npuOps.denoise || this._npuOps.starless || this._npuOps.gradient || this._npuOps.lucky
            || this._npuOps.luckySharp > 0 || this._npuOps.luckyGen > 0;
        if (this._npuDn && this._npuDn.key !== this._npuKey) this._npuDn = null;   // autres opérations : à refaire
        if (this._npuOn && this._npuCan(this._lastSnap)) this._runNpu(this._lastSnap);
        else if (this._npuOn && this._stackWorker && this._initialized) this._updatePreview();   // snapshot avec mosaïque
        this._scheduleRender();
        this.dispatchEvent(new CustomEvent('npu'));
    }

    /** 'off' | 'unavailable' (pas de mosaïque : RGB, mono) | 'busy' | 'ready' | 'stale' | 'error'. */
    get npuState() {
        if (!this._npuOn) return 'off';
        if (this.npuInfo?.error) return 'error';
        if (this._lastSnap?.npuAsked && !this._npuCan(this._lastSnap)) return 'unavailable';
        if (this._npuBusy) return 'busy';
        return this._npuDn && this._npuDn.src === this._lastSnap && this._npuDn.key === this._npuKey ? 'ready' : 'stale';
    }

    async _runNpu(snap) {
        if (this._npuBusy) return;            // repris à la fin de l'envoi en cours
        this._npuBusy = true;
        this.dispatchEvent(new CustomEvent('npu'));
        try {
            if (!snap.mosaic) await this._runNpuLucky(snap);
            else {
                const { width: w, height: h, mosaic, noise, bayer } = snap;
                const sigma = noise?.length === 4 && noise.every((v) => v > 0)
                    ? `&sigma=${noise.map((v) => v.toPrecision(6)).join(',')}` : '';
                const t0 = performance.now();
                const key = this._npuKey;
                const be = this._npuBackend?.stack;
                if (be) {
                    // calcul dans le navigateur (stackdn_onnx.js), même contrat que la route
                    const o = this._npuOps;
                    const r = await be.process(mosaic, w, h, bayer, noise,
                                               { denoise: o.denoise, starless: o.starless, clean: o.starless && o.clean,
                                                 gradient: o.gradient, coma: o.starless ? o.coma ?? 0 : 0 });
                    // corrections en RVBA (worker, nets_client.js) ou en mosaïque (StackDnOnnx direct)
                    this._npuDn = { src: snap, key, corr: r.corr ?? mosaicCorrection(r.delta, w, h, bayer),
                                    stars: r.corr ? r.starsRgba : r.stars ? mosaicCorrection(r.stars, w, h, bayer) : null };
                    this.npuInfo = { ...r.info, totalMs: Math.round(performance.now() - t0) };
                    if (this._lastSnap === snap) this._scheduleRender();
                } else {
                    const ops = `&denoise=${+this._npuOps.denoise}&starless=${+this._npuOps.starless}`
                        + `&gradient=${+this._npuOps.gradient}`
                        + (this._npuOps.starless && this._npuOps.coma > 0 ? `&coma=${this._npuOps.coma.toFixed(2)}` : '')
                        + (this._npuOps.starless && this._npuOps.clean ? '&clean=1' : '');
                    const r = await fetch(`/npu/stackdn?w=${w}&h=${h}&bayer=${bayer}${sigma}${ops}`, {
                        method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: mosaic });
                    if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
                    const buf = await r.arrayBuffer();
                    const delta = new Float32Array(buf, 0, w * h);
                    const info = JSON.parse(r.headers.get('X-Stackdn-Info') ?? '{}');
                    // couche d'étoiles (retrait des étoiles) : recomposition au rendu
                    const stars = r.headers.get('X-Stackdn-Layers') === 'stars' && buf.byteLength >= 8 * w * h
                        ? mosaicCorrection(new Float32Array(buf, 4 * w * h, w * h), w, h, bayer) : null;
                    this._npuDn = { src: snap, key, corr: mosaicCorrection(delta, w, h, bayer), stars };
                    this.npuInfo = { ...info, totalMs: Math.round(performance.now() - t0) };
                    if (this._lastSnap === snap) this._scheduleRender();
                }
            }
        } catch (e) {
            this.npuInfo = { error: e.message };
            console.warn('[Stacker] débruitage NPU :', e.message);
        } finally {
            this._npuBusy = false;
            this.dispatchEvent(new CustomEvent('npu'));
        }
        // un aperçu plus récent est arrivé pendant l'envoi
        const last = this._lastSnap;
        if (this._npuOn && !this.npuInfo?.error && this._npuCan(last)
            && (last !== snap || this._npuDn?.key !== this._npuKey)) this._runNpu(last);
    }

    /**
     * Recadrage de l'aperçu, appliqué avant toute la chaîne (gradient,
     * étoiles, débruitage, déconvolution, rendu, FITS) : mode 'off', 'auto'
     * (plus grand rectangle bien couvert, suivi d'un aperçu à l'autre) ou
     * 'manual' (rect en pixels de l'image entière). Événement 'crop'.
     */
    setCrop({ mode, rect } = {}) {
        if (mode) this._cropMode = mode;
        if (rect !== undefined) this._cropManual = rect;
        if (this._fullSnap) {
            this._setSnapFromFull(this._fullSnap);
            this._scheduleRender();
            if (this._npuOn && this._npuCan(this._lastSnap)) this._runNpu(this._lastSnap);
        }
        this.dispatchEvent(new CustomEvent('crop'));
    }

    /** { mode, rect (null = image entière), fullWidth, fullHeight } ou null sans aperçu. */
    get cropInfo() {
        const f = this._fullSnap;
        return f ? { mode: this._cropMode, rect: this._lastSnap?.crop ?? null, fullWidth: f.width, fullHeight: f.height,
                     reason: this._cropMode === 'auto' ? this._cropAuto?.reason ?? null : null } : null;
    }

    _cropRect(full) {
        const { width: W, height: H } = full;
        if (this._cropMode === 'manual') return clampRect(this._cropManual, W, H);
        if (this._cropMode !== 'auto' || full.data.length !== 4 * W * H) return null;
        // rectangle précédent gardé tant qu'il reste bien couvert et que le
        // nouveau n'est pas nettement plus grand : la correction de la carte
        // reste applicable d'un aperçu à l'autre (même taille, même cadre)
        const auto = autoCropRect(full.data, W, H);
        let r = auto.rect;
        const a = this._cropAuto;
        if (r && a?.r && a.W === W && a.H === H && rectStillCovered(full.data, W, H, a.r)
            && r.w * r.h < 1.1 * a.r.w * a.r.h) r = a.r;
        this._cropAuto = { W, H, r, reason: auto.reason };
        return r;
    }

    _setSnapFromFull(full) {
        this._fullSnap = full;
        const r = this._cropRect(full);
        const prev = this._lastSnap?.crop ?? null;
        const same = prev === r || (prev && r && prev.x === r.x && prev.y === r.y && prev.w === r.w && prev.h === r.h);
        if (!same) this._npuDn = null;          // autre cadre : correction de la carte à refaire
        this._lastSnap = r ? cropSnap(full, r) : full;
    }

    // Lucky Stack : l'empilement RVB part en float32 h×w×3, la correction
    // revient au même format (alpha 0 : rien à corriger)
    async _runNpuLucky(snap) {
        const { width: w, height: h, data } = snap, n = w * h;
        const rgb = new Float32Array(3 * n);
        for (let i = 0; i < n; i++) { rgb[3 * i] = data[4 * i]; rgb[3 * i + 1] = data[4 * i + 1]; rgb[3 * i + 2] = data[4 * i + 2]; }
        const t0 = performance.now(), key = this._npuKey;
        const be = this._npuBackend?.lucky;
        if (be) {
            // calcul dans le navigateur (lucky_onnx.js), même contrat que la route
            const want = [['sharp', this._npuOps.luckySharp], ['gen', this._npuOps.luckyGen]].filter(([, a]) => a > 0).map(([k]) => k);
            const res = await be.process(rgb, w, h, want);
            const rgba = (d) => {
                const o = new Float32Array(4 * n);
                for (let i = 0; i < n; i++) { o[4 * i] = d[3 * i]; o[4 * i + 1] = d[3 * i + 1]; o[4 * i + 2] = d[3 * i + 2]; }
                return o;
            };
            const luckyLayers = {};
            for (const [k, d] of Object.entries(res.layers)) luckyLayers[k] = rgba(d);
            this._npuDn = { src: snap, key, corr: new Float32Array(4 * n), stars: null, luckyDn: rgba(res.delta), luckyLayers };
            this._luckyCompose(this._npuDn);
            this.npuInfo = { lucky: res.info, totalMs: Math.round(performance.now() - t0) };
            if (this._lastSnap === snap) this._scheduleRender();
            return;
        }
        const r = await fetch(`/npu/luckydn?w=${w}&h=${h}&sharp=${+(this._npuOps.luckySharp > 0)}`
            + `&gen=${+(this._npuOps.luckyGen > 0)}`, {
            method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: rgb });
        if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
        const buf = await r.arrayBuffer();
        const rgba = (off) => {
            const d = new Float32Array(buf, off, 3 * n), o = new Float32Array(4 * n);
            for (let i = 0; i < n; i++) { o[4 * i] = d[3 * i]; o[4 * i + 1] = d[3 * i + 1]; o[4 * i + 2] = d[3 * i + 2]; }
            return o;
        };
        // couches de netteté à la suite du débruitage, dans l'ordre de l'en-tête
        const names = (r.headers.get('X-Luckydn-Layers') ?? '').split(',').filter(Boolean), luckyLayers = {};
        names.forEach((k, j) => { if (buf.byteLength >= 12 * n * (j + 2)) luckyLayers[k] = rgba(12 * n * (j + 1)); });
        this._npuDn = { src: snap, key, corr: new Float32Array(4 * n), stars: null, luckyDn: rgba(0), luckyLayers };
        this._luckyCompose(this._npuDn);
        this.npuInfo = { lucky: JSON.parse(r.headers.get('X-Luckydn-Info') ?? '{}'), totalMs: Math.round(performance.now() - t0) };
        if (this._lastSnap === snap) this._scheduleRender();
    }

    /** Affichage de la déconvolution : { enabled, antiRing, noiseK, starFrac } (sans recalcul). */
    setDeconvDisplay(o) { this._deconvOpts = o; this._scheduleRender(); }

    /** 'none' | 'ready' (s'applique au stack affiché) | 'stale' (stack changé depuis). */
    get deconvState() {
        if (!this._deconv) return 'none';
        return this._deconv.src === this._lastSnap ? 'ready' : 'stale';
    }
    /** Gamma après étirement (> 1 assombrit les tons moyens), étirement manuel. */
    setGamma(g) { this._gamma = g; this._scheduleRender(); }
    /** Point blanc calculé sur le disque de l'objet plutôt que sur toute l'image. */
    setDiscWhite(on) { this._discWhite = on; this._scheduleRender(); }

    /**
     * Saturation des 50 dernières images analysées (acceptées ou non) :
     * { peak, clipped, format } — peak = niveau max (0–1, canal le plus haut),
     * clipped = plus grande part de pixels du disque à ≥ 98 % ; null avant la
     * première image. En RAW c'est le capteur ; en JPEG/PNG, la sortie de l'ISP.
     */
    get exposureStats() {
        const hst = this._exposureHist;
        if (!hst.length) return null;
        let peak = 0, clipped = 0;
        for (const e of hst) { if (e.peak > peak) peak = e.peak; if (e.clipped > clipped) clipped = e.clipped; }
        return { peak, clipped, format: this._exposureFormat };
    }

    /** Active/désactive ondelettes + CLAHE (à la fin du stack). */
    setPostProcessing(active) { this._postActive = active; this._scheduleRender(); }

    /** Ondelettes + CLAHE aussi pendant l'empilement (sinon seulement à la fin). */
    setPostLive(on) {
        this._postLive = on;
        this.setPostProcessing(on || this._finished);
    }

    /**
     * Fin du stack (SER terminé, bouton Arrêter) : relit le stack complet
     * (l'aperçu est limité dans le temps pendant l'empilement, les dernières
     * images n'y sont peut-être pas) puis active ondelettes + CLAHE. À appeler
     * avant stop(), tant que le worker d'empilement existe.
     */
    async finish() {
        await this._inflight;   // image en cours (ses erreurs sont déjà signalées)
        if (this._stackWorker && this._initialized) await this._updatePreview();
        this._finished = true;
        this.setPostProcessing(true);
        console.log('[Stacker] ' + this.timingSummary());
    }

    timingSummary() {
        const f = (a) => a.length
            ? `${(a.reduce((x, y) => x + y, 0) / a.length).toFixed(0)}/${Math.max(...a).toFixed(0)} ms ×${a.length}`
            : '—';
        const t = this.timings;
        return `moy/max — analyse ${f(t.analyze)}, alignement ${f(t.align)}, `
             + `empilement ${f(t.stack)}, aperçu ${f(t.preview)} (GPU=${this._gpuOk}, ${this._gpuName})`;
    }
    get postProcessing() { return this._postActive; }

    setAlignMode(mode) {
        if (this._alignMode === mode) return;
        this._alignMode = mode;
        if (this._initialized) this.reset();
    }

    /** 'disc' (planète entière) | 'surface' (Lune, Soleil, disque partiel) — sans reset. */
    setTarget(t) {
        this._target = t === 'surface' ? 'surface' : 'disc';
        this._lastOffset = { dx: 0, dy: 0 };
    }

    setSearchRadius(r) {
        this._searchRadius = r;
        if (this._initialized) this.reset();
    }

    get currentThreshold() {
        if (this._sharpnessBuffer.length < 5) return 0;
        const sorted = [...this._sharpnessBuffer].sort((a, b) => a - b);
        const idx    = Math.max(0, Math.floor((1 - this._qualityThreshold) * sorted.length) - 1);
        return sorted[idx];
    }

    get lastSharpness() { return this._lastSharpness; }

    /** Change le débit de frames envoyées par le serveur (1–15 fps). */
    setRate(fps) { this._receiver?.setRate(fps); }

    /**
     * Change le ROI centré envoyé par le serveur.
     * @param {number|null} w  Largeur souhaitée (null = plein champ)
     * @param {number|null} h  Hauteur souhaitée
     */
    setRoi(w, h) {
        this._initialRoi = (w && h) ? [w, h] : null;
        this._receiver?.setRoi(w, h);
        this.flush(3);
        if (this._initialized) this.reset();
    }

    flush(n = 3) { this._receiver?.flush(n); }

    /** Présélection sur le Pi : fraction des images envoyées (0 = toutes). */
    setPreselect(keep) {
        this._preselect = keep;
        this._receiver?.setPreselect?.(keep);
    }

    /** Compression du RAW : 'none' ou 'zstd' (sans perte). */
    setCompression(codec) {
        this._initialCompression = codec;
        this._receiver?.setCompression?.(codec);
    }

    /** Change le format de flux : 'raw' (Bayer), 'jpeg' ou 'png' (ISP). */
    setFormat(format) {
        this._initialFormat = format;
        this._receiver?.setFormat(format);
        this.flush(3);
        if (this._initialized) this.reset();
    }

    get stackedCount() { return this._stackedCount; }

    /**
     * Retourne le résultat courant du stack (snapshot GPU).
     * Résout avec { float32Data, width, height, stackedCount, totalExpMs, gainMean, sensor }
     * (sensor : capteur des images empilées, null s'il est inconnu).
     */
    getStackResult() {
        // Stack arrêté (workers terminés) : dernier snapshot gardé pour l'aperçu.
        if (!this._stackWorker && this._lastSnap)
            return Promise.resolve({
                float32Data:  this._lastSnap.data,
                width:        this._lastSnap.width,
                height:       this._lastSnap.height,
                stackedCount: this._stackedCount,
                totalExpMs:   this._totalExpMs,
                gainMean:     this._stackedCount > 0 ? this._gainSum / this._stackedCount : 0,
                sensor:       this._sensor ?? null,
            });
        if (!this._stackWorker || !this._initialized)
            return Promise.reject(new Error('Stacking not initialized'));

        return new Promise((resolve, reject) => {
            const handler = ({ data }) => {
                if (!data) return;
                if (data.type === 'stack-snapshot-complete') {
                    this._stackWorker.removeEventListener('message', handler);
                    const r = this._lastSnap?.crop;
                    const full = data.float32Buffer ? new Float32Array(data.float32Buffer) : null;
                    const crop = full && r && r.x + r.w <= data.width && r.y + r.h <= data.height;
                    resolve({
                        float32Data:  crop ? cropPlane(full, data.width, r, 4) : full,
                        width:        crop ? r.w : data.width,
                        height:       crop ? r.h : data.height,
                        stackedCount: this._stackedCount,
                        totalExpMs:   this._totalExpMs,
                        gainMean:     this._stackedCount > 0 ? this._gainSum / this._stackedCount : 0,
                        sensor:       this._sensor ?? null,
                    });
                } else if (data.type === 'snapshot-error') {
                    this._stackWorker.removeEventListener('message', handler);
                    reject(new Error(data.error));
                }
            };
            this._stackWorker.addEventListener('message', handler);
            this._stackWorker.postMessage({ type: 'get-stack-snapshot' });
        });
    }

    // -------------------------------------------------------------------------
    // Pipeline
    // -------------------------------------------------------------------------

    _onFrame(pixels, meta) {
        if (this._stopped) return;
        if (this._paused) {
            // source fichier : garder l'image, la source attend (setProcessing)
            if (this._fileSource && !this._held) {
                this._held = [pixels, meta];
                this._receiver.setProcessing(true);
            }
            return;
        }
        this._receiver.setProcessing(true);
        // gardée : finish() attend l'image en cours avant la relecture finale
        this._inflight = this._processFrame(pixels, meta)
            .catch((err) => {
                this.dispatchEvent(new CustomEvent('error', { detail: { message: err.message } }));
            })
            .finally(() => {
                if (this._receiver) this._receiver.setProcessing(false);
            });
    }

    async _processFrame(pixels, meta) {
        const { width: srcW, height: srcH, gain, exposure_ms, bayer, bit_depth: bitDepth = 16,
                format = 'raw' } = meta;
        this.lastMeta = meta;   // compteurs de présélection du Pi, entre autres
        if (meta.sensor) this._sensor = meta.sensor;   // INSTRUME du FITS empilé
        const cropSize     = srcW;
        const bayerPattern = BAYER_INT[bayer] ?? 0;
        const frameIdx     = this._frameIndex++;

        // Ciel profond : pixels bruts Bayer directement au worker d'empilement
        // (pixels chauds, étoiles, drizzle Bayer — dso_stacker.js), sans
        // débayérisage ni score de netteté.
        if (this._alignMode === 'stars') {
            // Bayer brut (caméra, DNG, FITS CFA), ou plans 16 bits déjà débayérisés / mono (FITS)
            const layout = format === 'rgb16' ? 'rgb' : format === 'mono16' ? 'mono' : format === 'raw' ? 'bayer' : null;
            if (!layout) throw new Error(`alignement étoiles : format RAW, mono16 ou rgb16 requis (reçu ${format})`);
            let tStep = performance.now();
            const lap = (key) => { const t = performance.now(); this.timings[key].push(t - tStep); tStep = t; };
            if (this._initialized && (srcW !== this._cropW || srcH !== this._cropH || layout !== this._layout)) this.reset();
            this._layout = layout;
            const raw = (layout === 'bayer' && bitDepth === 8)
                ? Uint16Array.from(pixels, (v) => v << 8)
                : new Uint16Array(pixels.buffer.slice(pixels.byteOffset, pixels.byteOffset + pixels.byteLength));
            await this._processStarsFrame(raw, srcW, srcH, bayer, frameIdx, gain, exposure_ms, lap,
                                          meta.black_level ?? 0, layout);
            return;
        }

        // 1. Analyze — Bayer (debayer + score Laplacian) ou image déjà
        // débayerisée par l'ISP (JPEG/PNG, décodage navigateur + score).
        let analyzed;
        let tStep = performance.now();
        const lap = (key) => { const t = performance.now(); this.timings[key].push(t - tStep); tStep = t; };
        // Pool élite : copie de l'image d'origine, pour pouvoir la réanalyser
        // et la retirer du stack plus tard (même analyse → même contribution)
        const store = this._selection === 'elite' && this._mode !== 'live'
            ? { data: pixels.buffer.slice(pixels.byteOffset, pixels.byteOffset + pixels.byteLength),
                format, srcW, srcH, cropSize, bayerPattern, bitDepth }
            : null;
        if (format === 'jpeg' || format === 'png' || format === 'rgba') {
            const imgCopy = pixels.buffer.slice(pixels.byteOffset, pixels.byteOffset + pixels.byteLength);
            analyzed = await this._analyzeImage(new Uint8Array(imgCopy), format, cropSize, frameIdx,
                                                srcW, srcH);
        } else {
            const pixelCopy = pixels.buffer.slice(pixels.byteOffset, pixels.byteOffset + pixels.byteLength);
            const rawPixels = bitDepth === 8 ? new Uint8Array(pixelCopy) : new Uint16Array(pixelCopy);
            analyzed = await this._analyze(
                rawPixels, srcW, srcH, cropSize, bayerPattern, frameIdx, bitDepth
            );
        }
        if (!analyzed) return;
        lap('analyze');

        const { sharpness, center, float32Buffer, packedGrayBuffer,
                width: _fw, height: _fh } = analyzed;
        if (analyzed.peak !== undefined) {
            this._exposureHist.push({ peak: analyzed.peak, clipped: analyzed.clipped ?? 0 });
            if (this._exposureHist.length > 50) this._exposureHist.shift();
            this._exposureFormat = format;
        }
        this._blackLevel = format === 'raw' ? (meta.black_level ?? 0) / 65535 : 0;
        const frameW = _fw ?? cropSize;
        const frameH = _fh ?? cropSize;

        // Détection changement de dimensions (ROI modifié en cours de session)
        if (this._initialized && (frameW !== this._cropW || frameH !== this._cropH)) {
            console.log(`[Stacker] dimensions ${this._cropW}×${this._cropH} → ${frameW}×${frameH} — reset`);
            this.reset();
        }

        // 2. Qualité adaptative — fenêtre glissante 50 frames, seuil = percentile (1 - threshold)
        this._lastSharpness = sharpness ?? 0;
        this._sharpnessBuffer.push(this._lastSharpness);
        if (this._sharpnessBuffer.length > this._sharpnessBufferSize)
            this._sharpnessBuffer.shift();

        let accepted = this._mode === 'live';
        const elite = !!store;
        if (elite) {
            // pool pas plein : tout entre ; plein : seulement mieux que la pire
            const pool = this._pool;
            accepted = pool.length < this._poolSize
                || this._lastSharpness > pool.reduce((m, e) => Math.min(m, e.score), Infinity);
        } else if (!accepted) {
            if (this._sharpnessBuffer.length < 5) {
                accepted = true;   // accepter les premières frames le temps de calibrer
            } else {
                const sorted = [...this._sharpnessBuffer].sort((a, b) => a - b);
                const idx    = Math.max(0, Math.floor((1 - this._qualityThreshold) * sorted.length) - 1);
                accepted     = this._lastSharpness >= sorted[idx];
            }
        }

        this.dispatchEvent(new CustomEvent('frame', { detail: {
            frameIndex:    frameIdx,
            score:         this._lastSharpness,
            accepted,
            stackedCount:  this._stackedCount,
            droppedFrames: this._receiver?.droppedFrames ?? 0,
        }}));

        if (!accepted) return;

        // 3. Première frame acceptée : initialiser le stacking
        if (!this._initialized) {
            this._cropW = frameW;
            this._cropH = frameH;
            await this._initStacking(float32Buffer, frameW, frameH, center);
            const zeroShifts = this._alignmentPoints.map(() => ({ dx: 0, dy: 0, quality: 1 }));
            const zero = { dx: 0, dy: 0 };
            await this._stackFrame(float32Buffer, zeroShifts, sharpness, 1.0, zero);
            if (elite) this._pool.push({ score: this._lastSharpness, store, shifts: zeroShifts, offset: zero,
                                         exposure_ms: exposure_ms ?? 0, gain: gain ?? 0 });
        } else {
            // 4. Alignement (optionnel) puis accumulation. Les points
            // d'alignement sont cherchés autour de la position prédite par le
            // barycentre du disque : une dérive du suivi plus grande que le
            // rayon de recherche reste rattrapée.
            let shifts, offset = { dx: 0, dy: 0 };
            if (this._alignMode !== 'none') {
                offset = this._target === 'surface'
                    ? this._surfaceOffset(await this._phaseShift(packedGrayBuffer, this._cropW, this._cropH))
                    : this._recenterOffset(center);
                shifts = await this._matchTemplates(packedGrayBuffer, this._cropW, this._cropH, offset);
            } else {
                shifts = this._alignmentPoints.map(() => ({ dx: 0, dy: 0, quality: 1 }));
            }
            lap('align');
            await this._stackFrame(float32Buffer, shifts, sharpness, 1.0, offset);
            lap('stack');
            if (elite) this._pool.push({ score: this._lastSharpness, store, shifts, offset,
                                         exposure_ms: exposure_ms ?? 0, gain: gain ?? 0 });
        }

        // 5. Compteurs
        this._stackedCount++;
        this._totalExpMs += exposure_ms ?? 0;
        this._gainSum    += gain ?? 0;
        if (elite && this._pool.length > this._poolSize) await this._removeWorstFromPool();

        // 6. Preview
        const now = performance.now();
        if (this._canvas && this._stackedCount % this._previewEveryN === 0
            && (this._stackedCount === 1 || now >= this._nextPreviewAt)) {
            this._lastPreviewAt = now;
            tStep = performance.now();
            await this._updatePreview();
            this._previewDone(now);
            lap('preview');
        }
    }

    // Pool élite : retire du stack l'image la moins nette — réanalysée depuis
    // sa copie d'origine puis recalée avec ses décalages et un poids −1, ce qui
    // annule exactement sa contribution (accumulation linéaire).
    async _removeWorstFromPool() {
        const pool = this._pool;
        let k = 0;
        for (let i = 1; i < pool.length; i++) if (pool[i].score < pool[k].score) k = i;
        const [e] = pool.splice(k, 1);
        const st = e.store, id = -(++this._reqId);
        const analyzed = (st.format === 'jpeg' || st.format === 'png' || st.format === 'rgba')
            ? await this._analyzeImage(new Uint8Array(st.data), st.format, st.cropSize, id, st.srcW, st.srcH)
            : await this._analyze(st.bitDepth === 8 ? new Uint8Array(st.data) : new Uint16Array(st.data),
                                  st.srcW, st.srcH, st.cropSize, st.bayerPattern, id, st.bitDepth);
        if (!analyzed?.float32Buffer) return;
        await this._stackFrame(analyzed.float32Buffer, e.shifts, e.score, -1, e.offset);
        this._stackedCount--;
        this._totalExpMs -= e.exposure_ms;
        this._gainSum    -= e.gain;
        this._poolReplaced++;
    }

    /** Pool élite : { size, capacity, minScore, replaced, bytes } (null en fenêtre glissante). */
    get eliteStats() {
        if (this._selection !== 'elite') return null;
        const pool = this._pool;
        return {
            size: pool.length, capacity: this._poolSize, replaced: this._poolReplaced,
            minScore: pool.length ? pool.reduce((m, e) => Math.min(m, e.score), Infinity) : 0,
            bytes: pool.reduce((a, e) => a + e.store.data.byteLength, 0),
        };
    }

    // Mode 'stars' : une image Bayer → pixels chauds, étoiles, appariement,
    // rejet éventuel, drizzle dans le worker ; compte rendu dans
    // lastStarReport et dans l'événement 'frame' (detail.stars).
    async _processStarsFrame(raw, w, h, bayer, frameIdx, gain, exposure_ms, lap, blackLevel = 0, layout = 'bayer') {
        if (!this._initialized) {
            this._cropW = w;
            this._cropH = h;
            await new Promise((resolve, reject) => {
                const handler = ({ data }) => {
                    if (data?.type === 'init-stacking-done') {
                        this._stackWorker.removeEventListener('message', handler); resolve();
                    } else if (data?.type === 'init-stacking-error') {
                        this._stackWorker.removeEventListener('message', handler); reject(new Error(data.error));
                    }
                };
                this._stackWorker.addEventListener('message', handler);
                this._stackWorker.postMessage({ type: 'init-stacking', width: w, height: h, bayer, layout,
                                                starAlign: this._starAlign });
            });
            this._initialized = true;
            this._rejectedCount = 0;
        }
        const report = await new Promise((resolve, reject) => {
            const requestId = ++this._reqId;
            const handler = ({ data }) => {
                if (!data || data.requestId !== requestId) return;
                if (data.type === 'stack-stars-done') {
                    this._stackWorker.removeEventListener('message', handler); resolve(data.report);
                } else if (data.type === 'stack-frame-error') {
                    this._stackWorker.removeEventListener('message', handler); reject(new Error(data.error));
                }
            };
            this._stackWorker.addEventListener('message', handler);
            // Noir capteur en ADU 16 bits, même échelle que les pixels
            this._stackWorker.postMessage({ type: 'stack-frame-stars', requestId, raw, black: blackLevel },
                                          [raw.buffer]);
        });
        lap('stack');
        this._lastStarReport = report;
        if (report.accepted) {
            this._stackedCount++;
            this._totalExpMs += exposure_ms ?? 0;
            this._gainSum    += gain ?? 0;
        } else {
            this._rejectedCount = (this._rejectedCount ?? 0) + 1;
            console.log(`[Stacker] image ${frameIdx} rejetée : ${report.reason}`);
        }
        this.dispatchEvent(new CustomEvent('frame', { detail: {
            frameIndex: frameIdx, accepted: report.accepted, stackedCount: this._stackedCount,
            droppedFrames: this._receiver?.droppedFrames ?? 0, stars: report,
        }}));
        const now = performance.now();
        if (report.accepted && this._canvas
            && (this._stackedCount === 1 || now >= this._nextPreviewAt)) {
            this._lastPreviewAt = now;
            await this._updatePreview();
            this._previewDone(now);
            lap('preview');
        }
    }

    _previewDone(startedAt) {
        const end = performance.now();
        this._nextPreviewAt = end + Math.max(this._previewIntervalMs, 2 * (end - startedAt));
    }

    get lastStarReport() { return this._lastStarReport ?? null; }
    /** Dernière image affichée { data: RGBA float, width, height } (carte de forme des étoiles). */
    get lastSnapshot() { return this._lastSnap ?? null; }

    /** Réglages du mode étoiles modifiables en cours d'empilement (tri qualité). */
    setStarOptions(o) {
        Object.assign(this._starAlign, o);
        this._stackWorker?.postMessage({ type: 'set-stars-options', options: o });
    }
    get rejectedCount()  { return this._rejectedCount ?? 0; }

    // -------------------------------------------------------------------------
    // Appels workers
    // -------------------------------------------------------------------------

    _workerInit(worker, name) {
        return new Promise((resolve, reject) => {
            const timeout = setTimeout(
                () => reject(new Error(`Worker '${name}' init timeout`)), 30_000
            );
            const handler = ({ data }) => {
                if (!data) {
                    clearTimeout(timeout);
                    worker.removeEventListener('message', handler);
                    reject(new Error(`Worker '${name}' crashed on init`));
                    return;
                }
                if (data.type === 'ready') {
                    clearTimeout(timeout);
                    worker.removeEventListener('message', handler);
                    resolve();
                } else if (data.type === 'init-error') {
                    clearTimeout(timeout);
                    worker.removeEventListener('message', handler);
                    reject(new Error(data.error ?? `Worker '${name}' init-error`));
                }
            };
            worker.addEventListener('message', handler);
            worker.postMessage({ type: 'init' });
        });
    }

    // Envoie la frame au worker pour débayérisation + score — transfère le buffer (zéro copie)
    _analyze(pixels, srcW, srcH, cropSize, bayerPattern, requestId, bitDepth = 16) {
        return new Promise((resolve, reject) => {
            const timeout = setTimeout(
                () => reject(new Error('Analyze timeout')), 60_000
            );
            const handler = ({ data }) => {
                if (!data || data.requestId !== requestId) return;
                if (data.type === 'crop-analyze-result') {
                    clearTimeout(timeout);
                    this._analyzeWorker.removeEventListener('message', handler);
                    resolve(data.results?.[0] ?? null);
                } else if (data.type === 'crop-analyze-error') {
                    clearTimeout(timeout);
                    this._analyzeWorker.removeEventListener('message', handler);
                    reject(new Error(data.error));
                }
            };
            this._analyzeWorker.addEventListener('message', handler);

            this._analyzeWorker.postMessage({
                type:         'crop-analyze-batch',
                frames:       [{ data: pixels, index: 0 }],
                srcWidth:     srcW,
                srcHeight:    srcH,
                cropSize,
                centers:      [{ x: srcW / 2, y: srcH / 2 }],
                bayerPattern,
                bitDepth,
                threshold:    this._qualityThreshold,
                requestId,
                metadataOnly: false,
            }, [pixels.buffer]);
        });
    }

    // Envoie des bytes JPEG/PNG (déjà débayerisés par l'ISP) au worker pour
    // décodage + score — pendant analogue de _analyze() pour le chemin non-Bayer.
    _analyzeImage(bytes, format, cropSize, requestId, width, height) {
        return new Promise((resolve, reject) => {
            const timeout = setTimeout(
                () => reject(new Error('Image analyze timeout')), 60_000
            );
            const handler = ({ data }) => {
                if (!data || data.requestId !== requestId) return;
                if (data.type === 'image-analyze-result') {
                    clearTimeout(timeout);
                    this._analyzeWorker.removeEventListener('message', handler);
                    resolve(data.result ?? null);
                } else if (data.type === 'image-analyze-error') {
                    clearTimeout(timeout);
                    this._analyzeWorker.removeEventListener('message', handler);
                    reject(new Error(data.error));
                }
            };
            this._analyzeWorker.addEventListener('message', handler);

            this._analyzeWorker.postMessage({
                type:     'image-analyze',
                bytes,
                mimeType: format === 'png' ? 'image/png' : format === 'rgba' ? 'image/x-rgba' : 'image/jpeg',
                cropSize,
                width,
                height,
                requestId,
            }, [bytes.buffer]);
        });
    }

    // Initialise le stacking à partir de la première frame acceptée
    // center : barycentre de son disque (null s'il touche le bord : pas de recentrage)
    async _initStacking(float32Buffer, w, h, center = null) {
        const refGray = float32ToGray(float32Buffer, w, h);
        this._refBrightness = meanBrightness(float32Buffer, w, h);
        this._refCenter     = center;
        this._lastOffset    = { dx: 0, dy: 0 };
        // Référence de la corrélation de phase (cible surface), copiée : refGray
        // sert aussi à l'alignement
        this._analyzeWorker.postMessage({ type: 'set-shift-reference', gray: refGray.slice(), width: w, height: h });

        const searchRadius = this._searchRadius;
        const { alignmentPoints, patchSize } = createAPGrid(w, h, searchRadius);
        const activeAPs = filterAPsByQuality(alignmentPoints, refGray, w, h, patchSize);

        this._refGrayData     = refGray;
        this._alignmentPoints = activeAPs;
        this._patchSize       = patchSize;
        this._searchRadius    = searchRadius;

        await new Promise((resolve, reject) => {
            const handler = ({ data }) => {
                if (!data) return;
                if (data.type === 'init-stacking-done') {
                    this._stackWorker.removeEventListener('message', handler);
                    resolve();
                } else if (data.type === 'init-stacking-error') {
                    this._stackWorker.removeEventListener('message', handler);
                    reject(new Error(data.error));
                }
            };
            this._stackWorker.addEventListener('message', handler);
            this._stackWorker.postMessage({
                type:            'init-stacking',
                width:           w,
                height:          h,
                srcWidth:        w,
                srcHeight:       h,
                drizzleScale:    1.0,
                alignmentPoints: activeAPs,
                patchSize,
                refBrightness:   this._refBrightness,
                minApQuality:    0.02,
                bayerPattern:    -1,
                bitDepth:        16,
                bayerScale:      1.0,
                pixfrac:         1.0,
            });
        });

        this._initialized = true;
    }

    // Décalage du disque (image − référence) d'après les barycentres ; le
    // dernier connu quand le barycentre de l'image n'est pas fiable (la dérive
    // est continue), nul sans barycentre de référence.
    _recenterOffset(center) {
        if (this._refCenter && center)
            this._lastOffset = { dx: center.x - this._refCenter.x, dy: center.y - this._refCenter.y };
        return this._lastOffset;
    }

    // Corrélation de phase avec la référence (worker d'analyse), image
    // acceptée seulement — copie du gris : il part ensuite à l'alignement
    _phaseShift(grayBuffer, w, h) {
        return new Promise((resolve) => {
            const requestId = ++this._reqId;
            const handler = ({ data }) => {
                if (data?.type !== 'phase-shift-result' || data.requestId !== requestId) return;
                this._analyzeWorker.removeEventListener('message', handler);
                resolve(data.shift);
            };
            this._analyzeWorker.addEventListener('message', handler);
            this._analyzeWorker.postMessage({ type: 'phase-shift', gray: new Uint8Array(grayBuffer).slice(),
                                              width: w, height: h, requestId });
        });
    }

    // Cible surface : décalage donné par la corrélation de phase ; pic trop
    // bas (image floue, nuage, autre zone) → dernier décalage connu
    _surfaceOffset(shift) {
        if (shift && shift.peak >= 0.03) this._lastOffset = { dx: shift.dx, dy: shift.dy };
        return this._lastOffset;
    }

    // Template matching : retourne les shifts pour la frame courante (décalage
    // global compris), cherchés à ±searchRadius autour de ap + offset.
    // packedGrayBuffer est transféré → ne pas réutiliser après l'appel
    _matchTemplates(packedGrayBuffer, w, h, offset = null) {
        return new Promise((resolve, reject) => {
            const requestId = ++this._reqId;
            const timeout   = setTimeout(
                () => reject(new Error('Template match timeout')), 30_000
            );
            const handler = ({ data }) => {
                if (!data || data.requestId !== requestId) return;
                if (data.type === 'batch-result') {
                    clearTimeout(timeout);
                    this._stackWorker.removeEventListener('message', handler);
                    resolve(data.allShifts?.[0] ?? this._alignmentPoints.map(() => ({ dx: 0, dy: 0, quality: 1 })));
                } else if (data.type === 'batch-error') {
                    clearTimeout(timeout);
                    this._stackWorker.removeEventListener('message', handler);
                    reject(new Error(data.error));
                }
            };
            this._stackWorker.addEventListener('message', handler);

            const grayU8 = new Uint8Array(packedGrayBuffer);

            this._stackWorker.postMessage({
                type:            'match-templates-batch',
                requestId,
                refGrayData:     this._refGrayData,
                frameGrayDatas:  [grayU8],
                width:           w,
                height:          h,
                alignmentPoints: this._alignmentPoints,
                patchSize:       this._patchSize,
                searchRadius:    this._searchRadius,
                searchOffset:    offset,
            }, [grayU8.buffer]);
        });
    }

    // Accumulation dans le stack GPU — float32Buffer transféré. offset :
    // décalage global de l'image, appliqué aussi loin des points d'alignement
    _stackFrame(float32Buffer, shifts, sharpness, weight = 1.0, offset = null) {
        return new Promise((resolve, reject) => {
            const handler = ({ data }) => {
                if (!data) return;
                if (data.type === 'stack-batch-done') {
                    this._stackWorker.removeEventListener('message', handler);
                    resolve();
                } else if (data.type === 'stack-frame-error') {
                    this._stackWorker.removeEventListener('message', handler);
                    reject(new Error(data.error));
                }
            };
            this._stackWorker.addEventListener('message', handler);

            const rgba = new Float32Array(float32Buffer);
            this._stackWorker.postMessage({
                type:         'stack-frame-batch-rgba',
                frames:       [{ rgbaBuffer: rgba, sharpness: Math.max(sharpness ?? 1, 0.001) }],
                shifts:       [shifts],
                frameWeights: [weight],   // −1 : retrait exact d'une image (pool élite)
                globalOffsets: [offset ?? { dx: 0, dy: 0 }],
            }, [rgba.buffer]);   // transfert zéro copie
        });
    }

    // Lit le stack courant depuis le GPU, étire et dessine sur le canvas
    async _updatePreview() {
        // worker gardé localement : stop() peut le retirer pendant l'attente
        const wk = this._stackWorker;
        if (!wk) return;
        const snap = await new Promise((resolve) => {
            const handler = ({ data }) => {
                if (!data) return;
                if (data.type === 'stack-snapshot-complete' || data.type === 'snapshot-error') {
                    wk.removeEventListener('message', handler);
                    resolve(data.type === 'stack-snapshot-complete' ? data : null);
                }
            };
            wk.addEventListener('message', handler);
            wk.postMessage({ type: 'get-stack-snapshot', mosaic: this._npuOn });
        });
        if (!snap?.float32Buffer) return;
        this._setSnapFromFull({ data: new Float32Array(snap.float32Buffer), width: snap.width, height: snap.height,
                                npuAsked: this._npuOn,
                                ...(snap.mosaicBuffer ? { mosaic: new Float32Array(snap.mosaicBuffer), noise: snap.noise,
                                                          bayer: snap.bayer } : {}) });
        this._render();
        if (this._npuOn && this._npuCan(this._lastSnap)) this._runNpu(this._lastSnap);
    }

    /**
     * Affiche une image hors empilement (direct avant lancement, page Live
     * Stack) avec les réglages d'affichage de ce stacker, non démarré :
     * img = { data: float32 RGBA noir retiré, unités 0–1 sur 16 bits, width, height }.
     */
    showFrame(img, lock = false) {
        // lock : pose ou gain changés depuis le dernier réglage d'affichage ;
        // l'étirement du dernier rendu est gardé tel quel (unités absolues),
        // sinon il compenserait le changement et l'image ne bougerait pas.
        this._fixed = lock ? { auto: this.lastAutoStretch, manual: this._lastManual } : null;
        this._fullSnap = null;
        this._lastSnap = img;
        this._blackLevel = 0;
        this._render();
    }

    /**
     * Direct WebGPU : paramètres de l'étirement manuel calculés sur un
     * échantillon (même format que showFrame, tous ses pixels comptent), à
     * appliquer pixel par pixel par le GPU. null quand un réglage demande le
     * rendu complet (étirement auto, fond neutre, contraste, saturation…).
     */
    liveStretchParams(sample, lock = false) {
        if (this._stretchMode !== 'manual' || this._bgNeutral || this._contrast > 0 || this._removeGreen
            || this._localContrast > 0 || this._saturation !== 1 || this._objSat?.amount > 0
            || this._postActive || this._fx?.hdr > 0) return null;
        if (lock && this._liveP) return this._liveP;
        if (!sample) return null;
        const { data, width: w, height: h } = sample;
        const awb = this._awbEnabled ? computeAWBGains(data, w, h, 0, 1) : null;
        return this._liveP = manualStretchParams(data, w * h, this._stretchLow, this._stretchHigh, this._stretchBeta,
                                   awb, this._contrast, this._gamma, this._discWhite, 0, 1);
    }

    // Re-rendu du dernier snapshot quand un réglage d'affichage change (même
    // stack terminé) ; les mouvements de curseur rapprochés sont regroupés.
    // setTimeout plutôt que requestAnimationFrame, suspendu onglet masqué.
    _scheduleRender() {
        // réglage d'affichage changé : le direct recale son étirement
        this._fixed = null;
        this.dispatchEvent(new CustomEvent('settings'));
        if (!this._lastSnap || this._renderPending) return;
        this._renderPending = true;
        setTimeout(() => { this._renderPending = false; this._render(); }, 0);
    }

    _render() {
        const snap = this._lastSnap;
        if (!snap || !this._canvas) return;
        const { width: w, height: h } = snap;
        const awbGains = this._awbEnabled ? computeAWBGains(snap.data, w, h, this._blackLevel) : null;
        const post = this._postActive;
        const dc = this._deconvOpts;
        // image sans étoiles : la déconvolution passe sur la couche d'étoiles (_starLayer),
        // pas sur l'image entière (étoiles nettes moins une couche molle = cœur et creux)
        const starless = this._starlessShown;
        let base = dc?.enabled && this._deconv?.src === snap && !starless
            ? applyDeconv(snap.data, w, h, this._deconv.d, dc) : snap.data;
        if (this._npuApplied) {
            const c = this._npuApplied.corr, b = new Float32Array(base);
            for (let i = 0; i < b.length; i++) b[i] += c[i];      // alpha : correction nulle
            base = b;
        }
        const sharpened = post ? applyWavelets(base, w, h, this._wavelets, this._waveletDenoise)
                               : base;
        const T = this._starLayer;
        const stars = T ? { T, amount: this._starMix.amount } : null;
        if (this._stretchMode === 'auto') {
            const fx = this._fxEff;
            if (fxHeavy(fx)) { this._queueFxRender({ data: sharpened, w, h, snap, post }); return; }
            const t0 = performance.now();
            this.lastAutoStretch = autoStretchToCanvas(sharpened, w, h, this._canvas, this._autoState, snap, {
                target: this._stretchTarget, localContrast: this._localContrast,
                removeGreen: this._removeGreen, count: Math.max(1, this._stackedCount),
                clahe: post ? this._clahe : 0, saturation: this._saturation, objSat: this._objSat, fx,
                params: this._fixed?.auto ?? null, stars,
            });
            this.lastFx = fx.hdr > 0 || fx.converge > 0 || fx.chroma > 0
                ? { backend: 'cpu', ms: performance.now() - t0 } : null;
        } else {
            this._lastManual = stretchToCanvas(sharpened, w, h, this._canvas, this._stretchLow, this._stretchHigh,
                            this._stretchBeta, awbGains, this._contrast, post ? this._clahe : 0,
                            this._saturation, this._bgNeutral, this._removeGreen, this._localContrast,
                            this._gamma, this._discWhite, this._blackLevel, this._objSat,
                            this._fixed?.manual ?? null, stars, this._fx?.hdr ?? 0) ?? this._lastManual;
        }
        this.dispatchEvent(new CustomEvent('preview'));
    }

    // Finition lourde : un calcul à la fois ; pendant un calcul, seule la
    // dernière demande est gardée (curseur déplacé, nouvel aperçu).
    _queueFxRender(job) {
        this._fxNext = job;
        if (!this._fxBusy) this._pumpFx();
    }

    async _pumpFx() {
        this._fxBusy = true;
        try {
            while (this._fxNext) {
                const job = this._fxNext;
                this._fxNext = null;
                await this._fxRender(job);
            }
        } finally {
            this._fxBusy = false;
        }
    }

    async _fxRender({ data, w, h, snap, post }) {
        const fx = this._fxEff;
        const rgba = data instanceof Float32Array ? data : new Float32Array(data);
        const p = this._fixed?.auto ?? autoStretchParams(rgba, w, h, this._autoState, snap, this._stretchTarget,
                                                         { count: Math.max(1, this._stackedCount) });
        if (!p) return;
        const I = stretchLum(rgba, w, h, p), t0 = performance.now();
        let r;
        try {
            r = await runFxWorker(I.slice(), w, h, {
                beta: p.beta, localContrast: this._localContrast, lceRadiusFrac: AUTO_STRETCH_DEFAULTS.lceRadiusFrac,
                hdr: fx.hdr, denoise: fx.denoise, detail: fx.detail, stars: fx.stars,
            });
        } catch (e) {
            console.warn('[Finition] calcul impossible :', e.message);
            r = null;
            this.lastFx = { error: e.message };
        }
        // réglages changés pendant le calcul (mode manuel, finition lourde
        // coupée) : un rendu synchrone a déjà remplacé celui-ci
        if (!this._canvas || this._stretchMode !== 'auto' || !fxHeavy(this._fxEff)) return;
        const T = this._starLayer;
        const common = { removeGreen: this._removeGreen, clahe: post ? this._clahe : 0,
                         saturation: this._saturation, objSat: this._objSat,
                         stars: T ? { T, amount: this._starMix.amount } : null };
        if (r) {
            const idata = new ImageData(w, h);
            composeRender(rgba, w, h, p, r.Ig, r.fI, idata.data, {
                I, I2: r.I2, star: r.star, halo: r.halo, starAmount: fx.stars,
                converge: fx.converge, chroma: fx.chroma,
            });
            finishCanvas(idata, this._canvas, common);
            this.lastAutoStretch = p;
            this.lastFx = { backend: r.backend, ms: performance.now() - t0 };
        } else {
            // repli : rendu avec la seule finition légère
            this.lastAutoStretch = autoStretchToCanvas(rgba, w, h, this._canvas, this._autoState, snap, {
                target: this._stretchTarget, localContrast: this._localContrast,
                count: Math.max(1, this._stackedCount), ...common,
                fx: { ...fx, denoise: 0, detail: 0, stars: 0 },
            });
        }
        this.dispatchEvent(new CustomEvent('preview'));
    }
}
