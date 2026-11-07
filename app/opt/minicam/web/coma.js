// Correction de la coma et des couleurs des étoiles sur la couche d'étoiles,
// dans le navigateur : même calcul que minicam/coma.py de la Multicam A7S
// (voir ce fichier pour la méthode : couleurs réalignées par zone, PSF par
// zone sur une grille 6×4, cible ronde de la zone la plus nette, noyaux de
// Wiener par zone et par plan, convolutions fondues entre zones, étoiles
// saturées gardées). Plans R G1 G2 B (Float32Array h×w) ; interpolations
// comme OpenCV (warpAffine et remap bilinéaires en virgule fixe, 1/32 de pixel).
// La convolution par zone (≈ 1 800 multiplications par pixel et par plan) passe
// sur WebGPU quand il est là (convolveZonesGpu), sinon en JS (convolveZones).

import { gaussianBlur, morph } from './image_filters.js';

const HALF = 10, N = 2 * HALF + 1, GRID = [6, 4];

// --- interpolation bilinéaire d'OpenCV (INTER_BITS = 5, AB_BITS = 10) -------

const cvRound = (v) => { const r = Math.round(v); return Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r; };

/** Valeur bilinéaire au point (X, Y) en 1/32 de pixel ; border : 'constant' (0) ou 'reflect'. */
function sample(src, w, h, X, Y, border) {
    const ix = X >> 5, iy = Y >> 5, ax = (X & 31) / 32, ay = (Y & 31) / 32;
    const at = (x, y) => {
        if (x >= 0 && x < w && y >= 0 && y < h) return src[y * w + x];
        if (border === 'constant') return 0;
        // BORDER_REFLECT : fedcba|abcdef
        while (x < 0 || x >= w) x = x < 0 ? -x - 1 : 2 * w - 1 - x;
        while (y < 0 || y >= h) y = y < 0 ? -y - 1 : 2 * h - 1 - y;
        return src[y * w + x];
    };
    if (border === 'constant' && (ix < -1 || ix >= w || iy < -1 || iy >= h)) return 0;
    return at(ix, iy) * (1 - ay) * (1 - ax) + at(ix + 1, iy) * (1 - ay) * ax
         + at(ix, iy + 1) * ay * (1 - ax) + at(ix + 1, iy + 1) * ay * ax;
}

/** cv2.warpAffine(src, M, (dw, dh), INTER_LINEAR, BORDER_CONSTANT 0), M directe 2×3. */
function warpAffine(src, sw, sh, M, dw, dh) {
    const [a, b, c, d, e, f] = M.map(Number);
    let D = a * e - b * d;
    D = D !== 0 ? 1 / D : 0;
    const A11 = e * D, A22 = a * D, A12 = -b * D, A21 = -d * D;
    const B1 = -A11 * c - A12 * f, B2 = -A21 * c - A22 * f;
    const out = new Float32Array(dw * dh);
    const adelta = new Int32Array(dw), bdelta = new Int32Array(dw);
    for (let x = 0; x < dw; x++) { adelta[x] = cvRound(A11 * x * 1024); bdelta[x] = cvRound(A21 * x * 1024); }
    for (let y = 0; y < dh; y++) {
        const X0 = cvRound((A12 * y + B1) * 1024) + 16, Y0 = cvRound((A22 * y + B2) * 1024) + 16;
        for (let x = 0; x < dw; x++) {
            out[y * dw + x] = sample(src, sw, sh, (X0 + adelta[x]) >> 5, (Y0 + bdelta[x]) >> 5, 'constant');
        }
    }
    return out;
}

/** Fenêtre (n × n) de src (w × h) centrée en (x, y) ; hors image : 0. */
function window(src, w, h, x, y, r) {
    const n = 2 * r + 1, o = new Float32Array(n * n);
    for (let j = 0; j < n; j++) {
        const yy = y - r + j;
        if (yy < 0 || yy >= h) continue;
        for (let i = 0; i < n; i++) { const xx = x - r + i; if (xx >= 0 && xx < w) o[j * n + i] = src[yy * w + xx]; }
    }
    return o;
}

const sum = (a) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i]; return s; };
const crop = (a, n, m) => {                      // a (n×n) -> centre (n−2m)²
    const k = n - 2 * m, o = new Float32Array(k * k);
    for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) o[j * k + i] = a[(j + m) * n + i + m];
    return o;
};
const argmax = (a) => { let b = 0; for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i; return b; };

// --- étoiles de mesure -------------------------------------------------------

/** Maxima isolés de la luminance lissée (S/B > 30, seul pic à ±8 px, loin des bords) -> [[x, y]]. */
function detect(L, w, h, sig, k = 30, minSep = 8) {
    const s = gaussianBlur(L, w, h, 1), dil = morph(s, w, h, 3, true), thr = k * sig * 0.28;
    const pts = [];
    for (let y = HALF + 2; y < h - HALF - 2; y++) {
        for (let x = HALF + 2; x < w - HALF - 2; x++) {
            const i = y * w + x;
            if (s[i] > thr && s[i] >= dil[i]) pts.push([x, y, s[i]]);
        }
    }
    if (!pts.length) return [];
    pts.sort((a, b) => b[2] - a[2]);
    // isolées : un seul pic dans le carré ±minSep (sommes cumulées)
    const W1 = w + 1, integ = new Int32Array(W1 * (h + 1)), mask = new Uint8Array(w * h);
    for (const [x, y] of pts) mask[y * w + x]++;
    for (let y = 0; y < h; y++) {
        let row = 0;
        for (let x = 0; x < w; x++) { row += mask[y * w + x]; integ[(y + 1) * W1 + x + 1] = integ[y * W1 + x + 1] + row; }
    }
    const cl = (v, n) => Math.min(Math.max(v, 0), n);
    return pts.filter(([x, y]) => {
        const y0 = cl(y - minSep, h), y1 = cl(y + minSep + 1, h), x0 = cl(x - minSep, w), x1 = cl(x + minSep + 1, w);
        return integ[y1 * W1 + x1] - integ[y0 * W1 + x1] - integ[y1 * W1 + x0] + integ[y0 * W1 + x0] === 1;
    }).map(([x, y]) => [x, y]);
}

const DISK6 = (() => { const d = new Uint8Array(N * N);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) d[j * N + i] = (i - HALF) ** 2 + (j - HALF) ** 2 <= 36 ? 1 : 0;
    return d; })();

/** Vignettes recentrées sur le cœur (flux 1), positions, vignettes par plan (_stamps). */
function stamps(L, w, h, pts, planes, cells) {
    const st = [], pos = [], per = planes.map(() => []);
    const n4 = N + 4;
    for (const [x, y] of pts) {
        const c = window(L, w, h, x, y, HALF + 2), core = crop(c, n4, 2);
        let tmin = Infinity, tmax = -Infinity;
        for (let j = HALF - 1; j <= HALF + 1; j++) for (let i = HALF - 1; i <= HALF + 1; i++) {
            const v = core[j * N + i]; if (v < tmin) tmin = v; if (v > tmax) tmax = v;
        }
        if (tmin > 0.97 * tmax) continue;                         // plateau : saturée
        let pd = 0;
        for (let i = 0; i < N * N; i++) if (DISK6[i] && core[i] > 0) pd += core[i];
        if (pd <= 0) continue;
        const q = gaussianBlur(core, N, N, 0.7), qd = new Float32Array(N * N);
        for (let i = 0; i < N * N; i++) qd[i] = q[i] * DISK6[i];
        const m = argmax(qd), py = Math.floor(m / N), px = m % N;
        if (!(px >= 1 && px < N - 1 && py >= 1 && py < N - 1)) continue;
        const para = (a, b, d) => (a - 2 * b + d < 0 ? 0.5 * (a - d) / (a - 2 * b + d) : 0);
        const mx = px - HALF + para(q[py * N + px - 1], q[py * N + px], q[py * N + px + 1]);
        const my = py - HALF + para(q[(py - 1) * N + px], q[py * N + px], q[(py + 1) * N + px]);
        const f32 = Math.fround;
        const sh = crop(warpAffine(c, n4, n4, [1, 0, f32(-mx), 0, 1, f32(-my)], n4, n4), n4, 2);
        const tot = sum(sh);
        if (tot <= 0) continue;
        const pc = planes.map((p, k) => {
            const dx = (cells[k] % 2 - 0.5) / 2, dy = (Math.floor(cells[k] / 2) - 0.5) / 2;
            return crop(warpAffine(window(p, w, h, x, y, HALF + 2), n4, n4, [1, 0, f32(-mx + dx), 0, 1, f32(-my + dy)], n4, n4), n4, 2);
        });
        const sums = pc.map(sum);
        if (Math.min(...sums) <= 0) continue;
        pc.forEach((a, k) => { for (let i = 0; i < a.length; i++) a[i] /= sums[k]; per[k].push(a); });
        for (let i = 0; i < sh.length; i++) sh[i] /= tot;
        st.push(sh);
        pos.push([f32(x + mx), f32(y + my)]);
    }
    return { st, pos, per };
}

/** Queue + allongement + taille d'une PSF normalisée (_badness). */
function badness(p) {
    let f = 0, sx = 0, sy = 0;
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const q = Math.max(p[j * N + i], 0); f += q; sx += q * (i - HALF); sy += q * (j - HALF); }
    const mx = sx / f, my = sy / f;
    let ixx = 0, iyy = 0, ixy = 0;
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const q = Math.max(p[j * N + i], 0), dx = i - HALF - mx, dy = j - HALF - my;
        ixx += q * dx * dx; iyy += q * dy * dy; ixy += q * dx * dy;
    }
    ixx /= f; iyy /= f; ixy /= f;
    const tr = ixx + iyy, m = argmax(gaussianBlur(p, N, N, 0.7)), py = Math.floor(m / N), px = m % N;
    return Math.hypot(px - HALF - mx, py - HALF - my) + Math.hypot(ixx - iyy, 2 * ixy) / tr + 0.1 * Math.sqrt(tr);
}

/** Moyenne de la PSF tournée autour de son cœur (12 angles), somme 1 (_symmetrize). */
function symmetrize(p, steps = 12) {
    const acc = new Float32Array(N * N);
    for (let k = 0; k < steps; k++) {
        const an = (360 * k / steps) * Math.PI / 180, a = Math.cos(an), b = Math.sin(an);
        const M = [a, b, (1 - a) * HALF - b * HALF, -b, a, b * HALF + (1 - a) * HALF];
        const r = warpAffine(p, N, N, M, N, N);
        for (let i = 0; i < acc.length; i++) acc[i] += r[i];
    }
    const s = sum(acc);
    for (let i = 0; i < acc.length; i++) acc[i] /= s;
    return acc;
}

/** PSF moyenne : positive, raccordée à zéro au-delà du halo, somme 1 (_clean_psf). */
function cleanPsf(p) {
    const q = new Float32Array(N * N);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        const r = Math.hypot(i - HALF, j - HALF), w = Math.min(1, Math.max(0, (HALF - r) / 3));
        q[j * N + i] = Math.max(p[j * N + i], 0) * w;
    }
    const s = sum(q);
    for (let i = 0; i < q.length; i++) q[i] /= s;
    return q;
}

// --- noyaux de Wiener (FFT 64×64, float64) -----------------------------------

const FS = 64;
// table des racines de l'unité (cos, sin de −2πk/FS), précalculée
const TW_RE = Float64Array.from({ length: FS / 2 }, (_, k) => Math.cos(-2 * Math.PI * k / FS));
const TW_IM = Float64Array.from({ length: FS / 2 }, (_, k) => Math.sin(-2 * Math.PI * k / FS));
function fft1(re, im, inv) {                         // radix 2 en place, n = FS
    const n = FS;
    for (let i = 1, j = 0; i < n; i++) {
        let bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let len = 2; len <= n; len <<= 1) {
        const half = len >> 1, step = n / len;
        for (let i = 0; i < n; i += len) {
            for (let k = 0; k < half; k++) {
                const wr = TW_RE[k * step], wi = inv ? -TW_IM[k * step] : TW_IM[k * step];
                const a = i + k, b = a + half;
                const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi; re[a] += xr; im[a] += xi;
            }
        }
    }
}
function fft2(re, im, inv) {
    const r = new Float64Array(FS), i2 = new Float64Array(FS);
    for (let y = 0; y < FS; y++) {
        for (let x = 0; x < FS; x++) { r[x] = re[y * FS + x]; i2[x] = im[y * FS + x]; }
        fft1(r, i2, inv);
        for (let x = 0; x < FS; x++) { re[y * FS + x] = r[x]; im[y * FS + x] = i2[x]; }
    }
    for (let x = 0; x < FS; x++) {
        for (let y = 0; y < FS; y++) { r[y] = re[y * FS + x]; i2[y] = im[y * FS + x]; }
        fft1(r, i2, inv);
        for (let y = 0; y < FS; y++) { re[y * FS + x] = r[y]; im[y * FS + x] = i2[y]; }
    }
    if (inv) for (let i = 0; i < re.length; i++) { re[i] /= FS * FS; im[i] /= FS * FS; }
}
/** Spectre d'une vignette n×n centrée, centre ramené en (0, 0) (np.roll). */
function spectrum(a) {
    const re = new Float64Array(FS * FS), im = new Float64Array(FS * FS), h = N >> 1;
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
        re[((j - h + FS) % FS) * FS + (i - h + FS) % FS] = a[j * N + i];
    }
    fft2(re, im, false);
    return { re, im };
}
const HANN = (() => { const h = HALF, o = new Float64Array(N * N);
    for (let j = -h; j <= h; j++) for (let i = -h; i <= h; i++) {
        const r = Math.hypot(i, j) / (h + 0.5);
        o[(j + h) * N + i + h] = r < 1 ? 0.5 * (1 + Math.cos(Math.PI * r)) : 0;
    }
    return o; })();

/** Noyau K tel que P ⊛ K ≈ T, support rond 21×21, somme 1 (_wiener). */
function wiener(Pf, Tf, eps) {
    let mx = 0;
    for (let i = 0; i < Pf.re.length; i++) mx = Math.max(mx, Math.hypot(Pf.re[i], Pf.im[i]));
    const reg = eps * mx * mx, re = new Float64Array(FS * FS), im = new Float64Array(FS * FS);
    for (let i = 0; i < re.length; i++) {
        const pr = Pf.re[i], pi = Pf.im[i], tr = Tf.re[i], ti = Tf.im[i], d = pr * pr + pi * pi + reg;
        re[i] = (pr * tr + pi * ti) / d; im[i] = (pr * ti - pi * tr) / d;        // conj(P)·T / (|P|² + ε)
    }
    fft2(re, im, true);
    const k = new Float64Array(N * N), h = HALF, c = FS / 2;
    let s = 0;
    for (let j = -h; j <= h; j++) for (let i = -h; i <= h; i++) {
        // fftshift : indice (c + j, c + i) du spectre décalé = (j, i) modulo FS
        const v = re[((j + FS) % FS) * FS + (i + FS) % FS] * HANN[(j + h) * N + i + h];
        k[(j + h) * N + i + h] = v; s += v;
    }
    for (let i = 0; i < k.length; i++) k[i] = Math.fround(k[i] / s);
    return k;
}

/** Identité + (Wiener P→T − Wiener P→P), ε ×3 tant que Σ|K| > maxGain (_kernel). */
function kernel(P, Tf, eps, maxGain) {
    const Pf = spectrum(P);
    let k;
    for (let it = 0; it < 8; it++) {
        const a = wiener(Pf, Tf, eps), b = wiener(Pf, Pf, eps);
        k = new Float32Array(N * N);
        for (let i = 0; i < k.length; i++) k[i] = a[i] - b[i];
        k[HALF * N + HALF] += 1;
        let g = 0;
        for (let i = 0; i < k.length; i++) g += Math.abs(k[i]);
        if (g <= maxGain) break;
        eps *= 3;
    }
    const s = sum(k);
    for (let i = 0; i < k.length; i++) k[i] /= s;
    return { k, eps };
}

// --- champ : grille de zones ---------------------------------------------------

/** Grille (ny × nx) -> carte w×h, bilinéaire entre centres (_upsample). */
function upsample(g, nx, ny, w, h) {
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
        const gy = Math.min(Math.max((y + 0.5) / (h / ny) - 0.5, 0), ny - 1), y0 = Math.floor(gy), y1 = Math.min(y0 + 1, ny - 1), fy = gy - y0;
        for (let x = 0; x < w; x++) {
            const gx = Math.min(Math.max((x + 0.5) / (w / nx) - 0.5, 0), nx - 1), x0 = Math.floor(gx), x1 = Math.min(x0 + 1, nx - 1), fx = gx - x0;
            const a = g[y0 * nx + x0] * (1 - fx) + g[y0 * nx + x1] * fx, b = g[y1 * nx + x0] * (1 - fx) + g[y1 * nx + x1] * fx;
            out[y * w + x] = a * (1 - fy) + b * fy;
        }
    }
    return out;
}

/** Poids gaussiens des étoiles pour le centre de la zone (i, j). */
function zoneWeights(pos, w, h, nx, ny, i, j) {
    const cx = (i + 0.5) * w / nx, cy = (j + 0.5) * h / ny;
    return pos.map(([x, y]) => Math.exp(-0.5 * (((x - cx) / (w / nx)) ** 2 + ((y - cy) / (h / ny)) ** 2) / 0.36));
}
const neffOf = (wt) => { let s = 0, s2 = 0; for (const v of wt) { s += v; s2 += v * v; } return s * s / Math.max(s2, 1e-12); };

/** Rouge et bleu réalignés sur le vert, par zone (align_colors) -> { planes, info }. */
export function alignColors(stars, sigma, w, h, cells, strength = 1, grid = GRID) {
    const n = w * h, L = new Float32Array(n);
    for (const p of stars) for (let i = 0; i < n; i++) L[i] += p[i];
    const sig = Math.sqrt(sigma.reduce((a, v) => a + v * v, 0));
    const pts = detect(L, w, h, sig);
    const pos = [], dR = [], dB = [], wt = [];
    for (const [x, y] of pts) {
        let tmin = Infinity, tmax = -Infinity;
        for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) { const v = L[(y + j) * w + x + i]; if (v < tmin) tmin = v; if (v > tmax) tmax = v; }
        if (tmin > 0.97 * tmax) continue;                         // saturée
        const fl = [0, 0, 0, 0], sx = [0, 0, 0, 0], sy = [0, 0, 0, 0];
        for (let k = 0; k < 4; k++) {
            for (let j = -4; j <= 4; j++) for (let i = -4; i <= 4; i++) {
                if (i * i + j * j > 16) continue;
                const v = Math.max(stars[k][(y + j) * w + x + i], 0);
                fl[k] += v; sx[k] += v * i; sy[k] += v * j;
            }
        }
        if (fl.some((v) => v <= 0)) continue;
        const phx = fl.map((f, k) => 2 * (x + sx[k] / f) + (cells[k] % 2));
        const phy = fl.map((f, k) => 2 * (y + sy[k] / f) + Math.floor(cells[k] / 2));
        const gx = (phx[1] + phx[2]) / 2, gy = (phy[1] + phy[2]) / 2;
        const r = [phx[0] - gx, phy[0] - gy], b = [phx[3] - gx, phy[3] - gy];
        if (Math.hypot(...r) > 3 || Math.hypot(...b) > 3) continue;
        pos.push([x, y]); dR.push(r); dB.push(b); wt.push(Math.min((fl[0] + fl[1] + fl[2] + fl[3]) / sig, 1000));
    }
    if (pos.length < 25) return { planes: stars, info: { applied: false, stars: pos.length } };
    const [nx, ny] = grid, shift = [0, 1].map(() => [new Float32Array(nx * ny), new Float32Array(nx * ny)]);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const zw = zoneWeights(pos, w, h, nx, ny, i, j).map((v, s) => v * wt[s]);
        if (neffOf(zw) < 4) continue;
        const ws = zw.reduce((a, v) => a + v, 0);
        for (let a = 0; a < 2; a++) {
            shift[0][a][j * nx + i] = zw.reduce((s, v, t) => s + v * dR[t][a], 0) / ws;
            shift[1][a][j * nx + i] = zw.reduce((s, v, t) => s + v * dB[t][a], 0) / ws;
        }
    }
    const out = stars.map((p) => new Float32Array(p));
    [[0, 0], [1, 3]].forEach(([k, plane]) => {
        // décalage physique d -> d/2 pixels de plan ; on lit l'image décalée de +d/2 (cv2.remap, BORDER_REFLECT)
        const ux = upsample(shift[k][0], nx, ny, w, h), uy = upsample(shift[k][1], nx, ny, w, h), src = stars[plane];
        const o = out[plane];
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
            const i = y * w + x;
            const mx = Math.fround(x + Math.fround(strength * ux[i] / 2)), my = Math.fround(y + Math.fround(strength * uy[i] / 2));
            o[i] = sample(src, w, h, cvRound(mx * 32), cvRound(my * 32), 'reflect');
        }
    });
    const med = (d) => [0, 1].map((a) => { const v = d.map((e) => e[a]).sort((p, q) => p - q), m = v.length >> 1;
        return Math.round(100 * (v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2)) / 100; });
    return { planes: out, info: { applied: true, stars: pos.length, red: med(dR), blue: med(dB) } };
}

/** Élément structurant elliptique d'OpenCV (getStructuringElement, MORPH_ELLIPSE, k×k) : demi-largeurs par ligne. */
function ellipseRows(k) {
    const r = k >> 1, c = r, inv = 1 / (r * r), rows = [];
    for (let i = 0; i < k; i++) { const dy = i - r; rows.push(Math.abs(dy) <= r ? cvRound(c * Math.sqrt((r * r - dy * dy) * inv)) : -1); }
    return rows;
}

/**
 * Correction de la couche d'étoiles (ComaCorrector.correct) : plans (4 ×
 * Float32Array w×h), sigma par plan, force 0–1, cells = case de chaque plan
 * dans la cellule de Bayer (ORDER[bayer]) -> { planes, info }.
 */
export async function correctComa(stars, sigma, w, h, strength, cells,
                                  { eps0 = 1e-4, maxGain = 1.25, minStars = 25, grid = GRID, gpu = true } = {}) {
    const t0 = performance.now(), n = w * h, orig = stars;
    const al = alignColors(stars, sigma, w, h, cells, strength, grid);
    stars = al.planes;
    const L = new Float32Array(n);
    for (const p of stars) for (let i = 0; i < n; i++) L[i] += p[i];
    const sig = Math.sqrt(sigma.reduce((a, v) => a + v * v, 0));
    const { st, pos, per } = stamps(L, w, h, detect(L, w, h, sig), stars, cells);
    if (st.length < minStars || strength <= 0) {
        return { planes: stars, info: { applied: false, reason: st.length < minStars ? "trop peu d'étoiles isolées" : 'force nulle',
                                        chroma: al.info } };
    }
    const [nx, ny] = grid, zones = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const zw = zoneWeights(pos, w, h, nx, ny, i, j), ws = Math.max(zw.reduce((a, v) => a + v, 0), 1e-12);
        const avg = (list) => { const a = new Float32Array(N * N);
            list.forEach((s, t) => { const v = zw[t]; for (let q = 0; q < a.length; q++) a[q] += v * s[q]; });
            for (let q = 0; q < a.length; q++) a[q] /= ws; return cleanPsf(a); };
        const z = { i, j, neff: neffOf(zw), psf: avg(st), planes: per.map(avg) };
        z.bad = z.neff >= 4 ? badness(z.psf) : Infinity;
        zones.push(z);
    }
    let tz = zones[0];
    for (const z of zones) if (z.bad < tz.bad) tz = z;
    const T = symmetrize(tz.psf), Tf = spectrum(T);
    // un noyau par plan et par zone vers la même cible ronde
    const kernels = [], epsUsed = [];
    for (let c = 0; c < stars.length; c++) {
        kernels.push(zones.map((z) => {
            // (1 − force)·identité + force·noyau ; identité si la zone a trop peu d'étoiles
            const k = new Float32Array(N * N);
            if (z.neff >= 4) {
                const r = kernel(z.planes[c], Tf, eps0, maxGain);
                epsUsed.push(r.eps);
                for (let q = 0; q < k.length; q++) k[q] = strength * r.k[q];
                k[HALF * N + HALF] += 1 - strength;
            } else k[HALF * N + HALF] = 1;
            return k;
        }));
    }
    let out = null, backend = 'cpu';
    if (gpu) {
        try { out = await convolveZonesGpu(stars, kernels, w, h, nx, ny); if (out) backend = 'webgpu'; }
        catch (e) { console.warn('[Coma] WebGPU :', e.message); out = null; }
    }
    out ??= convolveZones(stars, kernels, w, h, nx, ny);
    // étoiles saturées : gardées telles quelles, raccord progressif
    let Lmax = -Infinity;
    for (let i = 0; i < n; i++) if (L[i] > Lmax) Lmax = L[i];
    const sat = new Float32Array(n);
    const rows = ellipseRows(41);
    let anySat = false;
    for (let i = 0; i < n; i++) {
        if (!(L[i] > 0.9 * Lmax)) continue;
        anySat = true;
        const x = i % w, y = (i - x) / w;
        rows.forEach((dx, r) => {                               // dilatation par l'ellipse 41×41
            const yy = y + r - 20;
            if (dx < 0 || yy < 0 || yy >= h) return;
            for (let xx = Math.max(0, x - dx); xx <= Math.min(w - 1, x + dx); xx++) sat[yy * w + xx] = 1;
        });
    }
    if (anySat) {
        const keep = gaussianBlur(sat, w, h, 6);
        out.forEach((o, c) => { const p = orig[c]; for (let i = 0; i < n; i++) o[i] = o[i] * (1 - keep[i]) + p[i] * keep[i]; });
    }
    // pas de valeur négative créée
    out.forEach((o, c) => { const p = orig[c]; for (let i = 0; i < n; i++) o[i] = Math.max(o[i], Math.min(p[i], 0)); });
    return { planes: out, info: { applied: true, stars: st.length, target_zone: [tz.i, tz.j],
                                  eps_max: epsUsed.length ? Math.max(...epsUsed) : null, chroma: al.info, backend,
                                  ms: Math.round(performance.now() - t0) } };
}

/**
 * Convolution de chaque plan par le noyau de chaque zone (21×21, BORDER_REFLECT
 * aux bords de l'image), fondue par poids bilinéaires entre centres de zones.
 * kernels[c][j·nx + i] : noyau de convolution (non retourné).
 */
export function convolveZones(stars, kernels, w, h, nx, ny) {
    const gx = new Float32Array(w), gy = new Float32Array(h);
    for (let x = 0; x < w; x++) gx[x] = Math.min(Math.max((x + 0.5) / (w / nx) - 0.5, 0), nx - 1);
    for (let y = 0; y < h; y++) gy[y] = Math.min(Math.max((y + 0.5) / (h / ny) - 0.5, 0), ny - 1);
    const refl = (i, m) => { while (i < 0 || i >= m) i = i < 0 ? -i - 1 : 2 * m - 1 - i; return i; };
    const xi = new Int32Array(w + 2 * HALF), yi = new Int32Array(h + 2 * HALF);
    for (let i = 0; i < xi.length; i++) xi[i] = refl(i - HALF, w);
    for (let i = 0; i < yi.length; i++) yi[i] = refl(i - HALF, h) * w;
    return stars.map((src, c) => {
        const out = new Float32Array(w * h);
        for (let j = 0; j < ny; j++) {
            for (let i = 0; i < nx; i++) {
                const k = kernels[c][j * nx + i];
                // zone : lignes et colonnes de poids non nul
                let x0 = w, x1 = -1, y0 = h, y1 = -1;
                for (let x = 0; x < w; x++) if (1 - Math.abs(gx[x] - i) > 0) { if (x < x0) x0 = x; x1 = x; }
                for (let y = 0; y < h; y++) if (1 - Math.abs(gy[y] - j) > 0) { if (y < y0) y0 = y; y1 = y; }
                for (let y = y0; y <= y1; y++) {
                    const wyv = 1 - Math.abs(gy[y] - j);
                    for (let x = x0; x <= x1; x++) {
                        const wv = wyv * (1 - Math.abs(gx[x] - i));
                        let s = 0;
                        // convolution : Σ k[a][b] · src(y − (a − 10), x − (b − 10))
                        for (let a = 0; a < N; a++) {
                            const row = yi[y - a + 2 * HALF];
                            const ko = a * N;
                            for (let b = 0; b < N; b++) s += k[ko + b] * src[row + xi[x - b + 2 * HALF]];
                        }
                        out[y * w + x] += wv * s;
                    }
                }
            }
        }
        return out;
    });
}

// --- même convolution sur WebGPU ----------------------------------------------

const WGSL = `
struct Params { w: u32, h: u32, nx: u32, ny: u32 };
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> ker: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

fn refl(i: i32, m: i32) -> i32 {            // BORDER_REFLECT : fedcba|abcdef
    var v = i;
    loop {
        if (v < 0) { v = -v - 1; } else if (v >= m) { v = 2 * m - 1 - v; } else { break; }
    }
    return v;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let w = i32(P.w); let h = i32(P.h); let nx = i32(P.nx); let ny = i32(P.ny);
    let x = i32(g.x); let y = i32(g.y); let c = i32(g.z);
    if (x >= w || y >= h) { return; }
    let n = w * h;
    let gx = clamp((f32(x) + 0.5) / (f32(w) / f32(nx)) - 0.5, 0.0, f32(nx - 1));
    let gy = clamp((f32(y) + 0.5) / (f32(h) / f32(ny)) - 0.5, 0.0, f32(ny - 1));
    let i0 = i32(floor(gx)); let j0 = i32(floor(gy));
    var acc = 0.0;
    for (var dj = 0; dj < 2; dj++) {
        let j = j0 + dj;
        let wy = 1.0 - abs(gy - f32(j));
        if (j >= ny || wy <= 0.0) { continue; }
        for (var di = 0; di < 2; di++) {
            let i = i0 + di;
            let wx = 1.0 - abs(gx - f32(i));
            if (i >= nx || wx <= 0.0) { continue; }
            let kb = ((c * ny + j) * nx + i) * 441;
            var s = 0.0;
            for (var a = 0; a < 21; a++) {
                let row = c * n + refl(y - a + 10, h) * w;
                for (var b = 0; b < 21; b++) {
                    s += ker[kb + a * 21 + b] * src[row + refl(x - b + 10, w)];
                }
            }
            acc += wy * wx * s;
        }
    }
    dst[c * n + y * w + x] = acc;
}`;

let gpuP = null;
function gpuDevice() {
    gpuP ??= (async () => {
        if (!globalThis.navigator?.gpu) return null;
        const ad = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        if (!ad) return null;
        const dev = await ad.requestDevice({ requiredLimits: {
            maxStorageBufferBindingSize: ad.limits.maxStorageBufferBindingSize, maxBufferSize: ad.limits.maxBufferSize } });
        const pipe = dev.createComputePipeline({ layout: 'auto',
            compute: { module: dev.createShaderModule({ code: WGSL }), entryPoint: 'main' } });
        dev.lost.then(() => { gpuP = null; });
        return { dev, pipe };
    })().catch(() => null);
    return gpuP;
}

/** convolveZones sur WebGPU ; null sans WebGPU ou si l'image dépasse les limites. */
export async function convolveZonesGpu(stars, kernels, w, h, nx, ny) {
    const g = await gpuDevice();
    if (!g) return null;
    const { dev, pipe } = g, n = w * h, C = stars.length, bytes = 4 * n * C;
    if (bytes > dev.limits.maxStorageBufferBindingSize) return null;
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    const src = dev.createBuffer({ size: bytes, usage: S | CD });
    const ker = dev.createBuffer({ size: 4 * C * nx * ny * N * N, usage: S | CD });
    const dst = dev.createBuffer({ size: bytes, usage: S | CS });
    const rd = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | CD });
    const uni = dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    try {
        stars.forEach((p, c) => dev.queue.writeBuffer(src, 4 * n * c, p));
        const kk = new Float32Array(C * nx * ny * N * N);
        kernels.forEach((zs, c) => zs.forEach((k, z) => kk.set(k, (c * nx * ny + z) * N * N)));
        dev.queue.writeBuffer(ker, 0, kk);
        dev.queue.writeBuffer(uni, 0, new Uint32Array([w, h, nx, ny]));
        const bind = dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: uni } }, { binding: 1, resource: { buffer: src } },
            { binding: 2, resource: { buffer: ker } }, { binding: 3, resource: { buffer: dst } }] });
        const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, bind);
        pass.dispatchWorkgroups(Math.ceil(w / 16), Math.ceil(h / 16), C);
        pass.end();
        enc.copyBufferToBuffer(dst, 0, rd, 0, bytes);
        dev.queue.submit([enc.finish()]);
        await rd.mapAsync(GPUMapMode.READ);
        const all = new Float32Array(rd.getMappedRange().slice(0));
        rd.unmap();
        return stars.map((_, c) => all.slice(c * n, (c + 1) * n));
    } finally {
        for (const b of [src, ker, dst, rd, uni]) b.destroy();
    }
}
