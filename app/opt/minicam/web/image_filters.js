// Filtres d'image sur des plans float32 (h×w), au comportement d'OpenCV et de
// numpy, pour refaire dans le navigateur les traitements de la Multicam A7S
// (minicam/stackdn.py, residue.py) : mêmes résultats aux arrondis près.

/** Médiane comme numpy.median (moyenne des deux du milieu) ; trie a. */
export function median(a) {
    a.sort();
    const n = a.length, h = n >> 1;
    return n % 2 ? a[h] : (a[h - 1] + a[h]) / 2;
}

/** Centile comme numpy.percentile (interpolation linéaire) ; trie a. */
export function percentile(a, q) {
    a.sort();
    const p = (q / 100) * (a.length - 1), i = Math.floor(p), f = p - i;
    return i + 1 < a.length ? a[i] + f * (a[i + 1] - a[i]) : a[i];
}

/** Arrondi de Python (au pair pour les demis). */
export function roundHalfEven(v) {
    const r = Math.round(v);
    return Math.abs(v % 1) === 0.5 && r % 2 ? r - 1 : r;
}

/** Indice replié en miroir 101 (bord non répété : cv2.BORDER_REFLECT_101). */
function reflect101(i, n) {
    if (n === 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * (n - 1) - i;
    return i;
}

/** cv2.GaussianBlur(q, (0, 0), sigma) en float32 : noyau 2·round(4σ)+1, miroir 101.
 *  Noyau symétrique : les deux pixels à même distance sont additionnés d'abord. */
export function gaussianBlur(q, w, h, sigma) {
    const n = (Math.round(sigma * 8 + 1)) | 1, r = n >> 1, k = new Float64Array(n);
    let sum = 0;
    for (let i = 0; i < n; i++) { k[i] = Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)); sum += k[i]; }
    for (let i = 0; i < n; i++) k[i] /= sum;
    const kc = k[r], ks = k.slice(r + 1);                 // ks[d − 1] : poids à la distance d
    const tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    const xi = new Int32Array(w + 2 * r);
    for (let i = 0; i < xi.length; i++) xi[i] = reflect101(i - r, w);
    for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = r; x < w - r; x++) {                    // intérieur : sans table
            const p = row + x;
            let s = kc * q[p];
            for (let d = 1; d <= r; d++) s += ks[d - 1] * (q[p - d] + q[p + d]);
            tmp[p] = s;
        }
        for (let x = 0; x < w; x++) {
            if (x === r && w - r > r) { x = w - r - 1; continue; }
            let s = kc * q[row + x];
            for (let d = 1; d <= r; d++) s += ks[d - 1] * (q[row + xi[x + r - d]] + q[row + xi[x + r + d]]);
            tmp[row + x] = s;
        }
    }
    const yi = new Int32Array(h + 2 * r);
    for (let i = 0; i < yi.length; i++) yi[i] = reflect101(i - r, h) * w;
    const acc = new Float64Array(w);
    for (let y = 0; y < h; y++) {
        const c = y * w;
        for (let x = 0; x < w; x++) acc[x] = kc * tmp[c + x];
        for (let d = 1; d <= r; d++) {
            const kd = ks[d - 1], up = yi[y + r - d], dn = yi[y + r + d];
            for (let x = 0; x < w; x++) acc[x] += kd * (tmp[up + x] + tmp[dn + x]);
        }
        out.set(acc, c);
    }
    return out;
}

/** cv2.erode (isMax = false) / cv2.dilate (true), carré de côté n, pixels hors image ignorés. */
export function morph(q, w, h, n, isMax) {
    const r = n >> 1, tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
            let v = q[row + x];
            const a = Math.max(0, x - r), b = Math.min(w - 1, x + r);
            for (let j = a; j <= b; j++) { const u = q[row + j]; if (isMax ? u > v : u < v) v = u; }
            tmp[row + x] = v;
        }
    }
    for (let y = 0; y < h; y++) {
        const a = Math.max(0, y - r), b = Math.min(h - 1, y + r);
        for (let x = 0; x < w; x++) {
            let v = tmp[y * w + x];
            for (let j = a; j <= b; j++) { const u = tmp[j * w + x]; if (isMax ? u > v : u < v) v = u; }
            out[y * w + x] = v;
        }
    }
    return out;
}

// Réseau de tri de Batcher (pair-impair) pour kk valeurs, réduit aux
// comparateurs dont dépend l'élément du milieu (9 : 24, 25 : 113 comparateurs)
function medianNet(kk) {
    let N = 1;
    while (N < kk) N <<= 1;
    const c = [];
    for (let p = 1; p < N; p <<= 1) {
        for (let k = p; k >= 1; k >>= 1) {
            for (let j = k % p; j <= N - 1 - k; j += 2 * k) {
                for (let i = 0; i <= Math.min(k - 1, N - j - k - 1); i++) {
                    if (Math.floor((i + j) / (2 * p)) === Math.floor((i + j + k) / (2 * p))) c.push([i + j, i + j + k]);
                }
            }
        }
    }
    const need = new Set([kk >> 1]), keep = [];
    for (let t = c.length - 1; t >= 0; t--) {
        const [a, b] = c[t];
        if (need.has(a) || need.has(b)) { keep.push(c[t]); need.add(a); need.add(b); }
    }
    // comparateurs avec un élément de remplissage (+∞, indice ≥ kk) : sans effet
    return Int8Array.from(keep.reverse().filter(([a, b]) => a < kk && b < kk).flat());
}
// Fonction (q, out, w, h) déroulée pour le réseau : valeurs dans des variables
// locales, échanges sans tableau (≈ 1,7× plus rapide qu'un tri par pixel).
// Code engendré ici à partir du réseau, une fois au chargement du module.
function medianKernel(k) {
    const kk = k * k, r = k >> 1, net = medianNet(kk), L = [];
    L.push('const xs = new Int32Array(w + ' + 2 * r + ');');
    L.push('for (let i = 0; i < xs.length; i++) xs[i] = Math.min(w - 1, Math.max(0, i - ' + r + '));');
    L.push('for (let y = 0; y < h; y++) {');
    for (let j = 0; j < k; j++) L.push(`const r${j} = Math.min(h - 1, Math.max(0, y + ${j - r})) * w;`);
    L.push('for (let x = 0; x < w; x++) {');
    for (let j = 0; j < k; j++) for (let i = 0; i < k; i++) L.push(`let v${j * k + i} = q[r${j} + xs[x + ${i}]];`);
    L.push('let t;');
    for (let i = 0; i < net.length; i += 2) {
        const a = net[i], b = net[i + 1];
        L.push(`if (v${a} > v${b}) { t = v${a}; v${a} = v${b}; v${b} = t; }`);
    }
    L.push(`out[y * w + x] = v${kk >> 1};`, '}', '}');
    return new Function('q', 'out', 'w', 'h', L.join('\n'));
}
const MEDIAN_KERNEL = { 3: medianKernel(3), 5: medianKernel(5) };

/** cv2.medianBlur(q, k) en float32 (k = 3 ou 5), bords répétés. */
export function medianBlur(q, w, h, k) {
    const out = new Float32Array(w * h);
    MEDIAN_KERNEL[k](q, out, w, h);
    return out;
}

/** cv2.boxFilter(q, -1, (3, 3), normalize=False) : somme 3×3, miroir 101. */
export function boxSum3(q, w, h) {
    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            let s = 0;
            for (let dy = -1; dy <= 1; dy++) {
                const row = reflect101(y + dy, h) * w;
                for (let dx = -1; dx <= 1; dx++) s += q[row + reflect101(x + dx, w)];
            }
            out[y * w + x] = s;
        }
    }
    return out;
}

/** cv2.resize INTER_LINEAR (centres de pixels, bords répétés). */
export function resizeLinear(src, sw, sh, dw, dh) {
    const axis = (n, gn) => {
        const i0 = new Int32Array(n), i1 = new Int32Array(n), f = new Float32Array(n), sc = gn / n;
        for (let i = 0; i < n; i++) {
            const s = (i + 0.5) * sc - 0.5;
            let j = Math.floor(s), t = s - j;
            if (s < 0) { j = 0; t = 0; }
            if (j >= gn - 1) { j = gn - 1; t = 0; }
            i0[i] = j; i1[i] = Math.min(j + 1, gn - 1); f[i] = t;
        }
        return { i0, i1, f };
    };
    const ax = axis(dw, sw), ay = axis(dh, sh), out = new Float32Array(dw * dh);
    for (let y = 0; y < dh; y++) {
        const r0 = ay.i0[y] * sw, r1 = ay.i1[y] * sw, fy = ay.f[y];
        for (let x = 0; x < dw; x++) {
            const fx = ax.f[x], x0 = ax.i0[x], x1 = ax.i1[x];
            out[y * dw + x] = (src[r0 + x0] * (1 - fx) + src[r0 + x1] * fx) * (1 - fy)
                            + (src[r1 + x0] * (1 - fx) + src[r1 + x1] * fx) * fy;
        }
    }
    return out;
}

/** cv2.resize INTER_AREA en réduction : moyenne pondérée par la surface couverte. */
export function resizeArea(src, sw, sh, dw, dh) {
    const fx = sw / dw, fy = sh / dh;
    if (Number.isInteger(fx) && Number.isInteger(fy)) {   // facteur entier : moyenne de blocs
        const out = new Float32Array(dw * dh), inv = 1 / (fx * fy);
        for (let y = 0; y < dh; y++) {
            for (let yy = y * fy; yy < (y + 1) * fy; yy++) {
                const r = yy * sw;
                for (let x = 0; x < dw; x++) {
                    let s = 0;
                    for (let xx = x * fx; xx < (x + 1) * fx; xx++) s += src[r + xx];
                    out[y * dw + x] += s;
                }
            }
            for (let x = 0; x < dw; x++) out[y * dw + x] *= inv;
        }
        return out;
    }
    const axis = (n, sn) => {
        const sc = sn / n, list = [];
        for (let i = 0; i < n; i++) {
            const a = i * sc, b = a + sc, w = [];
            for (let j = Math.floor(a); j < Math.min(sn, Math.ceil(b)); j++) {
                const c = Math.min(b, j + 1) - Math.max(a, j);
                if (c > 1e-9) w.push([j, c / sc]);
            }
            list.push(w);
        }
        return list;
    };
    const ax = axis(dw, sw), ay = axis(dh, sh), tmp = new Float32Array(dw * sh), out = new Float32Array(dw * dh);
    for (let y = 0; y < sh; y++) {
        for (let x = 0; x < dw; x++) {
            let s = 0;
            for (const [j, c] of ax[x]) s += c * src[y * sw + j];
            tmp[y * dw + x] = s;
        }
    }
    for (let y = 0; y < dh; y++) {
        for (let x = 0; x < dw; x++) {
            let s = 0;
            for (const [j, c] of ay[y]) s += c * tmp[j * dw + x];
            out[y * dw + x] = s;
        }
    }
    return out;
}

/**
 * Test |q − médiane k×k| > thr (cv2.medianBlur, bords répétés) sans calculer la
 * médiane partout : elle est toujours comprise entre la plus petite et la plus
 * grande des médianes des k colonnes de la fenêtre (chaque colonne a au moins
 * (k+1)/2 valeurs sous sa médiane, soit au moins (k²+1)/2 sous la plus grande).
 * Si q est à moins de thr de ces deux bornes, le test est faux ; sinon la
 * médiane exacte est calculée. -> { far (Uint8Array), med (Float32Array, juste
 * là où far) }. Même résultat que medianBlur suivi du test.
 */
export function medianFar(q, w, h, k, thr) {
    const r = k >> 1, n = w * h, col = new Float32Array(n), far = new Uint8Array(n), med = new Float32Array(n);
    const v = new Float32Array(k), win = new Float32Array(k * k), mid = (k * k) >> 1;
    const ins = (a, m) => {                                  // tri par insertion (petit tableau)
        for (let i = 1; i < m; i++) {
            const t = a[i];
            let j = i - 1;
            while (j >= 0 && a[j] > t) { a[j + 1] = a[j]; j--; }
            a[j + 1] = t;
        }
    };
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            for (let j = 0; j < k; j++) v[j] = q[Math.min(h - 1, Math.max(0, y + j - r)) * w + x];
            ins(v, k);
            col[y * w + x] = v[r];
        }
    }
    for (let y = 0; y < h; y++) {
        const row = y * w;
        for (let x = 0; x < w; x++) {
            let lo = Infinity, hi = -Infinity;
            for (let i = -r; i <= r; i++) {
                const c = col[row + Math.min(w - 1, Math.max(0, x + i))];
                if (c < lo) lo = c;
                if (c > hi) hi = c;
            }
            const p = q[row + x];
            if (Math.abs(p - lo) <= thr && Math.abs(p - hi) <= thr) continue;
            let c = 0;
            for (let j = -r; j <= r; j++) {
                const rr = Math.min(h - 1, Math.max(0, y + j)) * w;
                for (let i = -r; i <= r; i++) win[c++] = q[rr + Math.min(w - 1, Math.max(0, x + i))];
            }
            ins(win, k * k);
            med[row + x] = win[mid];
            if (Math.abs(p - win[mid]) > thr) far[row + x] = 1;
        }
    }
    return { far, med };
}
