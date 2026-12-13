// Exact JavaScript port of signbridge/features.py + realtime.Segmenter.
// A frame is a Float32Array(67*3) laid out [point][xyz]; NaN = missing.
// Parity with the Python implementation is checked by web/test/parity.mjs.

export const NUM_POSE = 25, NUM_HAND = 21, LH = 25, RH = 46, NP = 67;
export const FEATURE_DIM = NP * 3 + 2 * NUM_HAND * 3 + NP * 3 + 2; // 530
const L_SH = 11, R_SH = 12;

const fin = Number.isFinite;

function median(a) {
  const s = [...a].sort((x, y) => x - y), n = s.length;
  return n % 2 ? s[(n - 1) >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

// numpy.round: half to even
function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function resample(seq, length) {
  const T = seq.length;
  if (T === length || T === 0) return seq;
  const out = [];
  for (let i = 0; i < length; i++) {
    const v = length === 1 ? 0 : (i * (T - 1)) / (length - 1);
    out.push(seq[roundHalfEven(v)]);
  }
  return out;
}

export const fitLength = (seq, maxLen) => (seq.length > maxLen ? resample(seq, maxLen) : seq);

export function trimIdle(seq, pad = 2) {
  const has = seq.map(f => { for (let p = NUM_POSE; p < NP; p++) if (fin(f[p * 3])) return true; return false; });
  const first = has.indexOf(true);
  if (first < 0) return seq;
  const last = has.lastIndexOf(true);
  return seq.slice(Math.max(first - pad, 0), last + pad + 1);
}

function normalizeBody(seq) {
  const T = seq.length;
  let cx = 0, cy = 0, cz = 0, nValid = 0;
  const widths = [];
  for (const f of seq) {
    let ok = true;
    for (const p of [L_SH, R_SH]) for (let k = 0; k < 3; k++) if (!fin(f[p * 3 + k])) ok = false;
    if (!ok) continue;
    nValid++;
    cx += (f[L_SH * 3] + f[R_SH * 3]) / 2;
    cy += (f[L_SH * 3 + 1] + f[R_SH * 3 + 1]) / 2;
    cz += (f[L_SH * 3 + 2] + f[R_SH * 3 + 2]) / 2;
    widths.push(Math.hypot(f[L_SH * 3] - f[R_SH * 3], f[L_SH * 3 + 1] - f[R_SH * 3 + 1]));
  }
  let center, width;
  if (nValid) {
    center = [cx / nValid, cy / nValid, cz / nValid];
    width = median(widths);
  } else {
    const s = [0, 0, 0], c = [0, 0, 0];
    for (const f of seq) for (let p = 0; p < NP; p++) for (let k = 0; k < 3; k++) {
      const v = f[p * 3 + k]; if (fin(v)) { s[k] += v; c[k]++; }
    }
    center = s.map((v, k) => (c[k] ? v / c[k] : 0));
    width = 0;
  }
  if (!(width > 1e-3)) width = 0.25;
  return seq.map(f => {
    const g = new Float32Array(NP * 3);
    for (let i = 0; i < NP * 3; i++) g[i] = (f[i] - center[i % 3]) / width;
    return g;
  });
}

export function buildFeatures(seq) {
  const T = seq.length;
  const out = new Float32Array(T * FEATURE_DIM);
  if (!T) return out;
  const body = normalizeBody(seq);
  for (let t = 0; t < T; t++) {
    const b = body[t], o = t * FEATURE_DIM;
    let j = 0;
    for (let i = 0; i < NP * 3; i++) out[o + j++] = b[i];
    for (const s of [LH, RH]) {
      const wx = b[s * 3], wy = b[s * 3 + 1], wz = b[s * 3 + 2];
      let size = Math.hypot(b[(s + 9) * 3] - wx, b[(s + 9) * 3 + 1] - wy);
      if (!(fin(size) && size > 1e-4)) size = 1;
      for (let p = 0; p < NUM_HAND; p++) {
        out[o + j++] = (b[(s + p) * 3] - wx) / size;
        out[o + j++] = (b[(s + p) * 3 + 1] - wy) / size;
        out[o + j++] = (b[(s + p) * 3 + 2] - wz) / size;
      }
    }
    for (let i = 0; i < NP * 3; i++) out[o + j++] = t === 0 ? 0 : b[i] - body[t - 1][i];
    for (const s of [LH, RH]) {
      let all = true;
      for (let p = 0; p < NUM_HAND; p++) if (!fin(seq[t][(s + p) * 3])) { all = false; break; }
      out[o + j++] = all ? 1 : 0;
    }
  }
  for (let i = 0; i < out.length; i++) {
    const v = out[i];
    out[i] = fin(v) ? Math.max(-10, Math.min(10, v)) : 0;
  }
  return out;
}

// ---------------------------------------------------------------- segmenter
export class Segmenter {
  constructor({ startFrames = 3, endFrames = 6, minFrames = 8, maxFrames = 90, stillThresh = 0.004 } = {}) {
    Object.assign(this, { startFrames, endFrames, minFrames, maxFrames, stillThresh });
    this.prev = null;
    this.reset();
  }
  reset() { this.buf = []; this.active = false; this.seen = 0; this.quiet = 0; }
  motion(f) {
    const w = [[f[LH * 3], f[LH * 3 + 1]], [f[RH * 3], f[RH * 3 + 1]]];
    if (!this.prev) { this.prev = w; return 0; }
    const ds = [];
    for (let i = 0; i < 2; i++) {
      const d = Math.hypot(w[i][0] - this.prev[i][0], w[i][1] - this.prev[i][1]);
      if (fin(d)) ds.push(d);
      if (fin(w[i][0]) && fin(w[i][1])) this.prev[i] = w[i];
    }
    return ds.length ? ds.reduce((a, b) => a + b) / ds.length : 0;
  }
  push(f) {
    let hands = false;
    for (let p = NUM_POSE; p < NP; p++) if (fin(f[p * 3])) { hands = true; break; }
    const moving = this.motion(f) > this.stillThresh;
    if (!this.active) {
      this.seen = hands ? this.seen + 1 : 0;
      this.buf.push(f);
      this.buf = this.buf.slice(-this.startFrames);
      if (this.seen >= this.startFrames) { this.active = true; this.quiet = 0; }
      return null;
    }
    this.buf.push(f);
    this.quiet = hands && moving ? 0 : this.quiet + 1;
    if (!(this.quiet >= this.endFrames || this.buf.length >= this.maxFrames)) return null;
    const seg = this.buf.slice(0, this.buf.length - Math.min(this.quiet, this.buf.length - 1));
    this.reset();
    return seg.length >= this.minFrames ? seg : null;
  }
}

// ---------------------------------------------------------------- gloss -> text
const PRON = { ME: 'I', 'IX-1': 'I', MY: 'my', YOU: 'you', 'IX-2': 'you', HE: 'he', SHE: 'she', 'IX-3': 'they', WE: 'we', THEY: 'they' };
const QUESTION = new Set(['WHAT', 'WHERE', 'WHO', 'WHY', 'HOW', 'WHEN', 'WHICH']);
export function glossToText(glosses) {
  if (!glosses.length) return '';
  const words = [];
  for (let g of glosses) {
    g = g.trim().toUpperCase();
    if (words.length && words[words.length - 1].toUpperCase() === g) continue;
    words.push(PRON[g] ?? g.replace(/[-_]/g, ' ').toLowerCase());
  }
  let text = words.join(' ').replace(/\bi\b/g, 'I');
  text = text[0].toUpperCase() + text.slice(1);
  return text + (glosses.some(g => QUESTION.has(g.toUpperCase())) ? '?' : '.');
}
