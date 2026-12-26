// Broadcast scopes over a still (React UI 1.0's BroadcastScopesDock, recomputed): luma waveform, RGB parade
// and a Cb/Cr vectorscope with the skin-tone line. Pure functions over RGBA pixels so they can be tested.
//
// What changed from 1.0:
//   - 1.0 drew the vectorscope targets and the skin line with sin/cos swapped (clockwise from straight up),
//     which puts the skin line in the green-blue quadrant. Here every angle is measured counter-clockwise from
//     +Cb with +Cr up, and the 75 % bar targets are COMPUTED from the bar colours, so they cannot disagree
//     with the trace.
//   - 1.0's "skin alignment" was multiplied by 2.2 and clamped to 65-99 %, so it never read below 65 %. Here it
//     is the plain share of coloured samples within ±15° of the skin line.
//   - 1.0 redrew on every animation frame; a still only needs drawing when it changes.
//
// Scale: full-range 8-bit values shown as 0-100 %, which is what the preview JPEG/PNG holds (no studio swing).

export const SKIN_DEG = 123;           // the I-line: skin of every complexion sits near this hue
export const SKIN_TOL_DEG = 15;           // 1.0's band; measured swatches from pale to deep sit at 123-144°
const CHROMA_MIN = 6;                  // samples greyer than this (of 128) have no meaningful hue

/** BT.709 chroma of 8-bit RGB, each in -128..128. */
export function cbcr(r: number, g: number, b: number): [number, number] {
  return [-0.114572 * r - 0.385428 * g + 0.5 * b, 0.5 * r - 0.454153 * g - 0.045847 * b];
}
export const luma = (r: number, g: number, b: number): number => 0.2126 * r + 0.7152 * g + 0.0722 * b;

/** Hue angle in degrees, counter-clockwise from +Cb with +Cr up, 0..360. */
export function hueDeg(cb: number, cr: number): number {
  const a = (Math.atan2(cr, cb) * 180) / Math.PI;
  return a < 0 ? a + 360 : a;
}

/** Where the 75 % colour bars land (computed, not a table). */
export const BAR_TARGETS = ([
  ['R', [191, 0, 0]], ['Yl', [191, 191, 0]], ['G', [0, 191, 0]],
  ['Cy', [0, 191, 191]], ['B', [0, 0, 191]], ['Mg', [191, 0, 191]],
] as Array<[string, [number, number, number]]>).map(([label, rgb]) => { const [cb, cr] = cbcr(...rgb); return { label, cb, cr }; });

/**
 * Hit counts for the three scope kinds.
 * `data` is RGBA bytes, `w`×`h`; `wave` is w*256 (luma per column), each `parade` plane w*256, `vec` VEC*VEC.
 */
export const VEC = 128;
export interface ScopeStats { min: number; max: number; avg: number; clipHiPct: number; clipLoPct: number; skinPct: number | null; samples: number }
export interface ScopeCounts { wave: Uint32Array; parade: [Uint32Array, Uint32Array, Uint32Array]; vec: Uint32Array; w: number; stats: ScopeStats | null }
export function analyse(data: Uint8ClampedArray | Uint8Array, w: number, h: number): ScopeCounts {
  const wave = new Uint32Array(w * 256);
  const parade: ScopeCounts['parade'] = [new Uint32Array(w * 256), new Uint32Array(w * 256), new Uint32Array(w * 256)];
  const vec = new Uint32Array(VEC * VEC);
  let lo = 255; let hi = 0; let sum = 0; let n = 0; let clipHi = 0; let clipLo = 0; let coloured = 0; let onSkin = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = (y * w + x) * 4;
      if (data[i + 3] === 0) continue;
      const r = data[i]!; const g = data[i + 1]!; const b = data[i + 2]!;
      const l = luma(r, g, b);
      const li = Math.round(l);
      wave[x * 256 + li]! += 1;
      parade[0][x * 256 + r]! += 1; parade[1][x * 256 + g]! += 1; parade[2][x * 256 + b]! += 1;
      if (l < lo) lo = l;
      if (l > hi) hi = l;
      if (li >= 254) clipHi += 1;
      if (li <= 1) clipLo += 1;
      sum += l; n += 1;
      const [cb, cr] = cbcr(r, g, b);
      const vx = Math.max(0, Math.min(VEC - 1, Math.round(((cb + 128) / 256) * (VEC - 1))));
      const vy = Math.max(0, Math.min(VEC - 1, Math.round(((128 - cr) / 256) * (VEC - 1))));
      vec[vy * VEC + vx]! += 1;
      if (Math.hypot(cb, cr) >= CHROMA_MIN) {
        coloured += 1;
        let d = Math.abs(hueDeg(cb, cr) - SKIN_DEG);
        if (d > 180) d = 360 - d;
        if (d <= SKIN_TOL_DEG) onSkin += 1;
      }
    }
  }
  const pct = (v: number) => Math.round((v / 255) * 100);
  return {
    wave, parade, vec, w,
    stats: n ? {
      min: pct(lo), max: pct(hi), avg: pct(sum / n),
      clipHiPct: (clipHi / n) * 100, clipLoPct: (clipLo / n) * 100,
      skinPct: coloured ? (onSkin / coloured) * 100 : null,
      samples: n,
    } : null,
  };
}

/** Paints a hit-count field into RGBA (log-scaled phosphor), `rgb` the trace colour. */
export function phosphor(out: Uint8ClampedArray, counts: Uint32Array, rgb: readonly [number, number, number], gain = 1): void {
  let max = 0;
  for (let k = 0; k < counts.length; k++) if (counts[k]! > max) max = counts[k]!;
  if (!max) return;
  const norm = 1 / Math.log1p(max);
  for (let k = 0; k < counts.length; k++) {
    const c = counts[k];
    if (!c) continue;
    const a = Math.min(1, Math.log1p(c) * norm * 1.25 * gain);
    const j = k * 4;
    out[j] = Math.min(255, out[j]! + rgb[0] * a);
    out[j + 1] = Math.min(255, out[j + 1]! + rgb[1] * a);
    out[j + 2] = Math.min(255, out[j + 2]! + rgb[2] * a);
    out[j + 3] = 255;
  }
}

/** Transposes a column-major (w × 256, value-major per column) count field into a 256-row raster, top = 255. */
export function columnsToRaster(counts: Uint32Array, w: number): Uint32Array {
  const out = new Uint32Array(w * 256);
  for (let x = 0; x < w; x++) {
    const base = x * 256;
    for (let v = 0; v < 256; v++) {
      const c = counts[base + v];
      if (c) out[(255 - v) * w + x] = c;
    }
  }
  return out;
}
