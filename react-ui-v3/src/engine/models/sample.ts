// Finding the bitmap that is actually on screen (loupe, snapshot) and turning it into pixels.
// Displayed bitmaps are marked `data-pv-src`: orig | swap | ref. A stage in a wipe layout carries
// `data-pv-wipe` (+ `data-pv-orient`, and the live `--pv-wipe` percentage); there `orig`/`ref` are side A
// and `swap` is side B.

type Bitmap = HTMLImageElement | HTMLVideoElement | HTMLCanvasElement;
const srcSize = (el: Bitmap) => {
  const s = el as Partial<HTMLImageElement & HTMLVideoElement>;
  return { w: s.naturalWidth || s.videoWidth || s.width || 0, h: s.naturalHeight || s.videoHeight || s.height || 0 };
};

/** How much the difference views amplify |original - swap|. */
export const DIFF_GAIN = 2.2;

/** |a - b| x DIFF_GAIN, or `a` with `b` laid over it at `alpha`, as a canvas of b's size. */
function compose(a: Bitmap | null | undefined, b: Bitmap, { mix, alpha = 1 }: { mix?: string; alpha?: number }): HTMLCanvasElement | null {
  const sz = srcSize(b);
  if (!a || !sz.w) return null;
  const c = document.createElement('canvas');
  c.width = sz.w; c.height = sz.h;
  const g = c.getContext('2d', { willReadFrequently: true })!;
  g.drawImage(a, 0, 0, sz.w, sz.h);
  if (mix === 'blend') {
    g.globalAlpha = alpha;
    g.drawImage(b, 0, 0, sz.w, sz.h);
    return c;
  }
  g.globalCompositeOperation = 'difference';
  g.drawImage(b, 0, 0, sz.w, sz.h);
  // The gain is a second pass: a filter set before the difference would brighten `b` alone.
  const out = document.createElement('canvas');
  out.width = sz.w; out.height = sz.h;
  const o = out.getContext('2d', { willReadFrequently: true })!;
  o.filter = `brightness(${DIFF_GAIN})`;
  o.drawImage(c, 0, 0);
  return out;
}

// The loupe asks on every pointer move; the composite only changes with its inputs.
let mixed: { key: string; canvas: HTMLCanvasElement | null } = { key: '', canvas: null };
const urlOf = (el: Bitmap) => { const s = el as Partial<HTMLImageElement>; return s.currentSrc || s.src; };
function composed(stage: HTMLElement, a: Bitmap, b: Bitmap) {
  const mix = stage.dataset.pvMix;
  const alpha = (Number(stage.dataset.pvAlpha) || 0) / 100;
  const key = `${mix}|${alpha}|${urlOf(a)}|${urlOf(b)}`;
  if (mixed.key !== key || !mixed.canvas) mixed = { key, canvas: compose(a, b, { mix, alpha }) };
  return mixed.canvas;
}

/** The visible source bitmap under (x, y) in `scope`, with its stage; null when there is none. */
export function pickSource(scope: ParentNode | null | undefined, x?: number | null, y?: number | null): { el: Bitmap; stage: HTMLElement } | null {
  const stage = scope?.querySelector<HTMLElement>('[data-pv-stage]:not(.pv-hide)');
  if (!stage) return null;
  const list = Array.from(stage.querySelectorAll<Bitmap>('[data-pv-src]'));
  if (!list.length) return null;
  const swap = list.find((el) => el.dataset.pvSrc === 'swap');
  const other = list.find((el) => el.dataset.pvSrc !== 'swap');
  if (!swap || !other) return { el: list[0]!, stage };
  if (stage.dataset.pvMix) {   // alpha blend / difference: the picture on screen is neither bitmap alone
    const canvas = composed(stage, other, swap);
    return canvas ? { el: canvas, stage } : null;
  }
  if (stage.dataset.pvWipe == null) return { el: other, stage };   // the held "peek" original lies on top of the swap
  const r = stage.getBoundingClientRect();
  const horizontal = stage.dataset.pvOrient === 'h';
  const f = x == null || !r.width ? 1 : horizontal ? (y! - r.top) / r.height : (x - r.left) / r.width;
  const value = parseFloat(stage.style.getPropertyValue('--pv-wipe'));
  const wipe = Number.isFinite(value) ? value : 50;
  return { el: wipe < 100 && f * 100 >= wipe ? swap : other, stage };
}

let probe: HTMLCanvasElement | null = null;
/** The RGB of one source pixel, or null when the browser refuses to read it (tainted canvas). */
export function readPixel(el: Bitmap, px: number, py: number): [number, number, number] | null {
  try {
    probe ||= document.createElement('canvas');
    probe.width = 1; probe.height = 1;
    const g = probe.getContext('2d', { willReadFrequently: true })!;
    g.drawImage(el, px, py, 1, 1, 0, 0, 1, 1);
    const d = g.getImageData(0, 0, 1, 1).data;
    return [d[0]!, d[1]!, d[2]!];
  } catch { return null; }
}

const toBlob = (canvas: HTMLCanvasElement) => new Promise<Blob>((resolve, reject) => {
  try { canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('The browser could not encode the frame'))), 'image/png'); } catch (e) { reject(e); }
});

/**
 * The shown frame as a PNG blob. `pane` is the quad pane (orig | swap | diff | mask) when in Quad; otherwise
 * the bitmap under the last pointer position is used.
 */
export async function captureBlob(root: ParentNode, { pane = null, x = null, y = null }: { pane?: string | null; x?: number | null; y?: number | null } = {}): Promise<Blob> {
  if (pane === 'mask') throw new Error('The mask pane has nothing to snapshot - pick another pane');
  const scope = pane ? root.querySelector(`[data-pv-pane="${pane}"]`) : root;
  if (pane === 'diff') {
    const a = scope?.querySelector<Bitmap>('[data-pv-diff="a"]');
    const b = scope?.querySelector<Bitmap>('[data-pv-diff="b"]');
    const sz = b && srcSize(b);
    if (!a || !b || !sz?.w) throw new Error('No frame to capture yet');
    return toBlob(compose(a, b, { mix: 'diff' })!);
  }
  const hit = pickSource(scope, x, y);
  const sz = hit && srcSize(hit.el);
  if (!hit || !sz?.w) throw new Error('No frame to capture yet');
  const c = document.createElement('canvas');
  c.width = sz.w; c.height = sz.h;
  c.getContext('2d')!.drawImage(hit.el, 0, 0, sz.w, sz.h);
  return toBlob(c);
}

export function downloadBlob(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export const canCopyImage = () => typeof ClipboardItem !== 'undefined' && !!navigator.clipboard?.write;

export const copyBlob = (blob: Blob): Promise<void> => navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
