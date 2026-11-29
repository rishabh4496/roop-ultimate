// Finding the bitmap that is actually on screen (loupe, snapshot) and turning it into pixels.
// Displayed bitmaps are marked `data-pv-src`: orig | swap | ref. A stage in a wipe layout carries
// `data-pv-wipe` (+ `data-pv-orient`, and the live `--pv-wipe` percentage); there `orig`/`ref` are side A
// and `swap` is side B.

const srcSize = (el) => ({ w: el.naturalWidth || el.videoWidth || 0, h: el.naturalHeight || el.videoHeight || 0 });

/** The visible source bitmap under (x, y) in `scope`, with its stage; null when there is none. */
export function pickSource(scope, x, y) {
  const stage = scope?.querySelector('[data-pv-stage]:not(.pv-hide)');
  if (!stage) return null;
  const list = Array.from(stage.querySelectorAll('[data-pv-src]'));
  if (!list.length) return null;
  const swap = list.find((el) => el.dataset.pvSrc === 'swap');
  const other = list.find((el) => el.dataset.pvSrc !== 'swap');
  if (!swap || !other) return { el: list[0], stage };
  if (stage.dataset.pvWipe == null) return { el: other, stage };   // the held "peek" original lies on top of the swap
  const r = stage.getBoundingClientRect();
  const horizontal = stage.dataset.pvOrient === 'h';
  const f = x == null || !r.width ? 1 : horizontal ? (y - r.top) / r.height : (x - r.left) / r.width;
  const value = parseFloat(stage.style.getPropertyValue('--pv-wipe'));
  const wipe = Number.isFinite(value) ? value : 50;
  return { el: wipe < 100 && f * 100 >= wipe ? swap : other, stage };
}

let probe = null;
/** The RGB of one source pixel, or null when the browser refuses to read it (tainted canvas). */
export function readPixel(el, px, py) {
  try {
    probe ||= document.createElement('canvas');
    probe.width = 1; probe.height = 1;
    const g = probe.getContext('2d', { willReadFrequently: true });
    g.drawImage(el, px, py, 1, 1, 0, 0, 1, 1);
    const d = g.getImageData(0, 0, 1, 1).data;
    return [d[0], d[1], d[2]];
  } catch { return null; }
}

const toBlob = (canvas) => new Promise((resolve, reject) => {
  try { canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('The browser could not encode the frame'))), 'image/png'); } catch (e) { reject(e); }
});

/**
 * The shown frame as a PNG blob. `pane` is the quad pane (orig | swap | diff | mask) when in Quad; otherwise
 * the bitmap under the last pointer position is used.
 */
export async function captureBlob(root, { pane = null, x = null, y = null } = {}) {
  if (pane === 'mask') throw new Error('The mask pane has nothing to snapshot - pick another pane');
  const scope = pane ? root.querySelector(`[data-pv-pane="${pane}"]`) : root;
  if (pane === 'diff') {
    const a = scope?.querySelector('[data-pv-diff="a"]');
    const b = scope?.querySelector('[data-pv-diff="b"]');
    const sz = b && srcSize(b);
    if (!a || !sz?.w) throw new Error('No frame to capture yet');
    const c = document.createElement('canvas');
    c.width = sz.w; c.height = sz.h;
    const g = c.getContext('2d');
    g.drawImage(a, 0, 0, sz.w, sz.h);
    g.globalCompositeOperation = 'difference';
    g.filter = 'brightness(2.2)';
    g.drawImage(b, 0, 0, sz.w, sz.h);
    return toBlob(c);
  }
  const hit = pickSource(scope, x, y);
  const sz = hit && srcSize(hit.el);
  if (!sz?.w) throw new Error('No frame to capture yet');
  const c = document.createElement('canvas');
  c.width = sz.w; c.height = sz.h;
  c.getContext('2d').drawImage(hit.el, 0, 0, sz.w, sz.h);
  return toBlob(c);
}

export function downloadBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url; a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}

export const canCopyImage = () => typeof ClipboardItem !== 'undefined' && !!navigator.clipboard?.write;

export const copyBlob = (blob) => navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
