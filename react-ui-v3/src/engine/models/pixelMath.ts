// Pure image <-> screen mapping for the preview (P5D). CSS pixels in, CSS pixels out; the backing-store
// DPR is applied once by toBacking, never to a point that is already in CSS pixels.
//
// box   : the CSS rect the oriented image is drawn into, {left, top, width, height}
// W, H  : the source image size before rotation
// rot   : clockwise quarter turns of the container, 0 | 90 | 180 | 270
// crop  : visible part of the oriented image as fractions {x, y, w, h} in [0,1]; zoom is a smaller crop

export interface Point { x: number; y: number }
export interface Rect { left: number; top: number; width: number; height: number }
export interface Crop { x: number; y: number; w: number; h: number }

const ROTS = [0, 90, 180, 270];
const FULL: Crop = { x: 0, y: 0, w: 1, h: 1 };
const finitePos = (v: number | null | undefined): v is number => Number.isFinite(v) && (v as number) > 0;

function valid(box: Rect | null | undefined, W: number, H: number, rot: number, crop: Crop | null | undefined): box is Rect {
  return !!box && finitePos(box?.width) && finitePos(box?.height) && finitePos(W) && finitePos(H)
    && ROTS.includes(rot) && !!crop && [crop.x, crop.y, crop.w, crop.h].every(Number.isFinite)
    && crop.w > 0 && crop.h > 0 && crop.x >= 0 && crop.y >= 0 && crop.x + crop.w <= 1 + 1e-9 && crop.y + crop.h <= 1 + 1e-9;
}

// Oriented-fraction (fx, fy) in [0,1] of the full oriented image -> source-image pixel (continuous, edge coords).
const fracToSource = (fx: number, fy: number, W: number, H: number, rot: number): Point => {
  if (rot === 90) return { x: fy * W, y: (1 - fx) * H };
  if (rot === 180) return { x: (1 - fx) * W, y: (1 - fy) * H };
  if (rot === 270) return { x: (1 - fy) * W, y: fx * H };
  return { x: fx * W, y: fy * H };
};

// Inverse of fracToSource.
const sourceToFrac = (u: number, v: number, W: number, H: number, rot: number) => {
  if (rot === 90) return { fx: 1 - v / H, fy: u / W };
  if (rot === 180) return { fx: 1 - u / W, fy: 1 - v / H };
  if (rot === 270) return { fx: v / H, fy: 1 - u / W };
  return { fx: u / W, fy: v / H };
};

/** Source-image point under a CSS point, or null when it falls outside the visible image (half-open [0,W)x[0,H)). */
export function screenToImage(p: Point, box: Rect | null | undefined, W: number, H: number, rot = 0, crop: Crop = FULL): Point | null {
  if (!valid(box, W, H, rot, crop) || !Number.isFinite(p?.x) || !Number.isFinite(p?.y)) return null;
  const fx = crop.x + ((p.x - box.left) / box.width) * crop.w;
  const fy = crop.y + ((p.y - box.top) / box.height) * crop.h;
  if (fx < 0 || fy < 0 || fx >= 1 || fy >= 1) return null;
  const s = fracToSource(fx, fy, W, H, rot);
  if (s.x < 0 || s.y < 0 || s.x >= W || s.y >= H) return null;
  return s;
}

/** CSS point of a source-image point (inverse of screenToImage); null when outside the image or the crop. */
export function imageToScreen(s: Point, box: Rect | null | undefined, W: number, H: number, rot = 0, crop: Crop = FULL): Point | null {
  if (!valid(box, W, H, rot, crop) || !Number.isFinite(s?.x) || !Number.isFinite(s?.y)) return null;
  if (s.x < 0 || s.y < 0 || s.x >= W || s.y >= H) return null;
  const { fx, fy } = sourceToFrac(s.x, s.y, W, H, rot);
  const cx = (fx - crop.x) / crop.w;
  const cy = (fy - crop.y) / crop.h;
  if (cx < 0 || cy < 0 || cx >= 1 || cy >= 1) return null;
  return { x: box.left + cx * box.width, y: box.top + cy * box.height };
}

// The engine never sends a raw frame wider than this (Viewport asks for it), so a picture exactly this wide may be a reduced one.
export const RAW_WIDTH = 1280;

/**
 * The size of the FRAME a loaded picture shows, which is the space the engine reads masks and zones in. `media` is the clip's own
 * width and height as stored; a phone clip is stored lying down, so the picture says which way up it is.
 */
export function frameSize(w: number, h: number, media: { width?: number | null; height?: number | null } | null | undefined): { w: number; h: number } {
  const [a, b] = [Number(media?.width), Number(media?.height)];
  if (w !== RAW_WIDTH || !finitePos(a) || !finitePos(b)) return { w, h };
  const [mw, mh] = (w >= h) === (a >= b) ? [a, b] : [b, a];
  // The same shape, only larger: anything else is not a reduced copy of this clip.
  return mw > w && Math.abs((h * mw) / w - mh) <= mw / w + 1 ? { w: mw, h: mh } : { w, h };
}

/** Largest rect of the oriented image (rotated W×H) that fits inside a box, centred (letterbox). */
export function fitRect(W: number, H: number, rot: number, boxW: number, boxH: number): Rect | null {
  if (!finitePos(W) || !finitePos(H) || !finitePos(boxW) || !finitePos(boxH) || !ROTS.includes(rot)) return null;
  const [w, h] = rot === 90 || rot === 270 ? [H, W] : [W, H];
  const k = Math.min(boxW / w, boxH / h);
  const width = w * k;
  const height = h * k;
  return { left: (boxW - width) / 2, top: (boxH - height) / 2, width, height };
}

/** The one place DPR scales a CSS point into backing-store pixels. */
export function toBacking(p: Point, dpr: number): Point | null {
  if (!finitePos(dpr) || !Number.isFinite(p?.x) || !Number.isFinite(p?.y)) return null;
  return { x: p.x * dpr, y: p.y * dpr };
}
