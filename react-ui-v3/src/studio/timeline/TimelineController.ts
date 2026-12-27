import { setTransient, transientStore } from '@state/transientStore';
import type { TimelineProps, TimelineMarker, TimelineKeyframe } from '@state/contracts';

export interface TimelineWindow { start: number; end: number }
type Drag = { kind: 'scrub' | 'in' | 'out' | 'pan' | 'marker' | 'keyframe'; id?: string; start: number; value: number; x: number };
type Theme = { well: string; panel: string; raised: string; line: string; lineStrong: string; text: string; text2: string; text3: string; engrave: string; series1: string; series2: string; series3: string; program: string; ready: string; fontUI: string; fontMono: string };

const clamp = (n: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, n));
const nice = [1, 2, 5];

export function frameToX(frame: number, start: number, end: number, width: number): number {
  return end <= start ? width / 2 : ((frame - start) / (end - start)) * width;
}

export function xToFrame(x: number, start: number, end: number, width: number): number {
  return end <= start || width <= 0 ? Math.round(start) : Math.round(start + (clamp(x, 0, width) / width) * (end - start));
}

export function visibleWindow(start: number, end: number, total: number): TimelineWindow {
  if (total <= 0) return { start: 0, end: 0 };
  const lo = clamp(Math.floor(Math.min(start, end)), 1, total);
  const hi = clamp(Math.ceil(Math.max(start, end)), 1, total);
  return { start: lo, end: hi };
}

export function chooseTickStep(width: number, visibleFrames: number, fps: number): number {
  const target = Math.max(1, (visibleFrames / Math.max(width, 1)) * 88);
  const frameRate = Number.isFinite(fps) && fps > 0 ? fps : 1;
  const rawSeconds = target / frameRate;
  const power = 10 ** Math.floor(Math.log10(Math.max(rawSeconds, 0.001)));
  const seconds = nice.map((n) => n * power).find((n) => n >= rawSeconds) ?? 10 * power;
  return Math.max(1, Math.round(seconds * frameRate));
}

export function frameTimecode(frame: number, fps: number): string {
  if (!Number.isFinite(fps) || fps <= 0 || frame < 1) return 'timecode unavailable';
  const nominal = Math.max(1, Math.round(fps));
  const total = Math.max(0, Math.round(frame - 1));
  const ff = total % nominal;
  const totalSeconds = Math.floor(total / nominal);
  const ss = totalSeconds % 60;
  const mm = Math.floor(totalSeconds / 60) % 60;
  const hh = Math.floor(totalSeconds / 3600);
  return [hh, mm, ss, ff].map((v) => String(v).padStart(2, '0')).join(':');
}

export function snapFrame(frame: number, candidates: readonly number[], tolerance: number): number {
  if (!candidates.length || tolerance < 0) return frame;
  let lo = 0;
  let hi = candidates.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (candidates[mid] < frame) lo = mid + 1;
    else hi = mid;
  }
  const before = candidates[lo - 1];
  const after = candidates[lo];
  const nearest = before === undefined ? after : after === undefined || frame - before <= after - frame ? before : after;
  return nearest !== undefined && Math.abs(nearest - frame) <= tolerance ? nearest : frame;
}

function lowerBound<T extends { frame: number }>(rows: readonly T[], frame: number): number {
  let lo = 0;
  let hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid].frame < frame) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function themeOf(el: HTMLElement): Theme {
  const css = getComputedStyle(el);
  const read = (name: string) => css.getPropertyValue(name).trim();
  return {
    well: read('--well'), panel: read('--panel'), raised: read('--raised'),
    line: read('--line'), lineStrong: read('--line-strong'), text: read('--text'),
    text2: read('--text-2'), text3: read('--text-3'), engrave: read('--engrave'),
    series1: read('--series-1'), series2: read('--series-2'), series3: read('--series-3'),
    program: read('--tally-program'), ready: read('--tally-ready'),
    fontUI: read('--font-ui'), fontMono: read('--font-mono'),
  };
}

export class TimelineController {
  private props: TimelineProps;
  private ctx: CanvasRenderingContext2D;
  private frameId = 0;
  private width = 1;
  private height = 240;
  private dpr = 1;
  private zoom = 1;
  private viewStart = 1;
  private drag: Drag | null = null;
  private range: [number, number];
  private hover: { frame: number; x: number; y: number } | null = null;
  private theme: Theme;
  private images = new Map<number, HTMLImageElement>();
  private failedImages = new Set<number>();
  private imageLru: number[] = [];
  private imageQueue: number[] = [];
  private loading = new Map<number, HTMLImageElement>();
  private observers: Array<() => void> = [];
  private markers: TimelineMarker[] = [];
  private keyframes: TimelineKeyframe[] = [];
  private keyframesByLane = new Map<string, TimelineKeyframe[]>();
  private slider: HTMLElement | null;
  private keyStart: number | null = null;
  private thumbSample: string;
  private thumbGeneration = 0;

  constructor(private canvas: HTMLCanvasElement, props: TimelineProps, private root: HTMLElement, slider: HTMLElement | null) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Timeline canvas needs a 2D context');
    this.ctx = ctx;
    this.props = props;
    this.range = [...props.range];
    this.slider = slider;
    this.theme = themeOf(document.documentElement);
    this.thumbSample = props.thumbUrl(1, 112);
    this.sortRows();
    const resize = new ResizeObserver(() => this.resize());
    resize.observe(root);
    this.observers.push(() => resize.disconnect());
    const chassis = new MutationObserver(() => { this.theme = themeOf(document.documentElement); this.invalidate(); });
    chassis.observe(document.documentElement, { attributes: true, attributeFilter: ['data-chassis'] });
    this.observers.push(() => chassis.disconnect());
    this.observers.push(transientStore.subscribe((s) => s.playheadFrame, () => this.invalidate()));
    root.addEventListener('pointerdown', this.onPointerDown);
    root.addEventListener('pointermove', this.onPointerMove);
    root.addEventListener('pointerup', this.onPointerUp);
    root.addEventListener('pointercancel', this.onPointerCancel);
    root.addEventListener('pointerleave', this.onPointerLeave);
    root.addEventListener('wheel', this.onWheel, { passive: false });
    root.addEventListener('keydown', this.onKeyDown);
    root.addEventListener('keyup', this.onKeyUp);
    this.observers.push(() => {
      root.removeEventListener('pointerdown', this.onPointerDown);
      root.removeEventListener('pointermove', this.onPointerMove);
      root.removeEventListener('pointerup', this.onPointerUp);
      root.removeEventListener('pointercancel', this.onPointerCancel);
      root.removeEventListener('pointerleave', this.onPointerLeave);
      root.removeEventListener('wheel', this.onWheel);
      root.removeEventListener('keydown', this.onKeyDown);
      root.removeEventListener('keyup', this.onKeyUp);
    });
    this.resize();
  }

  update(props: TimelineProps): void {
    const sample = props.thumbUrl(1, 112);
    if (props.frames !== this.props.frames || sample !== this.thumbSample) {
      this.thumbSample = sample;
      this.thumbGeneration += 1;
      this.cancelLoading();
      this.images.clear(); this.imageLru = []; this.imageQueue = []; this.failedImages.clear();
    }
    this.props = props;
    this.range = [...props.range];
    this.sortRows();
    this.viewStart = clamp(this.viewStart, 1, Math.max(1, this.total()));
    this.invalidate();
  }

  destroy(): void {
    cancelAnimationFrame(this.frameId);
    this.thumbGeneration += 1;
    this.cancelLoading();
    this.observers.forEach((dispose) => dispose());
    this.images.clear();
    this.imageQueue.length = 0;
  }

  private cancelLoading(): void {
    for (const image of this.loading.values()) {
      image.onload = null;
      image.onerror = null;
      image.src = '';
    }
    this.loading.clear();
  }

  private total(): number { return Math.max(1, Math.floor(this.props.frames)); }
  private sortRows(): void {
    this.markers = [...this.props.markers].sort((a, b) => a.frame - b.frame);
    this.keyframes = [...this.props.keyframes].sort((a, b) => a.frame - b.frame);
    this.keyframesByLane.clear();
    for (const key of this.keyframes) {
      const lane = this.keyframesByLane.get(key.lane) ?? [];
      lane.push(key);
      this.keyframesByLane.set(key.lane, lane);
    }
  }
  private visibleCount(): number { return Math.max(1, (this.total() - 1) / this.zoom); }
  private viewEnd(): number { return Math.min(this.total(), this.viewStart + this.visibleCount()); }
  private xOf(frame: number): number { return frameToX(frame, this.viewStart, this.viewEnd(), this.width); }
  private frameOf(x: number): number { return clamp(xToFrame(x, this.viewStart, this.viewEnd(), this.width), 1, this.total()); }
  private point(e: PointerEvent): { x: number; y: number } {
    const r = this.canvas.getBoundingClientRect();
    return { x: clamp(e.clientX - r.left, 0, this.width), y: clamp(e.clientY - r.top, 0, this.height) };
  }

  private resize(): void {
    const r = this.canvas.getBoundingClientRect();
    if (!r.width || !r.height) return;
    this.width = r.width;
    this.height = r.height;
    this.dpr = Math.max(1, window.devicePixelRatio || 1);
    this.canvas.width = Math.round(this.width * this.dpr);
    this.canvas.height = Math.round(this.height * this.dpr);
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.invalidate();
  }

  private invalidate = (): void => {
    if (this.frameId) return;
    this.frameId = requestAnimationFrame(() => { this.frameId = 0; this.draw(); });
  };

  private snap(frame: number, ignore?: { kind: 'marker' | 'keyframe'; id?: string }): number {
    const tolerance = 9 * this.visibleCount() / Math.max(this.width, 1);
    const candidates = [Math.min(...this.range), Math.max(...this.range)];
    for (const row of [this.nearestFrame(this.markers, frame, ignore?.kind === 'marker' ? ignore.id : undefined), this.nearestFrame(this.keyframes, frame, ignore?.kind === 'keyframe' ? ignore.id : undefined)]) {
      if (row !== null) candidates.push(row);
    }
    candidates.sort((a, b) => a - b);
    return snapFrame(frame, candidates, tolerance);
  }

  private nearestFrame<T extends { frame: number; id: string }>(rows: readonly T[], frame: number, skip?: string): number | null {
    const at = lowerBound(rows, frame);
    const candidates: number[] = [];
    for (let offset = 0; offset < 3; offset += 1) {
      const before = rows[at - 1 - offset]; const after = rows[at + offset];
      if (before && before.id !== skip) candidates.push(before.frame);
      if (after && after.id !== skip) candidates.push(after.frame);
    }
    if (!candidates.length) return null;
    return candidates.reduce((best, value) => Math.abs(value - frame) < Math.abs(best - frame) ? value : best);
  }

  private nearestRow<T extends { frame: number; id: string }>(rows: readonly T[], frame: number): T | null {
    const at = lowerBound(rows, frame); const before = rows[at - 1]; const after = rows[at];
    return !before ? after ?? null : !after || frame - before.frame <= after.frame - frame ? before : after;
  }

  private forEachVisible<T extends { frame: number }>(rows: readonly T[], visit: (row: T) => void): void {
    const first = lowerBound(rows, this.viewStart);
    for (let i = first; i < rows.length && rows[i].frame <= this.viewEnd(); i += 1) visit(rows[i]);
  }

  private onPointerDown = (event: PointerEvent): void => {
    if (this.props.frames <= 0) return;
    if (event.button !== 0 && event.button !== 1) return;
    const p = this.point(event);
    if (event.button === 1 || event.shiftKey) {
      this.drag = { kind: 'pan', start: this.viewStart, value: 0, x: p.x };
    } else {
      const frame = this.frameOf(p.x);
      const marker = this.nearestRow(this.markers, frame);
      const keyframe = this.nearestRow(this.keyframes, frame);
      const snapTargets = [this.range[0], this.range[1], ...(marker ? [marker.frame] : []), ...(keyframe ? [keyframe.frame] : [])];
      const nearest = snapTargets.reduce((best, f) => Math.abs(this.xOf(f) - p.x) < Math.abs(this.xOf(best) - p.x) ? f : best, frame);
      const nearestX = this.xOf(nearest);
      const hitMarker = marker?.frame === nearest ? marker : null;
      const hitKeyframe = keyframe?.frame === nearest ? keyframe : null;
      if (Math.abs(this.xOf(this.range[0]) - p.x) < 9) this.drag = { kind: 'in', start: frame, value: this.range[0], x: p.x };
      else if (Math.abs(this.xOf(this.range[1]) - p.x) < 9) this.drag = { kind: 'out', start: frame, value: this.range[1], x: p.x };
      else if (hitMarker && Math.abs(nearestX - p.x) < 8) this.drag = { kind: 'marker', id: hitMarker.id, start: frame, value: hitMarker.frame, x: p.x };
      else if (hitKeyframe && Math.abs(nearestX - p.x) < 8) this.drag = { kind: 'keyframe', id: hitKeyframe.id, start: frame, value: hitKeyframe.frame, x: p.x };
      else this.drag = { kind: 'scrub', start: frame, value: frame, x: p.x };
      if (this.drag.kind === 'scrub') {
        const next = event.altKey ? frame : this.snap(frame);
        this.drag.value = next;
        setTransient({ scrubPosition: (next - 1) / Math.max(1, this.total() - 1), playheadFrame: next });
        this.props.onScrubbing?.(true);
      }
    }
    event.preventDefault();
    this.root.setPointerCapture(event.pointerId);
    this.invalidate();
  };

  private onPointerMove = (event: PointerEvent): void => {
    const p = this.point(event);
    if (!this.drag) {
      const frame = this.frameOf(p.x);
      this.hover = { frame, x: p.x, y: p.y };
      this.loadThumb(frame, 160);
      this.invalidate();
      return;
    }
    if (this.drag.kind === 'pan') {
      this.viewStart = clamp(this.drag.start - ((p.x - this.drag.x) * this.visibleCount()) / this.width, 1, this.total());
    } else {
      const raw = this.frameOf(p.x);
      const frame = event.altKey ? raw : this.snap(raw, this.drag.kind === 'marker' || this.drag.kind === 'keyframe' ? { kind: this.drag.kind, id: this.drag.id } : undefined);
      this.drag.value = frame;
      if (this.drag.kind === 'scrub') setTransient({ scrubPosition: (frame - 1) / Math.max(1, this.total() - 1), playheadFrame: frame });
      if (this.drag.kind === 'in') this.range = [Math.min(frame, this.range[1]), this.range[1]];
      if (this.drag.kind === 'out') this.range = [this.range[0], Math.max(frame, this.range[0])];
    }
    this.invalidate();
  };

  private onPointerUp = (): void => {
    const drag = this.drag;
    if (!drag) return;
    this.drag = null;
    if (drag.kind === 'scrub') {
      setTransient({ scrubPosition: null, playheadFrame: drag.value });
      this.props.onSeek(drag.value);
      this.props.onScrubbing?.(false);
    } else if (drag.kind === 'in' || drag.kind === 'out') this.props.onRange([...this.range]);
    else if (drag.kind === 'marker' && drag.id) this.props.onMoveMarker?.(drag.id, drag.value);
    else if (drag.kind === 'keyframe' && drag.id) this.props.onMoveKeyframe?.(drag.id, drag.value);
    this.invalidate();
  };

  private onPointerCancel = (): void => {
    const drag = this.drag; this.drag = null;
    if (drag?.kind === 'scrub') { setTransient({ scrubPosition: null }); this.props.onScrubbing?.(false); }
    if (drag?.kind === 'in' || drag?.kind === 'out') this.range = [...this.props.range];
    this.invalidate();
  };

  private onPointerLeave = (): void => { if (!this.drag) { this.hover = null; this.invalidate(); } };

  private onWheel = (event: WheelEvent): void => {
    if (this.props.frames <= 1) return;
    event.preventDefault();
    const rect = this.canvas.getBoundingClientRect();
    const x = clamp(event.clientX - rect.left, 0, this.width);
    if (event.shiftKey) {
      this.viewStart = clamp(this.viewStart + (event.deltaY * this.visibleCount()) / this.width, 1, this.total());
    } else {
      const anchor = this.frameOf(x);
      this.zoom = clamp(this.zoom * Math.exp(-event.deltaY * 0.0015), 1, Math.max(1, this.total() - 1));
      this.viewStart = clamp(anchor - (x / this.width) * this.visibleCount(), 1, this.total());
    }
    this.invalidate();
  };

  private onKeyDown = (event: KeyboardEvent): void => {
    if (event.target !== this.slider || this.props.frames <= 0) return;
    const state = transientStore.getState();
    const step = event.shiftKey ? 10 : 1;
    let next: number | null = null;
    if (event.key === 'ArrowRight' || event.key === 'ArrowUp') next = state.playheadFrame + step;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowDown') next = state.playheadFrame - step;
    if (event.key === 'PageUp') next = state.playheadFrame + Math.max(1, Math.round(this.props.fps || 1));
    if (event.key === 'PageDown') next = state.playheadFrame - Math.max(1, Math.round(this.props.fps || 1));
    if (event.key === 'Home') next = 1;
    if (event.key === 'End') next = this.total();
    if (next !== null) {
      event.preventDefault();
      this.keyStart ??= state.playheadFrame;
      next = clamp(next, 1, this.total());
      setTransient({ playheadFrame: next, scrubPosition: (next - 1) / Math.max(1, this.total() - 1) });
      this.invalidate();
    } else if (event.key.toLowerCase() === 'i' || event.key.toLowerCase() === 'o') {
      event.preventDefault();
      const frame = state.playheadFrame;
      this.range = event.key.toLowerCase() === 'i' ? [Math.min(frame, this.range[1]), this.range[1]] : [this.range[0], Math.max(frame, this.range[0])];
      this.props.onRange([...this.range]);
      this.invalidate();
    }
  };

  private onKeyUp = (event: KeyboardEvent): void => {
    if (event.target !== this.slider || this.keyStart === null) return;
    if (!['ArrowRight', 'ArrowLeft', 'ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'Home', 'End'].includes(event.key)) return;
    const frame = transientStore.getState().playheadFrame;
    this.keyStart = null;
    setTransient({ scrubPosition: null });
    this.props.onSeek(frame);
    this.invalidate();
  };

  private loadThumb(frame: number, width: number): void {
    const key = clamp(Math.round(frame), 1, this.total());
    if (this.images.has(key) || this.loading.has(key) || this.failedImages.has(key)) return;
    if (this.imageQueue.length >= 64) this.imageQueue.shift();
    this.imageQueue.push(key);
    this.pumpImages(width);
  }

  private pumpImages(width: number): void {
    while (this.loading.size < 4 && this.imageQueue.length) {
      const frame = this.imageQueue.pop(); // Newest first: the frame under the pointer, not every one it passed.
      if (frame === undefined || this.images.has(frame) || this.loading.has(frame)) continue;
      const image = new Image();
      this.loading.set(frame, image);
      const generation = this.thumbGeneration;
      image.onload = () => {
        image.onload = null;
        image.onerror = null;
        if (generation !== this.thumbGeneration) return;
        this.loading.delete(frame); this.images.set(frame, image); this.touchImage(frame); this.evictImages(); this.invalidate(); this.pumpImages(width);
      };
      image.onerror = () => {
        image.onload = null;
        image.onerror = null;
        if (generation !== this.thumbGeneration) return;
        this.loading.delete(frame); this.failedImages.add(frame);
        window.setTimeout(() => this.failedImages.delete(frame), 2000); // A busy engine answers 503 for a moment.
        if (this.failedImages.size > 64) this.failedImages.delete(this.failedImages.values().next().value as number);
        this.pumpImages(width);
      };
      image.src = this.props.thumbUrl(frame, width);
    }
  }

  private touchImage(frame: number): void { this.imageLru = [...this.imageLru.filter((n) => n !== frame), frame]; }
  private evictImages(): void {
    while (this.images.size > 64) { const oldest = this.imageLru.shift(); if (oldest === undefined) break; this.images.delete(oldest); }
  }

  private draw(): void {
    const { ctx, width: w, height: h, theme: t } = this;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = t.well; ctx.fillRect(0, 0, w, h);
    if (this.props.frames <= 0) {
      ctx.fillStyle = t.text2; ctx.font = `12px ${t.fontUI}`; ctx.fillText('No frames', 12, 22);
      this.updateSlider(0);
      return;
    }
    const total = this.total();
    const rulerH = 30, stripTop = 34, stripH = 46, waveTop = 84, waveH = 28, markerY = 120;
    const laneTop = 136, laneH = 21;
    const visible = visibleWindow(this.viewStart, this.viewEnd(), total);
    const playhead = clamp(transientStore.getState().playheadFrame, 1, total);
    this.drawRuler(rulerH, t);
    this.drawFilmstrip(stripTop, stripH, visible, t);
    this.drawWave(waveTop, waveH, visible, t);
    this.drawMarkers(markerY, t);
    this.drawLanes(laneTop, laneH, t);
    const xIn = this.xOf(this.range[0]), xOut = this.xOf(this.range[1]);
    ctx.fillStyle = t.well;
    ctx.globalAlpha = 0.72;
    ctx.fillRect(0, laneTop, Math.max(0, xIn), h - laneTop);
    ctx.fillRect(xOut, laneTop, Math.max(0, w - xOut), h - laneTop);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = t.engrave; ctx.lineWidth = 1;
    for (const [x, direction] of [[xIn, 1], [xOut, -1]] as const) {
      ctx.beginPath(); ctx.moveTo(x, 24); ctx.lineTo(x, h); ctx.stroke();
      ctx.fillStyle = t.engrave; ctx.fillRect(x - 3, 23, 6, 11);
      ctx.beginPath(); ctx.moveTo(x, 34); ctx.lineTo(x + direction * 8, 34); ctx.lineTo(x, 42); ctx.closePath(); ctx.fill();
    }
    this.drawPlayhead(this.xOf(playhead), h, t);
    this.drawHover(t);
    this.updateSlider(playhead);
  }

  private drawRuler(height: number, t: Theme): void {
    const { ctx, width: w } = this;
    ctx.fillStyle = t.panel; ctx.fillRect(0, 0, w, height);
    ctx.strokeStyle = t.lineStrong; ctx.beginPath(); ctx.moveTo(0, height - 0.5); ctx.lineTo(w, height - 0.5); ctx.stroke();
    const span = this.viewEnd() - this.viewStart;
    const step = chooseTickStep(w, span, this.props.fps);
    const first = Math.ceil(this.viewStart / step) * step;
    ctx.font = `11px ${t.fontMono}`; ctx.textAlign = 'center';
    for (let frame = first; frame <= this.viewEnd(); frame += step) {
      const x = this.xOf(frame);
      ctx.strokeStyle = t.lineStrong; ctx.beginPath(); ctx.moveTo(x, 19); ctx.lineTo(x, 29); ctx.stroke();
      ctx.fillStyle = t.text2; ctx.fillText(this.props.fps > 0 ? frameTimecode(frame, this.props.fps) : `F${frame}`, x, 12);
      if (step > 1) { ctx.strokeStyle = t.line; ctx.beginPath(); ctx.moveTo(x, 24); ctx.lineTo(Math.min(w, x + 5), 24); ctx.stroke(); }
    }
  }

  private drawFilmstrip(top: number, height: number, visible: TimelineWindow, t: Theme): void {
    const { ctx, width: w } = this;
    ctx.fillStyle = t.raised; ctx.fillRect(0, top, w, height);
    const count = Math.max(1, Math.ceil(w / 88));
    for (let i = 0; i < count; i += 1) {
      const x1 = (i * w) / count, x2 = ((i + 1) * w) / count;
      const frame = Math.round(visible.start + (visible.end - visible.start) * ((i + 0.5) / count));
      this.loadThumb(frame, 112);
      const image = this.images.get(frame);
      if (image) { this.touchImage(frame); ctx.drawImage(image, x1, top, x2 - x1, height); }
      else { ctx.fillStyle = t.raised; ctx.fillRect(x1, top, x2 - x1, height); }
      ctx.fillStyle = t.text3; ctx.font = `9px ${t.fontMono}`; ctx.textAlign = 'left'; ctx.fillText(String(frame), x1 + 4, top + height - 4);
      ctx.strokeStyle = t.line; ctx.strokeRect(x1, top, x2 - x1, height);
    }
  }

  private drawWave(top: number, height: number, visible: TimelineWindow, t: Theme): void {
    const { ctx, width: w } = this;
    ctx.fillStyle = t.panel; ctx.fillRect(0, top, w, height);
    const peaks = this.props.audioPeaks;
    if (!peaks?.length) return;
    ctx.strokeStyle = t.series2; ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = 0; x < w; x += 1) {
      const a = clamp(Math.floor(((visible.start - 1 + (x / w) * (visible.end - visible.start)) / this.total()) * peaks.length), 0, peaks.length - 1);
      const b = clamp(Math.ceil(((visible.start - 1 + ((x + 1) / w) * (visible.end - visible.start)) / this.total()) * peaks.length), a + 1, peaks.length);
      let amp = 0;
      for (let i = a; i < b; i += 1) amp = Math.max(amp, Number.isFinite(peaks[i]) ? peaks[i] : 0);
      const y = top + height / 2;
      const half = clamp(amp, 0, 1) * (height / 2 - 2);
      ctx.moveTo(x + 0.5, y - half); ctx.lineTo(x + 0.5, y + half);
    }
    ctx.stroke();
  }

  private drawMarkers(y: number, t: Theme): void {
    const { ctx } = this;
    ctx.font = `11px ${t.fontUI}`; ctx.textAlign = 'left';
    let lastX = -Infinity;
    this.forEachVisible(this.markers, (marker) => {
      const x = this.xOf(marker.frame);
      if (x - lastX < 6) return;
      lastX = x;
      ctx.fillStyle = marker.kind === 'scene' ? t.series2 : t.series3;
      ctx.beginPath(); ctx.moveTo(x, y - 6); ctx.lineTo(x + 5, y); ctx.lineTo(x, y + 6); ctx.lineTo(x - 5, y); ctx.closePath(); ctx.fill();
      ctx.fillStyle = t.text2; ctx.fillText(marker.label, x + 7, y + 4);
    });
  }

  private drawLanes(top: number, rowH: number, t: Theme): void {
    const { ctx, width: w } = this;
    const lanes = this.props.lanes;
    for (let i = 0; i < lanes.length; i += 1) {
      const y = top + i * rowH;
      if (y + rowH > this.height) break;
      ctx.fillStyle = i % 2 ? t.panel : t.well; ctx.fillRect(0, y, w, rowH);
      for (const [a, b] of lanes[i].intervals) {
        if (b < this.viewStart || a > this.viewEnd()) continue;
        const left = Math.max(0, this.xOf(Math.max(a, this.viewStart)));
        const right = Math.min(w, this.xOf(Math.min(b, this.viewEnd())));
        ctx.fillStyle = lanes[i].muted ? t.series3 : t.series2;
        ctx.globalAlpha = lanes[i].muted ? 0.3 : 0.65;
        ctx.fillRect(left, y + 6, Math.max(2, right - left), 9);
        ctx.globalAlpha = 1;
      }
      const laneKeys = this.keyframesByLane.get(lanes[i].id) ?? [];
      this.forEachVisible(laneKeys, (key) => {
        const x = this.xOf(key.frame); const cy = y + rowH / 2;
        ctx.fillStyle = t.engrave; ctx.beginPath(); ctx.moveTo(x, cy - 5); ctx.lineTo(x + 5, cy); ctx.lineTo(x, cy + 5); ctx.lineTo(x - 5, cy); ctx.closePath(); ctx.fill();
      });
      ctx.fillStyle = t.well; ctx.globalAlpha = 0.84; ctx.fillRect(0, y, 120, rowH); ctx.globalAlpha = 1;
      ctx.fillStyle = lanes[i].muted ? t.text3 : t.text2; ctx.font = `11px ${t.fontUI}`; ctx.textAlign = 'left'; ctx.fillText(lanes[i].name, 8, y + 14, 108);
      ctx.strokeStyle = t.line; ctx.beginPath(); ctx.moveTo(0, y + rowH - 0.5); ctx.lineTo(w, y + rowH - 0.5); ctx.stroke();
    }
  }

  private drawPlayhead(x: number, height: number, t: Theme): void {
    const { ctx } = this;
    ctx.strokeStyle = t.engrave; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(x, 15); ctx.lineTo(x, height); ctx.stroke();
    ctx.fillStyle = t.engrave; ctx.beginPath(); ctx.moveTo(x - 6, 15); ctx.lineTo(x + 6, 15); ctx.lineTo(x, 23); ctx.closePath(); ctx.fill();
  }

  private drawHover(t: Theme): void {
    if (!this.hover || this.drag) return;
    const { ctx } = this; const frame = this.hover.frame; const image = this.images.get(frame);
    const boxW = 150, boxH = 92; const left = clamp(this.hover.x - boxW / 2, 4, this.width - boxW - 4); const top = 31;
    ctx.fillStyle = t.panel; ctx.fillRect(left, top, boxW, boxH); ctx.strokeStyle = t.lineStrong; ctx.strokeRect(left, top, boxW, boxH);
    if (image) ctx.drawImage(image, left + 4, top + 4, boxW - 8, 56);
    ctx.fillStyle = t.text; ctx.font = `11px ${t.fontMono}`; ctx.textAlign = 'left';
    ctx.fillText(`F${frame}  ${frameTimecode(frame, this.props.fps)}`, left + 6, top + 76);
  }

  private updateSlider(frame: number): void {
    if (!this.slider) return;
    this.slider.setAttribute('aria-valuemin', this.props.frames > 0 ? '1' : '0');
    this.slider.setAttribute('aria-valuemax', String(this.props.frames > 0 ? this.total() : 0));
    this.slider.setAttribute('aria-valuenow', String(frame));
    this.slider.setAttribute('aria-valuetext', this.props.frames > 0 ? `Frame ${frame}, ${frameTimecode(frame, this.props.fps)}` : 'No frames');
  }
}
