// The preview's zoom/pan model. One PreviewView per Viewport. It owns NO React state: gestures mutate it
// and it writes `transform` straight onto the registered stage elements (once per animation frame for
// gestures, synchronously for a resize so the picture never lags the box). React only hears about the few
// derived primitives in `info` (mode, rounded percent, pannable) through useViewSel.
//
// Model: the picture is drawn in a stage of its natural size (so a stage pixel IS a frame pixel and every
// overlay keeps working in frame coordinates) and scaled with `scale(k)`. Only three numbers describe the
// view: `mode` (fit | fill | free), `w` (the picture's on-screen width in CSS px, free mode only) and the
// centre (u, v) as fractions of the picture. Panes in Quad / Reference have their own, smaller boxes; they
// derive their width from the same `w` scaled by fit ratio, which keeps every pane aligned.

export const MIN_FIT_RATIO = 0.1;   // free zoom never goes below this share of fit
export const MIN_PCT = 5;           // ... or below this device-pixel percentage, whichever is smaller
export const MAX_PCT = 3200;

export interface Size { w: number; h: number }
export interface Placement { W: number; H: number; k: number; tx: number; ty: number }
export type ViewMode = 'fit' | 'fill' | 'free';
export interface ViewInfo { mode: ViewMode; pct: number; pannable: boolean; ready: boolean }
/** One registered stage element and the box it is fitted into. */
export interface StageReg { el: HTMLElement; parent: Element; main: boolean; box: Size; px: boolean; vis: string | null }
type FrameListener = (main: Placement | null, view: PreviewView) => void;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const ok = (b: Size | null | undefined): boolean => !!b && b.w > 0 && b.h > 0;

export const fitWidth = (box: Size, nat: Size): number => (ok(box) && nat.w > 0 && nat.h > 0 ? Math.min(box.w, (box.h * nat.w) / nat.h) : 0);
export const fillWidth = (box: Size, nat: Size): number => (ok(box) && nat.w > 0 && nat.h > 0 ? Math.max(box.w, (box.h * nat.w) / nat.h) : 0);

export class PreviewView {
  box: Size = { w: 0, h: 0 };       // the main region (the viewport canvas)
  nat: Size = { w: 0, h: 0 };       // natural size of the displayed frame
  dpr = 1;
  mode: ViewMode = 'fit';
  w = 0;
  u = 0.5;
  v = 0.5;
  regs = new Set<StageReg>();
  byParent = new Map<Element, StageReg>();
  subs = new Set<() => void>();
  frameSubs = new Set<FrameListener>();
  info: ViewInfo = { mode: 'fit', pct: 0, pannable: false, ready: false };
  raf = 0;

  // ── registration ──────────────────────────────────────────────────────────
  /** Register a stage element; its parent is the region it is fitted into. Returns the detach function. */
  attach(el: HTMLElement, { main = false }: { main?: boolean } = {}): () => void {
    const parent = el.parentElement!;
    const reg: StageReg = { el, parent, main, box: { w: 0, h: 0 }, px: false, vis: null };
    this.regs.add(reg);
    this.byParent.set(parent, reg);
    const ro = new ResizeObserver((entries) => {
      const r = entries[entries.length - 1]!.contentRect;
      this.setBox(reg, r.width, r.height);
    });
    ro.observe(parent);
    return () => { ro.disconnect(); this.regs.delete(reg); if (this.byParent.get(parent) === reg) this.byParent.delete(parent); };
  }

  regOf(parent: Element): StageReg | null { return this.byParent.get(parent) || null; }
  get mainReg(): StageReg | null { for (const r of this.regs) if (r.main) return r; return null; }

  setBox(reg: StageReg, w: number, h: number): void {
    if (reg.box.w === w && reg.box.h === h) return;
    reg.box = { w, h };
    if (reg.main) this.box = reg.box;
    this.flush();
  }

  setNat(w: number, h: number): void {
    if (this.nat.w === w && this.nat.h === h) return;
    this.nat = { w, h };
    this.flush();
  }

  // ── geometry ──────────────────────────────────────────────────────────────
  /** Picture width (CSS px) in a region: fit, fill, or the free width scaled by this region's fit ratio. */
  widthIn(box: Size): number {
    if (!ok(box) || !this.nat.w) return 0;
    if (this.mode === 'fit') return fitWidth(box, this.nat);
    if (this.mode === 'fill') return fillWidth(box, this.nat);
    const ref = fitWidth(this.box, this.nat);
    return ref ? (this.w * fitWidth(box, this.nat)) / ref : 0;
  }

  /** Where the picture sits in a region: { W, H, k, tx, ty } or null while the box or frame is unknown. */
  place(reg: StageReg): Placement | null {
    const box = reg.box;
    const W = this.widthIn(box);
    if (!W) return null;
    const H = (W * this.nat.h) / this.nat.w;
    const tx = W <= box.w ? (box.w - W) / 2 : clamp(box.w / 2 - this.u * W, box.w - W, 0);
    const ty = H <= box.h ? (box.h - H) / 2 : clamp(box.h / 2 - this.v * H, box.h - H, 0);
    const snap = (x: number) => Math.round(x * this.dpr) / this.dpr;
    return { W, H, k: W / this.nat.w, tx: snap(tx), ty: snap(ty) };
  }

  placeMain(): Placement | null { const r = this.mainReg; return r ? this.place(r) : null; }

  /** Pull the centre back inside the picture, per axis. Axes that fit are centred. */
  normalize(): void {
    const p = this.placeMain();
    if (!p) return;
    const { w: bw, h: bh } = this.box;
    this.u = p.W > bw ? clamp(this.u, bw / (2 * p.W), 1 - bw / (2 * p.W)) : 0.5;
    this.v = p.H > bh ? clamp(this.v, bh / (2 * p.H), 1 - bh / (2 * p.H)) : 0.5;
  }

  get pct(): number { const p = this.placeMain(); return p ? ((p.W * this.dpr) / this.nat.w) * 100 : 0; }
  get pannable(): boolean { const p = this.placeMain(); return !!p && (p.W > this.box.w + 0.5 || p.H > this.box.h + 0.5); }
  widthForPct(pct: number): number { return (this.nat.w * pct) / 100 / this.dpr; }
  limits(): { min: number; max: number; fit: number } {
    const fit = fitWidth(this.box, this.nat);
    return { min: Math.min(fit, Math.max(fit * MIN_FIT_RATIO, this.widthForPct(MIN_PCT))), max: Math.max(fit, this.widthForPct(MAX_PCT)), fit };
  }

  // ── mutations ─────────────────────────────────────────────────────────────
  setMode(mode: ViewMode): void {
    this.mode = mode;
    this.u = 0.5; this.v = 0.5;
    this.flush(true);
  }

  /** Zoom to an absolute main-region width keeping the frame point under (ax, ay) - in `reg` px - fixed. */
  zoomTo(newW: number, reg: StageReg | null = this.mainReg, ax?: number, ay?: number): void {
    if (!reg || !this.nat.w) return;
    const p = this.place(reg);
    if (!p) return;
    this.dpr = window.devicePixelRatio || 1;
    const { min, max } = this.limits();
    const nw = clamp(newW, min, max);
    if (ax == null || ay == null) { ax = reg.box.w / 2; ay = reg.box.h / 2; }
    const fu = (ax - p.tx) / p.W;
    const fv = (ay - p.ty) / p.H;
    const fitMain = fitWidth(this.box, this.nat);
    const ratio = fitMain ? fitWidth(reg.box, this.nat) / fitMain : 1;
    const Wp = nw * ratio;
    this.mode = 'free';
    this.w = nw;
    this.u = fu - (ax - reg.box.w / 2) / Wp;
    this.v = fv - (ay - reg.box.h / 2) / ((Wp * this.nat.h) / this.nat.w);
    this.normalize();
    this.flush(true);
  }

  zoomBy(factor: number, reg?: StageReg | null, ax?: number, ay?: number): void {
    const p = this.placeMain();
    if (!p) return;
    const nw = p.W * factor;
    const fit = fitWidth(this.box, this.nat);
    if (factor < 1 && nw <= fit * 1.001) { this.setMode('fit'); return; }
    this.zoomTo(nw, reg, ax, ay);
  }

  setPercent(pct: number, reg?: StageReg | null, ax?: number, ay?: number): void { this.dpr = window.devicePixelRatio || 1; this.zoomTo(this.widthForPct(pct), reg, ax, ay); }

  /** Toggle between fit and 1:1 about a point. */
  toggleFit100(reg?: StageReg | null, ax?: number, ay?: number): void {
    if (this.mode === 'fit' || this.pct < 99.5) this.setPercent(100, reg, ax, ay);
    else this.setMode('fit');
  }

  panBy(dx: number, dy: number, reg: StageReg | null = this.mainReg): void {
    if (!reg || !this.pannable) return;
    const p = this.place(reg);
    if (!p) return;
    if (this.mode !== 'free') {
      const m = this.placeMain();
      this.w = m!.W;
      this.mode = 'free';
    }
    this.u -= dx / p.W;
    this.v -= dy / p.H;
    this.normalize();
    this.flush(true);
  }

  /** Centre the view on a point given as picture fractions (minimap). */
  panTo(u: number, v: number): void {
    if (!this.pannable) return;
    if (this.mode !== 'free') { this.w = this.placeMain()!.W; this.mode = 'free'; }
    this.u = u; this.v = v;
    this.normalize();
    this.flush(true);
  }

  // ── output ────────────────────────────────────────────────────────────────
  /** Apply now (`soon` false) or at the next animation frame (`soon` true, coalescing gesture events). */
  flush(soon = false): void {
    if (soon) {
      if (!this.raf) this.raf = requestAnimationFrame(() => { this.raf = 0; this.apply(); });
      return;
    }
    if (this.raf) { cancelAnimationFrame(this.raf); this.raf = 0; }
    this.apply();
  }

  apply(): void {
    this.dpr = window.devicePixelRatio || 1;
    let main: Placement | null = null;
    for (const reg of this.regs) {
      const p = this.place(reg);
      const { el } = reg;
      if (p) {
        el.style.transform = `translate(${p.tx}px, ${p.ty}px) scale(${p.k})`;
        el.style.setProperty('--pv-inv', String(1 / p.k));
        const px = p.k * this.dpr >= 2;
        if (px !== reg.px) { reg.px = px; el.classList.toggle('pv-px', px); }
      }
      const vis = p ? 'visible' : 'hidden';
      if (vis !== reg.vis) { reg.vis = vis; el.style.visibility = vis; }
      if (reg.main) main = p;
    }
    const next: ViewInfo = { mode: this.mode, pct: Math.round(this.pct), pannable: this.pannable, ready: !!main };
    const prev = this.info;
    if (next.mode !== prev.mode || next.pct !== prev.pct || next.pannable !== prev.pannable || next.ready !== prev.ready) {
      this.info = next;
      for (const f of this.subs) f();
    }
    for (const f of this.frameSubs) f(main, this);
  }

  // useSyncExternalStore plumbing
  subscribe = (fn: () => void): (() => void) => { this.subs.add(fn); return () => { this.subs.delete(fn); }; };
  subscribeFrame(fn: FrameListener): () => void { this.frameSubs.add(fn); return () => { this.frameSubs.delete(fn); }; }
  dispose(): void { if (this.raf) cancelAnimationFrame(this.raf); this.raf = 0; }
}
