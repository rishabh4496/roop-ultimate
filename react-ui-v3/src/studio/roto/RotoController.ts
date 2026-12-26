import * as RotoModel from '@engine/components/faceswap/rotoModel.js';
import { setTransient, transientStore } from '@state/transientStore';
import type { RotoPoint, RotoProps, RotoZone } from '@state/contracts';

export interface ViewportContext {
  toScreen(x: number, y: number): { x: number; y: number };
  toWorld(x: number, y: number): { x: number; y: number };
  subscribe(fn: () => void): () => void;
  element: HTMLElement | null;
}
type ModelPoint = { x: number; y: number; hin: [number, number] | null; hout: [number, number] | null };
type ModelZone = Omit<RotoZone, 'points'> & { points: ModelPoint[] };
type Selection = { id: string; point: number };
type Drag = { kind: 'point' | 'handle'; zoneId: string; point: number; which?: 'hin' | 'hout' } | { kind: 'pen'; point: number; start: { x: number; y: number } };
type Theme = { well: string; text: string; text2: string; line: string; engrave: string; exclude: string; include: string; fontUI: string };

export function commitOnce(done: { value: boolean }, callback: () => void): boolean {
  if (done.value) return false;
  done.value = true;
  callback();
  return true;
}

function modelZone(zone: RotoZone): ModelZone {
  return { ...zone, points: zone.points.map((p) => ({ x: p.x, y: p.y, hin: vector(p.hin), hout: vector(p.hout) })) };
}

function vector(value: RotoPoint['hin']): [number, number] | null {
  return value ? [value.x, value.y] : null;
}

function contractZone(zone: ModelZone): RotoZone {
  return { ...zone, points: zone.points.map((p) => ({ x: p.x, y: p.y, hin: p.hin ? { x: p.hin[0], y: p.hin[1] } : null, hout: p.hout ? { x: p.hout[0], y: p.hout[1] } : null })) };
}

const read = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export class RotoController {
  private ctx: CanvasRenderingContext2D;
  private width = 1;
  private height = 1;
  private dpr = 1;
  private raf = 0;
  private theme: Theme;
  private drag: Drag | null = null;
  private draft: ModelZone | null = null;
  private selection: Selection | null = null;
  private pendingInsert: { zoneId: string; point: number } | null = null;
  private deselectOnRelease = false;
  private gestureDone = { value: false };
  private disposers: Array<() => void> = [];

  constructor(private canvas: HTMLCanvasElement, private props: RotoProps, private viewport: ViewportContext) {
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('Roto canvas needs a 2D context');
    this.ctx = ctx;
    this.theme = this.readTheme();
    const resize = new ResizeObserver(() => this.resize());
    resize.observe(viewport.element ?? canvas.parentElement ?? canvas);
    this.disposers.push(() => resize.disconnect());
    this.disposers.push(viewport.subscribe(() => this.invalidate()));
    this.disposers.push(transientStore.subscribe((s) => s.activeRotoDraft, (draft) => { this.draft = draft ? modelZone(draft) : null; this.invalidate(); }));
    const chassis = new MutationObserver(() => { this.theme = this.readTheme(); this.invalidate(); });
    chassis.observe(document.documentElement, { attributes: true, attributeFilter: ['data-chassis'] });
    this.disposers.push(() => chassis.disconnect());
    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerup', this.onPointerUp);
    canvas.addEventListener('pointercancel', this.onPointerCancel);
    canvas.addEventListener('keydown', this.onKeyDown);
    this.disposers.push(() => {
      canvas.removeEventListener('pointerdown', this.onPointerDown);
      canvas.removeEventListener('pointermove', this.onPointerMove);
      canvas.removeEventListener('pointerup', this.onPointerUp);
      canvas.removeEventListener('pointercancel', this.onPointerCancel);
      canvas.removeEventListener('keydown', this.onKeyDown);
    });
    this.resize();
  }

  update(props: RotoProps, viewport: ViewportContext): void {
    if (props.selectedId !== this.props.selectedId && props.selectedId !== this.selection?.id) this.selection = props.selectedId ? { id: props.selectedId, point: -1 } : null;
    this.props = props;
    this.viewport = viewport;
    this.invalidate();
  }

  destroy(): void { cancelAnimationFrame(this.raf); this.disposers.forEach((fn) => fn()); }

  private readTheme(): Theme {
    return { well: read('--well'), text: read('--text'), text2: read('--text-2'), line: read('--line'), engrave: read('--engrave'), exclude: read('--tally-program'), include: read('--tally-ready'), fontUI: read('--font-ui') };
  }

  private resize(): void {
    const rect = (this.viewport.element ?? this.canvas.parentElement ?? this.canvas).getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    this.width = rect.width; this.height = rect.height; this.dpr = Math.max(1, window.devicePixelRatio || 1);
    this.canvas.width = Math.round(this.width * this.dpr); this.canvas.height = Math.round(this.height * this.dpr);
    this.canvas.style.width = `${this.width}px`; this.canvas.style.height = `${this.height}px`;
    this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.invalidate();
  }

  private invalidate = (): void => {
    if (this.raf) return;
    this.raf = requestAnimationFrame(() => { this.raf = 0; this.draw(); });
  };

  private local(event: PointerEvent): { x: number; y: number } {
    const rect = this.canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }
  private world(x: number, y: number): { x: number; y: number } { return this.viewport.toWorld(x, y); }
  private toScreen(x: number, y: number): { x: number; y: number } { return this.viewport.toScreen(x, y); }
  private zones(): ModelZone[] { return this.props.zones.map(modelZone); }
  private getZone(id: string): ModelZone | null {
    if (this.draft?.id === id) return this.draft;
    return this.zones().find((z) => z.id === id) ?? null;
  }
  private setDraft(zone: ModelZone | null): void {
    this.draft = zone;
    setTransient({ activeRotoDraft: zone ? contractZone(zone) : null });
  }
  private commit(zone: ModelZone): void {
    const rows = this.props.zones.filter((z) => z.id !== zone.id).map(modelZone);
    rows.push(zone);
    this.props.onCommit(rows.map(contractZone));
  }
  private worldTolerance(x: number, y: number): number {
    const a = this.world(x, y); const b = this.world(x + 9, y);
    return Math.hypot(b.x - a.x, b.y - a.y);
  }

  private onPointerDown = (event: PointerEvent): void => {
    if (event.button !== 0) return;
    event.stopPropagation();
    this.gestureDone = { value: false };
    const local = this.local(event); const point = this.world(local.x, local.y);
    const tolerance = this.worldTolerance(local.x, local.y);
    if (this.props.drawing) {
      this.deselectOnRelease = false;
      let draft = this.draft;
      if (!draft) {
        const fresh = RotoModel.newZone({ mode: this.props.newZone.mode, feather: this.props.newZone.feather }) as RotoZone;
        draft = modelZone(fresh);
        if (this.props.newZone.frames) draft = RotoModel.setRange(draft, this.props.newZone.frames) as ModelZone;
      }
      if (draft.points.length >= 3 && Math.hypot(draft.points[0].x - point.x, draft.points[0].y - point.y) <= tolerance) {
        this.draft = RotoModel.closeZone(draft) as ModelZone;
        this.drag = { kind: 'pen', point: 0, start: point };
      } else {
        draft = RotoModel.addPoint(draft, point.x, point.y) as ModelZone;
        const index = draft.points.length - 1;
        this.setDraft(draft);
        this.drag = { kind: 'pen', point: index, start: point };
      }
      this.canvas.setPointerCapture(event.pointerId); event.preventDefault(); this.invalidate(); return;
    }
    this.selection = null;
    this.deselectOnRelease = true;
    const zones = this.zones().reverse();
    for (const zone of zones) {
      const handle = RotoModel.hitHandle(zone, point.x, point.y, tolerance) as { i: number; which: 'hin' | 'hout' } | null;
      if (handle) { this.selection = { id: zone.id, point: handle.i }; this.drag = { kind: 'handle', zoneId: zone.id, point: handle.i, which: handle.which }; this.deselectOnRelease = false; break; }
      const vertex = RotoModel.hitPoint(zone, point.x, point.y, tolerance) as number;
      if (vertex >= 0) { this.selection = { id: zone.id, point: vertex }; this.drag = { kind: 'point', zoneId: zone.id, point: vertex }; this.deselectOnRelease = false; break; }
      const segment = RotoModel.hitSegment(zone, point.x, point.y, tolerance) as { seg: number; t: number } | null;
      if (segment) {
        const next = RotoModel.insertPoint(zone, segment.seg, segment.t) as ModelZone;
        this.selection = { id: zone.id, point: Math.min(next.points.length - 1, segment.seg + 1) };
        this.pendingInsert = { zoneId: zone.id, point: this.selection.point };
        this.drag = { kind: 'point', zoneId: zone.id, point: this.selection.point };
        this.deselectOnRelease = false;
        break;
      }
      if (zone.closed && RotoModel.pointInPolygon(RotoModel.flatten(zone.points), point.x, point.y)) {
        this.selection = { id: zone.id, point: -1 }; this.deselectOnRelease = false; break;
      }
    }
    this.canvas.setPointerCapture(event.pointerId); event.preventDefault(); this.invalidate();
  };

  private onPointerMove = (event: PointerEvent): void => {
    if (!this.drag) return;
    const local = this.local(event); const point = this.world(local.x, local.y); const drag = this.drag;
    if (drag.kind === 'pen') {
      if (Math.hypot(point.x - drag.start.x, point.y - drag.start.y) > this.worldTolerance(local.x, local.y) / 3) {
        this.setDraft(RotoModel.setHandle(this.draft!, drag.point, 'hout', point.x - drag.start.x, point.y - drag.start.y, true) as ModelZone);
      }
    } else {
      const zone = this.getZone(drag.zoneId);
      if (!zone) return;
      const next = drag.kind === 'point' ? RotoModel.movePoint(zone, drag.point, point.x, point.y) as ModelZone
        : RotoModel.setHandle(zone, drag.point, drag.which, point.x - zone.points[drag.point].x, point.y - zone.points[drag.point].y, true) as ModelZone;
      this.drag = drag.kind === 'point' ? drag : drag;
      this.draft = next;
      setTransient({ activeRotoDraft: contractZone(next) });
    }
    this.invalidate();
  };

  private onPointerUp = (): void => {
    const drag = this.drag; this.drag = null;
    if (drag) commitOnce(this.gestureDone, () => this.finishPointer(drag));
    else if (this.selection) this.props.onSelect(this.selection.id);
    else if (this.deselectOnRelease) this.props.onSelect(null);
    this.deselectOnRelease = false;
    this.invalidate();
  };

  private finishPointer(drag: Drag): void {
    if (drag.kind === 'pen' && this.draft) {
      if (this.draft.closed) { const zone = this.draft; this.setDraft(null); this.props.onSelect(zone.id); this.commit(zone); }
      else { this.props.onSelect(this.draft.id); this.commit(this.draft); }
    } else if (this.pendingInsert) {
      const zone = this.getZone(this.pendingInsert.zoneId);
      if (zone) { this.props.onSelect(zone.id); this.commit(zone); }
      this.pendingInsert = null;
    } else if (drag.kind === 'point' || drag.kind === 'handle') {
      const zone = this.getZone(drag.zoneId);
      if (zone) { this.setDraft(null); this.props.onSelect(zone.id); this.commit(zone); }
    } else if (this.selection) this.props.onSelect(this.selection.id);
    else if (this.deselectOnRelease) this.props.onSelect(null);
    this.deselectOnRelease = false;
  };

  private onPointerCancel = (): void => { this.drag = null; this.pendingInsert = null; this.deselectOnRelease = false; this.setDraft(null); this.invalidate(); };

  private onKeyDown = (event: KeyboardEvent): void => {
    if (event.key === 'Escape') { if (this.draft) { this.setDraft(null); event.preventDefault(); } return; }
    if (event.key === 'Enter' && this.draft) {
      event.preventDefault(); const closed = RotoModel.closeZone(this.draft) as ModelZone;
      if (closed.closed) { this.setDraft(null); this.props.onSelect(closed.id); this.commit(closed); }
      return;
    }
    const selection = this.selection;
    if (!selection) return;
    const zone = this.getZone(selection.id);
    if (!zone) return;
    if (event.key === 'Delete' || event.key === 'Backspace') {
      event.preventDefault();
      if (selection.point >= 0) {
        const next = RotoModel.removePoint(zone, selection.point) as ModelZone;
        this.selection = next.points.length ? { ...selection, point: Math.min(selection.point, next.points.length - 1) } : null;
        this.commit(next);
      } else {
        this.props.onCommit(this.props.zones.filter((row) => row.id !== selection.id)); this.selection = null; this.props.onSelect(null);
      }
    } else if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key) && selection.point >= 0) {
      event.preventDefault();
      const dx = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0;
      const dy = event.key === 'ArrowUp' ? -1 : event.key === 'ArrowDown' ? 1 : 0;
      const step = event.shiftKey ? 10 : 1;
      const point = zone.points[selection.point];
      const next = RotoModel.movePoint(zone, selection.point, point.x + dx * step, point.y + dy * step) as ModelZone;
      this.commit(next);
    }
  };

  private path(points: ModelPoint[], closed: boolean): { x: number; y: number }[] {
    return (RotoModel.flatten(points, RotoModel.BEZIER_STEPS, closed) as [number, number][]).map(([x, y]) => this.toScreen(x, y));
  }

  private draw(): void {
    const { ctx } = this; const { width, height, theme } = this;
    ctx.clearRect(0, 0, width, height);
    const zones = this.zones();
    if (this.draft) {
      const index = zones.findIndex((zone) => zone.id === this.draft?.id);
      if (index < 0) zones.push(this.draft); else zones[index] = this.draft;
    }
    for (const zone of zones) {
      if (!zone.enabled || !zone.points.length) continue;
      const selected = zone.id === (this.selection?.id ?? this.props.selectedId);
      const color = zone.mode === 'exclude' ? theme.exclude : theme.include;
      const path = this.path(zone.points, zone.closed);
      if (!path.length) continue;
      ctx.beginPath(); ctx.moveTo(path[0].x, path[0].y);
      for (let i = 1; i < path.length; i += 1) ctx.lineTo(path[i].x, path[i].y);
      if (zone.closed) ctx.closePath();
      const anchor = this.toScreen(zone.points[0].x, zone.points[0].y);
      const feather = zone.feather > 0 && zone.points.length ? Math.hypot(this.toScreen(zone.points[0].x + zone.feather, zone.points[0].y).x - anchor.x, this.toScreen(zone.points[0].x + zone.feather, zone.points[0].y).y - anchor.y) : 0;
      if (feather > 0) { ctx.save(); ctx.globalAlpha = 0.18; ctx.strokeStyle = color; ctx.lineWidth = feather * 2; ctx.setLineDash([]); ctx.stroke(); ctx.restore(); }
      ctx.strokeStyle = color; ctx.lineWidth = selected ? 2 : 1.5; ctx.setLineDash(zone.mode === 'exclude' ? [6, 4] : []); ctx.stroke(); ctx.setLineDash([]);
      if (zone.closed) { ctx.fillStyle = color; ctx.globalAlpha = 0.08; ctx.fill(); ctx.globalAlpha = 1; }
      const labelPoint = path[0]; ctx.fillStyle = color; ctx.font = `11px ${theme.fontUI}`; ctx.fillText(`${zone.mode === 'exclude' ? 'Exclude' : 'Include'} · ${zone.feather}px`, labelPoint.x + 8, labelPoint.y - 8);
      if (selected) this.drawControls(zone, color);
    }
    if (!zones.length && !this.props.drawing) { ctx.fillStyle = theme.text2; ctx.font = `12px ${theme.fontUI}`; ctx.fillText('No roto zones', 12, height - 14); }
    ctx.strokeStyle = theme.line; ctx.strokeRect(0.5, 0.5, width - 1, height - 1);
  }

  private drawControls(zone: ModelZone, color: string): void {
    const { ctx } = this;
    zone.points.forEach((point, index) => {
      const anchor = this.toScreen(point.x, point.y);
      for (const which of ['hin', 'hout'] as const) {
        const handle = point[which]; if (!handle) continue;
        const tip = this.toScreen(point.x + handle[0], point.y + handle[1]);
        ctx.strokeStyle = color; ctx.beginPath(); ctx.moveTo(anchor.x, anchor.y); ctx.lineTo(tip.x, tip.y); ctx.stroke();
        ctx.fillStyle = color; ctx.beginPath(); ctx.arc(tip.x, tip.y, 3, 0, Math.PI * 2); ctx.fill();
      }
      ctx.fillStyle = index === this.selection?.point ? this.theme.engrave : this.theme.text;
      ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(anchor.x, anchor.y, 4, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    });
  }
}
