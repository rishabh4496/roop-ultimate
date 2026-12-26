import { setTransient, transientStore } from '@state/transientStore';

export interface Point { x: number; y: number }
export interface Rect { left: number; top: number; width: number; height: number }
export interface ViewTransform { zoom: number; pan: Point }

const clamp = (value: number, min: number, max: number): number => Math.min(max, Math.max(min, value));

/** Imperative image-space transform shared by the picture and its overlays. */
export class ViewportController {
  private frameWidth = 1;
  private frameHeight = 1;
  private viewWidth = 1;
  private viewHeight = 1;
  private overlays = new Map<HTMLElement, readonly [number, number, number, number]>();
  private listeners = new Set<() => void>();
  private unsubscribe: (() => void) | null = null;

  resume(): void {
    if (this.unsubscribe) return;
    this.unsubscribe = transientStore.subscribe((state, prev) => {
      if (state.zoom !== prev.zoom || state.pan !== prev.pan || state.wipeRatio !== prev.wipeRatio) this.changed();
    });
  }

  get transform(): ViewTransform {
    const { zoom, pan } = transientStore.getState();
    return { zoom, pan };
  }

  get wipeRatio(): number { return transientStore.getState().wipeRatio; }
  get scalePercent(): number { return this.fitScale() * this.transform.zoom * 100; }

  setFrameSize(width: number, height: number): void {
    this.frameWidth = Math.max(1, width);
    this.frameHeight = Math.max(1, height);
    this.changed();
  }

  setViewportSize(width: number, height: number): void {
    this.viewWidth = Math.max(1, width);
    this.viewHeight = Math.max(1, height);
    this.changed();
  }

  fit(): void { setTransient({ zoom: 1, pan: { x: 0, y: 0 } }); }

  fill(): void { setTransient({ zoom: clamp(Math.max(this.viewWidth / this.frameWidth, this.viewHeight / this.frameHeight) / this.fitScale(), 0.1, 8), pan: { x: 0, y: 0 } }); }

  setScale(percent: number): void {
    const zoom = clamp((percent / 100) / this.fitScale(), 0.1, 8);
    setTransient({ zoom, pan: { x: 0, y: 0 } });
  }

  oneToOne(): void { this.setScale(100); }

  zoomAt(screen: Point, factor: number): void {
    const before = this.transform;
    const world = this.screenToWorld(screen, before);
    const zoom = clamp(before.zoom * factor, 0.1, 8);
    const scale = this.fitScale() * zoom;
    setTransient({
      zoom,
      pan: {
        x: screen.x - this.viewWidth / 2 - (world.x - this.frameWidth / 2) * scale,
        y: screen.y - this.viewHeight / 2 - (world.y - this.frameHeight / 2) * scale,
      },
    });
  }

  panBy(delta: Point): void {
    const { pan } = this.transform;
    setTransient({ pan: { x: pan.x + delta.x, y: pan.y + delta.y } });
  }

  setWipeAt(clientX: number, left: number, width: number): void {
    setTransient({ wipeRatio: clamp((clientX - left) / Math.max(width, 1), 0, 1) });
  }

  worldToScreen(point: Point, transform = this.transform): Point {
    const scale = this.fitScale() * transform.zoom;
    return {
      x: this.viewWidth / 2 + (point.x - this.frameWidth / 2) * scale + transform.pan.x,
      y: this.viewHeight / 2 + (point.y - this.frameHeight / 2) * scale + transform.pan.y,
    };
  }

  screenToWorld(point: Point, transform = this.transform): Point {
    const scale = this.fitScale() * transform.zoom;
    return {
      x: this.frameWidth / 2 + (point.x - this.viewWidth / 2 - transform.pan.x) / scale,
      y: this.frameHeight / 2 + (point.y - this.viewHeight / 2 - transform.pan.y) / scale,
    };
  }

  imageRect(width = this.frameWidth, height = this.frameHeight, transform = this.transform): Rect {
    const scale = Math.min(this.viewWidth / Math.max(width, 1), this.viewHeight / Math.max(height, 1)) * transform.zoom;
    return {
      left: (this.viewWidth - width * scale) / 2 + transform.pan.x,
      top: (this.viewHeight - height * scale) / 2 + transform.pan.y,
      width: width * scale,
      height: height * scale,
    };
  }

  registerFace(element: HTMLElement, bbox: readonly [number, number, number, number]): () => void {
    this.overlays.set(element, bbox);
    this.positionFace(element, bbox);
    return () => this.overlays.delete(element);
  }

  subscribe(listener: () => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  destroy(): void {
    this.unsubscribe?.();
    this.unsubscribe = null;
    this.listeners.clear();
  }

  private fitScale(): number { return Math.min(this.viewWidth / this.frameWidth, this.viewHeight / this.frameHeight); }

  private positionFace(element: HTMLElement, bbox: readonly [number, number, number, number]): void {
    const [x1, y1, x2, y2] = bbox;
    const topLeft = this.worldToScreen({ x: x1, y: y1 });
    const bottomRight = this.worldToScreen({ x: x2, y: y2 });
    element.style.left = `${topLeft.x}px`;
    element.style.top = `${topLeft.y}px`;
    element.style.width = `${Math.max(1, bottomRight.x - topLeft.x)}px`;
    element.style.height = `${Math.max(1, bottomRight.y - topLeft.y)}px`;
  }

  private changed(): void {
    for (const [element, bbox] of this.overlays) this.positionFace(element, bbox);
    for (const listener of this.listeners) listener();
  }
}
