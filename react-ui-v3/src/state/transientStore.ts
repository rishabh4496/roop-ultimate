// Contract A: everything that changes per frame. Read it with subscribe() or getState(), never as a React hook,
// so scrubbing, panning and telemetry cost no React render. test:transient counts the renders and expects 0.
import { createStore } from 'zustand/vanilla';
import { subscribeWithSelector } from 'zustand/middleware';
import type { RotoZone } from './contracts';

export const TELEMETRY_CAPACITY = 600;
export const TELEMETRY_CHANNELS = ['fps', 'faces', 'gpu', 'vram', 'cpu', 'ram'] as const;
export type TelemetryChannel = (typeof TELEMETRY_CHANNELS)[number];

/** Fixed memory: the oldest sample is overwritten. NaN means the engine did not report that value. */
export class TelemetryRing {
  readonly data: Record<TelemetryChannel, Float32Array>;
  head = 0;
  length = 0;
  constructor(readonly capacity = TELEMETRY_CAPACITY) {
    this.data = Object.fromEntries(TELEMETRY_CHANNELS.map((c) => [c, new Float32Array(capacity).fill(NaN)])) as Record<TelemetryChannel, Float32Array>;
  }
  push(sample: Partial<Record<TelemetryChannel, number>>): void {
    for (const c of TELEMETRY_CHANNELS) this.data[c][this.head] = sample[c] ?? NaN;
    this.head = (this.head + 1) % this.capacity;
    this.length = Math.min(this.length + 1, this.capacity);
  }
  /** i = 0 is the oldest sample kept. */
  at(channel: TelemetryChannel, i: number): number {
    return this.data[channel][(this.head - this.length + i + this.capacity * 2) % this.capacity];
  }
  latest(channel: TelemetryChannel): number { return this.length ? this.at(channel, this.length - 1) : NaN; }
}

export interface FrameMeta { kind: 'live' | 'play'; frame: number; width: number; height: number; at: number }

export interface TransientState {
  playheadFrame: number;
  /** 0..1 along the timeline while the pointer drags, or null. */
  scrubPosition: number | null;
  zoom: number;
  pan: { x: number; y: number };
  wipeRatio: number;
  hoverPixel: { x: number; y: number } | null;
  activeRotoDraft: RotoZone | null;
  telemetry: TelemetryRing;
  /** Bumped after each push into `telemetry`, which is mutated in place. */
  latestTelemetryRing: number;
  latestFrameMeta: FrameMeta | null;
  /** -1..1 on both axes, from the window centre. */
  pointer3D: { x: number; y: number };
  renderActive: boolean;
}

export const transientStore = createStore<TransientState>()(subscribeWithSelector((): TransientState => ({
  playheadFrame: 1,
  scrubPosition: null,
  zoom: 1,
  pan: { x: 0, y: 0 },
  wipeRatio: 0.5,
  hoverPixel: null,
  activeRotoDraft: null,
  telemetry: new TelemetryRing(),
  latestTelemetryRing: 0,
  latestFrameMeta: null,
  pointer3D: { x: 0, y: 0 },
  renderActive: false,
})));

export const setTransient = transientStore.setState;

export function pushTelemetry(sample: Partial<Record<TelemetryChannel, number>>): void {
  const { telemetry, latestTelemetryRing } = transientStore.getState();
  telemetry.push(sample);
  setTransient({ latestTelemetryRing: latestTelemetryRing + 1 });
}
