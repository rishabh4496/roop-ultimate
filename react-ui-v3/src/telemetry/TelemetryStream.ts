import { pushTelemetry } from '@state/transientStore';
import type { TelemetryChannel } from '@state/transientStore';

export type TelemetryPayload = Record<string, unknown>;
export interface StreamUpdate { pipeline: TelemetryPayload | null; receivedAt: number | null }
type Listener = (update: StreamUpdate) => void;
type SocketName = 'pipeline' | 'enhancer';

let started = false;
let emptyStopTimer = 0;
let pipeline: TelemetryPayload | null = null;
let receivedAt: number | null = null;
let engineReceivedAt: number | null = null;
const listeners = new Set<Listener>();
const sockets: Partial<Record<SocketName, WebSocket>> = {};
const retries: Partial<Record<SocketName, number>> = {};
const retryTimers: Partial<Record<SocketName, number>> = {};

const record = (value: unknown): TelemetryPayload | null => value !== null && typeof value === 'object' && !Array.isArray(value) ? value as TelemetryPayload : null;
const path = (value: unknown, keys: string[]): unknown => keys.reduce<unknown>((at, key) => record(at)?.[key], value);
const finite = (value: unknown): number => typeof value === 'number' && Number.isFinite(value) ? value : NaN;
const firstFinite = (...values: unknown[]): number => values.map(finite).find(Number.isFinite) ?? NaN;

export function mapTelemetryFrame(frame: TelemetryPayload): Partial<Record<TelemetryChannel, number>> {
  const dashboardSystem = path(frame, ['dashboard', 'system']);
  const enhancer = 'gpu_vram_used_mb' in frame;
  const fps = firstFinite(frame.fps_now, frame.instantaneous_fps, frame.fps);
  const gpu = firstFinite(path(dashboardSystem, ['gpu_util_pct']));
  const vram = enhancer
    ? firstFinite(frame.gpu_vram_used_mb) / 1024
    : firstFinite(path(dashboardSystem, ['gpu_mem_used_gb']));
  // The live /ws/telemetry payload has no face-rate counter; keep that lane unknown.
  return { fps, faces: NaN, gpu, vram };
}

/** The existing /ws/telemetry owner calls this; this module never opens that socket. */
export function ingestFrame(frame: TelemetryPayload): void {
  pushTelemetry(mapTelemetryFrame(frame));
  receivedAt = engineReceivedAt = Date.now();
  notify();
}

function ingestEnhancerFrame(frame: TelemetryPayload): void {
  const now = Date.now();
  if (engineReceivedAt && now - engineReceivedAt <= 10000) return;
  pushTelemetry(mapTelemetryFrame(frame));
  receivedAt = now;
  notify();
}

export function getPipelineStatus(): TelemetryPayload | null { return pipeline; }
export function getTelemetryReceivedAt(): number | null { return receivedAt; }

function notify(): void {
  const update = { pipeline, receivedAt };
  listeners.forEach((listener) => { try { listener(update); } catch { /* one view cannot stop the stream */ } });
}

function endpoint(name: SocketName): string {
  const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return name === 'pipeline' ? `${scheme}//${location.host}/ws/v1/pipeline/status` : `${scheme}//${location.host}/ws/enhancer/telemetry`;
}

function close(name: SocketName): void {
  const timer = retryTimers[name];
  if (timer !== undefined) window.clearTimeout(timer);
  delete retryTimers[name];
  const socket = sockets[name];
  delete sockets[name];
  if (socket && socket.readyState < WebSocket.CLOSING) socket.close();
}

function connect(name: SocketName): void {
  if (!started || !listeners.size || document.hidden || sockets[name]) return;
  const socket = new WebSocket(endpoint(name));
  sockets[name] = socket;
  socket.onopen = () => { retries[name] = 0; };
  socket.onmessage = (event) => {
    let value: TelemetryPayload | null = null;
    try { value = record(JSON.parse(String(event.data))); } catch { return; }
    if (!value) return;
    if (name === 'pipeline') { pipeline = value; notify(); }
    else ingestEnhancerFrame(value);
  };
  socket.onerror = () => socket.close();
  socket.onclose = () => {
    if (sockets[name] === socket) delete sockets[name];
    if (!started || !listeners.size || document.hidden) return;
    const attempt = retries[name] ?? 0;
    const delay = Math.min(30000, 500 * (2 ** Math.min(attempt, 6)));
    retries[name] = attempt + 1;
    retryTimers[name] = window.setTimeout(() => { delete retryTimers[name]; connect(name); }, delay);
  };
}

function visibilityChanged(): void {
  if (document.hidden) { close('pipeline'); close('enhancer'); }
  else { connect('pipeline'); connect('enhancer'); }
}

export function start(): void {
  if (started) return;
  started = true;
  document.addEventListener('visibilitychange', visibilityChanged);
  if (listeners.size) { connect('pipeline'); connect('enhancer'); }
}

export function stop(): void {
  if (emptyStopTimer) window.clearTimeout(emptyStopTimer);
  emptyStopTimer = 0;
  if (!started) return;
  started = false;
  document.removeEventListener('visibilitychange', visibilityChanged);
  close('pipeline'); close('enhancer');
}

/** Connections exist only while a canvas/view has subscribed. */
export function subscribe(listener: Listener): () => void {
  if (emptyStopTimer) window.clearTimeout(emptyStopTimer);
  emptyStopTimer = 0;
  listeners.add(listener);
  start();
  listener({ pipeline, receivedAt });
  return () => {
    listeners.delete(listener);
    if (!listeners.size && !emptyStopTimer) emptyStopTimer = window.setTimeout(() => { emptyStopTimer = 0; if (!listeners.size) stop(); }, 0);
  };
}
