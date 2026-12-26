// The live feeds of the engine, with types: the telemetry store, the compile / canary status, the frame socket, the
// failure log and the mutation bus. One socket and one store per page, shared with every 1.0 hook that is reused.
import useTelemetrySocketJs from '@engine/useTelemetrySocket.js';
import * as store from '@engine/store/telemetryStore.js';
import * as statusHook from '@engine/usePipelineStatus.js';
import * as status from '@engine/pipelineStatus.js';
import * as frames from '@engine/transport/frameSocket.js';
import * as frameHook from '@engine/transport/useFrameSocket.js';
import * as protocol from '@engine/transport/frameProtocol.js';
import * as failures from '@engine/failureLog.js';
import * as bus from '@engine/mutationBus.js';
import * as live from '@engine/store/liveSubscribe.js';
import type { SystemReading } from './server';

// ── /ws/telemetry (app/routes_telemetry.py) ──
/** The per-frame numbers of the running render. null = not measured yet, never a guess. */
export interface RunTelemetry {
  progress: number;
  desc: string;
  phase_desc: string;
  status_line: string;
  fps: number;
  fps_now: number | null;
  frame_ms: number | null;
  /** 'retired' = accepted by the output writer; 'processed' = finished by a worker. */
  fps_basis: string;
  current_frame: number;
  total_frames: number;
  eta_s: number | null;
  live_seq: number;
  started_at: number;
  engine_state: string;
  engine_label: string;
  engine_model: string;
  engine_precision: string;
  engine_since: number | null;
  io_decode: string;
  io_encode: string;
  io_pcie_saved_mb: number;
  io_queue_sat: number | null;
  io_fallbacks: number;
  io_fallback: string;
  lipsync_ms: number | null;
  mouth_mode: string;
  mouth_fallback: string;
  audio_offset_ms: number;
}
export type StageId = 'S1' | 'S2' | 'S3' | 'S4';
export type StageRunState = 'PENDING' | 'RUNNING' | 'DONE' | 'RESTORED' | 'SKIPPED' | 'FAILED';
/** One stage of the terminal dashboard (app/roop/terminal_dashboard.py _stage_dict). */
export interface DashboardStage {
  id?: string;
  name?: string;
  title?: string;
  state?: StageRunState | string;
  pct?: number | null;
  done?: number | null;
  total?: number | null;
  unit?: string;
  elapsed_s?: number | null;
  rate?: number | null;
  paused?: boolean;
  eta_s?: number | null;
  eta_at?: number | null;
  detail?: { phase?: string; steps?: unknown[]; [key: string]: unknown };
}
export interface DashboardFrame {
  schema?: number;
  active: boolean;
  stages?: Partial<Record<StageId, DashboardStage>>;
  telemetry?: { latency_ms?: Record<string, number | null>; [key: string]: unknown };
  [key: string]: unknown;
}
/** GET /api/system/telemetry (app/routes_diagnostics.py). A figure the machine cannot give is absent or null. */
export type SystemTelemetry = SystemReading;
export interface PipelineTelemetry { stage: string | null; stages: Record<string, unknown>; summary: Record<string, unknown> }
export interface TelemetryState { run: RunTelemetry; pipeline: PipelineTelemetry; dashboard: DashboardFrame; system: SystemTelemetry | null; enhancer: Record<string, unknown> }
/** A message of the socket. */
export type TelemetryFrame = Partial<RunTelemetry> & {
  event: string;
  processing?: boolean;
  paused?: boolean;
  pause_requested?: boolean;
  stop_requested?: boolean;
  error?: string | null;
  snapshot_seq?: number;
  snapshot_epoch?: number;
  dashboard?: DashboardFrame;
  stage?: string | null;
  stages?: Record<string, unknown>;
  summary?: Record<string, unknown>;
};

interface TelemetryStore {
  <T>(selector: (state: TelemetryState) => T): T;
  getState: () => TelemetryState;
  setState: (patch: Partial<TelemetryState>) => void;
  subscribe: (listener: (state: TelemetryState, previous: TelemetryState) => void) => () => void;
}
export const useTelemetryStore = store.useTelemetryStore as unknown as TelemetryStore;
export const useTelemetrySocket = useTelemetrySocketJs as (onFrame: (frame: TelemetryFrame) => void, enabled?: boolean) => { connected: boolean; lastFrameAt: number };
/** Calls back with the latest state at most `hz` times a second, outside React. Returns the unsubscribe function. */
export const subscribeThrottled = live.subscribeThrottled as unknown as (onFlush: (state: TelemetryState) => void, hz?: number) => () => void;
export const setRunTelemetry = store.setRunTelemetry as (patch: Partial<RunTelemetry> | null) => void;
export const setPipelineTelemetry = store.setPipelineTelemetry as (frame: TelemetryFrame) => void;
export const setDashboardTelemetry = store.setDashboardTelemetry as (frame: TelemetryFrame) => void;
export const setSystemTelemetry = store.setSystemTelemetry as (system: SystemTelemetry | null) => void;
export const clearEngineTelemetry = store.clearEngineTelemetry as () => void;
export interface RenderProgress {
  label: string; done: number | null; total: number | null; unit: string; fraction: number | null; fpsNow: number | null;
  /** 0 = not known. */
  etaMs: number;
}
export const selectRenderProgress = store.selectRenderProgress as unknown as (state: Pick<TelemetryState, 'run' | 'dashboard'>) => RenderProgress;
export const framesOf = store.framesOf as unknown as (run: RunTelemetry) => { done: number; total: number } | null;
export const engineTextOf = store.engineTextOf as (run: RunTelemetry) => string;
export const videoIoTextOf = store.videoIoTextOf as (run: RunTelemetry) => string;
export const fpsBasisWord = store.fpsBasisWord as (basis: string) => string;

// ── /ws/v1/pipeline/status: a TensorRT build or a canary is running ──
export interface BusyStage { kind: string; model: string; precision: string | null; since: number | null; elapsedS: number; workspaceMb: number | null; cachePath: string | null }
export interface CompileReceipt { model: string; precision: string; cacheHit: boolean | null; elapsedS: number; ok: boolean; at: number }
export interface PipelineStatus { busy: boolean; active: BusyStage[]; lastCompile: CompileReceipt | null; connected: boolean }
export const usePipelineStatus = statusHook.usePipelineStatus as unknown as () => PipelineStatus;
/** Mount once: owns the status socket. */
export const usePipelineStatusSocket = statusHook.usePipelineStatusSocket as () => void;
export const receiptText = status.receiptText as (receipt: CompileReceipt) => string;
export const clockText = status.clock as (seconds: number) => string;

// ── /ws/frames: binary pictures for playback and the live render view ──
export interface FrameMessage { version: number; kind: number; flags: number; stream: number; frame: number; width: number; height: number; bytes: ArrayBuffer }
/** onEnd comes once, at the out point, the end of the clip or an error; onError when the socket drops. */
export interface FrameStreamHandlers { onFrame?: (message: FrameMessage) => void; onEnd?: (end: { nextFrame: number; error: boolean }) => void; onError?: (reason: string) => void }
export interface FrameStream { id: number; grant: (count: number) => void; close: () => void }
export interface FrameSocket {
  isOpen: () => boolean;
  onStatus: (listener: (open: boolean) => void) => () => void;
  /** Keeps the socket warm until the returned function is called. */
  hold: () => () => void;
  subscribeLive: (listener: (message: FrameMessage) => void) => () => void;
  /** null when the socket is not open: use the HTTP pictures. */
  openStream: (range: { index: number; start: number; end: number; width?: number; quality?: number; credit?: number }, handlers: FrameStreamHandlers) => FrameStream | null;
}
export const frameSocket = frames.frameSocket as unknown as FrameSocket;
export const useFrameSocketOpen = frameHook.useFrameSocketOpen as () => boolean;
export const useFrameSocketHold = frameHook.useFrameSocketHold as (enabled?: boolean) => boolean;
export const parseFrameMessage = protocol.parseFrameMessage as (buffer: ArrayBuffer) => FrameMessage | null;

// ── failures ──
export const setFailureToast = failures.setFailureToast as (sink: (message: string, type: string) => void) => () => void;
export const reportFailure = failures.reportFailure as (context: string, error: unknown, opts?: { toast?: boolean }) => boolean;
export const logFailure = failures.logFailure as (context: string, opts?: { toast?: boolean }) => (error: unknown) => void;

// ── writes: told after every successful non-GET request ──
export interface Mutation { method: string; path: string }
export const onMutation = bus.onMutation as (listener: (mutation: Mutation) => void) => () => void;
