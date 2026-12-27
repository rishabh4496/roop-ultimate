import DecoderWorker from '@engine/workers/frameDecoder.worker.ts?worker';
import { frameSocket as engineFrameSocket } from '@engine/transport/frameSocket';
import { setTransient } from '@state/transientStore';
import { NewestFrameQueue } from './NewestFrameQueue';
import { PlaybackClock } from './PlaybackClock';
import { unpackPreviewFrames } from './PreviewFrameParser';

export interface IncomingFrame { frame: number; width: number; height: number; bytes: ArrayBuffer }
export interface PlayRequest { index: number; range: readonly [number, number]; fps: number; width?: number }
export interface DisplayFrame { bitmap: ImageBitmap; frame: number; width: number; height: number; kind: 'live' | 'play' }

interface SocketFrame extends IncomingFrame { stream?: number }
interface SocketHandlers {
  onFrame: (frame: SocketFrame) => void;
  onEnd: (result: { nextFrame: number; error: boolean }) => void;
  onError: (reason: string) => void;
}
interface PlayStream { grant: (count: number) => void; close: () => void }
interface FrameSocketApi {
  isOpen: () => boolean;
  hold: () => () => void;
  onStatus: (callback: (open: boolean) => void) => () => void;
  subscribeLive: (callback: (frame: IncomingFrame) => void) => () => void;
  openStream: (options: { index: number; start: number; end: number; width: number; quality: number; credit: number }, handlers: SocketHandlers) => PlayStream | null;
}

const frameSocket = engineFrameSocket as unknown as FrameSocketApi;

interface QueuedFrame {
  frame: number;
  width: number;
  height: number;
  bytes: ArrayBuffer;
  kind: 'live' | 'play';
}
type WorkerReply =
  | { id: number; ok: true; bitmap: ImageBitmap; width: number; height: number }
  | { id: number; ok: false; aborted?: boolean; message?: string };

/** Socket and decoder lifecycle for LIVE frames and for PLAY frames, which load ahead and show by the clip's clock. */
export class FrameStreamAdapter {
  private worker: Worker;
  private queue = new NewestFrameQueue<QueuedFrame>();
  private current: { id: number; generation: number; frame: QueuedFrame } | null = null;
  private nextId = 1;
  private generation = 0;
  private offLive: (() => void) | null = null;
  private offStatus: (() => void) | null = null;
  private releaseHold: (() => void) | null = null;
  private stream: PlayStream | null = null;
  private livePollTimer: number | null = null;
  private livePollAbort: AbortController | null = null;
  private livePollBusy = false;
  private liveSequence = -1;
  private playRequest: PlayRequest | null = null;
  private playCursor = 1;
  private playHttpActive = false;
  private playHttpBusy = false;
  private playHttpAbort: AbortController | null = null;
  private clock: PlaybackClock<QueuedFrame> | null = null;
  private clockTimer = 0;
  /** Set once the last frame has arrived; the buffer still plays out. */
  private playEnd: { nextFrame: number; error: boolean } | null = null;
  private disposed = false;

  constructor(
    private readonly onFrame: (frame: DisplayFrame) => void | Promise<void>,
    private readonly onEnd?: (result: { nextFrame: number; error: boolean }) => void,
    private readonly onError?: (reason: string) => void,
  ) {
    this.worker = new DecoderWorker();
    this.worker.addEventListener('message', this.handleWorkerMessage);
  }

  startLive(): void {
    this.stopStream();
    if (this.disposed) return;
    this.liveSequence = -1;
    this.offStatus = frameSocket.onStatus((open) => { if (open) this.stopLivePoll(); else this.startLivePoll(); });
    this.offLive = frameSocket.subscribeLive((frame) => {
      this.stopLivePoll();
      this.liveSequence = frame.frame;
      this.enqueue({ ...frame, kind: 'live' });
    });
    if (!frameSocket.isOpen()) this.startLivePoll();
  }

  startPlay(request: PlayRequest): void {
    this.stopStream();
    if (this.disposed) return;
    this.playRequest = request;
    this.playCursor = request.range[0];
    this.clock = new PlaybackClock(request.fps);
    this.clockTimer = requestAnimationFrame(this.tick);
    this.releaseHold = frameSocket.hold();
    this.offStatus = frameSocket.onStatus((open) => { if (open) this.startPlaySocket(); });
    if (frameSocket.isOpen()) this.startPlaySocket();
    else this.startPlayHttp(this.playCursor);
  }

  stop(): void { this.stopStream(); }

  dispose(): void {
    if (this.disposed) return;
    this.stopStream();
    this.disposed = true;
    this.worker.removeEventListener('message', this.handleWorkerMessage);
    this.worker.terminate();
  }

  private enqueue(frame: QueuedFrame): void {
    if (this.disposed) return;
    this.queue.push(frame);
    if (!this.current) this.decodeNext();
  }

  private decodeNext(): void {
    const frame = this.queue.take();
    if (!frame || this.disposed) return;
    const id = this.nextId++;
    const generation = this.generation;
    this.current = { id, generation, frame };
    this.worker.postMessage({ id, type: 'decode', buffer: frame.bytes, mime: 'image/jpeg' }, [frame.bytes]);
  }

  private handleWorkerMessage = (event: MessageEvent<WorkerReply>): void => {
    const current = this.current;
    const reply = event.data;
    if (!current || current.id !== reply.id) {
      if (reply.ok) reply.bitmap.close();
      return;
    }
    if (!reply.ok) {
      this.current = null;
      if (!reply.aborted) this.onError?.(reply.message || 'Frame decoding failed');
      this.decodeNext();
      return;
    }
    // Shown even when a newer one waits: dropping it would freeze the picture whenever decoding is slower than the clip.
    if (current.generation !== this.generation) {
      this.current = null;
      reply.bitmap.close();
      this.decodeNext();
      return;
    }
    void (async () => {
      const width = current.frame.kind === 'play' ? reply.width : current.frame.width;
      const height = current.frame.kind === 'play' ? reply.height : current.frame.height;
      try {
        await this.onFrame({
          bitmap: reply.bitmap,
          frame: current.frame.frame,
          width,
          height,
          kind: current.frame.kind,
        });
        if (current.generation === this.generation && !this.disposed) {
          setTransient({
            latestFrameMeta: { kind: current.frame.kind, frame: current.frame.frame, width, height, at: Date.now() },
            ...(current.frame.kind === 'play' ? { playheadFrame: current.frame.frame } : {}),
          });
        }
      } catch (error) {
        reply.bitmap.close();
        this.onError?.(error instanceof Error ? error.message : String(error));
      } finally {
        if (this.current === current) this.current = null;
        if (!this.current) this.decodeNext();
      }
    })();
  };

  private stopStream(): void {
    this.generation += 1;
    this.offLive?.();
    this.offLive = null;
    this.offStatus?.();
    this.offStatus = null;
    this.stopLivePoll();
    this.stream?.close();
    this.stream = null;
    this.playHttpAbort?.abort();
    this.playHttpAbort = null;
    this.playHttpActive = false;
    this.playHttpBusy = false;
    this.playRequest = null;
    this.stopClock();
    this.releaseHold?.();
    this.releaseHold = null;
    this.queue.clear();
    this.current = null;
  }

  private startPlaySocket(): void {
    const request = this.playRequest;
    if (this.disposed || !request || this.stream || this.playHttpActive || !frameSocket.isOpen()) return;
    const stream = frameSocket.openStream({
      index: request.index,
      start: this.playCursor,
      end: request.range[1],
      width: request.width ?? 960,
      quality: 82,
      credit: this.ahead(),
    }, {
      onFrame: (frame) => {
        this.playCursor = frame.frame + 1;
        this.clock?.push({ ...frame, kind: 'play' });
      },
      onEnd: (result) => {
        this.stream = null;
        if (result.error) this.startPlayHttp(Math.max(this.playCursor, result.nextFrame));
        else this.playEnd = result;
      },
      onError: () => {
        this.stream = null;
        this.startPlayHttp(this.playCursor);
      },
    });
    if (stream) this.stream = stream;
    else this.startPlayHttp(this.playCursor);
  }

  private startPlayHttp(frame: number): void {
    if (this.disposed || !this.playRequest || this.playHttpActive) return;
    this.playHttpActive = true;
    this.playCursor = frame;
    void this.fetchNextPlayFrame();
  }

  private async fetchNextPlayFrame(): Promise<void> {
    const request = this.playRequest;
    if (this.disposed || !request || !this.playHttpActive || this.playHttpBusy || this.playEnd) return;
    if (this.playCursor > request.range[1]) {
      this.playEnd = { nextFrame: this.playCursor, error: false };
      return;
    }
    const frame = this.playCursor;
    const count = Math.min(Math.ceil(this.ahead() / 2), request.range[1] - frame + 1);
    const controller = new AbortController();
    this.playHttpAbort = controller;
    this.playHttpBusy = true;
    try {
      const query = new URLSearchParams({ index: String(request.index), start: String(frame), count: String(count), width: String(request.width ?? 960) });
      const response = await fetch(`/api/target/preview_seq?${query}`, { signal: controller.signal, cache: 'no-store' });
      if (!response.ok) throw new Error(`Playback fallback returned HTTP ${response.status}`);
      const pictures = unpackPreviewFrames(await response.arrayBuffer());
      if (controller.signal.aborted || this.disposed) return;
      pictures.forEach((bytes, i) => this.clock?.push({ frame: frame + i, width: request.width ?? 960, height: 0, bytes, kind: 'play' }));
      this.playCursor = frame + pictures.length;
      if (pictures.length < count) this.playEnd = { nextFrame: this.playCursor, error: false }; // The clip ended early.
    } catch (error) {
      if (!controller.signal.aborted) this.failPlay(error instanceof Error ? error.message : String(error));
    } finally {
      if (this.playHttpAbort === controller) this.playHttpAbort = null;
      this.playHttpBusy = false;
    }
  }

  private finishPlay(result: { nextFrame: number; error: boolean }): void {
    this.playRequest = null;
    this.playHttpActive = false;
    this.stopClock();
    this.playHttpAbort?.abort();
    this.playHttpAbort = null;
    this.offStatus?.();
    this.offStatus = null;
    this.releaseHold?.();
    this.releaseHold = null;
    this.onEnd?.(result);
  }

  /** Half a second of frames on the way or waiting. */
  private ahead(): number { return Math.min(60, Math.max(16, Math.ceil((this.playRequest?.fps ?? 30) / 2))); }

  private tick = (now: number): void => {
    const clock = this.clock;
    if (!clock) return;
    const { frame, used } = clock.take(now);
    if (used) this.stream?.grant(used);
    if (frame) this.enqueue(frame);
    if (this.playHttpActive && clock.size < this.ahead()) void this.fetchNextPlayFrame();
    if (this.playEnd && !clock.size && !this.current && !this.queue.hasPending) this.finishPlay(this.playEnd);
    else this.clockTimer = requestAnimationFrame(this.tick);
  };

  private stopClock(): void {
    cancelAnimationFrame(this.clockTimer);
    this.clock = null;
    this.playEnd = null;
  }

  private failPlay(reason: string): void {
    this.playRequest = null;
    this.stopClock();
    this.playHttpActive = false;
    this.playHttpAbort?.abort();
    this.playHttpAbort = null;
    this.offStatus?.();
    this.offStatus = null;
    this.releaseHold?.();
    this.releaseHold = null;
    this.onError?.(reason);
  }

  private startLivePoll(): void {
    if (this.disposed || this.livePollTimer !== null) return;
    const poll = async () => {
      if (this.disposed || frameSocket.isOpen() || this.livePollBusy) return;
      const controller = new AbortController();
      const generation = this.generation;
      this.livePollAbort = controller;
      this.livePollBusy = true;
      try {
        const response = await fetch(`/api/live_frame?seq=${this.liveSequence}`, { signal: controller.signal, cache: 'no-store' });
        if (!response.ok || controller.signal.aborted || generation !== this.generation) return;
        const sequence = Number(response.headers.get('X-Live-Seq'));
        const size = /^([0-9]+)x([0-9]+)$/.exec(response.headers.get('X-Source-Size') || '');
        if (!Number.isFinite(sequence) || sequence === this.liveSequence) return;
        this.liveSequence = sequence;
        this.enqueue({
          frame: sequence,
          width: size ? Number(size[1]) : 1280,
          height: size ? Number(size[2]) : 720,
          bytes: await response.arrayBuffer(),
          kind: 'live',
        });
      } catch {
        // Poll again when the socket is unavailable; the static preview remains visible.
      } finally {
        if (this.livePollAbort === controller) {
          this.livePollAbort = null;
          this.livePollBusy = false;
        }
      }
    };
    void poll();
    this.livePollTimer = window.setInterval(() => { void poll(); }, 500);
  }

  private stopLivePoll(): void {
    if (this.livePollTimer !== null) window.clearInterval(this.livePollTimer);
    this.livePollTimer = null;
    this.livePollAbort?.abort();
    this.livePollAbort = null;
    this.livePollBusy = false;
  }
}
