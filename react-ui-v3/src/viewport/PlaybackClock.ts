interface Timed { frame: number }

/** Frames loaded ahead, each handed out when the clip's own clock reaches it. Late frames are skipped, not shown late. */
export class PlaybackClock<T extends Timed> {
  private frames: T[] = [];
  private anchor: { at: number; frame: number } | null = null;
  private last = 0;

  constructor(private readonly fps: number) {}

  get size(): number { return this.frames.length; }

  push(frame: T): void { this.frames.push(frame); }

  /** The frame to show now, if any, and how many left the buffer. */
  take(now: number): { frame: T | null; used: number } {
    if (this.anchor === null && this.frames.length) this.anchor = { at: now, frame: this.frames[0].frame };
    if (!this.anchor) return { frame: null, used: 0 };
    const due = this.anchor.frame + Math.floor(((now - this.anchor.at) * this.fps) / 1000 + 1e-6);
    let used = 0;
    while (used < this.frames.length && this.frames[used].frame <= due) used += 1;
    if (used === 0) {
      // The source fell behind: wait for its next frame and count on from there, instead of racing to catch up.
      if (!this.frames.length && due > this.last) this.anchor = null;
      return { frame: null, used };
    }
    const frame = this.frames[used - 1];
    this.frames = this.frames.slice(used);
    this.last = frame.frame;
    return { frame, used };
  }
}
