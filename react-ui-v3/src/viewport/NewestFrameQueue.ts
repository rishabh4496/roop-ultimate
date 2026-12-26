/** Keeps only the newest value waiting behind an in-flight decode. */
export class NewestFrameQueue<T> {
  private pending: T | undefined;
  push(value: T): T | undefined {
    const replaced = this.pending;
    this.pending = value;
    return replaced;
  }
  take(): T | undefined {
    const value = this.pending;
    this.pending = undefined;
    return value;
  }
  clear(): T | undefined { return this.take(); }
  get hasPending(): boolean { return this.pending !== undefined; }
}
