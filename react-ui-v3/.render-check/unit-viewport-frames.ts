import assert from 'node:assert/strict';
import { NewestFrameQueue } from '@viewport/NewestFrameQueue';
import { unpackPreviewFrame } from '@viewport/PreviewFrameParser';

export default async function (): Promise<void> {
  const queue = new NewestFrameQueue<number>();
  assert.equal(queue.hasPending, false);
  assert.equal(queue.push(10), undefined);
  assert.equal(queue.push(11), 10);
  assert.equal(queue.push(12), 11);
  assert.equal(queue.hasPending, true);
  assert.equal(queue.take(), 12);
  assert.equal(queue.take(), undefined);
  assert.equal(queue.hasPending, false);
  const parsed = unpackPreviewFrame(new Uint8Array([0, 0, 0, 3, 7, 8, 9]).buffer);
  assert.ok(parsed);
  assert.deepEqual(Array.from(new Uint8Array(parsed)), [7, 8, 9]);
  assert.equal(unpackPreviewFrame(new ArrayBuffer(0)), null);
  assert.throws(() => unpackPreviewFrame(new Uint8Array([0, 0, 0, 5, 7]).buffer), /invalid length/);
}
