import assert from 'node:assert/strict';
import { NewestFrameQueue } from '@viewport/NewestFrameQueue';
import { PlaybackClock } from '@viewport/PlaybackClock';
import { unpackPreviewFrames } from '@viewport/PreviewFrameParser';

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
  const parsed = unpackPreviewFrames(new Uint8Array([0, 0, 0, 3, 7, 8, 9, 0, 0, 0, 1, 5]).buffer);
  assert.deepEqual(parsed.map((bytes) => Array.from(new Uint8Array(bytes))), [[7, 8, 9], [5]]);
  assert.deepEqual(unpackPreviewFrames(new ArrayBuffer(0)), []);
  assert.throws(() => unpackPreviewFrames(new Uint8Array([0, 0, 0, 5, 7]).buffer), /invalid length/);
  assert.throws(() => unpackPreviewFrames(new Uint8Array([0, 0]).buffer), /truncated/);

  const clock = new PlaybackClock<{ frame: number }>(10); // 100 ms a frame
  assert.deepEqual(clock.take(0), { frame: null, used: 0 });
  for (let frame = 5; frame <= 10; frame += 1) clock.push({ frame });
  assert.deepEqual(clock.take(1000), { frame: { frame: 5 }, used: 1 });
  assert.deepEqual(clock.take(1050), { frame: null, used: 0 }, 'a frame stays up for its whole time');
  assert.deepEqual(clock.take(1100), { frame: { frame: 6 }, used: 1 });
  assert.deepEqual(clock.take(1400), { frame: { frame: 9 }, used: 3 }, 'a slow screen skips frames and stays on time');
  assert.deepEqual(clock.take(1500), { frame: { frame: 10 }, used: 1 });
  assert.deepEqual(clock.take(3000), { frame: null, used: 0 });
  clock.push({ frame: 11 });
  clock.push({ frame: 12 });
  assert.deepEqual(clock.take(3010), { frame: { frame: 11 }, used: 1 }, 'after a stall it goes on from the next frame, at normal speed');
  assert.deepEqual(clock.take(3110), { frame: { frame: 12 }, used: 1 });
}
