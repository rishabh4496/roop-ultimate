import assert from 'node:assert/strict';
import { chooseTickStep, frameTimecode, frameToX, snapFrame, visibleWindow, xToFrame } from '../src/studio/timeline/TimelineController';

export default async function (): Promise<void> {
  assert.equal(frameToX(1, 1, 101, 1000), 0);
  assert.equal(frameToX(101, 1, 101, 1000), 1000);
  assert.equal(xToFrame(375, 1, 101, 1000), 39);
  assert.ok(chooseTickStep(1400, 100000, 23.976) > 1);
  assert.equal(snapFrame(47, [10, 50, 80], 4), 50);
  assert.equal(snapFrame(47, [10, 50, 80], 2), 47);
  assert.deepEqual(visibleWindow(120, 240, 100000), { start: 120, end: 240 });
  assert.deepEqual(visibleWindow(3, 3, 0), { start: 0, end: 0 });
  assert.equal(frameTimecode(25, 23.976), '00:00:01:00');
  assert.equal(frameTimecode(1, 0), 'timecode unavailable');
}
