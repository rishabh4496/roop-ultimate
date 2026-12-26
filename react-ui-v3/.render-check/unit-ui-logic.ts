// The arithmetic behind the controls: scales, chart axes, grid columns, tilt, and when a two-step question may run.
import assert from 'node:assert/strict';
import { columnsFor, divisions, niceTicks, ratioOf, snap, tiltOf } from '../src/ui/scale';
import { refusal } from '../src/ui/twoStep';
import type { Ask } from '../src/state/ask';

export default function () {
  // Slider values land on the step grid without floating-point dust, and never leave the range.
  assert.equal(snap(0.30000000000000004, 0, 1, 0.1), 0.3);
  assert.equal(snap(7, 0, 5, 1), 5);
  assert.equal(snap(-3, 0, 5, 1), 0);
  assert.equal(snap(0.4, 0.25, 1, 0.25), 0.5);
  assert.equal(snap(9, 0, 10, 4), 8, 'the last step that fits, as the browser does it');
  assert.equal(snap(Number.NaN, 2, 10, 1), 2, 'text that is no number falls back to the low end');

  assert.equal(ratioOf(5, 0, 10), 0.5);
  assert.equal(ratioOf(50, 0, 10), 1);
  assert.equal(ratioOf(3, 3, 3), 0, 'an empty range does not divide by zero');

  // One engraved tick per step while they fit, otherwise twenty divisions.
  assert.deepEqual(divisions(0, 10, 1), { count: 10, major: 5 });
  assert.deepEqual(divisions(0, 1, 0.01), { count: 20, major: 5 });
  assert.deepEqual(divisions(1, 4, 1), { count: 3, major: 1 }, 'few steps are all major');

  assert.deepEqual(niceTicks(0, 100, 4), [0, 25, 50, 75, 100]);
  assert.deepEqual(niceTicks(0, 0.4, 4), [0, 0.1, 0.2, 0.3, 0.4]);
  assert.ok(niceTicks(5, 5, 4).length >= 2, 'a flat line still gets an axis');
  for (const [lo, hi] of [[0, 7], [13, 61], [-4, 9], [0.02, 0.031]] as const) {
    const t = niceTicks(lo, hi, 4);
    assert.ok(t[0] <= lo && t[t.length - 1] >= hi, `${t} covers ${lo}..${hi}`);
  }

  assert.equal(columnsFor(1000, 160, 8), 6);
  assert.equal(columnsFor(100, 160, 8), 1, 'never zero columns');
  assert.equal(columnsFor(0, 160, 8), 1);

  // Four degrees at the corners, none at the centre, and the card leans towards the pointer.
  assert.deepEqual(tiltOf(0.5, 0.5), { rx: 0, ry: 0 });
  assert.deepEqual(tiltOf(1, 0), { rx: 4, ry: 4 });
  assert.deepEqual(tiltOf(0, 1), { rx: -4, ry: -4 });

  // A question runs only in time, unblocked, and about the same thing.
  let digest = 'a';
  let blocked: string | null = null;
  const ask: Ask = { title: 'Delete 2 files?', facts: [], verb: 'Delete', ttl: 1000, digest: () => digest, blocked: () => blocked, run: async () => {} };
  const armed = { digest: 'a', at: 100 };
  assert.equal(refusal(ask, armed, 1100), null);
  assert.match(refusal(ask, armed, 1101) ?? '', /too long/);
  digest = 'b';
  assert.match(refusal(ask, armed, 200) ?? '', /changed/);
  digest = 'a';
  blocked = 'A render is using this file.';
  assert.match(refusal(ask, armed, 200) ?? '', /A render is using this file\. Nothing was done/);
  blocked = null;
  assert.equal(refusal({ ...ask, ttl: undefined }, armed, 60_100), null, 'a minute when no time is given');
  assert.ok(refusal({ ...ask, ttl: undefined }, armed, 60_101));
}
