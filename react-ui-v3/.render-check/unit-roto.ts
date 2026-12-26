import assert from 'node:assert/strict';
import * as model from '@engine/components/faceswap/rotoModel.js';
import { commitOnce } from '../src/studio/roto/RotoController';

export default async function (): Promise<void> {
  let zone = model.newZone({ id: 'unit', mode: 'exclude' });
  zone = model.addPoint(zone, 0, 0);
  zone = model.addPoint(zone, 100, 0);
  zone = model.addPoint(zone, 50, 100);
  zone = model.closeZone(zone);
  assert.equal(model.hitPoint(zone, 1, 1, 4), 0);
  assert.deepEqual(model.hitSegment(zone, 50, 0, 3), { seg: 0, t: 0.5 });
  assert.equal(model.pointInPolygon(model.flatten(zone.points), 50, 40), true);
  let commits = 0;
  const done = { value: false };
  assert.equal(commitOnce(done, () => { commits += 1; }), true);
  assert.equal(commitOnce(done, () => { commits += 1; }), false);
  assert.equal(commits, 1);
}
