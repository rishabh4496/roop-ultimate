import assert from 'node:assert/strict';
import { setTransient } from '@state/transientStore';
import { ViewportController } from '@viewport/ViewportController';

export default async function (): Promise<void> {
  setTransient({ zoom: 1, pan: { x: 0, y: 0 }, wipeRatio: 0.5 });
  const viewport = new ViewportController();
  viewport.setFrameSize(1920, 1080);
  viewport.setViewportSize(960, 540);
  assert.deepEqual(viewport.worldToScreen({ x: 960, y: 540 }), { x: 480, y: 270 });
  assert.deepEqual(viewport.screenToWorld({ x: 480, y: 270 }), { x: 960, y: 540 });

  const anchor = { x: 234, y: 187 };
  const worldBefore = viewport.screenToWorld(anchor);
  viewport.zoomAt(anchor, 2);
  const worldAfter = viewport.screenToWorld(anchor);
  assert.ok(Math.abs(worldBefore.x - worldAfter.x) < 1e-8);
  assert.ok(Math.abs(worldBefore.y - worldAfter.y) < 1e-8);
  assert.equal(viewport.transform.zoom, 2);
  viewport.zoomAt(anchor, 100);
  assert.equal(viewport.transform.zoom, 8);

  viewport.fit();
  assert.deepEqual(viewport.transform, { zoom: 1, pan: { x: 0, y: 0 } });
  viewport.oneToOne();
  assert.equal(viewport.transform.zoom, 2);
  viewport.setWipeAt(720, 120, 800);
  assert.equal(viewport.wipeRatio, 0.75);
  viewport.destroy();
  setTransient({ zoom: 1, pan: { x: 0, y: 0 }, wipeRatio: 0.5 });
}
