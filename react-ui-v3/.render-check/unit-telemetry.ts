import assert from 'node:assert/strict';
import { TelemetryRing } from '../src/state/transientStore';
import { mapTelemetryFrame } from '../src/telemetry/TelemetryStream';

export default async function (): Promise<void> {
  const ring = new TelemetryRing(3);
  ring.push({ fps: 1 }); ring.push({ fps: 2 }); ring.push({ fps: 3 }); ring.push({ fps: 4 });
  assert.equal(ring.length, 3);
  assert.equal(ring.at('fps', 0), 2);
  assert.equal(ring.latest('fps'), 4);
  const first = mapTelemetryFrame({ fps_now: 22, ts: 1, dashboard: { system: { gpu_util_pct: 75, gpu_mem_used_gb: 8 } } });
  assert.equal(first.fps, 22);
  assert.equal(first.gpu, 75);
  assert.equal(first.vram, 8);
  assert.ok(Number.isNaN(first.faces));
  const missing = mapTelemetryFrame({});
  assert.ok(Number.isNaN(missing.fps));
  assert.ok(Number.isNaN(missing.gpu));
}
