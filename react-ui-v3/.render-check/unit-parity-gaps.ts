import { ok } from './unit-engine-env';

export default async function () {
  const { buildHealthChecks } = await import('../src/engine/models/settingsHealth');
  const unknown = buildHealthChecks({});
  ok('health shows missing hardware as unknown', unknown.some((check) => check.id === 'gpu' && check.status === 'unknown'));
  const partial = buildHealthChecks({ system: { vram_total: 8, ram_total: 16, swap_total: 8, disk_total: 100 } });
  ok('health leaves unreported resource readings unknown', partial.every((check) => check.status === 'unknown'));
  const checks = buildHealthChecks({
    hardware: { available: true, gpu_name: 'Test GPU', cuda_available: false, tensorrt_available: false, nvdec_available: true, nvenc_available: false },
    system: { vram_total: 8, vram_used: 7.6, ram_total: 16, ram_available: 1.5, disk_total: 100, disk_free: 8, fallbacks: { total: 1, sites: [] } },
    meta: { active_provider: 'CPUExecutionProvider', requested_provider: 'CUDAExecutionProvider', degradation_reason: 'provider unavailable' },
    runtime: { sections: { ERRORS: { values: { count: 1 } }, WARNINGS: { values: { count: 2 } } } },
  });
  const status = Object.fromEntries(checks.map((check) => [check.id, check.status]));
  ok('health flags unavailable CUDA and video encode', status.cuda === 'warn' && status.video === 'warn');
  ok('health flags low VRAM, RAM and disk headroom', status.vram === 'bad' && status.ram === 'bad' && status.disk === 'bad');
  ok('health reports provider downgrade, fallbacks and runtime errors', status.provider === 'warn' && status.fallbacks === 'warn' && status.runtime === 'bad');
};
