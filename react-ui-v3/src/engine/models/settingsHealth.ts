import type { EngineMeta } from '../types';
import type { HardwareProfile, RuntimeReport, SystemReading } from '../server';

export interface HealthCheck { id: string; label: string; status: 'ok' | 'warn' | 'bad' | 'unknown'; detail: string }

/** Summarize only hardware and runtime facts reported by the engine; missing readings stay unknown. */
export function buildHealthChecks({ hardware, system, meta, runtime }: {
  hardware?: HardwareProfile | null; system?: SystemReading | null; meta?: EngineMeta | null; runtime?: RuntimeReport | null;
}): HealthCheck[] {
  const checks: HealthCheck[] = [];
  const add = (id: string, label: string, status: HealthCheck['status'], detail: string) => checks.push({ id, label, status, detail });
  const name = hardware?.gpu_name || hardware?.gpu;
  add('gpu', 'GPU detected', !hardware ? 'unknown' : hardware.available === false ? 'warn' : 'ok', !hardware ? 'Hardware probe has not answered' : name || hardware.message || 'GPU available');
  if (hardware?.cuda_available !== undefined) add('cuda', 'CUDA runtime', hardware.cuda_available ? 'ok' : 'warn', hardware.cuda_available ? `CUDA ${hardware.cuda_version || 'available'} · driver ${hardware.driver_version || 'unknown'}` : 'CUDA is not available to the engine');
  if (hardware && (hardware.tensorrt_available !== undefined || hardware.tensorrt_version)) add('trt', 'TensorRT', hardware.tensorrt_available || hardware.tensorrt_version ? 'ok' : 'warn', hardware.tensorrt_available || hardware.tensorrt_version ? `TensorRT ${hardware.tensorrt_version || 'available'}` : 'Not available; the engine uses another provider');
  const proofs = hardware?.device_profile?.checks;
  if (proofs && typeof proofs === 'object') for (const [provider, value] of Object.entries(proofs)) {
    const proof = value && typeof value === 'object' ? value as Record<string, unknown> : {};
    const label = provider.replace('ExecutionProvider', '');
    add(`proof-${label}`, `${label} device check`, proof.ok ? 'ok' : 'warn', proof.ok ? `Ran ${proof.ops_on_provider ?? '?'} of ${proof.ops_total ?? '?'} operations and matched CPU` : String(proof.reason || 'Provider check failed'));
  }
  const provider = meta?.provider_status;
  const requested = meta?.requested_provider || provider?.requested;
  const active = meta?.active_provider || provider?.active;
  const reason = meta?.degradation_reason || provider?.degradation_reason;
  const degraded = provider?.degraded ?? (!!reason || (!!requested && requested.toLowerCase() !== 'auto' && !!active && requested.toLowerCase() !== active.toLowerCase()));
  if (requested || active || provider) add('provider', 'Execution provider', degraded ? 'warn' : active ? 'ok' : 'unknown', [requested && `${requested} requested`, active ? `${active} running` : 'Running provider unknown', reason].filter(Boolean).join(' · '));
  if (hardware && (hardware.nvdec_available !== undefined || hardware.nvenc_available !== undefined)) add('video', 'Hardware video', hardware.nvdec_available && hardware.nvenc_available ? 'ok' : 'warn', `Decode ${hardware.nvdec_available ? 'available' : 'unavailable'} · encode ${hardware.nvenc_available ? 'available' : 'unavailable'}`);
  if (system?.vram_total) {
    const fraction = typeof system.vram_used === 'number' ? system.vram_used / system.vram_total : null;
    add('vram', 'VRAM headroom', fraction == null ? 'unknown' : fraction > 0.92 ? 'bad' : fraction > 0.8 ? 'warn' : 'ok', `${system.vram_used ?? '?'} of ${system.vram_total} GB used`);
  }
  if (system?.ram_total) add('ram', 'System RAM', typeof system.ram_available !== 'number' ? 'unknown' : system.ram_available < 2 ? 'bad' : system.ram_available < 4 ? 'warn' : 'ok', `${system.ram_available ?? '?'} GB available of ${system.ram_total} GB`);
  if (system?.swap_total) add('swap', 'Swap / page file', typeof system.swap_percent !== 'number' ? 'unknown' : system.swap_percent > 70 ? 'warn' : 'ok', `${system.swap_percent ?? '?'}% of ${system.swap_total} GB used`);
  if (system?.disk_total) add('disk', 'Output drive space', typeof system.disk_free !== 'number' ? 'unknown' : system.disk_free < 10 ? 'bad' : system.disk_free < 30 ? 'warn' : 'ok', `${system.disk_free ?? '?'} GB free of ${system.disk_total} GB`);
  const fallbacks = system?.fallbacks?.total;
  if (typeof fallbacks === 'number' && Number.isFinite(fallbacks)) add('fallbacks', 'Internal fallbacks', fallbacks > 0 ? 'warn' : 'ok', fallbacks > 0 ? `${fallbacks} fallback(s) this session` : 'None this session');
  const errors = runtime?.sections?.ERRORS?.values?.count;
  const warnings = runtime?.sections?.WARNINGS?.values?.count;
  if (typeof errors === 'number' || typeof warnings === 'number') add('runtime', 'Last run log', Number(errors) > 0 ? 'bad' : Number(warnings) > 0 ? 'warn' : 'ok', `${Number(errors) || 0} error(s), ${Number(warnings) || 0} warning(s)`);
  return checks;
}
