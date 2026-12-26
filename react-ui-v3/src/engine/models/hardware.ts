import type { HardwareProfile } from '../server';

// The machine itself is read with useHardware (state/queries). Nothing here assumes a particular GPU.

/** "NVIDIA GeForce RTX 4070 (12.0 GB)", or "this machine's GPU" when nothing was detected. */
export function deviceLabel(hw: Pick<HardwareProfile, 'gpu_name' | 'gpu' | 'vram_total_gb'> | null | undefined): string | null {
  const name = hw?.gpu_name || hw?.gpu;
  if (!name) return null;
  const gb = Number(hw?.vram_total_gb);
  return Number.isFinite(gb) && gb > 0 ? `${name} (${gb.toFixed(1)} GB)` : name;
}
