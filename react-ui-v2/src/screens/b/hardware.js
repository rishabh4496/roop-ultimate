import { useCallback, useEffect, useState } from 'react';
import { getJSON } from '@engine/api';

// The detected machine (GET /api/system/hardware), fetched once and shared by every panel that labels
// a number with the device it was measured on. Nothing here assumes a particular GPU.

let cache = null; // { hw } | { error }
let pending = null;
const listeners = new Set();

const publish = (v) => { cache = v; listeners.forEach((fn) => fn(v)); };

function load(refresh) {
  if (pending) return pending;
  pending = getJSON(`/api/system/hardware${refresh ? '?refresh=true' : ''}`, { timeout: 30000 })
    .then((hw) => publish({ hw }))
    .catch((e) => publish({ error: e.message || 'unreachable' }))
    .finally(() => { pending = null; });
  return pending;
}

/** { hw, error, loading, reload } - hw is null until the probe answers or when it is unavailable. */
export function useHardware() {
  const [state, setState] = useState(cache);
  useEffect(() => {
    listeners.add(setState);
    if (!cache) load(false);
    else setState(cache);
    return () => { listeners.delete(setState); };
  }, []);
  const reload = useCallback(() => load(true), []);
  return { hw: state?.hw || null, error: state?.error || '', loading: !state, reload };
}

/** "NVIDIA GeForce RTX 4070 (12.0 GB)", or "this machine's GPU" when nothing was detected. */
export function deviceLabel(hw) {
  const name = hw?.gpu_name || hw?.gpu;
  if (!name) return null;
  const gb = Number(hw.vram_total_gb);
  return Number.isFinite(gb) && gb > 0 ? `${name} (${gb.toFixed(1)} GB)` : name;
}
