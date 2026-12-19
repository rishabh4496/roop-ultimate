// Four temporal lock modes over real Stage 4 settings:
//
//   temporal_detection           one tracked detection pre-pass; short misses gap-filled
//   temporal_smart_skip          reuse the previous frame's face ROI when little moved
//   temporal_trajectory_smooth   zero-phase bidirectional trajectory + landmark lock
//   temporal_flow_mask_lock      flow-aligned mask boundary lock across frames
//   temporal_hf_detail_carry     flow-warped high-frequency detail carry

export const TEMPORAL_MODES = [
  {
    id: 'off',
    label: 'Off',
    hint: 'No temporal processing: every frame is detected and swapped on its own. Fastest; can flicker.',
    patch: {
      temporal_detection: false,
      temporal_smart_skip: false,
      temporal_trajectory_smooth: false,
      temporal_flow_mask_lock: false,
      temporal_hf_detail_carry: false,
    },
  },
  {
    id: 'smart_skip',
    label: 'Smart-Skip ROI',
    hint: 'Tracked detection + trajectory smooth, reusing static face ROIs when little moved.',
    patch: {
      temporal_detection: true,
      temporal_smart_skip: true,
      temporal_trajectory_smooth: true,
      temporal_flow_mask_lock: false,
      temporal_hf_detail_carry: false,
    },
  },
  {
    id: 'balanced',
    label: 'Causal + Mask Lock',
    hint: 'Tracked detection with trajectory & flow mask lock; disables HF pore carry for faster throughput.',
    patch: {
      temporal_detection: true,
      temporal_smart_skip: false,
      temporal_trajectory_smooth: true,
      temporal_flow_mask_lock: true,
      temporal_hf_detail_carry: false,
    },
  },
  {
    id: 'cinema',
    label: '3-Layer Temporal Lock',
    hint: 'Default-ON Stage 4 stack: bidirectional zero-phase trajectory, flow mask lock, and HF pore carry (resets at scene cuts).',
    patch: {
      temporal_detection: true,
      track_identities: true,
      temporal_trajectory_smooth: true,
      temporal_flow_mask_lock: true,
      temporal_hf_detail_carry: true,
    },
  },
];

const on = (v) => v === true;
const get = (s, k, d) => (s[k] === undefined || s[k] === null ? d : s[k]);

export function temporalModeOf(settings) {
  const s = settings || {};
  const td = on(get(s, 'temporal_detection', true));
  const skip = on(get(s, 'temporal_smart_skip', false));
  const traj = on(get(s, 'temporal_trajectory_smooth', true));
  const maskLock = on(get(s, 'temporal_flow_mask_lock', true));
  const hfCarry = on(get(s, 'temporal_hf_detail_carry', true));

  if (!td && !skip && !traj && !maskLock && !hfCarry) return 'off';
  if (td && skip && traj && !maskLock && !hfCarry) return 'smart_skip';
  if (td && !skip && traj && maskLock && !hfCarry) return 'balanced';
  if (td && traj && maskLock && hfCarry) return 'cinema';
  return 'custom';
}

export function temporalPatch(id) {
  const m = TEMPORAL_MODES.find((x) => x.id === id);
  return m ? { ...m.patch } : {};
}

export function temporalNote(settings) {
  const id = temporalModeOf(settings);
  const m = TEMPORAL_MODES.find((x) => x.id === id);
  if (m) return m.hint;
  const s = settings || {};
  const parts = [];
  if (on(get(s, 'temporal_detection', true))) parts.push('tracked detection');
  if (on(get(s, 'temporal_smart_skip', false))) parts.push('Smart-Skip');
  if (on(get(s, 'temporal_trajectory_smooth', true))) parts.push('trajectory lock');
  if (on(get(s, 'temporal_flow_mask_lock', true))) parts.push('flow mask lock');
  if (on(get(s, 'temporal_hf_detail_carry', true))) parts.push('HF detail carry');
  return parts.length ? `Custom: ${parts.join(', ')}.` : 'Custom: nothing temporal is on.';
}
