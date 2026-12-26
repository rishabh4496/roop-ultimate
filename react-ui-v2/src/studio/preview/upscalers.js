// No imports on purpose: the Studio's Fine-tune spec reads this list too, and the spec is imported by the
// settings store's history (presets.js), which grid.js itself depends on.
// The engine's frame upscalers (api._FRAME_UPSCALERS) and its classical resizers (api._classical_spec).
// 1.0 kept this list inside FaceSwap.jsx, which 2.0 may not import, so it is restated here.
export const UPSCALERS = [
  { value: 'esrganx2', label: 'Real-ESRGAN ×2' },
  { value: 'esrganx4', label: 'Real-ESRGAN ×4' },
  { value: 'esrgan_anime_x4', label: 'Real-ESRGAN Anime ×4' },
  { value: 'ultrasharp_x4', label: 'Ultra-Sharp ×4' },
  { value: 'lsdirx4', label: 'LSDIR ×4' },
  { value: 'clear_reality_x4', label: 'Clear Reality ×4' },
  { value: 'span_x4', label: 'SPAN ×4' },
  { value: 'compact_x4', label: 'Compact ×4 (fast AI)' },
  { value: 'nomos8k_x4', label: 'Nomos8k ×4' },
  { value: 'seedvr2', label: 'SeedVR2 3B up to 1080p (very slow)' },
  { value: 'lanczos_x2', label: 'Lanczos ×2 (no AI)' },
  { value: 'lanczos_x4', label: 'Lanczos ×4 (no AI)' },
  { value: 'fsr_x2', label: 'FSR-lite ×2 (no AI)' },
  { value: 'fsr_x4', label: 'FSR-lite ×4 (no AI)' },
  { value: 'spline_x2', label: 'Spline36 ×2 (no AI)' },
  { value: 'spline_x4', label: 'Spline36 ×4 (no AI)' },
  { value: 'sinc_x2', label: 'Sinc ×2 (no AI)' },
  { value: 'sinc_x4', label: 'Sinc ×4 (no AI)' },
];
