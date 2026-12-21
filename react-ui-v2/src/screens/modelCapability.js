// Model Center capability join: what the engine offers (/api/meta), what is selected (settings), which
// required files are not verified on disk (/api/models/integrity) and the helper readiness. Pure, so the
// render check pins it without a backend. Options are not mapped to files, so no option is claimed runnable.

export const CAPABILITY_FAMILIES = [
  { key: 'swap_model', list: 'swap_models', title: 'Swapper' },
  { key: 'selected_enhancer', list: 'enhancers', title: 'Restorer' },
  { key: 'mask_engine', list: 'mask_engines', title: 'Mask' },
  { key: 'detector_engine', list: 'detector_engines', title: 'Detector' },
  { key: 'recognizer', list: 'recognizers', title: 'Render recognizer' },
  { key: 'lipsync_model', list: 'lipsync_models', title: 'Lip-sync model' },
  { key: 'sam2_model_size', list: 'sam2_model_sizes', title: 'SAM 2 size' },
];

const BAD_STATUS = ['missing', 'corrupt'];

export function joinCapabilities({ meta = {}, settings = {}, integrity = null, helpers = [] } = {}) {
  const blocked = (integrity?.files || [])
    .filter((f) => f.required && BAD_STATUS.includes(f.status))
    .map((f) => ({ file: f.file, reason: f.error || (f.status === 'corrupt' ? 'failed hash check' : 'missing on disk') }));
  const families = CAPABILITY_FAMILIES
    .filter((f) => Array.isArray(meta[f.list]) && meta[f.list].length)
    .map((f) => ({ key: f.key, title: f.title, selected: settings[f.key] == null ? null : String(settings[f.key]), options: meta[f.list].map(String) }));
  const providers = (meta.providers || []).map((name) => ({
    name,
    active: meta.active_provider === name,
    available: (meta.available_providers || []).includes(name),
    selected: settings.provider === name,
  }));
  const checked = !!integrity && integrity.phase !== 'unavailable' && !integrity.busy;
  return {
    families,
    providers,
    blocked,
    helpers: helpers.map((h) => ({ id: h.id, title: h.title, ready: !!h.ready })),
    checked,
    ready: checked && blocked.length === 0,
  };
}
