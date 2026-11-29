import { getJSON, postFiles, postJSON } from '@engine/api';
import { useStudio } from '../../engine/studio';
import { notify } from '../../ui/controls';

// Engine calls ScreensA makes on output files. Every one is an endpoint 1.0's Gallery already uses:
// /api/output(/delete), /api/reveal, /api/export/{presets,apply}, /api/target/add, /api/source/add.

export const listOutputs = () => getJSON('/api/output');

export async function deleteOutputs(names) {
  const failed = [];
  for (const name of names) {
    try { await postJSON('/api/output/delete', { name }); }
    catch (err) { failed.push(`Could not delete “${name}”: ${err.message}`); }
  }
  return failed;
}

export async function reveal(path) {
  try { await postJSON('/api/reveal', path ? { path } : {}); } catch (e) { notify(e.message, 'error'); }
}

export async function copyText(text, what = 'Copied') {
  try { await navigator.clipboard.writeText(text); notify(what); } catch { notify('The browser blocked the clipboard', 'error'); }
}

async function asFile(f) {
  const res = await fetch(f.url);
  if (!res.ok) throw new Error(`could not read ${f.name} (${res.status})`);
  return new File([await res.blob()], f.name);
}

/** Puts an output into the Studio's media bin. */
export async function reuseAsTarget(f) {
  try {
    await postFiles('/api/target/add', [await asFile(f)], undefined, { timeout: 0 });
    await useStudio.getState().refresh();
    notify(`Added “${f.name}” to the Studio's targets`);
  } catch (e) { notify(`Could not use it as a target: ${e.message}`, 'error'); }
}

/** Extracts the faces of an output into the cast. */
export async function reuseAsSource(f) {
  try {
    const before = (await getJSON('/api/state')).source_faces?.length || 0;
    const r = await postFiles('/api/source/add', [await asFile(f)], undefined, { timeout: 0 });
    const added = (r?.source_faces?.length || 0) - before;
    await useStudio.getState().refresh();
    if (r?.errors?.length) notify(r.errors[0].message, 'error');
    else if (r?.unsupported?.length) notify('That file cannot be used as a source', 'error');
    else if (added > 0) notify(`Added ${added} face${added === 1 ? '' : 's'} from “${f.name}” to the cast`);
    else notify('No face was found in that file', 'error');
  } catch (e) { notify(`Could not use it as a source: ${e.message}`, 'error'); }
}

export async function exportPreset(name, preset) {
  try {
    const r = await postJSON('/api/export/apply', { source: name, preset }, { timeout: 0 });
    notify(`Exported ${r.name}`);
    return r;
  } catch (e) { notify(e.message, 'error'); return null; }
}

export const listPresets = () => getJSON('/api/export/presets').then((r) => r.presets || []).catch(() => []);
