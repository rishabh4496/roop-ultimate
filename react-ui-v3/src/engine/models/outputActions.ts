import { getJSON, messageOf, postFiles, postJSON } from '../api';
import type { ExportedFile, OutputFile } from '../server';
import type { EngineStateResponse } from '../types';
import { useStudio } from '../studio';
import { notify } from '@state/notices';

// What can be done with a finished file. Every one is an endpoint 1.0's Gallery already uses:
// /api/output/delete, /api/reveal, /api/export/apply, /api/target/add, /api/source/add.

export async function deleteOutputs(names: readonly string[]): Promise<string[]> {
  const failed: string[] = [];
  for (const name of names) {
    try { await postJSON('/api/output/delete', { name }); }
    catch (err) { failed.push(`Could not delete “${name}”: ${messageOf(err)}`); }
  }
  return failed;
}

export async function reveal(path?: string | null): Promise<void> {
  try { await postJSON('/api/reveal', path ? { path } : {}); } catch (e) { notify(messageOf(e), 'error'); }
}

export async function copyText(text: string, what = 'Copied'): Promise<void> {
  try { await navigator.clipboard.writeText(text); notify(what); } catch { notify('The browser blocked the clipboard', 'error'); }
}

type OutputRef = Pick<OutputFile, 'name' | 'url'>;
interface UploadReply { source_faces?: unknown[]; errors?: Array<{ message: string }>; unsupported?: unknown[] }
async function asFile(f: OutputRef): Promise<File> {
  const res = await fetch(f.url);
  if (!res.ok) throw new Error(`could not read ${f.name} (${res.status})`);
  return new File([await res.blob()], f.name);
}

/** Puts an output into the Studio's media bin. */
export async function reuseAsTarget(f: OutputRef): Promise<void> {
  try {
    await postFiles('/api/target/add', [await asFile(f)], undefined, { timeout: 0 });
    await useStudio.getState().refresh();
    notify(`Added “${f.name}” to the Studio's targets`);
  } catch (e) { notify(`Could not use it as a target: ${messageOf(e)}`, 'error'); }
}

/** Extracts the faces of an output into the cast. */
export async function reuseAsSource(f: OutputRef): Promise<void> {
  try {
    const before = (await getJSON<EngineStateResponse>('/api/state')).source_faces?.length || 0;
    const r = await postFiles<UploadReply>('/api/source/add', [await asFile(f)], undefined, { timeout: 0 });
    const added = (r?.source_faces?.length || 0) - before;
    await useStudio.getState().refresh();
    if (r?.errors?.length) notify(r.errors[0]!.message, 'error');
    else if (r?.unsupported?.length) notify('That file cannot be used as a source', 'error');
    else if (added > 0) notify(`Added ${added} face${added === 1 ? '' : 's'} from “${f.name}” to the cast`);
    else notify('No face was found in that file', 'error');
  } catch (e) { notify(`Could not use it as a source: ${messageOf(e)}`, 'error'); }
}

export async function exportPreset(name: string, preset: string): Promise<ExportedFile | null> {
  try {
    const r = await postJSON<ExportedFile>('/api/export/apply', { source: name, preset }, { timeout: 0 });
    notify(`Exported ${r.name}`);
    return r;
  } catch (e) { notify(messageOf(e), 'error'); return null; }
}
