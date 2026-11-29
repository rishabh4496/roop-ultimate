import { useCallback, useEffect, useMemo, useState } from 'react';
import { getJSON, postFile, postJSON } from '@engine/api';
import { useStudio } from '../../engine/studio';
import { notify } from '../../ui/controls';
import { isObject, usePref } from './prefs';

// The faceset library (app/routes_faceset.py): every action answers with the new list, which replaces
// the state. Tags are NOT an engine concept - they are kept in the browser (roop.v2.sa.library.tags,
// keyed by file name) and follow a rename.

export function useLibrary() {
  const [entries, setEntries] = useState(null);
  const [dir, setDir] = useState('');
  const [error, setError] = useState(null);

  const reload = useCallback(async () => {
    try {
      const r = await getJSON('/api/faceset/library');
      setEntries(r.entries || []); setDir(r.dir || ''); setError(null);
    } catch (e) { setError(e.message); setEntries((x) => x || []); }
  }, []);
  useEffect(() => { reload(); }, [reload]);

  const act = useCallback(async (path, body, msg) => {
    try {
      const r = await postJSON(path, body, { timeout: 0 });
      if (r?.entries) { setEntries(r.entries); if (r.dir) setDir(r.dir); } else await reload();
      if (msg) notify(typeof msg === 'function' ? msg(r) : msg);
      return r || {};
    } catch (e) { notify(e.message, 'error'); return null; }
  }, [reload]);

  return useMemo(() => ({
    entries, dir, error, reload,
    loadInto: async (e) => {
      const r = await act('/api/faceset/library/load', { filename: e.filename }, `Loaded “${e.name}” into the cast`);
      if (r) await useStudio.getState().refresh();
      return r;
    },
    save: (name) => act('/api/faceset/library/save', { name }, (r) => `Saved “${r?.saved || name}” to the library`),
    remove: (e, quiet = false) => act('/api/faceset/library/delete', { filename: e.filename }, quiet ? null : `Deleted “${e.name}”`),
    rename: (e, name) => act('/api/faceset/library/rename', { filename: e.filename, name }, `Renamed to “${name}”`),
    rebuildThumb: (e) => act('/api/faceset/library/rebuild_thumbs', { filename: e.filename }, `Rebuilt the thumbnail of “${e.name}”`),
    importFile: async (file) => {
      try {
        await postFile('/api/faceset/library/import', file, undefined, { timeout: 0 });
        await reload();
        notify(`Imported “${file.name}”`);
      } catch (err) { notify(err.message, 'error'); }
    },
    openFolder: () => act('/api/faceset/library/open', {}, null),
  }), [entries, dir, error, reload, act]);
}

const validTags = (v) => isObject(v) && Object.values(v).every((a) => Array.isArray(a) && a.every((t) => typeof t === 'string'));
const clean = (t) => String(t).trim().toLowerCase().replace(/\s+/g, ' ').slice(0, 24);

/** Browser-side tags per faceset file name. Entries that left the library are forgotten. */
export function useFacesetTags(entries, loadedOk) {
  const [tags, setTags] = usePref('library.tags', {}, validTags);
  useEffect(() => {
    if (!entries || !loadedOk) return;
    const live = new Set(entries.map((e) => e.filename));
    setTags((t) => {
      const stale = Object.keys(t).filter((k) => !live.has(k));
      if (!stale.length) return t;
      const next = { ...t };
      stale.forEach((k) => delete next[k]);
      return next;
    });
  }, [entries, loadedOk, setTags]);

  return useMemo(() => ({
    of: (filename) => tags[filename] || [],
    all: Array.from(new Set(Object.values(tags).flat())).sort(),
    add: (filenames, tag) => {
      const t = clean(tag);
      if (!t) return;
      setTags((cur) => {
        const next = { ...cur };
        filenames.forEach((f) => { const have = next[f] || []; if (!have.includes(t) && have.length < 12) next[f] = [...have, t]; });
        return next;
      });
    },
    remove: (filename, tag) => setTags((cur) => {
      const next = { ...cur };
      const left = (next[filename] || []).filter((x) => x !== tag);
      if (left.length) next[filename] = left; else delete next[filename];
      return next;
    }),
    move: (from, to) => setTags((cur) => {
      if (!cur[from] || from === to) return cur;
      const next = { ...cur, [to]: cur[from] };
      delete next[from];
      return next;
    }),
  }), [tags, setTags]);
}
