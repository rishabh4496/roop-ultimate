import { useCallback, useEffect, useMemo } from 'react';
import { useQuery, useQueryClient, type QueryClient } from '@tanstack/react-query';
import { notify } from '@state/notices';
import { fileQueries } from '@state/queries/files';
import { keys } from '@state/queries/keys';
import { messageOf, postFile, postJSON } from './api';
import { isObject, usePref } from './models/prefs';
import type { FacesetEntry, FacesetLibrary } from './server';
import { useStudio } from './studio';

// The faceset library (app/routes_faceset.py): every action answers with the new list, which replaces
// the cached one. Tags are NOT an engine concept - they are kept in the browser (roop.v3.library.tags,
// keyed by file name) and follow a rename.

type Reply = Partial<FacesetLibrary>;
type Entry = Pick<FacesetEntry, 'filename' | 'name'>;

/** The writes, for any client. Each says what happened itself; null (or false) = refused. */
export function libraryActions(client: QueryClient) {
  const reload = () => client.invalidateQueries({ queryKey: keys.facesets });
  const act = async (path: string, body: object, msg: string | ((r: Reply) => string) | null = null): Promise<Reply | null> => {
    try {
      const r = await postJSON<Reply | null>(path, body, { timeout: 0 });
      if (Array.isArray(r?.entries)) {
        const { entries, dir } = r;
        client.setQueryData<FacesetLibrary>(keys.facesets, (was) => ({ entries, dir: dir || was?.dir || '' }));
      } else await reload();
      if (msg) notify(typeof msg === 'function' ? msg(r || {}) : msg);
      return r || {};
    } catch (e) { notify(messageOf(e), 'error'); return null; }
  };
  return {
    reload,
    loadInto: async (e: Entry) => {
      const r = await act('/api/faceset/library/load', { filename: e.filename }, `Loaded “${e.name}” into the cast`);
      if (r) {
        try { await useStudio.getState().refresh(); }
        catch (err) { notify(`Could not refresh the cast: ${messageOf(err)}`, 'warn'); }
      }
      return r;
    },
    /** `index`: which source of the cast. */
    save: (name: string, index: number) => act('/api/faceset/library/save', { name, index }, (r) => `Saved “${r.saved || name}” to the library`),
    remove: async (e: Entry, quiet = false): Promise<boolean> => {
      const r = await act('/api/faceset/library/delete', { filename: e.filename });
      if (!r) return false;
      if (!Array.isArray(r.entries) || r.entries.some((entry) => entry.filename === e.filename)) {
        notify(`Could not delete “${e.name}” from the library`, 'error');
        return false;
      }
      if (!quiet) notify(`Deleted “${e.name}”`);
      return true;
    },
    rename: (e: Entry, name: string) => act('/api/faceset/library/rename', { filename: e.filename, name }, `Renamed to “${name}”`),
    rebuildThumb: (e: Entry) => act('/api/faceset/library/rebuild_thumbs', { filename: e.filename }, `Rebuilt the thumbnail of “${e.name}”`),
    importFile: async (file: File): Promise<void> => {
      try {
        const r = await postFile<{ imported?: string }>('/api/faceset/library/import', file, undefined, { timeout: 0 });
        await reload();
        notify(`Imported “${r?.imported || file.name}”`);
      } catch (err) { notify(messageOf(err), 'error'); }
    },
    openFolder: () => act('/api/faceset/library/open', {}),
  };
}

export type Library = ReturnType<typeof libraryActions> & {
  /** null until the first answer; empty when that was an error. */
  entries: FacesetEntry[] | null;
  dir: string;
  error: string | null;
};

export function useLibrary(): Library {
  const client = useQueryClient();
  const { data, error } = useQuery(fileQueries.facesets());
  const actions = useMemo(() => libraryActions(client), [client]);
  return useMemo(() => ({ ...actions, entries: data?.entries ?? (error ? [] : null), dir: data?.dir ?? '', error: error ? messageOf(error) : null }), [actions, data, error]);
}

type Tags = Record<string, string[]>;
const validTags = (v: unknown): boolean => isObject(v) && Object.values(v as object).every((a) => Array.isArray(a) && a.every((t) => typeof t === 'string'));
const clean = (t: string) => String(t).trim().toLowerCase().replace(/\s+/g, ' ').slice(0, 24);
const NO_TAGS: Tags = {};

export interface FacesetTags {
  of: (filename: string) => string[];
  all: string[];
  add: (filenames: string[], tag: string) => void;
  remove: (filename: string, tag: string) => void;
  move: (from: string, to: string) => void;
}

/** Browser-side tags per faceset file name. Entries that left the library are forgotten. */
export function useFacesetTags(entries: readonly Pick<FacesetEntry, 'filename'>[] | null, loadedOk: boolean): FacesetTags {
  const [tags, setTags] = usePref<Tags>('library.tags', NO_TAGS, validTags);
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

  const add = useCallback((filenames: string[], tag: string) => {
    const t = clean(tag);
    if (!t) return;
    setTags((cur) => {
      const next = { ...cur };
      filenames.forEach((f) => { const have = next[f] || []; if (!have.includes(t) && have.length < 12) next[f] = [...have, t]; });
      return next;
    });
  }, [setTags]);

  return useMemo(() => ({
    of: (filename) => tags[filename] || [],
    all: Array.from(new Set(Object.values(tags).flat())).sort(),
    add,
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
  }), [tags, add, setTags]);
}
