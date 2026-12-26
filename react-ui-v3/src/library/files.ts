import { askFirst } from '@state/ask';
import { notify } from '@state/notices';
import { bytes } from '../engine/models/format';
import type { Library } from '../engine/useLibrary';
import type { FacesetEntry } from '../engine';

const print = (entries: readonly FacesetEntry[]) => JSON.stringify(entries.map((e) => [e.filename, e.size, e.mtime]));

/** `read` gives the library as it is when the button is pressed. */
export function askRemove(list: readonly FacesetEntry[], lib: Library, read: () => readonly FacesetEntry[], gone: (filename: string) => void): void {
  if (!list.length) return;
  const names = new Set(list.map((e) => e.filename));
  askFirst({
    title: list.length === 1 ? `Delete “${list[0].name}” from the library?` : `Delete ${list.length} facesets from the library?`,
    facts: [
      ...(list.length > 1 ? [`${list.slice(0, 4).map((e) => e.name).join(', ')}${list.length > 4 ? ` and ${list.length - 4} more` : ''}`] : []),
      `${bytes(list.reduce((n, e) => n + e.size, 0))} on disk, ${list.reduce((n, e) => n + (e.faces ?? 0), 0)} faces`,
      'The file is removed from this PC. This cannot be undone.',
    ],
    verb: 'Delete',
    digest: () => print(read().filter((e) => names.has(e.filename))),
    run: async () => {
      let done = 0;
      for (const e of list) if (await lib.remove(e, list.length > 1)) { done += 1; gone(e.filename); }
      if (done < list.length) throw new Error(list.length === 1 ? 'The engine did not delete it.' : `Deleted ${done} of ${list.length}. The engine did not delete the rest.`);
      if (list.length > 1) notify(`Deleted ${done} facesets`);
    },
  });
}

/** The name a face of the cast would be saved under: "oak.fsz3d" is saved as "oak". */
export const bareName = (name: string | null): string => (name ?? '').replace(/\.(fsz3d|fsz|jpe?g|png|webp|bmp)$/i, '');
export const exportHref = (e: FacesetEntry): string => `/api/file?path=${encodeURIComponent(e.path)}`;
