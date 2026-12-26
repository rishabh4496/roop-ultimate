// What the screens do with files on this PC, in one place.
import { bridge } from '@desktop/bridge';
import { askFirst } from '@state/ask';
import { notify } from '@state/notices';
import { fileUrl } from '../engine';
import { bytes } from '../engine/models/format';
import { deleteOutputs, reveal } from '../engine/models/outputActions';
import type { OutputFile } from '../engine';

/** Show a file in its folder: the desktop window does it itself, otherwise the engine does. No path is the output folder. */
export async function openFolderOf(path?: string): Promise<void> {
  if (path && bridge.isDesktop && await bridge.revealInExplorer(path)) return;
  await reveal(path);
}

/** The file's own address. The engine sends the name as it is on disk, so `#` and `%` are written out here. */
export const srcOf = (f: Pick<OutputFile, 'name' | 'url' | 'mtime' | 'size'>): string => {
  const url = f.url.startsWith('/outputs/') ? fileUrl(f.name) : f.url;
  return `${url}${url.includes('?') ? '&' : '?'}v=${Math.round(f.mtime)}-${f.size}`;
};

const print = (files: readonly OutputFile[]) => JSON.stringify(files.map((f) => [f.name, f.size, f.mtime]));

/** `read` gives the files as they are when the button is pressed. */
export function askDelete(files: readonly OutputFile[], read: () => readonly OutputFile[], reload: () => Promise<unknown>, done: () => void): void {
  if (!files.length) return;
  const names = new Set(files.map((f) => f.name));
  askFirst({
    title: files.length === 1 ? `Delete “${files[0].name}”?` : `Delete ${files.length} files?`,
    facts: [...(files.length > 1 ? [files.slice(0, 4).map((f) => f.name).join(', ') + (files.length > 4 ? ` and ${files.length - 4} more` : '')] : []), `${bytes(files.reduce((n, f) => n + f.size, 0))} on disk`, 'The files are removed from this PC. This cannot be undone.'],
    verb: files.length === 1 ? 'Delete file' : 'Delete files',
    digest: () => print(read().filter((f) => names.has(f.name))),
    run: async () => {
      const failed = await deleteOutputs([...names]);
      await reload();
      if (failed.length) throw new Error(failed.join('; '));
      notify(files.length === 1 ? `Deleted “${files[0].name}”` : `Deleted ${files.length} files`);
      done();
    },
  });
}
