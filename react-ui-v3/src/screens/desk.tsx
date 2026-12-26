// The frame the list screens share: a main pane, an optional details pane that becomes a sheet when there is no room, and the
// two small shapes they all print: label and value pairs, and a sortable column head.
import { useEffect, type ReactNode } from 'react';
import { ArrowDown, ArrowUp, X } from 'lucide-react';
import { numIn, usePref } from '../engine/models/prefs';
import { isTyping } from '../shell/shellCommands';
import { IconButton, Pane, Sheet, Splitter, useMediaQuery } from '../ui';
import './desk.css';

/** Side panes are sheets below this width (docs/UI_V3_DESIGN_SYSTEM.md). */
export const useNarrow = () => useMediaQuery('(max-width: 1100px)');

export interface Side { title: string; actions?: ReactNode; body: ReactNode; padded?: boolean }

/** The list and, when something in it is open, its details. The width of the details is kept per screen. */
export function Bench({ id, side, onClose, width = 380, children }: { id: string; side: Side | null; onClose: () => void; width?: number; children: ReactNode }) {
  const narrow = useNarrow();
  const [size, setSize] = usePref(`bench.${id}`, width, numIn(280, 900));
  return (
    <div className="flex min-h-0 min-w-0 flex-1">
      <div className="@container flex min-h-0 min-w-0 flex-1 flex-col">{children}</div>
      {side && !narrow && (
        <>
          <Splitter label="Details width" pane="after" value={size} min={280} max={900} reset={width} onChange={setSize} />
          <div className="bench-side" style={{ width: size }}>
            <Pane title={side.title} padded={side.padded} actions={<>{side.actions}<IconButton icon={X} size="sm" label="Close the details" onClick={onClose} /></>}>{side.body}</Pane>
          </div>
        </>
      )}
      <Sheet open={!!side && narrow} onClose={onClose} title={side?.title ?? ''} width={440}>
        {side?.actions && <div className="mb-3 flex flex-wrap items-center gap-2">{side.actions}</div>}
        {side?.body}
      </Sheet>
    </div>
  );
}

export type Fact = readonly [label: string, value: ReactNode];
/** Label and value pairs. A value nobody knows (null, undefined, '') is left out rather than guessed. */
export function Facts({ rows }: { rows: readonly Fact[] }) {
  return (
    <dl className="pairs">
      {rows.filter(([, v]) => v !== null && v !== undefined && v !== '').map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
    </dl>
  );
}

export interface Sort<K extends string> { key: K; dir: 'asc' | 'desc' }
/** The head of a column that sorts. Pressing the sorted one turns it round. */
export function SortHead<K extends string>({ id, label, sort, onSort, first = 'desc', className = '' }: { id: K; label: string; sort: Sort<K>; onSort: (sort: Sort<K>) => void; first?: 'asc' | 'desc'; className?: string }) {
  const on = sort.key === id;
  const Arrow = sort.dir === 'asc' ? ArrowUp : ArrowDown;
  return (
    <button type="button" className={`col-sort ${className}`} aria-pressed={on} aria-label={`Sort by ${label.toLowerCase()}${on ? `, now ${sort.dir === 'asc' ? 'lowest' : 'highest'} first` : ''}`}
      onClick={() => onSort({ key: id, dir: on ? (sort.dir === 'asc' ? 'desc' : 'asc') : first })}>
      {label}{on && <Arrow aria-hidden="true" />}
    </button>
  );
}

/** The file-manager keys over a list with a selection: Ctrl+A, Escape and Delete. Not while typing, nor behind a dialog. */
export function useListKeys({ count, all, clear, remove }: { count: number; all: () => void; clear: () => void; remove: () => void }) {
  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.repeat || isTyping(e.target) || document.querySelector('dialog[open], :popover-open')) return;
      if ((e.ctrlKey || e.metaKey) && !e.shiftKey && !e.altKey && e.key.toLowerCase() === 'a') { e.preventDefault(); all(); }
      else if (!count || e.ctrlKey || e.metaKey || e.altKey) return;
      else if (e.key === 'Escape') { e.preventDefault(); clear(); }
      else if (e.key === 'Delete') { e.preventDefault(); remove(); }
    };
    window.addEventListener('keydown', press);
    return () => window.removeEventListener('keydown', press);
  }, [count, all, clear, remove]);
}
