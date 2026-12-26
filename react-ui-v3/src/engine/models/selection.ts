import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

// Multi-select the way a file manager does it: click toggles, Shift-click extends from the anchor to
// here, Ctrl/Cmd-click toggles. `keys` is the visible order (memoised by the caller); a key that leaves
// it (filtered out, deleted) leaves the selection too.

export interface Selection {
  selected: ReadonlySet<string>; count: number; has: (key: string) => boolean; toggle: (key: string, opts?: { shift?: boolean }) => void;
  all: () => void; clear: () => void; allSelected: boolean;
}
export function useSelection(keys: readonly string[]): Selection {
  const [stored, setSelected] = useState(() => new Set<string>());
  const anchor = useRef<string | null>(null);
  const live = useMemo(() => new Set(keys), [keys]);
  const selected = useMemo(() => new Set([...stored].filter((k) => live.has(k))), [stored, live]);
  useEffect(() => {
    if (anchor.current != null && !live.has(anchor.current)) anchor.current = null;
    setSelected((prev) => {
      const next = new Set([...prev].filter((k) => live.has(k)));
      return next.size === prev.size ? prev : next;
    });
  }, [live]);

  const toggle = useCallback((key: string, { shift = false }: { shift?: boolean } = {}) => {
    const a = shift && anchor.current != null ? keys.indexOf(anchor.current) : -1;
    const b = keys.indexOf(key);
    if (b < 0) return;
    if (a < 0) anchor.current = key;
    setSelected((prev) => {
      const next = new Set(prev);
      if (a >= 0) {
        for (let i = Math.min(a, b); i <= Math.max(a, b); i += 1) next.add(keys[i]!);
      } else if (next.has(key)) next.delete(key);
      else next.add(key);
      return next;
    });
  }, [keys]);
  const all = useCallback(() => { anchor.current = null; setSelected(new Set(keys)); }, [keys]);
  const clear = useCallback(() => { anchor.current = null; setSelected(new Set()); }, []);

  return useMemo(() => ({
    selected, count: selected.size, has: (k) => selected.has(k), toggle, all, clear,
    allSelected: keys.length > 0 && selected.size === keys.length,
  }), [selected, toggle, all, clear, keys.length]);
}
