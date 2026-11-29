import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

// Multi-select the way a file manager does it: click toggles, Shift-click extends from the anchor to
// here, Ctrl/Cmd-click toggles. `keys` is the visible order (memoised by the caller); a key that leaves
// it (filtered out, deleted) leaves the selection too.

export function useSelection(keys) {
  const [selected, setSelected] = useState(() => new Set());
  const anchor = useRef(null);
  const order = useRef(keys);
  useEffect(() => {
    order.current = keys;
    setSelected((prev) => {
      if (!prev.size) return prev;
      const live = new Set(keys);
      const next = new Set();
      prev.forEach((k) => { if (live.has(k)) next.add(k); });
      return next.size === prev.size ? prev : next;
    });
  }, [keys]);

  const toggle = useCallback((key, { shift = false } = {}) => {
    setSelected((prev) => {
      const next = new Set(prev);
      const list = order.current;
      if (shift && anchor.current != null) {
        const a = list.indexOf(anchor.current);
        const b = list.indexOf(key);
        if (a >= 0 && b >= 0) {
          for (let i = Math.min(a, b); i <= Math.max(a, b); i += 1) next.add(list[i]);
          return next;
        }
      }
      if (next.has(key)) next.delete(key); else next.add(key);
      anchor.current = key;
      return next;
    });
  }, []);
  const all = useCallback(() => setSelected(new Set(order.current)), []);
  const clear = useCallback(() => { anchor.current = null; setSelected(new Set()); }, []);
  const set = useCallback((list) => setSelected(new Set(list)), []);

  return useMemo(() => ({
    selected, count: selected.size, has: (k) => selected.has(k), toggle, all, clear, set,
    allSelected: keys.length > 0 && selected.size === keys.length,
  }), [selected, toggle, all, clear, set, keys.length]);
}
