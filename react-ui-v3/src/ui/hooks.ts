import { useCallback, useState, useSyncExternalStore } from 'react';

/** Does this media query match? Follows changes. */
export function useMediaQuery(query: string): boolean {
  const listen = useCallback((fn: () => void) => {
    const mq = window.matchMedia(query);
    mq.addEventListener('change', fn);
    return () => mq.removeEventListener('change', fn);
  }, [query]);
  return useSyncExternalStore(listen, () => window.matchMedia(query).matches);
}

/** `const [ref, size] = useElementSize()`: the content box in whole pixels, 0 x 0 until measured. */
export function useElementSize<T extends Element = HTMLDivElement>(): [ref: (el: T | null) => (() => void) | void, size: { width: number; height: number }] {
  const [size, setSize] = useState({ width: 0, height: 0 });
  const ref = useCallback((el: T | null) => {
    if (!el) return;
    const watch = new ResizeObserver(([entry]) => {
      const width = Math.round(entry.contentRect.width);
      const height = Math.round(entry.contentRect.height);
      setSize((s) => (s.width === width && s.height === height ? s : { width, height }));
    });
    watch.observe(el);
    return () => watch.disconnect();
  }, []);
  return [ref, size];
}

/** The value being edited until it is committed: `onChange` hears every step, `onCommit` only the last one. */
export function useDraft<T>(value: T, onChange?: (value: T) => void, onCommit?: (value: T) => void) {
  const [draft, setDraft] = useState<{ value: T } | null>(null);
  return {
    shown: draft ? draft.value : value,
    edit: (next: T) => { setDraft({ value: next }); onChange?.(next); },
    commit: () => { if (draft) { setDraft(null); onCommit?.(draft.value); } },
    drop: () => setDraft(null),
  };
}
