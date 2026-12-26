import { useEffect, useRef, type Key, type ReactNode } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';
import { useElementSize } from './hooks';
import { columnsFor } from './scale';

interface Rolling<T> {
  /** What is listed: "Faces". */
  label: string;
  items: readonly T[];
  getKey: (item: T, index: number) => Key;
  render: (item: T, index: number) => ReactNode;
  /** Kept in view when it changes. */
  activeIndex?: number;
  className?: string;
}
export interface VirtualListProps<T> extends Rolling<T> { /** Every row has this height. */ rowHeight: number }

/** A long list of equal rows. Only the rows in view are mounted. Its parent gives it a height. */
export function VirtualList<T>({ label, items, getKey, render, activeIndex, className = '', rowHeight }: VirtualListProps<T>) {
  'use no memo'; // the virtualizer answers from its own state, which the compiler would freeze
  const box = useRef<HTMLDivElement>(null);
  // oxlint-disable-next-line react/incompatible-library -- not memoized, see above
  const roll = useVirtualizer({ count: items.length, getScrollElement: () => box.current, estimateSize: () => rowHeight, overscan: 8, getItemKey: (i) => getKey(items[i], i) });
  const hadFocus = useRef(false);
  useEffect(() => {
    const el = box.current;
    if (!el) return undefined;
    const onIn = () => { hadFocus.current = true; };
    const onOut = (e: FocusEvent) => { if (!el.contains(e.relatedTarget as Node | null)) hadFocus.current = false; };
    el.addEventListener('focusin', onIn);
    el.addEventListener('focusout', onOut);
    return () => { el.removeEventListener('focusin', onIn); el.removeEventListener('focusout', onOut); };
  }, []);
  useEffect(() => { roll.measure(); }, [roll, rowHeight]);
  useEffect(() => { if (activeIndex !== undefined && activeIndex >= 0) roll.scrollToIndex(activeIndex); }, [roll, activeIndex]);
  const rows = roll.getVirtualItems();
  useEffect(() => {
    const el = box.current;
    if (el && hadFocus.current && document.activeElement === document.body) el.focus({ preventScroll: true });
  }, [rows]);
  return (
    // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- a scrolling region must be reachable by keyboard
    <div ref={box} className={`rolls ${className}`} role="list" aria-label={label} tabIndex={0}>
      <div role="presentation" className="relative" style={{ height: roll.getTotalSize() }}>
        {rows.map((row) => (
          <div key={row.key} role="listitem" aria-setsize={items.length} aria-posinset={row.index + 1} className="absolute inset-x-0 top-0" style={{ height: rowHeight, transform: `translateY(${row.start}px)` }}>{render(items[row.index], row.index)}</div>
        ))}
      </div>
    </div>
  );
}

export interface VirtualGridProps<T> extends Rolling<T> { /** Columns are at least this wide. */ minWidth: number; /** The height of a cell for its width: `(w) => w * 0.75 + 44`. */ cellHeight: (width: number) => number; gap?: number }

/** A long grid of equal cards. Only the rows in view are mounted. Its parent gives it a height. */
export function VirtualGrid<T>({ label, items, getKey, render, activeIndex, className = '', minWidth, cellHeight, gap = 12 }: VirtualGridProps<T>) {
  'use no memo';
  const box = useRef<HTMLDivElement>(null);
  const [measure, { width }] = useElementSize();
  const columns = columnsFor(width, minWidth, gap);
  const height = cellHeight((width - gap * (columns - 1)) / columns);
  // oxlint-disable-next-line react/incompatible-library -- not memoized, see above
  const roll = useVirtualizer({ count: width ? Math.ceil(items.length / columns) : 0, getScrollElement: () => box.current, estimateSize: () => height + gap, overscan: 2 });
  const hadFocus = useRef(false);
  useEffect(() => {
    const el = box.current;
    if (!el) return undefined;
    const onIn = () => { hadFocus.current = true; };
    const onOut = (e: FocusEvent) => { if (!el.contains(e.relatedTarget as Node | null)) hadFocus.current = false; };
    el.addEventListener('focusin', onIn);
    el.addEventListener('focusout', onOut);
    return () => { el.removeEventListener('focusin', onIn); el.removeEventListener('focusout', onOut); };
  }, []);
  useEffect(() => { roll.measure(); }, [roll, height, gap]);
  useEffect(() => { if (activeIndex !== undefined && activeIndex >= 0) roll.scrollToIndex(Math.floor(activeIndex / columns)); }, [roll, activeIndex, columns]);
  const rows = roll.getVirtualItems();
  useEffect(() => {
    const el = box.current;
    if (el && hadFocus.current && document.activeElement === document.body) el.focus({ preventScroll: true });
  }, [rows]);
  return (
    // oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- a scrolling region must be reachable by keyboard
    <div ref={box} className={`rolls p-3 ${className}`} role="list" aria-label={label} tabIndex={0}>
      <div ref={measure} role="presentation" className="relative" style={{ height: Math.max(0, roll.getTotalSize() - gap) }}>
        {rows.map((row) => (
          <div key={row.key} role="presentation" className="absolute inset-x-0 top-0 grid" style={{ gap, height, gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))`, transform: `translateY(${row.start}px)` }}>
            {items.slice(row.index * columns, (row.index + 1) * columns).map((item, i) => {
              const index = row.index * columns + i;
              return <div key={getKey(item, index)} role="listitem" aria-setsize={items.length} aria-posinset={index + 1} className="min-w-0">{render(item, index)}</div>;
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
