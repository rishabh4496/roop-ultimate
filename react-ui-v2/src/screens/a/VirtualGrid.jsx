import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';

// ── VirtualGrid: a scroll pane that only mounts the rows in view ─────────────
// Grid mode packs as many `cell`-wide columns as fit; list mode is one column. Rows are measured, so a
// card that grows (an inline report) pushes the rows below it instead of being clipped. The pane has its
// own scroll (height set by .sa-pane in screens-a.css) so it does not depend on how the shell scrolls.

export default function VirtualGrid({
  items, getKey, renderItem, mode = 'grid', cell = 240, gap = 12, ratio = 16 / 9, caption = 92, listRow = 64,
  apiRef, className = '', label, onKeyDown, testid,
}) {
  const scrollRef = useRef(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el) return undefined;
    const ro = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const cols = mode === 'list' ? 1 : Math.max(1, Math.floor((width + gap) / (cell + gap)));
  const cellW = cols ? (width - gap * (cols - 1)) / cols : cell;
  const rowH = mode === 'list' ? listRow : Math.round(cellW / ratio + caption);
  const rows = Math.ceil(items.length / cols);

  const virt = useVirtualizer({
    count: rows, getScrollElement: () => scrollRef.current, estimateSize: () => rowH + gap, overscan: 3,
    measureElement: (el) => el.getBoundingClientRect().height + gap,
  });
  useEffect(() => { virt.measure(); }, [virt, rowH, cols]);
  useEffect(() => {
    if (!apiRef) return undefined;
    apiRef.current = { scrollToIndex: (i) => virt.scrollToIndex(Math.floor(i / cols), { align: 'auto' }) };
    return () => { apiRef.current = null; };
  }, [apiRef, virt, cols]);

  return (
    <div ref={scrollRef} className={`sa-pane ${className}`} onKeyDown={onKeyDown} data-testid={testid} aria-label={label} role="group">
      <div style={{ height: virt.getTotalSize(), position: 'relative', width: '100%' }}>
        {width > 0 && virt.getVirtualItems().map((vr) => {
          const start = vr.index * cols;
          return (
            <div key={vr.key} ref={virt.measureElement} data-index={vr.index} className="sa-vrow"
              style={{ transform: `translateY(${vr.start}px)`, gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`, gap, paddingBottom: 0 }}>
              {items.slice(start, start + cols).map((it, j) => (
                <React.Fragment key={getKey(it)}>{renderItem(it, start + j)}</React.Fragment>
              ))}
            </div>
          );
        })}
      </div>
    </div>
  );
}
