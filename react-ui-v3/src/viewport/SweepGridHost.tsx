import { useEffect, useMemo } from 'react';
import type { GridPane, SweepGridProps } from '@state/contracts';
import { countRender } from '@state/renderCounter';
import { ViewportController } from './ViewportController';
import { ViewportProvider } from './useViewport';
import { ViewportSurface } from './ViewportSurface';
import './viewport.css';

export default function SweepGridHost({ cells, rowLabel, rowValues, colLabel, colValues, onPick }: SweepGridProps) {
  countRender('SweepGridHost');
  const controller = useMemo(() => new ViewportController(), []);
  useEffect(() => { controller.resume(); return () => controller.destroy(); }, [controller]);

  return <ViewportProvider value={controller}>
    <section className="viewport-grid viewport-grid--sweep" aria-label="Parameter sweep comparison">
      {cells.slice(0, 9).map((pane, index) => {
        const row = Math.floor(index / 3), col = index % 3;
        return <GridCell key={pane.id} pane={pane} controller={controller} row={row} col={col} onPick={() => onPick(row, col)} />;
      })}
      <div className="viewport-grid__sweep-head"><strong>{colLabel}</strong>{colValues.slice(0, 3).map((value, index) => <span key={`${index}-${value}`}>{value}</span>)}</div>
      <div className="viewport-grid__sweep-side"><strong>{rowLabel}</strong>{rowValues.slice(0, 3).map((value, index) => <span key={`${index}-${value}`}>{value}</span>)}</div>
    </section>
  </ViewportProvider>;
}

function GridCell({ pane, controller, row, col, onPick }: { pane: GridPane; controller: ViewportController; row: number; col: number; onPick: () => void }) {
  const sources = useMemo(() => [pane.url], [pane.url]);
  const name = `${pane.label}, ${row + 1} of 3 by ${col + 1} of 3`;
  return <div className="viewport-grid__pane">
    <ViewportSurface controller={controller} sources={sources} mode="single" frameWidth={1280} frameHeight={720} busy={pane.busy} error={pane.error}>
      {pane.note && <span className="viewport-grid__label">{pane.note}</span>}
    </ViewportSurface>
    <span className="viewport-grid__label">{pane.label}</span>
    <button type="button" className="viewport-grid__pick" aria-label={`Choose ${name}`} onClick={onPick} />
  </div>;
}
