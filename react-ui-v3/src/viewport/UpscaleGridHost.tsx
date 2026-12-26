import { useEffect, useMemo } from 'react';
import type { GridPane, UpscaleGridProps } from '@state/contracts';
import { countRender } from '@state/renderCounter';
import { ViewportController } from './ViewportController';
import { ViewportProvider } from './useViewport';
import { ViewportSurface } from './ViewportSurface';
import './viewport.css';

export default function UpscaleGridHost({ panes, onPick, pickedId }: UpscaleGridProps) {
  countRender('UpscaleGridHost');
  const controller = useMemo(() => new ViewportController(), []);
  useEffect(() => { controller.resume(); return () => controller.destroy(); }, [controller]);

  return <ViewportProvider value={controller}>
    <section className="viewport-grid viewport-grid--upscale" aria-label="Upscale comparison">
      {panes.map((pane) => <GridPaneView key={pane.id} pane={pane} controller={controller} picked={pickedId === pane.id} onPick={onPick ? () => onPick(pane.id) : undefined} />)}
    </section>
  </ViewportProvider>;
}

function GridPaneView({ pane, controller, picked, onPick }: { pane: GridPane; controller: ViewportController; picked: boolean; onPick?: () => void }) {
  const sources = useMemo(() => [pane.url], [pane.url]);
  return <div className="viewport-grid__pane">
    <ViewportSurface controller={controller} sources={sources} mode="single" frameWidth={1280} frameHeight={720} busy={pane.busy} error={pane.error}>
      {pane.note && <span className="viewport-grid__label">{pane.note}</span>}
    </ViewportSurface>
    <span className="viewport-grid__label">{pane.label}</span>
    {onPick && <button type="button" className="viewport-grid__pick" aria-label={`Choose ${pane.label}`} aria-pressed={picked} onClick={onPick} />}
  </div>;
}
