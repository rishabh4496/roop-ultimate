import { useEffect, type CSSProperties } from 'react';
import { PANE_LIMITS, useStudioPrefs, type PaneId } from '@state/studioPrefs';
import { countRender } from '@state/renderCounter';
import { useCollectFrameTiming } from '../engine/models/runMonitor';
import { useRun } from '../engine/run';
import { useStudio } from '../engine/studio';
import { setDropHandlers } from '../shell/DropOverlay';
import { DROPS } from '../studio/actions';
import { Bin, Intake } from '../studio/Bin';
import { ClipTimeline } from '../studio/ClipTimeline';
import { NARROW, setDeck, useDeck } from '../studio/deck';
import { Inspector } from '../studio/Inspector';
import { RunDeck } from '../studio/RunDeck';
import { Stage } from '../studio/Stage';
import { useStudioKeys } from '../studio/studioKeys';
import '../engine/models/keys';
import '../studio/studio.css';
import { Sheet, Skeleton, Splitter, useMediaQuery } from '../ui';

function Edge({ pane, label }: { pane: PaneId; label: string }) {
  const value = useStudioPrefs((s) => s.panes[pane]);
  const { min, max, start } = PANE_LIMITS[pane];
  return <Splitter label={label} value={value} min={min} max={max} reset={start} pane={pane === 'left' ? 'before' : 'after'} onChange={(px) => useStudioPrefs.getState().setPane(pane, px)} />;
}

const closeSheet = () => setDeck({ sheet: null });

export default function Studio() {
  countRender('Studio');
  const booted = useStudio((s) => s.booted);
  const panes = useStudioPrefs((s) => s.panes);
  const processing = useRun((s) => s.progress.processing);
  const sheet = useDeck((d) => d.sheet);
  const narrow = useMediaQuery(NARROW);
  useStudioKeys();
  useCollectFrameTiming(processing);
  useEffect(() => { setDropHandlers(DROPS); return () => { setDropHandlers(null); setDeck({ playing: false, scrubbing: false, sheet: null }); }; }, []);
  useEffect(() => { if (booted) void useStudio.getState().loadDefaults(); }, [booted]);
  const side = booted ? null : <div className="p-3"><Skeleton lines={5} label="Waiting for the engine" /></div>;
  return (
    <div className="studio" data-testid="studio" style={{ '--left': `${panes.left}px`, '--right': `${panes.right}px` } as CSSProperties}>
      <h1 className="sr-only">Studio</h1>
      <Intake />
      {narrow ? (
        <>
          <Sheet open={sheet === 'bin'} onClose={closeSheet} title="Faces and clips" side="left" width={360}><Bin /></Sheet>
          <Stage />
          <Sheet open={sheet === 'inspector'} onClose={closeSheet} title="Settings for this clip" side="right" width={400}><Inspector /></Sheet>
        </>
      ) : (
        <>
          <aside className="st-side" aria-label="Faces, clips and people">{side ?? <Bin />}</aside>
          <Edge pane="left" label="Width of the faces and clips" />
          <Stage />
          <Edge pane="right" label="Width of the settings" />
          <aside className="st-side" aria-label="Settings for this clip">{side ?? <Inspector />}</aside>
        </>
      )}
      <ClipTimeline />
      <RunDeck />
    </div>
  );
}
