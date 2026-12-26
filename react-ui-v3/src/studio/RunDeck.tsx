// The strip that is always in reach: can it render, how long, and the button.
import { ListPlus } from 'lucide-react';
import { useQueue } from '../engine';
import { baseName } from '../engine/models/format';
import { readiness } from '../engine/payload';
import { outputPath, useAway, useRun } from '../engine/run';
import { useStudio } from '../engine/studio';
import { go } from '../shell/router';
import { Button, Tally } from '../ui';
import { addToBatch, startRender } from './actions';
import { setDeck } from './deck';
import { openSection } from './One';
import { useEstimate } from './useEstimate';

export function RunDeck() {
  const why = useStudio(readiness);
  const processing = useRun((s) => s.progress.processing);
  const desc = useRun((s) => s.progress.desc);
  const error = useRun((s) => s.progress.error);
  const output = useRun((s) => outputPath(s.progress.output));
  const starting = useRun((s) => s.busy === 'start');
  const away = useAway();
  const queue = useQueue();
  const { words } = useEstimate();
  const open = (section: string) => { setDeck({ tab: 'render' }); openSection(section); };
  return (
    <div className="st-deck" role="group" aria-label="Render this clip">
      <Tally state={processing ? 'program' : away ? 'caution' : why ? 'idle' : 'ready'}>{processing ? 'Rendering' : away ? 'Engine away' : why ? 'Not ready' : 'Ready'}</Tally>
      <p className="st-grow">{away || (processing ? desc : why ?? words)}</p>
      {!processing && error && <Button size="sm" variant="quiet" onClick={() => go('history')}>{`The last render failed: ${error}`}</Button>}
      {!processing && !error && output && <Button size="sm" variant="quiet" onClick={() => go('outputs')}>{`Open ${baseName(output)}`}</Button>}
      {processing
        ? <Button onClick={() => open('monitor')}>Watch the figures</Button>
        : <Button variant="quiet" onClick={() => open('check')}>Check first</Button>}
      <Button icon={ListPlus} busy={queue.busy} disabled={!!why || !!away} why={why ?? away} onClick={() => { void addToBatch(queue); }}>Add to batch</Button>
      {!processing && <Button variant="key" size="lg" busy={starting} disabled={!!why || !!away} why={why ?? away} onClick={() => { void startRender(); }}>Start render</Button>}
    </div>
  );
}
