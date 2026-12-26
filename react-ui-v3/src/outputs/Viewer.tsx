// A finished file at full size, on its own or against its source or another output.
import { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import { hrefOf } from '../shell/router';
import { isTyping } from '../shell/shellCommands';
import type { OutputFile } from '../engine';
import { bytes, clock } from '../engine/models/format';
import { oneOf, usePref } from '../engine/models/prefs';
import { useRun } from '../engine/run';
import { Dialog, IconButton, Kbd, Segmented, Select } from '../ui';
import { kindOf, originalOf } from './facts';
import { srcOf } from './files';
import { MediaStage, type Measured, type StageHandle } from './MediaStage';

export interface ViewerProps { files: readonly OutputFile[]; name: string; against: string; onName: (name: string) => void; onAgainst: (name: string) => void; onClose: () => void; reviewOf: (f: OutputFile) => string | null }

export function Viewer({ files, name, against, onName, onAgainst, onClose, reviewOf }: ViewerProps) {
  const file = files.find((f) => f.name === name);
  return <Dialog open={!!file} size="xl" title={file?.name ?? ''} onClose={onClose}>{file && <Body key={srcOf(file)} files={files} file={file} against={against} onName={onName} onAgainst={onAgainst} review={reviewOf(file)} />}</Dialog>;
}

function Body({ files, file, against, onName, onAgainst, review }: { files: readonly OutputFile[]; file: OutputFile; against: string; onName: (name: string) => void; onAgainst: (name: string) => void; review: string | null }) {
  const latest = useRun((s) => (s.progress.processing ? null : s.progress.output));
  const [mode, setMode] = usePref<'wipe' | 'side'>('outputs.compare', 'wipe', oneOf('wipe', 'side'));
  const [seen, setSeen] = useState<Measured>({});
  const [lost, setLost] = useState<{ main?: boolean; other?: string }>({});
  const stage = useRef<StageHandle>(null);
  const kind = kindOf(file);
  const original = originalOf(file, latest);
  const others = files.filter((f) => f.name !== file.name && kindOf(f) === kind);
  const rival = others.find((f) => f.name === against);
  const other = against === ':source' ? original && { url: original.url, label: 'Original', offsetS: original.offsetS } : rival ? { url: srcOf(rival), label: rival.name } : null;
  const at = files.findIndex((f) => f.name === file.name);
  const go = (by: number) => { const next = files[at + by]; if (next) onName(next.name); };
  const keys = useRef({ go, onAgainst, other: !!other, original: !!original });
  useEffect(() => { keys.current = { go, onAgainst, other: !!other, original: !!original }; });
  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      // A question over the viewer has the keys.
      if (e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey || isTyping(e.target) || document.querySelectorAll('dialog[open]').length > 1) return;
      const on = e.target instanceof Element ? e.target : null;
      if (on?.closest('input, select, [role=slider]') || ((e.key === ' ' || e.key === 'Enter') && on?.closest('button, a'))) return;
      const { current: k } = keys;
      const act = {
        ArrowLeft: () => k.go(-1), ArrowRight: () => k.go(1), ' ': () => stage.current?.toggle(), ',': () => stage.current?.step(-1), '.': () => stage.current?.step(1),
        '[': () => stage.current?.pace(-1), ']': () => stage.current?.pace(1), '+': () => stage.current?.zoom(1.5), '=': () => stage.current?.zoom(1.5), '-': () => stage.current?.zoom(1 / 1.5), 0: () => stage.current?.fit(),
        c: () => { if (k.other) k.onAgainst(''); else if (k.original) k.onAgainst(':source'); },
      }[e.key];
      if (!act) return;
      e.preventDefault();
      act();
    };
    window.addEventListener('keydown', press);
    return () => window.removeEventListener('keydown', press);
  }, []);
  return (
    <div className="viewer">
      <div className="flex flex-wrap items-center gap-2">
        <IconButton icon={ChevronLeft} label="Previous file" disabled={at <= 0} onClick={() => go(-1)} />
        <IconButton icon={ChevronRight} label="Next file" disabled={at >= files.length - 1} onClick={() => go(1)} />
        <span className="count">{at + 1} of {files.length}</span>
        {kind !== 'file' && (
          <Select label="Compare with" className="viewer-against" value={other ? against : ''} onChange={(v) => { setLost({}); onAgainst(v); }}
            options={[{ value: '', label: 'Nothing' }, ...(original ? [{ value: ':source', label: 'The original clip' }] : []), ...others.map((f) => ({ value: f.name, label: f.name }))]} />
        )}
        {other && <Segmented label="Show both" hideLabel value={mode} onChange={setMode} options={[{ value: 'wipe', label: 'Wipe' }, { value: 'side', label: 'Side by side' }]} />}
        <span className="count ml-auto">{[seen.width && `${seen.width} × ${seen.height}`, seen.duration && clock(seen.duration), seen.fps && `${seen.fps} fps`, bytes(file.size)].filter(Boolean).join(', ')}</span>
      </div>
      {lost.main ? <p className="warned" role="alert">This file could not be played here. Download it, or show it in its folder.</p>
        : kind === 'file' ? <p className="note">There is no preview for this kind of file.</p>
          : <MediaStage kind={kind} mode={mode} handle={stage} main={{ url: srcOf(file), label: other && against === ':source' ? 'Finished' : file.name }} other={other && lost.other !== other.url ? other : null}
            onMeasure={(m) => setSeen((was) => ({ ...was, ...m }))} onLost={(which) => setLost(which === 'main' ? { main: true } : { other: other?.url })} />}
      {other && lost.other === other.url && <p className="warned" role="alert">The other one could not be loaded.</p>}
      <p className="note flex flex-wrap items-center gap-x-4 gap-y-1">
        <span>{original ? '' : 'The engine keeps the original of the latest render only.'}{!original && review ? <> Its frames are still in <a className="link" href={hrefOf('outputs', { tab: 'review', review })}>the review</a>.</> : null}</span>
        <span className="max-md:hidden"><Kbd keys="←" /> <Kbd keys="→" /> file</span>
        {kind === 'video' && <span className="max-md:hidden"><Kbd keys="Space" /> play, <Kbd keys="," /> <Kbd keys="." /> frame, <Kbd keys="[" /> <Kbd keys="]" /> speed</span>}
        <span className="max-md:hidden"><Kbd keys="+" /> <Kbd keys="−" /> <Kbd keys="0" /> zoom, <Kbd keys="C" /> compare</span>
      </p>
    </div>
  );
}
