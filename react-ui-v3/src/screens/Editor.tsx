import { useMemo, useState } from 'react';
import { Clapperboard, FileDown, FileUp, RotateCcw } from 'lucide-react';
import { useOutputs } from '@state/queries/files';
import { useTimelineTracks } from '@state/queries/clip';
import { useStudio, currentTarget } from '../engine/studio';
import { useCommands, useShortcuts, type Command, type ShortcutGroup } from '../shell/commands';
import { Button, Empty, ErrorState, NumberInput, Pane, Select, Skeleton, Tabs } from '../ui';
import type { OutputFile } from '../engine/server';
import { messageOf, postJSON } from '../engine/api';
import { downloadText, cutListDocument } from '../engine/interchange';
import { CompareStage } from '../editor/CompareStage';
import { ReviewDesk } from '../editor/ReviewDesk';
import { RecoveryDesk } from '../editor/RecoveryDesk';
import { ToolsDesk } from '../editor/ToolsDesk';
import './Editor.css';

type Desk = 'compare' | 'review' | 'recovery' | 'nle' | 'tools';

const SHORTCUTS: ShortcutGroup[] = [{ title: 'Editor', items: [{ keys: ['←', '→'], label: 'Step one frame in the comparison' }, { keys: ['Shift', '←', '→'], label: 'Step ten frames' }] }];

function Interchange({ output }: { output: OutputFile | null }) {
  const target = useStudio(currentTarget);
  const mediaId = useStudio((s) => s.targetMediaId);
  const tracks = useTimelineTracks(mediaId);
  const [catalog, setCatalog] = useState<string>('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState('');
  const [imported, setImported] = useState<Array<Record<string, unknown>> | null>(null);
  const [format, setFormat] = useState<'edl' | 'otio'>('edl');
  const [fps, setFps] = useState(30);

  const exportList = (kind: 'edl' | 'otio') => {
    if (!target) return;
    setBusy(kind); setError('');
    void Promise.resolve().then(() => cutListDocument(target, tracks.data?.presence)).then(({ document, fps: rate }) => {
      const route = kind === 'edl' ? '/api/timeline/export_edl' : '/api/timeline/export_otio';
      const key = kind === 'edl' ? 'edl' : 'otio';
      return postJSON<Record<string, unknown>>(route, { document, fps: rate }).then((result) => {
        if (typeof result[key] !== 'string') { setError(`The engine returned no ${kind.toUpperCase()} text`); return; }
        downloadText(result[key] as string, String(result.filename || `${document.name}.${kind}`), kind === 'otio' ? 'application/json' : 'text/plain');
      });
    }).catch((e: unknown) => setError(messageOf(e))).finally(() => setBusy(''));
  };

  const catalogActive = () => {
    if (!output) return;
    setBusy('catalog'); setError(''); setCatalog('');
    void postJSON<{ total_ranges?: number; ranges?: Array<Record<string, unknown>> }>('/api/timeline/catalog', { video_path: output.absolute_path, fps: output.kind === 'video' ? fps : 30 }).then((r) => {
      const ranges = Array.isArray(r.ranges) ? r.ranges : [];
      setCatalog(`${Number(r.total_ranges ?? ranges.length)} active time ranges reported for ${output.name}.`);
    }).catch((e: unknown) => setError(messageOf(e))).finally(() => setBusy(''));
  };

  const importList = (file: File | undefined) => {
    if (!file) return;
    setBusy('import'); setError(''); setImported(null);
    void file.text().then((text) => {
      const route = format === 'edl' ? '/api/timeline/import_edl' : '/api/timeline/import_otio';
      return postJSON<{ cuts?: Array<Record<string, unknown>> }>(route, format === 'edl' ? { edl_text: text, fps } : { otio_json: text, fps });
    }).then((result) => {
      setImported(Array.isArray(result.cuts) ? result.cuts : []);
    }).catch((e: unknown) => setError(messageOf(e))).finally(() => setBusy(''));
  };

  return (
    <div className="ed-interchange">
      <div className="ed-row"><Button busy={busy === 'catalog'} disabled={!output} why="Choose a finished output first" onClick={() => { void catalogActive(); }}>Catalog active face timecodes</Button><span className="ed-muted">Uses the selected output and its frame rate.</span></div>
      {catalog && <p role="status" className="ed-result">{catalog}</p>}
      {tracks.isPending && mediaId && <Skeleton lines={1} label="Reading people along the clip" />}
      {tracks.error && <p className="ed-error">Presence lanes unavailable: {messageOf(tracks.error)}</p>}
      <div className="ed-row"><Button busy={busy === 'edl'} disabled={!target} why="Open a clip in Studio first" icon={FileDown} onClick={() => { void exportList('edl'); }}>Export EDL</Button><Button busy={busy === 'otio'} disabled={!target} why="Open a clip in Studio first" icon={FileDown} onClick={() => { void exportList('otio'); }}>Export OTIO</Button></div>
      <div className="ed-row ed-import">
        <Select label="Import format" value={format} onChange={setFormat} options={[{ value: 'edl', label: 'EDL' }, { value: 'otio', label: 'OpenTimelineIO' }]} />
        <label className="push" data-variant="plain" data-size="md"><FileUp aria-hidden="true" /> Import file<input className="sr-only" type="file" accept={format === 'edl' ? '.edl,.txt' : '.otio,.json'} onChange={(e) => { void importList(e.target.files?.[0]); e.target.value = ''; }} /></label>
        <NumberInput label="Import fps" value={fps} min={1} max={120} step={0.001} onCommit={setFps} unit="fps" />
      </div>
      {busy === 'import' && <p role="status">Reading the interchange file…</p>}
      {imported && <p className="ed-result" role="status">Imported {imported.length} cut{imported.length === 1 ? '' : 's'} from the file. The clip range was not changed.</p>}
      {error && <p className="ed-error" role="alert">{error}</p>}
    </div>
  );
}

export default function Editor() {
  const { data: outputs, isPending, error, refetch } = useOutputs();
  const targets = useStudio((s) => s.targets);
  const selectedTarget = useStudio((s) => s.selectedTarget);
  const selectTarget = useStudio((s) => s.selectTarget);
  const [outputId, setOutputId] = useState('');
  const [desk, setDesk] = useState<Desk>('compare');
  const commands = useMemo<Command[]>(() => [
    { id: 'editor.compare', label: 'Compare an output', group: 'Editor', run: () => { setDesk('compare'); requestAnimationFrame(() => document.getElementById('editor-compare')?.focus()); }, keywords: ['wipe', 'pixel diff', 'loupe'] },
    { id: 'editor.review', label: 'Review flagged frames', group: 'Editor', run: () => { setDesk('review'); requestAnimationFrame(() => document.getElementById('editor-review')?.focus()); }, keywords: ['faults', 'quality'] },
    { id: 'editor.tools', label: 'Resize, crop, turn or enhance a file', group: 'Editor', run: () => { setDesk('tools'); requestAnimationFrame(() => document.getElementById('editor-tools')?.focus()); }, keywords: ['transform', 'upscale', 'colorize', 'audio', 'fps', 'filter'] },
  ], []);
  useCommands(commands);
  useShortcuts(SHORTCUTS);
  const files = outputs?.files || [];
  const output = files.find((f) => f.path === outputId) || files[0] || null;
  const tabs = [
    { id: 'compare' as const, label: 'Compare' }, { id: 'review' as const, label: 'Review' },
    { id: 'recovery' as const, label: 'Recovery' }, { id: 'nle' as const, label: 'NLE' },
    { id: 'tools' as const, label: 'File tools' },
  ];
  const body = desk === 'compare'
    ? <Pane title="Output comparison" className="ed-pane" padded={false}>
        {isPending ? <Skeleton lines={4} label="Loading outputs" /> : error ? <ErrorState title="Outputs could not be read" error={error} onRetry={() => { void refetch(); }} /> : !files.length ? <Empty title="No finished output yet" icon={Clapperboard}>Render a clip in Studio, then compare the result here.</Empty> : <>
          <div className="ed-row ed-choose"><Select label="Finished output" value={output?.path || ''} options={files.map((f) => ({ value: f.path, label: f.name }))} onChange={setOutputId} />
            <Select label="Source clip" value={String(selectedTarget)} options={targets.map((t, i) => ({ value: String(i), label: t.name }))} onChange={(v) => { void selectTarget(Number(v)); }} />
          </div>
          <CompareStage output={output} targetIndex={selectedTarget} frameCount={targets[selectedTarget]?.frames || 1} fps={targets[selectedTarget]?.fps || 30} />
        </>}
      </Pane>
    : desk === 'review' ? <Pane title="Review desk" className="ed-pane" padded={false}><ReviewDesk /></Pane>
      : desk === 'recovery' ? <Pane title="Recovery desk" className="ed-pane" padded={false}><RecoveryDesk /></Pane>
        : desk === 'tools' ? <Pane title="File tools" className="ed-pane" padded={false}><ToolsDesk /></Pane>
        : <Pane title="Timeline interchange" className="ed-pane"><Interchange output={output} /></Pane>;

  return (
    <div className="screen-editor" data-testid="editor">
      <div className="ed-head"><div><h1>Editor</h1><p>Check an output against its source, review flagged frames, move a cut list between tools, and resize or enhance a file.</p></div>
        <Button size="sm" icon={RotateCcw} onClick={() => { void refetch(); }}>Refresh outputs</Button>
      </div>
      <Tabs label="Editor workspaces" tabs={tabs} value={desk} onChange={setDesk}>{body}</Tabs>
      <div className="ed-footer"><Button size="sm" onClick={() => { window.location.hash = '#/studio'; }}>Back to Studio</Button></div>
    </div>
  );
}
