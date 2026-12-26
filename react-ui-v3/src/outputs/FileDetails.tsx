// Everything known about one finished file, what can be done with it, and the two checks the engine can run on it.
import { useState } from 'react';
import { Copy, Download, FolderOpen, Gauge, Maximize2, ShieldCheck, SlidersHorizontal, Trash2 } from 'lucide-react';
import { skipToken, useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { useExportPresets, writes } from '@state/queries';
import { notify } from '@state/notices';
import { messageOf, type HistoryEntry, type OutputFile, type ProvenanceCheck, type QualityReport } from '../engine';
import { bytes, clock, dur, when } from '../engine/models/format';
import { getDuration, useDurations } from '../engine/models/durations';
import { copyText, exportPreset, reuseAsSource, reuseAsTarget } from '../engine/models/outputActions';
import { applyRun, canReuse } from '../history/reuse';
import { Facts, type Fact } from '../screens/desk';
import { hrefOf } from '../shell/router';
import { Button, IconButton, Meter, Section, Select, Tally } from '../ui';
import { kindOf, receiptOf } from './facts';
import { openFolderOf, srcOf } from './files';
import { Thumb } from './Thumb';

export function FileDetails({ file, run, onView, onDelete, reload }: { file: OutputFile; run: HistoryEntry | null; onView: () => void; onDelete: () => void; reload: () => void }) {
  useDurations();
  const { data: presets } = useExportPresets();
  const [busy, setBusy] = useState('');
  const during = async (what: string, work: () => Promise<unknown>) => { setBusy(what); try { await work(); } catch (e) { notify(messageOf(e), 'error'); } setBusy(''); };
  const kind = kindOf(file);
  const length = getDuration(file);
  const receipt = receiptOf(file.provenance_status);
  return (
    <div>
      {kind !== 'file' && <button type="button" className="detail-picture" aria-label={`View ${file.name} at full size`} onClick={onView}><Thumb file={file} /></button>}
      <div className="grid gap-3 p-3">
        <div className="flex flex-wrap gap-2">
          <Button variant="key" icon={Maximize2} disabled={kind === 'file'} why={kind === 'file' ? 'There is no preview for this kind of file' : null} onClick={onView}>View and compare</Button>
          <a className="push" data-variant="plain" href={srcOf(file)} download={file.name}><Download aria-hidden="true" />Download</a>
          {kind === 'video' && <a className="push" data-variant="plain" href={hrefOf('editor', { output: file.name })}><SlidersHorizontal aria-hidden="true" />Open in Editor</a>}
          <Button icon={FolderOpen} onClick={() => { void openFolderOf(file.absolute_path); }}>Show in folder</Button>
        </div>
        <Facts rows={[
          ['Size', bytes(file.size)], ['Length', length ? clock(length) : null], ['Finished', when(file.mtime)],
          ['Receipt', receipt && <Tally key="r" state={receipt[0]}>{receipt[1]}</Tally>],
          ['Path', <span key="p" className="flex items-start gap-1"><span className="figures min-w-0 flex-1 break-all select-text">{file.absolute_path}</span><IconButton icon={Copy} size="sm" label="Copy the path" onClick={() => { void copyText(file.absolute_path, 'Path copied'); }} /></span>],
        ]} />
      </div>
      {run && (
        <Section title="The run that made it">
          <Facts rows={[['Finished', when(run.time)], ['Frames', run.frames?.toLocaleString()], ['Speed', run.fps ? `${run.fps.toFixed(1)} fps` : null], ['Took', run.duration_s ? dur(run.duration_s) : null],
            ['Swapper', run.settings?.swap_model as string], ['Restorer', run.settings?.selected_enhancer as string]]} />
          <div className="mt-3 flex flex-wrap gap-2">
            <Button disabled={!canReuse(run)} why={canReuse(run) ? null : 'This run kept no settings'} onClick={() => { void applyRun(run); }}>Use its settings</Button>
            <a className="push" data-variant="quiet" href={hrefOf('history', { run: run.id })}>Open it in History</a>
          </div>
        </Section>
      )}
      <Quality key={`q${srcOf(file)}`} file={file} />
      <FileCheck key={`c${srcOf(file)}`} file={file} />
      <Section title="Use it again">
        <div className="flex flex-wrap gap-2">
          {kind !== 'file' && <Button busy={busy === 'target'} disabled={!!busy} onClick={() => { void during('target', () => reuseAsTarget(file)); }}>Add to the clips</Button>}
          {kind === 'image' && <Button busy={busy === 'source'} disabled={!!busy} onClick={() => { void during('source', () => reuseAsSource(file)); }}>Take the faces from it</Button>}
        </div>
        {kind === 'video' && !!presets?.length && (
          <Select label="Export a crop for" layout="stack" className="mt-3" value="" disabled={!!busy} hint={busy === 'export' ? 'Exporting. The new file appears in the list when it is done.' : 'Makes a new file next to this one.'}
            options={[{ value: '', label: 'Choose a format' }, ...presets.map((p) => ({ value: p.key, label: p.label || p.key }))]}
            onChange={(p) => { if (p) void during('export', async () => { if (await exportPreset(file.name, p)) reload(); }); }} />
        )}
        <Button variant="danger" className="mt-3" icon={Trash2} onClick={onDelete}>Delete file</Button>
      </Section>
    </div>
  );
}
const qualityKey = (f: OutputFile) => ['quality-report', srcOf(f)];
/** The last grade of this file, if it was measured since the app was opened. */
export const useGrade = (f: OutputFile) => useQuery<QualityReport>({ queryKey: qualityKey(f), queryFn: skipToken, gcTime: Infinity }).data?.metrics?.grade;
const VERDICT: Partial<Record<string, string>> = { A: 'Excellent', B: 'Good', C: 'Acceptable', D: 'Needs work', E: 'Poor' };
const score = (v: unknown) => Math.max(0, Math.min(100, Number(v) || 0));

function Quality({ file }: { file: OutputFile }) {
  const client = useQueryClient();
  const { data } = useQuery<QualityReport>({ queryKey: qualityKey(file), queryFn: skipToken, gcTime: Infinity });
  const measure = useMutation(writes.analyzeQuality);
  const run = () => measure.mutate(file.absolute_path, { onSuccess: (r) => client.setQueryData(qualityKey(file), r) });
  if (kindOf(file) === 'file') return null;
  const m = data?.ok ? data.metrics : undefined;
  const grade = m?.grade ?? '';
  const rows: Array<[string, unknown, string?]> = m ? [
    ['Looks like the source', m.identity_score, m.identity_similarity != null ? `similarity ${m.identity_similarity}` : undefined], ['Steady over time', m.temporal_stability],
    ['Sharp', m.sharpness_score], ['Face found', data?.is_video ? m.detection_rate : undefined, 'of the frames looked at'],
  ] : [];
  return (
    <Section title="Quality" aside={grade ? <span className="count">grade {grade}</span> : undefined}>
      <div className="grid gap-3">
        {m && (
          <>
            <div className="flex items-center gap-3">
              <span className="grade" data-grade={grade}>{grade}</span>
              <div><div className="font-medium">{VERDICT[grade] ?? 'Scored'}, {score(m.overall_score).toFixed(0)} of 100</div><div className="note">{data?.is_video ? `${data.sampled} frames looked at` : 'One picture'}{data?.has_source ? '' : '. No source face is loaded, so likeness was not measured'}</div></div>
            </div>
            {rows.filter(([, v]) => v !== undefined).map(([label, v, more]) => <Meter key={label} label={label} value={score(v)} max={100} text={`${score(v).toFixed(0)}${more ? `, ${more}` : ''}`} />)}
          </>
        )}
        {data && !data.ok && <p className="warned" role="status">{data.message || 'No face was found in this file'}</p>}
        {measure.error && <p className="warned" role="alert">{messageOf(measure.error)}</p>}
        <div><Button icon={Gauge} busy={measure.isPending} onClick={run}>{measure.isPending ? 'Measuring' : data ? 'Measure again' : 'Measure quality'}</Button></div>
        <p className="note">An estimate: the engine looks for the face in up to 24 frames of this file. It uses the GPU while it runs.</p>
      </div>
    </Section>
  );
}

interface Made { kind?: string; frames?: number; audio_rate?: number; audio_samples?: number; notes?: string[]; timing?: { max_error_ms?: number; against?: string } }
interface Media { codec?: string; width?: number; height?: number; fps?: number; duration_s?: number; frames?: number; audio_codec?: string }
function checkRows(res: ProvenanceCheck, video: boolean): Fact[] {
  const m = res.media as Media | null | undefined;
  const made = (res.manifest?.settings as { export?: Made } | undefined)?.export;
  const off = made?.timing?.max_error_ms;
  const film = made?.kind === 'video';
  return [
    ['Picture', m ? [m.codec, m.width && `${m.width} × ${m.height}`, m.fps && `${m.fps.toFixed(2)} fps`].filter(Boolean).join(', ') : 'the engine could not read it'],
    ['Length', m && `${m.duration_s ? clock(m.duration_s) : 'unknown'}${m.frames ? `, ${m.frames.toLocaleString()} frames` : ''}`],
    ['Sound', m && video ? m.audio_codec || 'none' : null],
    ['Counted when made', film && made.frames ? `${made.frames.toLocaleString()} frames${made.audio_rate && made.audio_samples ? `, ${(made.audio_samples / made.audio_rate).toFixed(2)} s of sound` : ''}` : null],
    ['Frame times', film && off != null ? (made.timing?.against === 'source' ? (off < 1 ? 'same as the source' : `up to ${off.toFixed(0)} ms from the source`) : off < 1 ? 'evenly spaced' : `up to ${off.toFixed(0)} ms from even`) : null],
    ['Size when signed', res.manifest?.size_bytes ? bytes(res.manifest.size_bytes as number) : null],
    ['SHA-256 when signed', res.manifest?.sha256 ? <span key="h" className="figures break-all">{String(res.manifest.sha256)}</span> : null],
    ['Notes', made?.notes?.join('; ')],
  ];
}

function FileCheck({ file }: { file: OutputFile }) {
  const check = useMutation(writes.verifyProvenance);
  const said = check.data && receiptOf(check.data.status);
  return (
    <Section title="Receipt">
      <div className="grid gap-3">
        {said && <Tally state={said[0]}>{said[1]}</Tally>}
        {said?.[0] === 'program' && check.data?.reason && <p className="warned">{check.data.reason}</p>}
        {check.data && <Facts rows={checkRows(check.data, kindOf(file) === 'video')} />}
        {check.error && <p className="warned" role="alert">{messageOf(check.error)}</p>}
        <div><Button icon={ShieldCheck} busy={check.isPending} onClick={() => check.mutate(file.absolute_path)}>{check.data ? 'Check again' : 'Check the file'}</Button></div>
        <p className="note">Reads the whole file and compares it with the receipt signed when it was made. It says nothing about how the swap looks.</p>
      </div>
    </Section>
  );
}
