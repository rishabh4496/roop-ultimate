// Tools for one file that run no swap: its size, rotation, crop, speed and sound, and the engine's picture tools.
// The file goes in as an upload and the result is a new file among the outputs, shown here against the original.
import { useEffect, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Download, FileUp, Pause, Play } from 'lucide-react';
import { notify } from '@state/notices';
import { queries } from '@state/queries';
import { fileUrl, messageOf, postFile } from '../engine/api';
import type { EditedFile } from '../engine/server';
import { bytes } from '../engine/models/format';
import { Button, Empty, ErrorState, NumberInput, Segmented, Select, Skeleton, Slider } from '../ui';

const same = (list: readonly string[]) => list.map((value) => ({ value, label: value }));
const SIZES = [{ value: 'Original', label: 'Keep the size' }, ...[3840, 2560, 1920, 1280, 1024, 640].map((w) => ({ value: `${w}x`, label: `${w} px wide` }))];
const TURNS = [{ value: 'None', label: 'Do not turn' }, { value: '90° Clockwise', label: '90° clockwise' }, { value: '90° Counter-Clockwise', label: '90° counter-clockwise' }, { value: '180°', label: '180°' }];
const CROPS = [['crop_left', 'Cut from the left'], ['crop_right', 'Cut from the right'], ['crop_top', 'Cut from the top'], ['crop_bottom', 'Cut from the bottom']] as const;
const START = { resolution: 'Original', rotation: 'None', fps: 30, crop_left: 0, crop_right: 0, crop_top: 0, crop_bottom: 0, override_audio_path: '', audio_offset_ms: 0 };
const OPERATIONS: Record<string, string> = { upscale: 'Make larger', colorize: 'Add colour', filter: 'Style' };
const isVideo = (f: File) => f.type.startsWith('video') || /\.(gif|mp4|m4v|mkv|mov|avi|webm|ts|mts|m2ts|mxf|mpg|mpeg|wmv|flv|3gp|ogv)$/i.test(f.name);
const isMoving = (f: File) => isVideo(f) && !/\.gif$/i.test(f.name);

function useObjectUrl(file: File | null): string {
  const [url, setUrl] = useState('');
  useEffect(() => {
    if (!file) return undefined;
    const next = URL.createObjectURL(file);
    setUrl(next);
    return () => { setUrl(''); URL.revokeObjectURL(next); };
  }, [file]);
  return url;
}

function Shown({ url, video, label, hold }: { url: string; video: boolean; label: string; hold?: (el: HTMLVideoElement | null) => void }) {
  const [bad, setBad] = useState('');
  if (bad === url) return <p className="ed-muted">This browser cannot show the {label.toLowerCase()}.</p>;
  return video
    ? <video ref={hold} className="ed-picture" src={url} muted loop playsInline preload="auto" aria-label={label} onError={() => setBad(url)} />
    : <img className="ed-picture" src={url} alt={label} onError={() => setBad(url)} />;
}

interface Done { source: File; result: EditedFile; at: number }

function Result({ source, result, at }: Done) {
  const before = useObjectUrl(source);
  // A second run on the same file writes the same name, so the time keeps the browser from showing the first one.
  const saved = fileUrl(result.path);
  const after = `${saved}${saved.includes('?') ? '&' : '?'}at=${at}`;
  const [view, setView] = useState<'wipe' | 'split'>('split');
  const [playing, setPlaying] = useState(false);
  const clips = useRef<Record<string, HTMLVideoElement | null>>({});
  const layer = useRef<HTMLDivElement>(null);
  const moving = result.kind === 'video';
  const play = () => {
    const both = Object.values(clips.current).filter((v) => v !== null);
    if (playing) both.forEach((v) => v.pause());
    else { const at = both[0]?.currentTime ?? 0; both.forEach((v) => { v.currentTime = at; void v.play().catch(() => undefined); }); }
    setPlaying(!playing);
  };
  const original = before && <Shown url={before} video={isMoving(source)} label="Original" hold={(el) => { clips.current.before = el; }} />;
  const changed = <Shown url={after} video={moving} label="Result" hold={(el) => { clips.current.after = el; }} />;
  return (
    <div data-testid="tool-result">
      <div className="ed-viewrow">
        <Segmented label="View" hideLabel value={view} onChange={(v) => { setView(v); setPlaying(false); }} options={[{ value: 'split', label: 'Side by side' }, { value: 'wipe', label: 'Wipe' }]} />
        {view === 'wipe' && <label className="ed-control"><span>Wipe position</span><input className="ed-range" type="range" min={0} max={100} defaultValue={50} onInput={(e) => { if (layer.current) layer.current.style.clipPath = `inset(0 ${100 - Number(e.currentTarget.value)}% 0 0)`; }} /></label>}
        {moving && <Button size="sm" icon={playing ? Pause : Play} onClick={play}>{playing ? 'Pause' : 'Play'}</Button>}
      </div>
      <div className="ed-stage" data-view={view}>
        {view === 'split' ? <div className="ed-split">{original}{changed}</div> : <><div className="ed-base">{changed}</div><div ref={layer} className="ed-layer">{original}</div></>}
        <span className="ed-tag ed-tag-source">Original</span><span className="ed-tag ed-tag-output">Result</span>
      </div>
      <div className="ed-row ed-saved"><span className="figures">{result.name}</span><a className="push" data-variant="plain" data-size="sm" href={after} download={result.name}><Download aria-hidden="true" /> Download</a></div>
    </div>
  );
}

export function ToolsDesk() {
  const ops = useQuery(queries.frameOps());
  const [file, setFile] = useState<File | null>(null);
  const [tool, setTool] = useState('change');
  const [form, setForm] = useState(START);
  const [sound, setSound] = useState('');
  const [model, setModel] = useState('');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [done, setDone] = useState<Done | null>(null);
  const preview = useObjectUrl(file);
  const set = <K extends keyof typeof START>(key: K, value: (typeof START)[K]) => setForm((f) => ({ ...f, [key]: value }));
  const models = ops.data?.[tool] ?? [];
  const chosen = models.includes(model) ? model : models[0] ?? '';
  const run = () => {
    if (!file) return;
    setBusy('run'); setError('');
    void (tool === 'change' ? postFile<EditedFile>('/api/extras/apply', file, Object.fromEntries(Object.entries(form).map(([k, v]) => [k, String(v)])), { timeout: 0 }) : postFile<EditedFile>('/api/extras/enhance', file, { operation: tool, subtype: chosen }, { timeout: 0 }))
      .then((result) => { setDone({ source: file, result, at: Date.now() }); notify(`Saved ${result.name} to the outputs`); })
      .catch((e: unknown) => { setError(messageOf(e)); notify(messageOf(e), 'error'); }).finally(() => setBusy(''));
  };
  const pickSound = (track: File | undefined) => {
    if (!track) return;
    setBusy('sound'); setError('');
    void postFile<{ path: string }>('/api/lipsync/audio/add', track, undefined, { timeout: 0 }).then((r) => { set('override_audio_path', r.path); setSound(track.name); })
      .catch((e: unknown) => setError(messageOf(e))).finally(() => setBusy(''));
  };
  return (
    <div className="ed-tools" id="editor-tools" tabIndex={-1} onDragOver={(e) => { if (e.dataTransfer.types.includes('Files')) e.preventDefault(); }} onDrop={(e) => { if (e.dataTransfer.files.length) { e.preventDefault(); setFile(e.dataTransfer.files[0] ?? null); setDone(null); setError(''); } }}>
      <div className="ed-tool-form">
        <div className="ed-row">
          <label className="push" data-variant="plain" data-size="md"><FileUp aria-hidden="true" /> {file ? 'Choose another file' : 'Choose a video or picture'} <span className="ed-muted">(or drop a file)</span><input className="sr-only" type="file" accept="video/*,image/*,.mkv" onChange={(e) => { const next = e.target.files?.[0]; if (next) { setFile(next); setDone(null); setError(''); } e.target.value = ''; }} /></label>
          {file && <span className="figures ed-file">{file.name} · {bytes(file.size)}</span>}
        </div>
        <Segmented label="Tool" layout="stack" value={tool} onChange={setTool} options={[{ value: 'change', label: 'Size and sound' }, ...Object.keys(ops.data ?? {}).map((id) => ({ value: id, label: OPERATIONS[id] ?? id }))]} />
        {ops.isPending && <Skeleton lines={1} label="Reading the engine's tools" />}
        {ops.isError && <ErrorState title="The engine's picture tools could not be read" error={ops.error} onRetry={() => { void ops.refetch(); }} />}
        {tool === 'change' ? <>
          <Select label="Size" value={form.resolution} options={SIZES} onChange={(v) => set('resolution', v)} />
          <Select label="Turn" value={form.rotation} options={TURNS} onChange={(v) => set('rotation', v)} />
          {CROPS.map(([key, label]) => <Slider key={key} label={label} value={form[key]} min={0} max={49} defaultValue={0} format={(v) => `${v}%`} onCommit={(v) => set(key, v)} />)}
          {file && isVideo(file) && <>
            <NumberInput label="Frame rate" value={form.fps} min={1} max={120} step={0.001} unit="fps" hint="Use the clip's own rate, or it plays faster or slower." onCommit={(v) => set('fps', v)} />
            <div className="ed-row">
              <label className="push" data-variant="plain" data-size="sm" aria-busy={busy === 'sound'}>{busy === 'sound' ? 'Reading the sound…' : 'Replace the sound'}<input className="sr-only" type="file" accept="audio/*,video/*" disabled={!!busy} onChange={(e) => { pickSound(e.target.files?.[0]); e.target.value = ''; }} /></label>
              <span className="ed-muted ed-file">{form.override_audio_path ? sound : "Keeps the clip's own sound"}</span>
              {form.override_audio_path && <Button size="sm" onClick={() => set('override_audio_path', '')}>Keep the original</Button>}
            </div>
            <Slider label="Move the sound" value={form.audio_offset_ms} min={-500} max={500} step={5} defaultValue={0} format={(v) => (v ? `${Math.abs(v)} ms ${v > 0 ? 'later' : 'earlier'}` : 'in place')} onCommit={(v) => set('audio_offset_ms', v)} />
          </>}
        </> : <Select label="Model" value={chosen} options={same(models)} onChange={setModel} />}
        <div className="ed-row">
          <Button variant="key" busy={busy === 'run'} disabled={!file || !!busy || (tool !== 'change' && !chosen)} why={file ? 'Wait for the current step to finish' : 'Choose a file first'} onClick={run}>{tool === 'change' ? 'Make the new file' : `${OPERATIONS[tool] ?? tool} now`}</Button>
          {tool === 'change' && <Button disabled={!!busy} onClick={() => { setForm(START); setSound(''); }}>Reset</Button>}
        </div>
        {busy === 'run' && <p role="status">Working. A long clip can take many minutes; the result also appears in Outputs.</p>}
        {error && <p className="ed-error" role="alert">{error}</p>}
      </div>
      <div className="ed-tool-stage">{done ? <Result key={done.at} {...done} /> : preview ? <div className="ed-stage"><div className="ed-base"><Shown url={preview} video={isMoving(file!)} label="Selected file" /></div><span className="ed-tag ed-tag-source">Selected file</span></div> : <Empty title="No file selected">Choose or drop a picture or clip to preview it here.</Empty>}</div>
    </div>
  );
}
