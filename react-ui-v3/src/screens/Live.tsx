import { Suspense, useCallback, useEffect, useMemo, useState } from 'react';
import { Radio, RefreshCw, Video, VideoOff, WifiOff } from 'lucide-react';
import useLive from '../engine/useLive';
import { RESOLUTIONS, SOURCE_KINDS, liveConsentScope } from '../engine/useLive';
import { useStudio } from '../engine/studio';
import { useRun } from '../engine/run';
import { useCommands, useShortcuts, type Command, type ShortcutGroup } from '../shell/commands';
import { LiveViewportHost } from '../studio/hosts';
import { ConsentGate } from '../shell/ConsentGate';
import { Button, Empty, LineChart, NumberInput, Pane, Select, Skeleton, Switch } from '../ui';
import './Live.css';

const LIVE_SHORTCUTS: ShortcutGroup[] = [{ title: 'Live', items: [{ keys: ['S'], label: 'Start the camera after the consent gate is checked' }, { keys: ['Shift', 'S'], label: 'Stop the live camera' }] }];
const figure = (value: number | null | undefined, digits = 1) => (typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—');

function StatusValue({ label, value }: { label: string; value: string }) { return <div className="lv-stat"><span>{label}</span><strong className="figures">{value}</strong></div>; }

export default function Live() {
  const live = useLive();
  const [browserPreview, setBrowserPreview] = useState({ fps: 0, drawMs: 0 });
  const measurePreview = useCallback((sample: { fps: number; drawMs: number }) => setBrowserPreview((current) => Math.abs(current.fps - sample.fps) < 0.05 && Math.abs(current.drawMs - sample.drawMs) < 1 ? current : sample), []);
  const setTarget = live.setTarget;
  const start = live.start;
  const stop = live.stop;
  const processing = useRun((s) => s.progress.processing);
  const sourcesInfo = useStudio((s) => s.sourcesInfo);
  const targets = useStudio((s) => s.targets);
  const selectedTarget = useStudio((s) => s.selectedTarget);
  const targetMediaId = useStudio((s) => s.targetMediaId);
  const targetPersonIds = useStudio((s) => s.targetPersonIds);
  const faceMapping = useStudio((s) => s.faceMapping);
  const settings = useStudio((s) => s.settings);
  const selectedTargetPersonId = useStudio((s) => s.selectedTargetPersonId);
  const selectedSource = useStudio((s) => s.selectedSource);
  const captured = live.form.source === 'monitor' ? live.devices.monitors : live.devices.windows;
  const needsTarget = live.form.source !== 'webcam';
  const sourceReady = sourcesInfo.length > 0;
  const targetReady = !needsTarget || captured.some((s) => s.id === live.target);
  const audioReady = !live.form.audio || live.devices.audio.length > 0;
  const noAudioSelection = live.form.audio && live.audioIn === '' && live.audioOut === '';
  const blocked = processing ? 'A render is using the GPU' : !sourceReady ? 'Add a face photo to the Studio cast first' : live.online !== true ? 'Waiting for the engine connection' : !targetReady ? 'Choose an available screen or window' : !audioReady ? 'Audio devices are unavailable; turn audio off to continue' : noAudioSelection ? 'Choose a microphone or audio output to enable audio' : null;
  const studioScope = { sourcesInfo, targets, selectedTarget, targetMediaId, targetPersonIds, faceMapping, settings, selectedTargetPersonId, selectedSource };
  const scope = liveConsentScope(live.form, live.target, studioScope).split('\n');
  const running = live.phase === 'live' || live.phase === 'warming';
  const stats = live.status?.stats;
  const overBudget = stats?.frames ? (stats.budget_exceeded / stats.frames) * 100 : null;
  const keyShare = stats?.frames ? (stats.keyframes / stats.frames) * 100 : null;
  const commands = useMemo<Command[]>(() => [
    { id: 'live.start', label: 'Start live camera', group: 'Live', run: () => { if (!blocked) void start(); }, disabled: blocked || undefined },
    { id: 'live.stop', label: 'Stop live camera', group: 'Live', run: () => { if (running) void stop(); }, disabled: running ? undefined : 'The camera is not running' },
  ], [blocked, running, start, stop]);
  useCommands(commands); useShortcuts(LIVE_SHORTCUTS);

  useEffect(() => {
    if (!needsTarget || !captured.length || captured.some((s) => s.id === live.target)) return;
    setTarget(captured[0]!.id);
  }, [needsTarget, live.target, captured, setTarget]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey || e.defaultPrevented) return;
      if (e.target instanceof HTMLElement && e.target.closest('input,select,textarea,[contenteditable="true"],[role="slider"],[role="combobox"],[role="menu"],[role="dialog"],dialog[open],[popover]:popover-open')) return;
      if (e.key.toLowerCase() === 's' && !e.shiftKey && !running && !blocked) { e.preventDefault(); void start(); }
      if (e.key.toLowerCase() === 's' && e.shiftKey && running) { e.preventDefault(); void stop(); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [running, blocked, start, stop]);

  return <div className="screen-live" data-testid="live">
    <header className="lv-head"><div><h1>Live</h1><p>Process a camera, screen, or window with the Studio cast on this machine.</p></div><span className="lv-phase" data-phase={live.phase}><Radio aria-hidden="true" />{live.phase}</span></header>
    <div className="lv-layout">
      <Pane title="Live picture" className="lv-picture-pane" padded={false} actions={running ? <span className="lv-on-air"><Radio aria-hidden="true" /> Live</span> : undefined}>
        <div className="lv-picture"><Suspense fallback={<Skeleton lines={3} label="Loading the live viewport" />}><LiveViewportHost key={running && live.online === true ? 'active' : 'idle'} active={running && live.online === true} fallbackUrl={null} label={live.phase === 'live' ? 'Live camera picture' : live.phase === 'warming' ? 'Waiting for the first processed frame' : 'Camera is off'} mirror={live.form.mirror} onMirrorChange={() => live.setForm({ mirror: !live.form.mirror })} onMeasure={measurePreview} /></Suspense></div>
        {!sourceReady && <Empty title="Add a face photo to the cast" icon={Video}>Live uses the Studio cast and its current swap settings.</Empty>}
        {live.online === false && <p className="lv-warning" role="alert"><WifiOff aria-hidden="true" /> The engine is not answering. Camera state is unknown; it will retry.</p>}
        {live.status?.error && <p className="lv-warning" role="alert">{live.status.active ? `Live warning: ${live.status.error}` : `The engine ended the session: ${live.status.error}`}</p>}
        {live.startError && <p className="lv-warning" role="alert">{live.startError}</p>}
      </Pane>
      <div className="lv-controls">
        <Pane title="Capture source" className="lv-pane">
          <div className="lv-fields">
            <Select label="Source type" value={live.form.source} onChange={(source) => live.setForm({ source })} options={SOURCE_KINDS.map(([value, label]) => ({ value, label }))} disabled={running || !!live.pending} />
            {live.form.source === 'webcam' ? <NumberInput label="Camera index" value={live.form.cam} min={0} max={9} step={1} onCommit={(cam) => live.setForm({ cam })} disabled={running || !!live.pending} hint="0 is the system default camera." /> : <div className="lv-source-select"><Select label={live.form.source === 'monitor' ? 'Screen' : 'Window'} value={live.target} onChange={live.setTarget} options={captured.length ? captured.map((item) => ({ value: item.id, label: item.name || item.title || item.id })) : [{ value: '', label: live.devices.sourcesOk === false ? 'Could not list sources' : `No ${live.form.source === 'monitor' ? 'screens' : 'windows'} found` }]} disabled={running || !!live.pending || !captured.length} /><Button size="sm" variant="quiet" icon={RefreshCw} tip="Refresh screens and windows" disabled={running || !!live.pending} onClick={() => { void live.loadDevices(); }}>Refresh</Button></div>}
            <Select label="Resolution" value={live.form.res} onChange={(res) => live.setForm({ res })} options={RESOLUTIONS.map((value) => ({ value, label: value }))} disabled={running || !!live.pending} />
            <NumberInput label="Target fps" value={live.form.fps} min={10} max={60} step={1} unit="fps" onCommit={(fps) => live.setForm({ fps })} disabled={running || !!live.pending} />
            <NumberInput label="Detect every N frames" value={live.form.interval} min={1} max={30} step={1} onCommit={(interval) => live.setForm({ interval })} disabled={running || !!live.pending} />
          </div>
        </Pane>
        <Pane title="Output and consent" className="lv-pane">
          <div className="lv-fields"><Switch label="Stream to a virtual camera" hint="Requires the OBS virtual camera" checked={live.form.obs} onChange={(obs) => live.setForm({ obs })} disabled={running || !!live.pending} /><Switch label="Mirror preview" hint="Display only; the captured camera image is unchanged" checked={live.form.mirror} onChange={(mirror) => live.setForm({ mirror })} /><Switch label="Pass audio through" checked={live.form.audio} onChange={(audio) => live.setForm({ audio })} disabled={running || !!live.pending} />
            {live.form.audio && <><Select label="Microphone" value={live.audioIn} onChange={live.setAudioIn} options={[{ value: '', label: 'System default' }, ...live.devices.audio.filter((d) => d.max_input_channels > 0).map((d) => ({ value: String(d.index), label: d.name }))]} disabled={running || !!live.pending} /><Select label="Audio output" value={live.audioOut} onChange={live.setAudioOut} options={[{ value: '', label: 'System default' }, ...live.devices.audio.filter((d) => d.max_output_channels > 0).map((d) => ({ value: String(d.index), label: d.name }))]} disabled={running || !!live.pending} />{!live.devices.audio.length && <p className="lv-muted">Audio devices unavailable: {live.devices.audioError || 'the engine reported none'}.</p>}{live.devices.audio.length > 0 && noAudioSelection && <p className="lv-warning" role="status">Select a microphone or output device to enable audio. The other device can use its system default.</p>}</>}
          </div>
          {running ? <Button variant="danger" size="lg" icon={VideoOff} busy={live.pending === 'stop'} disabled={!!live.pending} onClick={() => { void live.stop(); }}>Stop camera</Button> : blocked ? <Button variant="key" size="lg" icon={Video} disabled why={blocked}>Start camera</Button> : <ConsentGate key={JSON.stringify([scope, live.form.obs, live.form.audio, live.audioIn, live.audioOut])} title="Before starting live swaps" facts={scope} verb="Start camera" busy={live.pending === 'start'} error={live.startError} onAuthorize={() => { void live.start(true); }} />}
        </Pane>
        <Pane title="Engine status" className="lv-pane">
          <div className="lv-status-grid"><StatusValue label="Processing rate" value={stats ? `${figure(stats.processing_fps)} fps` : '—'} /><StatusValue label="Average latency" value={stats ? `${figure(stats.average_latency_ms)} ms` : '—'} /><StatusValue label="Last latency" value={stats ? `${figure(stats.last_latency_ms)} ms` : '—'} /><StatusValue label="Dropped capture frames" value={stats ? String(stats.dropped_capture_frames) : '—'} /><StatusValue label="Latency budget" value={stats ? `${figure(stats.latency_budget_ms)} ms` : '—'} /><StatusValue label="Over budget" value={overBudget === null ? '—' : `${overBudget.toFixed(0)}%`} /><StatusValue label="Browser preview" value={browserPreview.fps ? `${figure(browserPreview.fps)} fps · ${figure(browserPreview.drawMs)} ms draw` : '—'} /><StatusValue label="Processed frames" value={stats ? stats.frames.toLocaleString() : '—'} /></div>
          {running && live.samples.length > 1 && <div className="lv-charts"><LineChart label="Live latency over recent frames" height={82} series={[{ name: 'Latency', values: live.samples.map((sample) => sample.lat) }]} xLabel={(index) => `Sample ${index + 1}`} format={(value) => `${value.toFixed(1)} ms`} /><LineChart label="Live processing rate over recent frames" height={82} series={[{ name: 'Processing fps', values: live.samples.map((sample) => sample.fps) }]} xLabel={(index) => `Sample ${index + 1}`} format={(value) => `${value.toFixed(1)} fps`} /></div>}
          {running && live.status?.stats && <p className="lv-muted" data-testid="live-session-detail">{live.status.source_type || 'webcam'}{live.status.target_id ? ` · ${live.status.target_id}` : ''}{live.status.resolution ? ` · ${live.status.resolution}` : ''}{live.status.detector_interval ? ` · detect every ${live.status.detector_interval}` : ''}{live.status.fps_target ? ` · ${live.status.fps_target} fps target` : ''}{keyShare !== null ? ` · ${keyShare.toFixed(0)}% keyframes` : ''}{live.status.virtual_camera ? ` · ${live.status.virtual_camera}` : ''}{live.status.audio?.active ? ' · audio passthrough active' : ''}</p>}
          {live.phase === 'unknown' && <p className="lv-muted">Waiting for a response from the engine. No camera numbers are available.</p>}
          {live.phase === 'warming' && <p className="lv-muted">The camera is open. Waiting for the first frame after model setup.</p>}
          {live.phase === 'failed' && <p className="lv-warning">The camera session ended. Check the engine message above and choose another source if needed.</p>}
        </Pane>
      </div>
    </div>
  </div>;
}
