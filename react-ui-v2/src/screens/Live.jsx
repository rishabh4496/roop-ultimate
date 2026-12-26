import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Video, VideoOff, Loader2, Radio, Mic, Cast, Gauge, FlipHorizontal2, Maximize2, Camera, RefreshCw, TriangleAlert, WifiOff } from 'lucide-react';
import { useStudio } from '../engine/studio';
import { useRun } from '../engine/run';
import { Panel, SplitText } from '../fx/effects';
import { Select, Slider, Switch, notify } from '../ui/controls';
import { SplitPane, ResizeBox } from './b/Splitter';
import { Spark } from './b/Chart';
import LiveFrame from './b/LiveFrame';
import useLive, { RESOLUTIONS, SOURCE_KINDS } from './b/useLive';

// ── Live: webcam (or screen / window) -> live swap -> optional OBS virtual camera ──
// The session lives in the engine (roop/virtualcam.py). Everything this screen claims about it is what
// GET /api/livecam/status reports (see b/useLive.js): LIVE only once the engine has processed a frame,
// "opening" while it is active but silent, and a failed session shows the engine's own error. The swap uses
// the Studio's cast and settings.

const PHASE = {
  unknown: ['badge-dim', 'camera status unknown'],
  idle: ['badge-dim', 'camera off'],
  starting: ['badge-accent', 'opening…'],
  warming: ['badge-accent', 'warming up'],
  live: ['badge-danger', 'LIVE'],
  stopping: ['badge-dim', 'stopping…'],
  failed: ['badge-warn', 'stopped by the engine'],
};

const Stat = ({ k, v, tone, title }) => (
  <div className="rounded-lg border border-[var(--rule)] bg-black/30 px-2 py-1" title={title}>
    <div className="text-[var(--fg-faint)]">{k}</div>
    <div className="tnum" style={{ color: tone || '#fff' }}>{v}</div>
  </div>
);
const f1 = (v) => (Number.isFinite(v) ? v.toFixed(1) : '—');

export default function Live() {
  const live = useLive();
  const { form, setForm, status, online, phase, active, pending, devices } = live;
  const sources = useStudio((s) => s.sources);
  const selectedEnhancer = useStudio((s) => s.settings?.selected_enhancer);
  const processing = useRun((r) => r.progress.processing);
  const [measure, setMeasure] = useState({ fps: 0, rtt: 0 });
  const stage = useRef(null);
  const imgRef = useRef(null);
  const onMeasure = useCallback((m) => setMeasure((cur) => (Math.abs(cur.fps - m.fps) < 0.05 && Math.abs(cur.rtt - m.rtt) < 1 ? cur : m)), []);

  const inputs = devices.audio.filter((d) => d.max_input_channels > 0);
  const outputs = devices.audio.filter((d) => d.max_output_channels > 0);
  const st = status || {};
  const stats = st.stats && typeof st.stats === 'object' ? st.stats : null;
  const locked = active || !!pending;
  const [badgeTone, badgeWord] = PHASE[phase];

  // A screen or window source needs something chosen: default to the first one the engine lists.
  const list = form.source === 'monitor' ? devices.monitors : form.source === 'window' ? devices.windows : [];
  useEffect(() => {
    if (form.source === 'webcam') return;
    if (!list.some((d) => d.id === live.target) && list[0]) live.setTarget(list[0].id);
  }, [form.source, list, live.target]); // eslint-disable-line react-hooks/exhaustive-deps
  const needsTarget = form.source !== 'webcam';
  const noTarget = needsTarget && !list.some((d) => d.id === live.target);
  const noAudioSelection = form.audio && live.audioIn === '' && live.audioOut === '';

  const budget = stats?.latency_budget_ms;
  const lat = live.samples.map((s) => s.lat);
  const fps = live.samples.map((s) => s.fps);
  const over = stats?.frames ? (stats.budget_exceeded / stats.frames) * 100 : null;
  const keyShare = stats?.frames ? (stats.keyframes / stats.frames) * 100 : null;

  const saveFrame = () => {
    const img = imgRef.current;
    if (!img?.naturalWidth) { notify('There is no frame to save yet', 'warn'); return; }
    const c = document.createElement('canvas');
    c.width = img.naturalWidth; c.height = img.naturalHeight;
    c.getContext('2d').drawImage(img, 0, 0);
    c.toBlob((b) => {
      if (!b) { notify('Could not encode the frame', 'error'); return; }
      const url = URL.createObjectURL(b);
      const a = document.createElement('a');
      a.href = url; a.download = `live-${new Date().toISOString().replace(/[:.]/g, '-')}.png`;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, 'image/png');
  };
  const fullscreen = () => { const el = stage.current; if (el?.requestFullscreen) el.requestFullscreen().catch(() => notify('The browser refused fullscreen', 'warn')); };

  return (
    <div className="mx-auto max-w-[1700px] space-y-3" data-testid="live">
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight"><SplitText text="Live" className="gradient-text" /></h1>
          <p className="text-[12.5px] text-[var(--fg-dim)]">Swaps your webcam, screen or a window in real time with the Studio's cast and settings, and can feed an OBS virtual camera.</p>
        </div>
        <span className="ml-auto flex flex-wrap items-center gap-2">
          {online && active && (
            <span className="chip font-mono tnum" data-testid="live-pill" title="Engine processing rate, average frame latency and GPU memory in use">
              {f1(stats?.processing_fps)} fps · {Number.isFinite(stats?.average_latency_ms) ? `${Math.round(stats.average_latency_ms)} ms` : '— ms'}
              {' · '}{Number.isFinite(st.vram?.used_gb) ? `${st.vram.used_gb.toFixed(1)} / ${Number(st.vram.total_gb).toFixed(0)} GB` : 'VRAM —'}
            </span>
          )}
          <span className="chip" data-testid="live-causal" title="A live frame has no future, so the offline bidirectional pre-pass and the stabilisers are off">causal · no pre-pass</span>
          <span className={`badge ${badgeTone}`} data-testid="live-phase" role="status">{phase === 'live' && <Radio size={11} />} {badgeWord}</span>
        </span>
      </div>
      {online === false && <div className="flex items-center gap-2 rounded-xl border border-[color-mix(in_oklab,var(--danger)_40%,transparent)] px-3 py-2 text-[12.5px] text-[var(--danger)]" role="alert"><WifiOff size={14} /> The engine is not answering, so the camera state below is unknown. It retries every few seconds.</div>}

      <SplitPane id="live" side="second" initial={360} min={300} max={620} label="Resize the preview and the controls">
        <div className="min-w-0 space-y-3">
          <Panel title="Live camera" accent={phase === 'live' ? 'live' : undefined} beam={phase === 'live'}>
            <ResizeBox id="live-preview" initial={460} min={220} max={1100} label="Resize the live preview" data-testid="live-preview">
              <div ref={stage} className="sb-stage">
                {active && online && phase !== 'warming'
                  ? <LiveFrame imgRef={imgRef} mirror={form.mirror} onMeasure={onMeasure} />
                  : <div className="grid h-full place-items-center text-center text-[var(--fg-dim)]"><div><VideoOff size={30} className="mx-auto mb-2 opacity-60" /><div className="text-[13px]">{phase === 'starting' ? 'Opening the camera…' : phase === 'failed' ? 'The session ended' : phase === 'unknown' ? 'Waiting for camera status…' : phase === 'warming' ? 'Waiting for the first frame…' : 'Camera off'}</div></div></div>}
                {phase === 'live' && <span className="absolute left-3 top-3 badge badge-danger"><Radio size={11} /> LIVE</span>}
                {phase === 'warming' && <span className="absolute left-3 top-3 badge badge-accent"><Loader2 size={11} className="animate-spin" /> loading the swap model</span>}
                {phase === 'live' && (
                  <div className="sb-hud">
                    <button type="button" className={`sb-hud-btn ${form.mirror ? 'on' : ''}`} aria-pressed={form.mirror} aria-label="Mirror the preview" title="Mirror the preview (display only)" onClick={() => setForm({ mirror: !form.mirror })}><FlipHorizontal2 size={14} /></button>
                    <button type="button" className="sb-hud-btn" aria-label="Save the current frame" title="Save the current frame" onClick={saveFrame}><Camera size={14} /></button>
                    <button type="button" className="sb-hud-btn" aria-label="Fullscreen preview" title="Fullscreen" onClick={fullscreen}><Maximize2 size={14} /></button>
                  </div>
                )}
              </div>
            </ResizeBox>
            {online && active && stats && (
              <div className="mt-2 grid grid-cols-2 gap-2 font-mono text-[11px] sm:grid-cols-3 xl:grid-cols-6" data-testid="live-stats">
                <Stat k="processing fps" v={f1(stats.processing_fps)} title="Frames the swap finishes per second, from the engine" />
                <Stat k="latency avg" v={Number.isFinite(stats.average_latency_ms) ? `${f1(stats.average_latency_ms)} ms` : '—'} tone={budget && stats.average_latency_ms > budget ? 'var(--warn)' : 'var(--ok)'} title={budget ? `The engine's budget is ${budget} ms per frame` : undefined} />
                <Stat k="latency last" v={Number.isFinite(stats.last_latency_ms) ? `${f1(stats.last_latency_ms)} ms` : '—'} />
                <Stat k="dropped" v={Number.isFinite(stats.dropped_capture_frames) ? stats.dropped_capture_frames : '—'} tone={stats.dropped_capture_frames > 0 ? 'var(--warn)' : undefined} title="Capture frames the engine skipped to stay current" />
                <Stat k="over budget" v={over != null ? `${over.toFixed(0)}%` : '—'} tone={over > 10 ? 'var(--warn)' : undefined} title="Share of frames slower than the latency budget" />
                <Stat k="preview" v={measure.fps ? `${f1(measure.fps)} fps · ${Math.round(measure.rtt)} ms` : '—'} title="What this browser receives: frames/s and the fetch time of one frame" />
              </div>
            )}
            {online && active && (
              <div className="mt-3 grid gap-4 sm:grid-cols-2" data-testid="live-charts">
                <Spark label="Latency per frame" data={lat} autoHi hi={Number(budget) > 0 ? Math.ceil(budget * 1.5) : 60} unit=" ms" decimals={1} height={56} color="var(--accent)" refLine={budget ? { value: budget, label: `budget ${budget} ms` } : undefined}
                  note={budget ? `budget ${budget} ms: a runtime target, not a guarantee` : undefined} emptyText="waiting for frames" />
                <Spark label="Processing fps" data={fps} autoHi hi={30} unit=" fps" decimals={1} height={56} color="var(--ok)" emptyText="waiting for frames" />
              </div>
            )}
            {online && st.error && (
              <div className={`mt-2 flex items-start gap-2 text-[12px] ${active ? 'text-[var(--warn)]' : 'text-[var(--danger)]'}`} role="alert"><TriangleAlert size={14} className="mt-0.5 shrink-0" /> {active ? `Running, with a warning: ${st.error}` : `The engine stopped the session: ${st.error}`}</div>
            )}
            {live.startError && !st.error && <div className="mt-2 text-[12px] text-[var(--danger)]" role="alert">{live.startError}</div>}
          </Panel>
        </div>

        <div className="min-w-0 space-y-3">
          <Panel title="Source">
            <fieldset disabled={locked} className="min-w-0 border-0 p-0">
            <div className="flex gap-1.5" role="radiogroup" aria-label="Capture source">
              {SOURCE_KINDS.map(([k, l]) => <button key={k} type="button" role="radio" aria-checked={form.source === k} disabled={locked} className={`chip !h-8 flex-1 justify-center ${form.source === k ? 'on' : ''}`} onClick={() => setForm({ source: k })}>{l}</button>)}
            </div>
            <div className="mt-3 space-y-2.5">
              {form.source === 'webcam' && (
                <label className="block text-[11.5px] text-[var(--fg-dim)]">Camera index
                  <input type="number" min={0} max={9} className="input mt-1" value={form.cam} disabled={locked} onChange={(e) => setForm({ cam: Math.min(9, Math.max(0, Math.round(Number(e.target.value) || 0))) })} data-testid="live-cam" />
                  <span className="field-hint">0 is the system's default camera; the engine opens this index.</span>
                </label>
              )}
              {needsTarget && (
                <div className="flex items-end gap-2">
                  <Select className="flex-1" label={form.source === 'monitor' ? 'Screen' : 'Window'} value={live.target} disabled={locked || !list.length}
                    options={list.length ? list.map((d) => ({ value: d.id, label: d.name || d.title || d.id })) : [{ value: '', label: devices.sourcesOk === false ? 'the engine could not list sources' : `no ${form.source === 'monitor' ? 'screens' : 'windows'} found` }]} onChange={live.setTarget} data-testid="live-target" />
                  <button type="button" className="btn btn-sm btn-icon mb-0.5" aria-label="Refresh the list of screens and windows" title="Refresh" disabled={locked} onClick={live.loadDevices}><RefreshCw size={13} /></button>
                </div>
              )}
              <Select label="Resolution" value={form.res} options={RESOLUTIONS} onChange={(v) => setForm({ res: v })} disabled={locked} />
              <Slider label="Target fps" value={form.fps} min={10} max={60} step={1} onChange={(v) => setForm({ fps: v })} />
              <Slider label="Detect every N frames" hint="Higher is faster; lower follows quick head moves better" value={form.interval} min={1} max={30} step={1} onChange={(v) => setForm({ interval: v })} />
            </div>
            </fieldset>
          </Panel>
          <Panel title="Output">
            <fieldset disabled={locked} className="min-w-0 space-y-2.5 border-0 p-0">
              <Switch label="Stream to a virtual camera" hint="Needs the OBS virtual camera installed" checked={form.obs} onChange={(v) => setForm({ obs: v })} />
              <Switch label="Pass audio through" hint="Delays audio to match the swapped video" checked={form.audio} onChange={(v) => setForm({ audio: v })} />
              {form.audio && (
                <div className="grid grid-cols-1 gap-2">
                  <Select label={<span className="inline-flex items-center gap-1"><Mic size={11} /> Microphone</span>} value={live.audioIn} options={[{ value: '', label: 'Default' }, ...inputs.map((d) => ({ value: String(d.index), label: d.name }))]} onChange={live.setAudioIn} disabled={locked} />
                  <Select label={<span className="inline-flex items-center gap-1"><Cast size={11} /> Output</span>} value={live.audioOut} options={[{ value: '', label: 'Default' }, ...outputs.map((d) => ({ value: String(d.index), label: d.name }))]} onChange={live.setAudioOut} disabled={locked} />
                  {!devices.audio.length && <div className="text-[11.5px] text-[var(--warn)]">{devices.audioError || 'No audio devices reported (sounddevice not installed?).'}</div>}
                  {devices.audio.length > 0 && noAudioSelection && <div className="text-[11.5px] text-[var(--warn)]">Select a microphone or output device to enable audio. The other device can use its system default.</div>}
                </div>
              )}
            </fieldset>
            {selectedEnhancer === 'UltraMax' && (
              <div className="mt-3 flex items-center justify-between gap-2 rounded-xl border border-[var(--rule)] bg-black/25 px-2.5 py-2 text-[11.5px] text-[var(--fg-dim)]">
                <span>UltraMax Realism is active (uses Studio pipeline settings).</span>
                <a className="shrink-0 font-medium text-[var(--accent-2)] hover:underline" href="#/studio">Edit in Studio</a>
              </div>
            )}
            <div className="mt-2 text-[12px] text-[var(--fg-dim)]" data-testid="live-everyone">Every face in the picture is swapped, not only yours.</div>
            {!sources.length && <div className="mt-2 text-[12px] text-[var(--warn)]">Add a face to the Studio's cast first: that is who you become.</div>}
            {processing && <div className="mt-2 text-[12px] text-[var(--warn)]">A render is running: the live camera needs the GPU, so it cannot start until the render ends.</div>}
            <div className="mt-3 flex gap-2">
              {!active ? (
                <button type="button" className="btn btn-primary flex-1" disabled={!!pending || processing || !sources.length || online !== true || noTarget || noAudioSelection} onClick={live.start} data-testid="live-start"
                  title={processing ? 'A render is running: the live camera needs the GPU' : undefined}>
                  {pending === 'start' ? <Loader2 size={15} className="animate-spin" /> : <Video size={15} />} {pending === 'start' ? 'Opening…' : 'Start'}
                </button>
              ) : (
                <button type="button" className="btn btn-danger flex-1" disabled={!!pending} onClick={live.stop} data-testid="live-stop">
                  {pending === 'stop' ? <Loader2 size={15} className="animate-spin" /> : <VideoOff size={15} />} Stop
                </button>
              )}
            </div>
            {online && active && st.detector_interval && (
              <div className="mt-2 flex items-center gap-1.5 font-mono text-[11px] text-[var(--fg-faint)]" data-testid="live-session">
                <Gauge size={11} /> {st.source_type || 'webcam'}{st.source_type === 'webcam' && st.camera_index != null ? ` ${st.camera_index}` : st.target_id ? ` ${st.target_id}` : ''} · {st.resolution} · detect every {st.detector_interval}{st.fps_target ? ` · ${st.fps_target} fps target` : ''}{keyShare != null ? ` · ${keyShare.toFixed(0)}% keyframes` : ''}{st.virtual_camera ? ` · ${st.virtual_camera}` : ''}{st.audio?.active ? ' · audio passthrough active' : ''}
              </div>
            )}
          </Panel>
        </div>
      </SplitPane>
    </div>
  );
}
