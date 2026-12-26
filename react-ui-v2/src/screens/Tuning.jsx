import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Play, Square, Loader2, RefreshCw, Trash2, Undo2, Check, X, Cpu, Fingerprint, Wand2 } from 'lucide-react';
import { getJSON, postJSON } from '@engine/api';
import { useStudio } from '../engine/studio';
import { useRun } from '../engine/run';
import { Panel } from '../fx/effects';
import { notify } from '../ui/controls';
import { askFirst } from '../ui/TwoStep';
import { confirmFirst } from '../engine/ask';
import { Spark } from './b/Chart';
import { useHardware, deviceLabel } from './b/hardware';

// Settings → Tuning: the engine's own measuring tools. Every panel is a thin view of a route that does
// real work; nothing here invents a number. Deliberately NOT here: UltraMax "compile"
// (/api/enhancer/ultramax/compile sleeps ~1 s and reports success without building anything, and
// nothing in the render reads its settings) - see docs/CHANGELOG.md 2026-11-28.

// Routes spelled out, never interpolated: test_default_client_capability.py reads them as text.
const BENCH_ROUTE = { apply: '/api/benchmark/apply', decline: '/api/benchmark/decline', revert: '/api/benchmark/revert' };
// Benchmark history: GET /api/benchmark/profiles?limit=20 lists past runs; /api/benchmark/profiles/apply re-applies one.
const PROFILES_ROUTE = { list: '/api/benchmark/profiles?limit=20', apply: '/api/benchmark/profiles/apply' };
const TUNE_ROUTE = { start: '/api/autotune/start', cancel: '/api/autotune/cancel', revert: '/api/autotune/revert' };

const usePoll = (fn, ms, on) => {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    if (!on) return undefined;
    let cancelled = false;
    let id;
    const tick = async () => {
      if (!document.hidden) await ref.current();
      if (!cancelled) id = setTimeout(tick, ms);
    };
    id = setTimeout(tick, ms);
    return () => { cancelled = true; clearTimeout(id); };
  }, [ms, on]);
};

const Stat = ({ k, v, tone }) => (
  <div className="rounded-xl border border-[var(--rule)] bg-black/30 p-2">
    <div className="font-mono text-[10px] uppercase tracking-wide text-[var(--fg-faint)]">{k}</div>
    <div className="mt-0.5 text-[15px] font-semibold tnum" style={{ color: tone || 'var(--fg)' }}>{v}</div>
  </div>
);

// A benchmark number belongs to the device that produced it: label it, never present it as universal.
function BenchHistory({ revision, onApplied }) {
  const [rows, setRows] = useState(null);
  const [busy, setBusy] = useState('');
  const { hw } = useHardware();
  useEffect(() => {
    let alive = true;
    getJSON(PROFILES_ROUTE.list, { timeout: 15000 }).then((d) => { if (alive) setRows(Array.isArray(d?.profiles) ? d.profiles : []); }).catch(() => { if (alive) setRows([]); });
    return () => { alive = false; };
  }, [revision]);
  if (!rows?.length) return null;
  const oldestFirst = [...rows].reverse();
  const apply = async (row) => {
    if (!await confirmFirst({ title: `Apply the settings recommended by run ${row.run_id}?`, facts: ['This changes engine settings (threads, temp format, provider options).'], verb: 'Apply', safe: true })) return;
    setBusy(row.run_id);
    try {
      const r = await postJSON(PROFILES_ROUTE.apply, { run_id: row.run_id, recommended_settings: row.recommended_settings });
      notify(r?.message || `Applied the profile from run ${row.run_id}`);
      useStudio.getState().boot().catch(() => {});
      onApplied?.();
    } catch (e) { notify(e.message, 'error'); } finally { setBusy(''); }
  };
  return (
    <details className="mt-3 rounded-xl border border-[var(--rule)] bg-black/20 p-2.5" data-testid="bench-history">
      <summary className="cursor-pointer text-[12px] font-semibold text-white">History · {rows.length} run{rows.length === 1 ? '' : 's'}</summary>
      <div className="mt-2 grid gap-3 sm:grid-cols-2">
        <Spark label="Average fps by run" data={oldestFirst.map((r) => Number(r.avg_fps) || null)} autoHi hi={10} unit=" fps" decimals={1} height={44} color="var(--ok)" />
        <Spark label="Score by run" data={oldestFirst.map((r) => Number(r.score) || null)} autoHi hi={100} unit="" height={44} color="var(--accent-2)" />
      </div>
      <p className="mt-1 text-[11px] text-[var(--fg-faint)]">Scores are for {deviceLabel(hw) || 'the device they were measured on'} and are not comparable with another GPU.</p>
      <ul className="mt-2 max-h-56 space-y-1 overflow-y-auto">
        {rows.map((r) => (
          <li key={r.run_id} className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-lg border border-[var(--rule)] px-2 py-1 font-mono text-[11px]">
            <span className="text-[var(--fg-dim)]">{String(r.timestamp || '').replace('T', ' ').slice(0, 16)}</span>
            <span className="text-white">{r.workload || 'run'}</span>
            <span>score <b className="text-[var(--accent-2)]">{r.score}</b></span>
            <span>{Number(r.avg_fps || 0).toFixed(1)} fps{r.p1_low_fps ? ` · 1% low ${Number(r.p1_low_fps).toFixed(1)}` : ''}</span>
            {r.applied && <span className="badge badge-ok">applied</span>}
            <button type="button" className="btn btn-ghost btn-sm ml-auto" disabled={!!busy} onClick={() => apply(r)} aria-label={`Apply the settings from run ${r.run_id}`}>{busy === r.run_id ? <Loader2 size={12} className="animate-spin" /> : <Check size={12} />} Apply</button>
          </li>
        ))}
      </ul>
    </details>
  );
}

// ── Benchmark: a standardized clip through the user's pipeline, then a recommendation ──────────
export function BenchmarkPanel() {
  const processing = useRun((r) => r.progress.processing);
  const [prompt, setPrompt] = useState(null);
  const [faces, setFaces] = useState('1');
  const [mode, setMode] = useState('quick');
  const [prog, setProg] = useState(null);
  const [report, setReport] = useState(null);
  const [busy, setBusy] = useState('');
  const [revision, setRevision] = useState(0);
  const { hw } = useHardware();
  const load = useCallback(async () => {
    try {
      const [p, r, progress] = await Promise.all([getJSON('/api/benchmark/prompt'), getJSON('/api/benchmark/result'), getJSON('/api/benchmark/progress')]);
      setPrompt(p); setFaces(p.default_faces || '1'); setMode(p.default_mode || 'quick');
      setReport(r?.ready ? r : null);
      setProg(progress);
    } catch (e) { notify(`Benchmark: ${e.message}`, 'error'); }
  }, []);
  useEffect(() => { load(); }, [load]);
  const running = !!prog?.running;
  usePoll(async () => {
    const p = await getJSON('/api/benchmark/progress').catch(() => null);
    if (!p) return;
    setProg(p);
    if (!p.running && !p.error && !p.cancelled) { const r = await getJSON('/api/benchmark/result').catch(() => null); if (r?.ready) { setReport(r); setRevision((n) => n + 1); } }
  }, 1000, running);

  const start = async () => {
    setBusy('start');
    try {
      const r = await postJSON('/api/benchmark/start', { faces, mode, persist: true });
      setReport(null);
      setProg({ running: true, status: 'Starting…', total_frames: r.frames });
    }
    catch (e) { notify(e.message, 'error'); } finally { setBusy(''); }
  };
  const act = async (verb, label) => {
    setBusy(verb);
    try {
      const r = await postJSON(BENCH_ROUTE[verb], verb === 'apply' ? { run_id: report?.run_id, recommended_settings: report?.recommended_settings } : { run_id: report?.run_id });
      notify(r?.message || label);
      if (verb === 'apply' || verb === 'revert') useStudio.getState().boot().catch(() => {});
      if (verb === 'apply' || verb === 'revert') setReport((x) => (x ? { ...x, applied: verb === 'apply' && (Object.keys(r.applied || {}).length > 0 || Object.keys(r.pending || {}).length > 0) } : x));
      if (verb === 'apply' || verb === 'revert') setRevision((n) => n + 1);
    } catch (e) { notify(e.message, 'error'); } finally { setBusy(''); }
  };
  const changed = (report?.comparison || []).filter((r) => r.changed);
  const hasChanges = changed.some((r) => r.key !== 'expected_fps');
  return (
    <Panel title="Benchmark" accent={running ? 'running' : report ? `score ${report.score}` : undefined} beam={running} data-testid="benchmark">
      <p className="mb-2 text-[11.5px] text-[var(--fg-dim)]">Runs a standardized clip through your current pipeline, finds the bottleneck, and recommends settings. Nothing changes until you apply.</p>
      {!running && prog?.error && <p className="mb-2 text-[12px] text-[var(--danger)]" role="alert">{prog.error}</p>}
      {!running && prog?.cancelled && <p className="mb-2 text-[12px] text-[var(--fg-dim)]" role="status">Benchmark cancelled.</p>}
      {prompt && !running && (
        <div className="grid grid-cols-2 gap-2">
          <label className="text-[11.5px] text-[var(--fg-dim)]">Faces per frame
            <select className="select mt-1" value={faces} onChange={(e) => setFaces(e.target.value)} data-testid="bench-faces">
              {(prompt.face_choices || []).map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
            </select>
          </label>
          <label className="text-[11.5px] text-[var(--fg-dim)]">Length
            <select className="select mt-1" value={mode} onChange={(e) => setMode(e.target.value)} data-testid="bench-mode">
              {(prompt.mode_choices || []).map((c) => <option key={c.value} value={c.value}>{c.label}</option>)}
            </select>
          </label>
          {prompt.model_summary && <div className="col-span-2 truncate font-mono text-[10.5px] text-[var(--fg-faint)]" title={prompt.model_summary}>{prompt.model_summary}</div>}
          {(prompt.warnings || []).map((w) => <div key={w} className="col-span-2 text-[11.5px] text-[var(--warn)]">{w}</div>)}
          <button type="button" className="btn btn-primary col-span-2" disabled={!!busy || processing || prompt.can_run === false} onClick={start} data-testid="bench-start"
            title={processing ? 'A render is running: a benchmark would measure a busy GPU' : undefined}>
            {busy === 'start' ? <Loader2 size={14} className="animate-spin" /> : <Play size={14} />} Run benchmark
          </button>
        </div>
      )}
      {running && (
        <div data-testid="bench-progress">
          <div className="flex items-center justify-between text-[12px]"><span className="truncate text-white">{prog.status || prog.phase}</span><span className="font-mono tnum text-[var(--accent-2)]">{Math.round(prog.progress_pct || 0)}%</span></div>
          <div className="bar mt-1.5"><i style={{ width: `${prog.progress_pct || 0}%` }} /></div>
          <div className="mt-2 grid grid-cols-3 gap-2">
            <Stat k="fps" v={(prog.current_fps || 0).toFixed(1)} />
            <Stat k="frame" v={`${prog.frame || 0}/${prog.total_frames || 0}`} />
            <Stat k="VRAM" v={`${Math.round(prog.vram_pct || 0)}%`} />
          </div>
          <button type="button" className="btn btn-danger btn-sm mt-2" disabled={!!busy} onClick={async () => {
            setBusy('cancel');
            try { await postJSON('/api/benchmark/cancel', {}); notify('Benchmark cancellation requested', 'info'); }
            catch (e) { notify(e.message, 'error'); } finally { setBusy(''); }
          }} data-testid="bench-cancel"><Square size={12} /> Cancel</button>
        </div>
      )}
      {report && !running && (
        <div className="mt-3 space-y-2" data-testid="bench-report">
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
            <Stat k="score" v={report.score} tone="var(--accent-2)" />
            <Stat k="avg fps" v={Number(report.average_fps || 0).toFixed(1)} />
            <Stat k="peak VRAM" v={`${Math.round((report.peak_vram_mb || 0) / 1024 * 10) / 10} GB`} />
            <Stat k="bottleneck" v={report.bottleneck || '—'} tone="var(--warn)" />
          </div>
          <div className="text-[11px] text-[var(--fg-faint)]" data-testid="bench-device">
            Measured on <b className="text-[var(--fg-dim)]">{report.device?.gpu_name ? `${report.device.gpu_name}${report.device.vram_total_mb ? ` (${(report.device.vram_total_mb / 1024).toFixed(1)} GB)` : ''}` : deviceLabel(hw) || 'this machine'}</b>. These numbers describe that device, not every GPU.
          </div>
          {report.bottleneck === 'GPU compute bound' && (
            <div className="rounded-xl border border-[color-mix(in_oklab,var(--ok)_40%,transparent)] p-2 text-[12px] text-[var(--ok)]" data-testid="bench-gpu-bound">
              GPU-bound on this device: the GPU, not the CPU or disk, set the pace. Removing work per face (a lighter restorer, mask or swap resolution) is what speeds renders; more threads will not.
            </div>
          )}
          {report.badge && <div className="text-[12px] text-[var(--fg-dim)]"><b className="text-white">{report.badge}</b>{report.badge_detail ? ` · ${report.badge_detail}` : ''}</div>}
          {changed.length > 0 ? (
            <table className="w-full text-left font-mono text-[11px]">
              <thead className="text-[var(--fg-faint)]"><tr><th className="py-1 font-normal">setting</th><th className="font-normal">now</th><th className="font-normal">recommended</th></tr></thead>
              <tbody>{changed.map((r) => (
                <tr key={r.key || r.setting} className="border-t border-[var(--rule)]" title={r.note || undefined}>
                  <td className="py-1 text-white">{r.setting}</td><td className="text-[var(--fg-dim)]">{r.current}</td><td className="text-[var(--ok)]">{r.recommended}{r.requires_restart ? ' *' : ''}</td>
                </tr>
              ))}</tbody>
            </table>
          ) : <div className="text-[12px] text-[var(--fg-dim)]">Your current settings are already what the benchmark recommends.</div>}
          {(report.bottleneck_evidence || []).length > 0 && (
            <ul className="list-disc space-y-0.5 pl-4 text-[11.5px] text-[var(--fg-dim)]" data-testid="bench-evidence">{report.bottleneck_evidence.map((e, i) => <li key={i}>{e}</li>)}</ul>
          )}
          {(report.warnings || []).map((w) => <div key={w} className="text-[11.5px] text-[var(--warn)]">{w}</div>)}
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary btn-sm" disabled={!!busy || report.applied || !hasChanges} onClick={() => act('apply', 'Recommended settings applied')} data-testid="bench-apply"><Check size={13} /> {report.applied ? 'Applied' : 'Apply'}</button>
            <button type="button" className="btn btn-sm" disabled={!!busy || report.applied} onClick={() => act('decline', 'Kept your settings')} data-testid="bench-decline"><X size={13} /> Keep mine</button>
            <button type="button" className="btn btn-ghost btn-sm" disabled={!!busy} onClick={async () => { if (await confirmFirst({ title: 'Undo every setting a benchmark has changed?', facts: ['Those settings go back to the shipped defaults.'], verb: 'Undo' })) act('revert', 'Benchmark changes reverted'); }} data-testid="bench-revert"><Undo2 size={13} /> Revert benchmark changes</button>
          </div>
        </div>
      )}
      <BenchHistory revision={revision} onApplied={() => setRevision((n) => n + 1)} />
    </Panel>
  );
}

// ── Auto-tune: replays the last render's setup on a short stretch, arm by arm ────────────────────
export function AutotunePanel() {
  const [st, setSt] = useState(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const load = useCallback(async () => {
    try { setSt(await getJSON('/api/autotune')); setError(''); }
    catch (e) { setError(e.message); }
  }, []);
  useEffect(() => { load(); }, [load]);
  const running = !!st?.progress?.running;
  const finishing = !!st?.progress && !running && !st.ready && !st.reason;
  usePoll(load, 1500, running || finishing);
  const finished = st?.result?.finished;
  const applied = Object.keys(st?.result?.applied || {}).length > 0;
  useEffect(() => {
    if (finished && applied) useStudio.getState().boot().catch(() => {});
  }, [finished, applied]);
  const post = async (verb, ok) => {
    setBusy(verb);
    try {
      const r = await postJSON(TUNE_ROUTE[verb], {});
      notify(r?.status === 'nothing_to_revert' ? 'Nothing to revert' : r?.status === 'idle' ? 'Auto-tune is not running' : ok);
      await load();
      if (verb === 'revert' && r?.status === 'reverted') useStudio.getState().boot().catch(() => {});
    }
    catch (e) { notify(e.message, 'error'); } finally { setBusy(''); }
  };
  const res = st?.result;
  const p = st?.progress;
  return (
    <Panel title="Auto-tune" accent={running ? 'running' : undefined} beam={running} data-testid="autotune">
      <p className="mb-2 text-[11.5px] text-[var(--fg-dim)]">Replays your last render on a short stretch of it with each provider and batch size, confirms the fastest that still swaps every face and gives the same picture, and applies it. Needs a clip of 600 frames or more.</p>
      {error && <p className="mb-2 text-[12px] text-[var(--danger)]" role="alert">{error}</p>}
      {!st && !error && <div className="bar indeterminate"><i /></div>}
      {st && !running && (
        <div className="space-y-2">
          <div className="text-[12px] text-[var(--fg-dim)]">{st.ready ? <>Ready on <b className="text-white">{st.target}</b> ({st.available_frames} frames)</> : <span className="text-[var(--warn)]">{st.reason || 'Not ready'}</span>}</div>
          <div className="flex flex-wrap gap-2">
            <button type="button" className="btn btn-primary btn-sm" disabled={!st.ready || !!busy} onClick={() => post('start', 'Auto-tune started')} data-testid="autotune-start"><Wand2 size={13} /> Start auto-tune</button>
            {applied && (
              <button type="button" className="btn btn-ghost btn-sm" disabled={!!busy} onClick={() => post('revert', 'Auto-tune changes reverted')} data-testid="autotune-revert"><Undo2 size={13} /> Revert</button>
            )}
          </div>
        </div>
      )}
      {running && (
        <div data-testid="autotune-progress">
          <div className="text-[12px] text-white">{p.status || p.phase}{p.arm || p.current_arm ? ` · ${p.arm || p.current_arm}` : ''}</div>
          {p.arms_total ? <div className="bar mt-1.5"><i style={{ width: `${(p.arms_done / p.arms_total) * 100}%` }} /></div> : <div className="bar indeterminate mt-1.5"><i /></div>}
          <button type="button" className="btn btn-danger btn-sm mt-2" disabled={!!busy} onClick={() => post('cancel', 'Auto-tune cancellation requested')} data-testid="autotune-cancel"><Square size={12} /> Cancel</button>
        </div>
      )}
      {res && !running && (
        <div className="mt-2 rounded-xl border border-[var(--rule)] p-2 text-[12px]" data-testid="autotune-result">
          <div>Last run: <b style={{ color: res.status === 'complete' ? 'var(--ok)' : 'var(--warn)' }}>{res.status}</b>{res.target ? ` on ${res.target}` : ''}{res.finished ? ` · ${String(res.finished).replace('T', ' ')}` : ''}</div>
          {res.winner && <div className="mt-0.5 text-[var(--fg-dim)]">Fastest: <b className="text-white">{res.winner.arm}</b> at {res.winner.fps} fps{Object.keys(res.reverted || {}).length ? ' (reverted)' : res.restart_required && applied ? ' (restart required)' : applied ? ' (changes applied)' : ''}</div>}
          {res.error && <div className="mt-0.5 text-[var(--danger)]">{res.error}</div>}
          {(res.confirm || []).map((c) => <div key={c.arm} className="mt-0.5 text-[11.5px] text-[var(--fg-dim)]">{c.arm}: {c.reason}</div>)}
          <div className="mt-0.5 text-[11px]" style={{ color: st.result_from_other_device ? 'var(--warn)' : 'var(--fg-faint)' }}>
            {st.result_from_other_device ? `Tuned on ${res.device || 'another device'}, not on this one: run it again here.` : `Tuned on ${res.device || 'an unrecorded device'}: the winner is specific to that device.`}
          </div>
        </div>
      )}
    </Panel>
  );
}

// ── Recognition backbone for the identity embedding API ───────────────────────────────────────
export function RecognitionPanel() {
  const [cur, setCur] = useState(null);
  const [models, setModels] = useState([]);
  const [model, setModel] = useState('default');
  const [provider, setProvider] = useState('app');
  const [busy, setBusy] = useState(false);
  const load = useCallback(async () => {
    try {
      const [m, c] = await Promise.all([getJSON('/api/recognition/models'), getJSON('/api/recognition/current')]);
      setModels(m.models || []); setCur(c); setModel(c.selection?.model || 'default'); setProvider(c.selection?.provider || 'app');
    } catch (e) { notify(`Recognition: ${e.message}`, 'error'); }
  }, []);
  useEffect(() => { load(); }, [load]);
  if (!cur) return <Panel title="Identity embedding" data-testid="recognition"><div className="bar indeterminate"><i /></div></Panel>;
  const adv = cur.advice || {};
  const providers = cur.providers || [];
  const spec = models.find((m) => m.key === model);
  const chosen = providers.find((p) => p.value === provider);
  const modelUnavailable = !spec || spec.status !== 'ready';
  const dirty = model !== cur.selection?.model || provider !== cur.selection?.provider;
  const active = cur.active;
  const apply = async () => {
    setBusy(true);
    try {
      // The backend requires an admitted local model; a cold TensorRT engine can still take minutes.
      const r = await postJSON('/api/recognition/set', { model_name: model, provider }, { timeout: 15 * 60 * 1000 });
      if (r?.after) setCur(r.after);
      setModels((await getJSON('/api/recognition/models')).models || []);
      notify(r?.message || 'Applied', r?.degraded ? 'warn' : 'success');
    } catch (e) { notify(e.message, 'error'); } finally { setBusy(false); }
  };
  return (
    <Panel title="Identity embedding" data-testid="recognition">
      <p className="mb-2 text-[11.5px] text-[var(--fg-dim)]">The backbone for the identity embedding API (Face Bank pooling, tracking helpers). Who is who in renders is the Recognizer setting.</p>
      <div className="rounded-xl border border-[var(--rule)] bg-black/25 p-2 text-[12px]">
        <div className="flex flex-wrap items-center gap-2"><span className="badge">{adv.label}</span><span className="text-[var(--fg-dim)]">{adv.device_name || 'No GPU detected'}</span></div>
        {adv.strategy && <div className="mt-1 text-[var(--fg-dim)]">Suggested: <b className="text-white">{providers.find((p) => p.value === adv.provider)?.label || adv.provider}</b> · {adv.strategy}</div>}
        {adv.provider && provider !== adv.provider && <button type="button" className="btn btn-ghost btn-sm mt-1" disabled={busy} onClick={() => setProvider(adv.provider)}>Use the suggested provider</button>}
      </div>
      <div className="mt-2 grid grid-cols-2 gap-2">
        <label className="text-[11.5px] text-[var(--fg-dim)]">Model
          <select className="select mt-1" value={model} disabled={busy} onChange={(e) => setModel(e.target.value)} data-testid="recog-model">
            {models.map((m) => <option key={m.key} value={m.key}>{m.display_name}{m.status ? (m.status === 'ready' ? '' : ` (${m.status})`) : ''}</option>)}
          </select>
        </label>
        <label className="text-[11.5px] text-[var(--fg-dim)]">Acceleration
          <select className="select mt-1" value={provider} disabled={busy} onChange={(e) => setProvider(e.target.value)} data-testid="recog-provider">
            {providers.map((p) => <option key={p.value} value={p.value}>{p.available ? p.label : `${p.label} (unavailable)`}</option>)}
          </select>
        </label>
      </div>
      {spec?.description && <div className="mt-1 text-[11.5px] text-[var(--fg-faint)]">{spec.description}{spec.dim ? ` · ${spec.dim}-d` : ''}</div>}
      {modelUnavailable && spec?.status_reason && <div className="mt-1 text-[11.5px] text-[var(--warn)]">{spec.status_reason}</div>}
      {chosen && !chosen.available && <div className="mt-1 text-[11.5px] text-[var(--warn)]">{chosen.reason || 'Unavailable on this machine'}: the engine would fall back.</div>}
      <div className="mt-2 flex items-center gap-2">
        <button type="button" className="btn btn-primary btn-sm" disabled={busy || !dirty || modelUnavailable} onClick={apply} data-testid="recog-apply">{busy ? <Loader2 size={13} className="animate-spin" /> : <Fingerprint size={13} />} {busy ? 'Loading / building engine…' : 'Apply'}</button>
        <span className="text-[11.5px] text-[var(--fg-faint)]">{active ? `Loaded: ${active.model || active.model_name} on ${(active.active_providers?.[0] || 'CPU').replace('ExecutionProvider', '')}${active.degraded ? ' (CPU fallback)' : ''}` : 'Nothing loaded yet'}</span>
      </div>
    </Panel>
  );
}

// ── TensorRT engine cache ───────────────────────────────────────────────────────────────────────
const TRT_STATUS = {
  ready: ['Engines built', 'var(--ok)'], not_built: ['Not built yet: the next render builds them (2-18 min cold)', 'var(--warn)'],
  not_loaded: ['TensorRT selected, no session loaded yet', 'var(--fg-dim)'], not_tensorrt: ['Not running on TensorRT', 'var(--fg-faint)'],
};
const KIND_TONE = { active: 'var(--ok)', stale: 'var(--warn)', unknown: 'var(--fg-faint)', other: 'var(--fg-faint)' };

export function TrtCachePanel() {
  const [d, setD] = useState(null);
  const [busy, setBusy] = useState('');
  const load = useCallback(async () => { try { setD(await getJSON('/api/trt_cache', { timeout: 20000 })); } catch (e) { notify(`TensorRT cache: ${e.message}`, 'error'); } }, []);
  useEffect(() => { load(); }, [load]);
  const now = useRef(d);
  now.current = d;
  const ask = (scope) => askFirst({
    title: scope === 'all' ? 'Clear ALL TensorRT engines?' : `Clear ${d?.stale_mb ?? 0} MB of stale engines?`,
    facts: scope === 'all'
      ? [`${d.total_mb} MB on disk`, 'Every engine is rebuilt on the next render: 2-18 minutes before the first frame, per model set.']
      : ['Built for settings or versions this app no longer uses. The active namespace is kept.'],
    verb: 'Clear',
    digest: () => JSON.stringify([now.current?.active_namespace, now.current?.total_mb, now.current?.stale_mb]),
    blocked: () => (useRun.getState().progress.processing ? 'A render is running and uses these engines.' : null),
    run: () => clear(scope),
  });
  const clear = async (scope) => {
    setBusy(scope);
    try {
      const r = await postJSON('/api/trt_cache/clear', { scope }, { timeout: 0 });
      notify(`Freed ${r.freed_mb} MB${r.failed?.length ? `, ${r.failed.length} in use (retry after a restart)` : ''}`);
      if (r.after) setD(r.after); else load();
    } finally { setBusy(''); }
  };
  if (!d) return <Panel title="TensorRT engines" data-testid="trt-cache"><div className="bar indeterminate"><i /></div></Panel>;
  const [label, tone] = TRT_STATUS[d.status] || [d.status, 'var(--fg-dim)'];
  return (
    <Panel title="TensorRT engines" accent={`${d.total_mb} MB`} data-testid="trt-cache"
      actions={<button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Refresh" onClick={load} disabled={!!busy}><RefreshCw size={13} /></button>}>
      <div className="flex flex-wrap items-center gap-2 text-[12px]"><Cpu size={13} style={{ color: tone }} /><span style={{ color: tone }} data-testid="trt-status">{label}</span>{d.active_engines > 0 && <span className="text-[var(--fg-faint)]">· {d.active_engines} active engine(s)</span>}</div>
      <div className="mt-2 max-h-48 overflow-y-auto" role="region" aria-label="Engine files" tabIndex={0}>
        <table className="w-full text-left font-mono text-[11px]">
          <tbody>
            {(d.namespaces || []).filter((r) => r.size_mb > 0).map((r) => (
              <tr key={r.name} className="border-t border-[var(--rule)]" data-testid="trt-ns">
                <td className="py-1 pr-2" style={{ color: KIND_TONE[r.kind] }}>{r.kind}</td>
                <td className="max-w-[16rem] truncate pr-2 text-[var(--fg-dim)]" title={r.name}>{r.name}</td>
                <td className="pr-2 text-right text-[var(--fg-dim)]">{r.engines}</td>
                <td className="text-right text-[var(--fg-dim)]">{r.size_mb} MB</td>
              </tr>
            ))}
            {d.loose_mb > 0 && <tr className="border-t border-[var(--rule)]"><td className="py-1 text-[var(--fg-faint)]">other</td><td className="text-[var(--fg-faint)]" colSpan={2}>loose files ({d.loose_engines})</td><td className="text-right text-[var(--fg-dim)]">{d.loose_mb} MB</td></tr>}
          </tbody>
        </table>
      </div>
      <div className="mt-2 flex flex-wrap gap-2">
        <button type="button" className="btn btn-sm" disabled={!!busy || !d.active_namespace || !(d.stale_mb > 0)} onClick={() => ask('stale')} data-testid="trt-clear-stale">
          {busy === 'stale' ? <Loader2 size={12} className="animate-spin" /> : <Trash2 size={12} />} Clear stale TRT engines ({d.stale_mb} MB)
        </button>
        <button type="button" className="btn btn-danger btn-sm" disabled={!!busy} onClick={() => ask('all')} data-testid="trt-clear-all">
          {busy === 'all' ? <Loader2 size={12} className="animate-spin" /> : <Trash2 size={12} />} Clear all
        </button>
      </div>
      <div className="mt-1 text-[11px] text-[var(--fg-faint)]">There is no separate rebuild step: engines rebuild on the next preview or render that uses TensorRT.</div>
      {!d.active_namespace && d.status !== 'not_tensorrt' && <div className="mt-1 text-[11px] text-[var(--fg-faint)]">"Clear stale" unlocks after a TensorRT preview or render, once the engine knows which namespace is live.</div>}
    </Panel>
  );
}

export default function TuningPanels() {
  return (
    <div className="grid gap-3 min-[1280px]:grid-cols-2" data-testid="tuning">
      <BenchmarkPanel />
      <AutotunePanel />
      {/* Each of these has one home: recognition and the TensorRT cache in Models, live telemetry in System. */}
      <p className="text-[12px] text-[var(--fg-dim)] min-[1280px]:col-span-2">
        Recognition and the TensorRT engine cache are in <a href="#/models" className="underline">Models</a>. Live telemetry is in <a href="#/settings?tab=system" className="underline">System</a>.
      </p>
    </div>
  );
}

