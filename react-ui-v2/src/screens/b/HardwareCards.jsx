import React, { useCallback, useEffect, useState } from 'react';
import { Cpu, ShieldCheck, RefreshCw, Loader2, CircleCheck, TriangleAlert, CircleX, CircleHelp, Copy } from 'lucide-react';
import { getJSON } from '@engine/api';
import { useStudio } from '../../engine/studio';
import { Panel } from '../../fx/effects';
import { useSysTele, useSystemTelemetry } from './telemetry';
import { useHardware, deviceLabel } from './hardware';
import { copyText } from './clipboard';
import { notify } from '../../ui/controls';

const Row = ({ k, v, tone }) => (
  <div className="flex items-baseline justify-between gap-3 border-b border-[var(--rule)] py-1.5 last:border-0">
    <span className="text-[12px] text-[var(--fg-dim)]">{k}</span>
    <span className="selectable min-w-0 truncate text-right font-mono text-[11.5px]" style={{ color: tone || '#fff' }} title={String(v ?? '')}>{v ?? '—'}</span>
  </div>
);

const POOLS = [
  ['trt', 'perf_trt_pool', 'Swapper (TensorRT)'],
  ['detmask', 'perf_detmask_pool', 'Detect / mask'],
  ['detector', 'perf_detector_pool', 'Detector'],
  ['expr', 'perf_expr_pool', 'Expression'],
];

/** The detected device, and which hardware-derived settings this install is following. */
export function ProfilePanel() {
  const { hw, error, loading } = useHardware();
  const { last } = useSystemTelemetry();
  const settings = useStudio((s) => s.settings);
  const meta = useStudio((s) => s.meta);
  const pools = last?.pools;
  const tier = hw?.vram_tier;
  const sig = settings?.hardware_signature;
  return (
    <Panel title="Hardware profile" accent={tier ? `${tier} VRAM tier` : undefined} data-testid="hw-profile">
      {error && <div className="text-[12.5px] text-[var(--danger)]" role="alert">{error}</div>}
      {loading && !error && <div className="bar indeterminate"><i /></div>}
      {hw && hw.available === false && <p className="text-[12.5px] text-[var(--warn)]">{hw.message || 'No GPU was detected; the engine runs on CPU.'}</p>}
      {hw && (
        <>
          <div className="flex items-center gap-2 pb-1 text-[var(--accent-2)]"><Cpu size={15} /><span className="text-[13px] font-semibold text-white">{deviceLabel(hw) || 'No GPU detected'}</span>{tier && <span className="badge badge-accent ml-auto">{tier}</span>}</div>
          <Row k="Architecture" v={[hw.architecture, hw.compute_capability && `sm ${hw.compute_capability}`].filter(Boolean).join(' · ') || null} />
          <Row k="Provider (requested → running)" v={settings?.provider ? `${settings.provider} → ${meta?.active_provider || '—'}` : null} />
          <Row k="Settings follow" v={sig ? String(sig) : 'no signature saved yet'} />
          <Row k="Thread count" v={settings?.max_threads != null ? `${settings.max_threads} · ${settings.auto_thread_selection ? 'chosen for this machine' : 'set by you'}` : null} />
          {pools && (
            <div className="mt-2" data-testid="hw-pools">
              <div className="mb-0.5 font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--fg-faint)]">Session pools · saved → running{Number.isFinite(pools.vram_gb) ? ` · ${pools.vram_gb} GB VRAM seen` : ''}</div>
              {POOLS.filter(([k]) => pools[k] != null).map(([k, key, label]) => {
                const saved = settings?.[key];
                const pending = saved != null && String(saved) !== 'auto' && Number(saved) !== Number(pools[k]);
                return <Row key={k} k={label} v={`${saved ?? 'auto'} → ${pools[k]}${pending ? '  (restart pending)' : ''}`} tone={pending ? 'var(--warn)' : undefined} />;
              })}
              <p className="mt-1 text-[11px] text-[var(--fg-faint)]">Pool sizes are built into the sessions at start-up; “auto” is derived from the VRAM above.</p>
            </div>
          )}
        </>
      )}
    </Panel>
  );
}

const ICON = { ok: CircleCheck, warn: TriangleAlert, bad: CircleX, unknown: CircleHelp };
const TONE = { ok: 'var(--ok)', warn: 'var(--warn)', bad: 'var(--danger)', unknown: 'var(--fg-faint)' };

/** Each check is derived from a value the engine reported; a value it did not report reads "unknown". */
export function buildChecks({ hw, tele, meta, runtime }) {
  const checks = [];
  const add = (id, label, status, detail) => checks.push({ id, label, status, detail });
  const hwKnown = hw && hw.available !== false;
  add('gpu', 'GPU detected', hw ? (hwKnown ? 'ok' : 'warn') : 'unknown', hw ? (hwKnown ? deviceLabel(hw) : (hw.message || 'No GPU: the engine runs on CPU')) : 'hardware probe has not answered');
  if (hw && hw.cuda_available !== undefined) add('cuda', 'CUDA runtime', hw.cuda_available ? 'ok' : 'warn', hw.cuda_available ? `CUDA ${hw.cuda_version || ''} · driver ${hw.driver_version || '?'}` : 'CUDA is not available to the engine');
  if (hw && (hw.tensorrt_available !== undefined || hw.tensorrt_version)) add('trt', 'TensorRT', hw.tensorrt_available || hw.tensorrt_version ? 'ok' : 'warn', hw.tensorrt_available || hw.tensorrt_version ? `TensorRT ${hw.tensorrt_version || ''}` : 'not available: the engine uses CUDA or CPU providers');
  for (const [name, c] of Object.entries(hw?.device_profile?.checks || {})) {
    const label = name.replace('ExecutionProvider', '');
    add(`proof-${label}`, `${label} test on this device`, c.ok ? 'ok' : 'warn', c.ok
      ? `ran ${c.ops_on_provider} of ${c.ops_total} operations and matched the CPU${c.remembered ? ' · saved result for this GPU and driver' : ' · checked at this start'}`
      : c.reason);
  }
  if (meta?.requested_provider || meta?.active_provider || meta?.provider_status) {
    const status = meta.provider_status;
    const requested = meta.requested_provider || status?.requested;
    const active = meta.active_provider || status?.active;
    const reason = meta.degradation_reason || status?.degradation_reason;
    const degraded = status?.degraded ?? (!!reason || (!!requested && requested !== 'auto' && !!active && requested.toLowerCase() !== active.toLowerCase()));
    add('provider', 'Execution provider', degraded ? 'warn' : active ? 'ok' : 'unknown',
      [requested && `${requested} requested`, active ? `${active} running` : 'running provider unknown', reason].filter(Boolean).join(' · '));
  }
  if (hw && (hw.nvdec_available !== undefined || hw.nvenc_available !== undefined)) add('video', 'Hardware video (NVDEC / NVENC)', hw.nvdec_available && hw.nvenc_available ? 'ok' : 'warn', `decode ${hw.nvdec_available ? 'yes' : 'no'} · encode ${hw.nvenc_available ? 'yes' : 'no'}`);
  if (tele) {
    if (Number(tele.vram_total) > 0) {
      const f = tele.vram_used / tele.vram_total;
      add('vram', 'VRAM headroom', f > 0.92 ? 'bad' : f > 0.8 ? 'warn' : 'ok', `${tele.vram_used} of ${tele.vram_total} GB used`);
    }
    if (Number(tele.ram_total) > 0) {
      const free = Number(tele.ram_available);
      add('ram', 'System RAM', free < 2 ? 'bad' : free < 4 ? 'warn' : 'ok', `${free} GB available of ${tele.ram_total} GB`);
    }
    if (Number(tele.swap_total) > 0) add('swap', 'Swap / page file', tele.swap_percent > 70 ? 'warn' : 'ok', `${tele.swap_percent}% of ${tele.swap_total} GB used`);
    if (Number(tele.disk_total) > 0) add('disk', 'Free space on the output drive', tele.disk_free < 10 ? 'bad' : tele.disk_free < 30 ? 'warn' : 'ok', `${tele.disk_free} GB free of ${tele.disk_total} GB`);
    const fb = tele.fallbacks?.total;
    const sites = Array.isArray(tele.fallbacks?.sites) ? tele.fallbacks.sites : [];
    const worst = sites.slice(0, 5).map((s) => `${s.site} ×${s.count}`).join(' · ');
    if (Number.isFinite(fb)) add('fallbacks', 'Internal fallbacks taken', fb > 0 ? 'warn' : 'ok', fb > 0 ? `${fb} this session: a stage failed and the engine continued without it${worst ? ` — ${worst}` : ''}` : 'none this session');
  }
  const errs = runtime?.sections?.ERRORS?.values?.count;
  const warns = runtime?.sections?.WARNINGS?.values?.count;
  if (Number.isFinite(errs) || Number.isFinite(warns)) add('runtime', 'Last run log', errs > 0 ? 'bad' : warns > 0 ? 'warn' : 'ok', `${errs || 0} error(s), ${warns || 0} warning(s)`);
  return checks;
}

const shownValue = (v) => (v === null || v === undefined ? '—' : typeof v === 'object' ? JSON.stringify(v) : String(v));

/** The engine's own runtime report (GET /api/runtime/state): every section, every value as sent. */
export function RuntimeReportPanel() {
  const [report, setReport] = useState(null);
  const [error, setError] = useState('');
  const load = useCallback(async () => {
    try { setReport(await getJSON('/api/runtime/state', { timeout: 15000 })); setError(''); }
    catch (e) { setError(e.message); }
  }, []);
  useEffect(() => { load(); }, [load]);
  const sections = Object.entries(report?.sections || {});
  const budget = report?.sections?.HARDWARE?.values?.vram_budget;
  const copy = async () => {
    notify((await copyText(JSON.stringify(report, null, 2))) ? 'Runtime report copied' : 'Could not copy the report', 'info');
  };
  return (
    <Panel title="Runtime report" accent={sections.length ? `${sections.length} sections` : undefined} data-testid="runtime-report"
      actions={<>
        <button type="button" className="btn btn-ghost btn-sm" onClick={copy} disabled={!report}><Copy size={13} /> Copy JSON</button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Refresh the runtime report" onClick={load}><RefreshCw size={13} /></button>
      </>}>
      {error && <div className="text-[12.5px] text-[var(--danger)]" role="alert">{error}</div>}
      {!report && !error && <div className="bar indeterminate"><i /></div>}
      {budget && (
        <div className="mb-2 font-mono text-[11.5px]" data-testid="vram-budget" style={{ color: Number(budget.headroom_gb) < 1 ? 'var(--warn)' : 'var(--fg-dim)' }}>
          VRAM budget {shownValue(budget.budget_gb)} GB · used {shownValue(budget.used_gb)} · headroom {shownValue(budget.headroom_gb)} · last render peak {shownValue(budget.last_render_peak_gb)}
        </div>
      )}
      <div className="grid gap-1.5 min-[1500px]:grid-cols-2">
        {sections.map(([name, s]) => (
          <details key={name} className="rounded-lg border border-[var(--rule)] bg-black/30 px-2 py-1" data-testid={`report-${name}`} open={name === 'PRECISION' || name === 'PROVIDER'}>
            <summary className="cursor-pointer text-[12px] text-white">{name} <span className="font-mono text-[10.5px] text-[var(--fg-faint)]">{s.status}</span></summary>
            <dl className="mt-1 max-h-56 overflow-y-auto font-mono text-[11px]">
              {Object.entries(s.values || {}).map(([k, v]) => (
                <div key={k} className="border-t border-[var(--rule)] py-1">
                  <dt className="text-[var(--fg-faint)]">{k}</dt>
                  <dd className="selectable whitespace-pre-wrap break-words text-[var(--fg)]">{v && typeof v === 'object' ? JSON.stringify(v, null, 1) : shownValue(v)}</dd>
                </div>
              ))}
            </dl>
          </details>
        ))}
      </div>
    </Panel>
  );
}

export function HealthPanel() {
  const { hw } = useHardware();
  const meta = useStudio((s) => s.meta);
  const tele = useSysTele((s) => s.last);
  const online = useSysTele((s) => s.online);
  useSystemTelemetry();
  const [runtime, setRuntime] = useState(null);
  const [busy, setBusy] = useState(false);
  const load = useCallback(async () => {
    setBusy(true);
    try { setRuntime(await getJSON('/api/runtime/state', { timeout: 15000 })); } catch { setRuntime(null); } finally { setBusy(false); }
  }, []);
  useEffect(() => { load(); }, [load]);
  const checks = buildChecks({ hw, tele: online === false ? null : tele, meta, runtime });
  const bad = checks.filter((c) => c.status === 'bad').length;
  const warn = checks.filter((c) => c.status === 'warn').length;
  const complete = online === true && checks.length > 0 && checks.every((c) => c.status === 'ok');
  return (
    <Panel title="Environment health" accent={bad ? `${bad} failing` : warn ? `${warn} to review` : complete ? 'all clear' : undefined} data-testid="env-health"
      actions={<button type="button" className="btn btn-ghost btn-sm" onClick={load} disabled={busy} aria-label="Re-check the environment">{busy ? <Loader2 size={13} className="animate-spin" /> : <RefreshCw size={13} />} Re-check</button>}>
      {online === false && <div className="mb-2 text-[12px] text-[var(--danger)]" role="alert">The engine did not answer, so live checks are unknown.</div>}
      {!checks.length && <div className="bar indeterminate"><i /></div>}
      <ul className="space-y-1">
        {checks.map((c) => {
          const Ico = ICON[c.status];
          return (
            <li key={c.id} className="flex items-start gap-2 rounded-lg px-1 py-1" data-status={c.status}>
              <Ico size={14} className="mt-0.5 shrink-0" style={{ color: TONE[c.status] }} aria-hidden="true" />
              <span className="min-w-0 flex-1"><span className="text-[12.5px] text-white">{c.label}</span><span className="sr-only"> {c.status === 'ok' ? 'passed' : c.status === 'unknown' ? 'unknown' : c.status === 'warn' ? 'needs review' : 'failed'}</span>
                <span className="block break-words font-mono text-[11px] text-[var(--fg-faint)]">{c.detail}</span></span>
            </li>
          );
        })}
      </ul>
      {complete && <div className="mt-2 flex items-center gap-1.5 text-[11.5px] text-[var(--ok)]"><ShieldCheck size={13} /> Every check the engine can measure passed.</div>}
    </Panel>
  );
}
