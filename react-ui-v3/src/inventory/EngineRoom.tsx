// How the models run: the provider, the identity backbone, and the TensorRT engines built for this GPU.
import { useState } from 'react';
import { RefreshCw, Trash2 } from 'lucide-react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { askFirst } from '@state/ask';
import { notify } from '@state/notices';
import { keys, useMeta, useRecognitionCurrent, useRecognitionModels, useTrtCache, writes } from '@state/queries';
import { messageOf, type EngineMeta, type TrtCache } from '../engine';
import { bytes } from '../engine/models/format';
import { RIGHTS_TEXT } from '../engine/models/modelCapability';
import { useRun } from '../engine/run';
import { useStudio } from '../engine/studio';
import { Facts } from '../screens/desk';
import { Button, ErrorState, IconButton, Section, Segmented, Select, Skeleton, Tally, type TallyState } from '../ui';
import { useApply } from './useApply';

const yes = (v: unknown) => (v == null ? null : v ? 'yes' : 'no');

export function EngineRoom() {
  return (
    <div className="engine-room">
      <div><Provider /><Recognition /></div>
      <div><TrtEngines /></div>
    </div>
  );
}

function Provider() {
  const { data: meta, error, refetch, isFetching } = useMeta();
  const settings = useStudio((s) => s.settings);
  const { saving, apply } = useApply();
  if (error && !meta) return <ErrorState title="The provider is unknown" error={error} retrying={isFetching} onRetry={() => { void refetch(); }} />;
  if (!meta || !settings) return <div className="p-3"><Skeleton lines={5} label="Reading the provider" /></div>;
  const status = meta.provider_status ?? {};
  const fact = <K extends keyof EngineMeta>(key: K): EngineMeta[K] | undefined => meta[key] ?? (status[key as string] as EngineMeta[K] | undefined);
  const active = meta.active_provider ?? status.active;
  const reason = meta.degradation_reason ?? status.degradation_reason;
  const stage = meta.degradation_stage ?? status.degradation_stage;
  const small = fact('is_sub_7gb_gpu');
  const standing = (p: string) => (active === p ? 'running now' : !meta.available_providers ? '' : meta.available_providers.includes(p) ? 'available' : 'not available on this PC');
  return (
    <Section title="Provider" collapsible={false} aside={<Tally state={reason ? 'caution' : active ? 'ready' : 'idle'}>{active ? `Running on ${active}` : 'Not known'}</Tally>}>
      <div className="grid gap-3">
        <Segmented label="Run the models on" layout="stack" value={String(settings.provider ?? '')} disabled={saving} hint="Read when the app starts: restart it after a change."
          options={(meta.providers ?? []).map((p) => ({ value: p, label: p === 'tensorrt' ? 'TensorRT' : p.toUpperCase() }))} onChange={(p) => { void apply({ provider: p }, `Saved ${p}. Restart the app to use it.`); }} />
        {!!meta.trt_precisions?.length && <Segmented label="TensorRT precision" layout="stack" value={String(settings.trt_precision ?? '')} disabled={saving} hint="Mixed runs FP16 for speed and keeps sensitive models on FP32." options={meta.trt_precisions.map((p) => ({ value: p, label: p === 'mixed' ? 'Mixed (FP16 + FP32)' : p.toUpperCase() }))} onChange={(p) => { void apply({ trt_precision: p }, `Saved ${p}. Restart the app to use it.`); }} />}
        {reason && <p className="warned" role="status">Not running as asked: {reason}{stage ? ` (${stage})` : ''}</p>}
        <Facts rows={[
          ...(meta.providers ?? []).map((p) => [p === 'tensorrt' ? 'TensorRT' : p.toUpperCase(), standing(p)] as const),
          ['Asked for', meta.requested_provider ?? status.requested], ['Allowed on this GPU', meta.admitted_provider ?? status.admitted],
          ['TensorRT installed', yes(fact('tensorrt_available'))], ['TensorRT allowed', yes(fact('tensorrt_allowed'))], ['TensorRT session works', yes(fact('tensorrt_session_usable'))],
          ['GPU under 7 GB', small == null ? null : `${yes(small)}${small ? `, small-GPU override ${fact('allow_small_gpu_trt') ? 'on' : 'off'}` : ''}`],
        ]} />
      </div>
    </Section>
  );
}

const text = (v: unknown) => (v == null || v === '' ? null : String(v));
function Recognition() {
  const models = useRecognitionModels();
  const { data: now, error, refetch, isFetching } = useRecognitionCurrent();
  const set = useMutation(writes.setRecognition);
  const [draft, setDraft] = useState<{ model?: string; provider?: string }>({});
  if ((error || models.error) && !now) return <ErrorState title="The identity backbone is unknown" error={error ?? models.error} retrying={isFetching} onRetry={() => { void refetch(); void models.refetch(); }} />;
  if (!now || !models.data) return <div className="p-3"><Skeleton lines={5} label="Reading the identity backbone" /></div>;
  const model = draft.model ?? now.selection.model;
  const provider = draft.provider ?? now.selection.provider;
  const spec = models.data.find((m) => m.key === model);
  const chosen = now.providers.find((p) => p.value === provider);
  const { advice, active } = now;
  const advised = now.providers.find((p) => p.value === advice.provider);
  const same = model === now.selection.model && provider === now.selection.provider;
  const why = !spec ? 'The engine does not list this model' : !spec.status ? 'The engine did not report this model’s readiness' : spec.status !== 'ready' ? spec.status_reason || `This model is ${spec.status}` : same ? 'These are already the ones in use' : null;
  const running = active && (Array.isArray(active.active_providers) ? active.active_providers : [])[0];
  const apply = async () => {
    try { const r = await set.mutateAsync({ model_name: model, provider }); setDraft({}); notify(r.message || 'Identity backbone changed', r.degraded ? 'warn' : 'success'); } catch (e) { notify(messageOf(e), 'error'); }
  };
  return (
    <Section title="Identity backbone" collapsible={false}>
      <div className="grid gap-3">
        <p className="note">Used by the Face Bank and the tracking helpers. Who is who during a render is the Render recognizer in the inventory.</p>
        <Select label="Model" layout="stack" value={model} disabled={set.isPending} options={models.data.map((m) => ({ value: m.key, label: !m.status ? `${m.display_name} (status not reported)` : m.status === 'ready' ? m.display_name : `${m.display_name} (${m.status})` }))} onChange={(v) => setDraft({ ...draft, model: v })} />
        <Select label="Runs on" layout="stack" value={provider} disabled={set.isPending} options={now.providers.map((p) => ({ value: p.value, label: p.available ? p.label : `${p.label} (not available)` }))} onChange={(v) => setDraft({ ...draft, provider: v })}
          hint={chosen && !chosen.available ? `${chosen.reason || 'Not available on this PC'}. The engine would use the CPU instead.` : undefined} />
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="key" busy={set.isPending} disabled={!!why} why={why} onClick={() => { void apply(); }}>{set.isPending ? 'Loading the backbone' : 'Apply'}</Button>
          {advised && provider !== advised.value && <Button variant="quiet" disabled={set.isPending} onClick={() => setDraft({ ...draft, provider: advised.value })}>Use {advised.label}, as advised</Button>}
        </div>
        {set.isPending && <p className="note" role="status">The first TensorRT build of a backbone can take several minutes.</p>}
        <Facts rows={[
          ['Loaded', active ? `${text(active.model) ?? text(active.model_name) ?? 'unnamed'}${running ? ` on ${String(running).replace('ExecutionProvider', '')}` : ''}${active.degraded ? ', fell back to the CPU' : ''}` : 'nothing yet'],
          ['About it', spec?.description], ['Embedding', spec?.dim ? `${spec.dim} numbers` : null], ['Input', spec?.input], ['Color space', spec?.color_space], ['Rights', spec && (spec.rights_profile ? RIGHTS_TEXT[spec.rights_profile] ?? spec.rights_profile : 'Not reported by the engine')],
          ['Size', spec && bytes(spec.installed_size_bytes ?? spec.expected_size_bytes)], ['This PC', [text(advice.device_name) ?? 'no GPU found', text(advice.label)].filter(Boolean).join(', ')], ['Advice', text(advice.strategy)],
        ]} />
      </div>
    </Section>
  );
}

const STATUS: Record<TrtCache['status'], [TallyState, string]> = {
  ready: ['ready', 'Built'], not_built: ['caution', 'Not built yet'], not_loaded: ['idle', 'Nothing loaded yet'], not_tensorrt: ['idle', 'Not running on TensorRT'],
};
const mb = (n: number) => bytes(n * 1024 * 1024);
function TrtEngines() {
  const client = useQueryClient();
  const { data: d, error, refetch, isFetching } = useTrtCache();
  const clear = useMutation(writes.clearTrtCache);
  const now = () => client.getQueryData<TrtCache>(keys.trtCache);
  if (error && !d) return <ErrorState title="The TensorRT cache could not be read" error={error} retrying={isFetching} onRetry={() => { void refetch(); }} />;
  if (!d) return <div className="p-3"><Skeleton lines={5} label="Reading the TensorRT cache" /></div>;
  const [light, word] = STATUS[d.status] ?? ['idle', d.status];
  const ask = (scope: 'stale' | 'all') => askFirst({
    title: scope === 'all' ? 'Clear every TensorRT engine?' : `Clear ${mb(d.stale_mb)} of old TensorRT engines?`, verb: 'Clear',
    facts: scope === 'all' ? [`${mb(d.total_mb)} on disk`, 'Every engine is built again at the next render: 2 to 18 minutes before the first frame, for each set of models.']
      : ['They were built for settings or versions this app no longer uses.', 'The ones in use are kept.'],
    digest: () => { const c = now(); return JSON.stringify([c?.active_namespace, c?.total_mb, c?.stale_mb]); },
    blocked: () => (useRun.getState().progress.processing ? 'A render is running and uses these engines.' : null),
    run: async () => {
      const r = await clear.mutateAsync(scope);
      notify(`Freed ${mb(r.freed_mb)}${r.failed.length ? `, ${r.failed.length} still in use: try again after a restart` : ''}`, r.failed.length ? 'warn' : 'success');
    },
  });
  const rows = d.namespaces.filter((n) => n.size_mb > 0);
  const noStale = !d.active_namespace ? 'Render once with TensorRT first, so the engine knows which ones are in use' : d.stale_mb > 0 ? null : 'There are no old engines';
  return (
    <Section title="TensorRT engines" collapsible={false} aside={<><Tally state={light}>{word}</Tally><IconButton icon={RefreshCw} size="sm" label="Read the TensorRT cache again" busy={isFetching} onClick={() => { void refetch(); }} /></>}>
      <div className="grid gap-3">
        <p className="note">An engine is a model compiled for this GPU. {d.status === 'not_built' ? 'The next render builds them, which takes 2 to 18 minutes.' : 'Missing ones are built by the next preview or render that needs them.'}</p>
        {(rows.length > 0 || d.loose_mb > 0) && (
          <div className="overflow-x-auto">
            <table className="ledger">
              <thead><tr><th>Built for</th><th>Use</th><th data-num>Engines</th><th data-num>Size</th></tr></thead>
              <tbody>
                {rows.map((n) => (
                  <tr key={n.name}>
                    <td><span className="figures break-all select-text">{n.name}</span>{n.modified && <span className="note block">{n.modified}</span>}</td>
                    <td className="whitespace-nowrap">{n.kind === 'active' ? <Tally state="ready">In use</Tally> : n.kind === 'stale' ? <Tally state="caution">Old</Tally> : <Tally state="idle">{n.kind === 'unknown' ? 'Not known' : 'Other'}</Tally>}</td>
                    <td data-num className="figures">{n.engines}</td><td data-num className="figures whitespace-nowrap">{mb(n.size_mb)}</td>
                  </tr>
                ))}
                {d.loose_mb > 0 && <tr><td>Loose files</td><td><Tally state="idle">Other</Tally></td><td data-num className="figures">{d.loose_engines}</td><td data-num className="figures whitespace-nowrap">{mb(d.loose_mb)}</td></tr>}
              </tbody>
              <tfoot><tr><td colSpan={3}>Total</td><td data-num className="figures whitespace-nowrap">{mb(d.total_mb)}</td></tr></tfoot>
            </table>
          </div>
        )}
        <div className="flex flex-wrap gap-2">
          <Button icon={Trash2} disabled={!!noStale || clear.isPending} why={noStale} onClick={() => ask('stale')}>Clear old engines</Button>
          <Button variant="danger" icon={Trash2} disabled={!(d.total_mb > 0) || clear.isPending} why={d.total_mb > 0 ? null : 'The cache is empty'} onClick={() => ask('all')}>Clear all</Button>
        </div>
      </div>
    </Section>
  );
}
