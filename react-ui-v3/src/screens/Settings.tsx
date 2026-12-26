// Engine settings come from the generated schema. Machine actions use the typed query ports; visual preferences stay local.
import { useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useStore } from 'zustand';
import schema from '@schema';
import { askFirst } from '@state/ask';
import { notify } from '@state/notices';
import { machineWrites, refreshHardware, refreshUpdateCheck, tuningWrites, useAutotune, useBenchmarkProgress, useBenchmarkPrompt, useBenchmarkResult, useHardware, useSettingsDefaults, useStorageReview, useTerms, useUpdateCheck, useMeta, useRuntimeReport } from '@state/queries';
import type { EngineMeta } from '../engine';
import { messageOf } from '../engine';
import { useStudio } from '../engine/studio';
import { copyText } from '../engine/models/outputActions';
import { differsFromDefault, exportDoc, matches, parseImport, type SettingItem } from '../engine/models/settingsModel';
import { motionStore, setMotionTier, type MotionTier } from '../motion3d/motionGovernor';
import { setChassis, useShell, type Chassis } from '../shell/shellStore';
import { useCommands, useShortcuts, type Command, type ShortcutGroup } from '../shell/commands';
import { go, useRoute } from '../shell/router';
import { Button, Empty, ErrorState, Meter, SearchBox, Segmented, Select, Skeleton, Switch, TextInput, NumberInput, Section, Tabs, Tally } from '../ui';
import { Facts } from './desk';
import './settings.css';

interface SchemaField {
  type: string; default?: unknown; minimum?: number; maximum?: number; step?: number;
  ui?: { label?: string; section?: string } | null; env?: { var?: string; kind?: string } | null;
  enum?: unknown[]; choices?: unknown[]; options?: unknown[];
}
const fields = schema.settings as unknown as Record<string, SchemaField>;
const SETTING_ITEMS: SettingItem[] = (schema.ui_order as string[]).flatMap((key) => {
  const field = fields[key];
  return field?.ui?.label && field.ui.section ? [{ key, type: field.type, label: field.ui.label, section: field.ui.section, env: field.env?.var }] : [];
});
const OPTION_FIELDS: Record<string, string> = {
  provider: 'providers', trt_precision: 'trt_precisions', selected_enhancer: 'enhancers', swap_model: 'swap_models', mask_engine: 'mask_engines',
  recognizer: 'recognizers', face_detection_mode: 'face_detection_modes', sam2_model_size: 'sam2_model_sizes', color_transfer_mode: 'color_transfer_modes',
  process_priority: 'priorities', upscale_after_swap: 'upscale',
};
const SECTION_OPTIONS = [...new Set(SETTING_ITEMS.map((i) => i.section))].map((value) => ({ value, label: value }));
const TABS = [
  { id: 'settings', label: 'Configuration' }, { id: 'machine', label: 'Machine' }, { id: 'storage', label: 'Storage' }, { id: 'appearance', label: 'Motion and appearance' },
] as const;
type Tab = (typeof TABS)[number]['id'];
const SHORTCUTS: ShortcutGroup[] = [{ title: 'Settings', items: [
  { keys: ['Ctrl', 'F'], label: 'Search engine settings' }, { keys: ['Alt', 'R'], label: 'Open reset and defaults' },
] }];
const pretty = (v: unknown) => (typeof v === 'string' ? v : JSON.stringify(v ?? ''));
const parseJson = (text: string): { ok: true; value: unknown } | { ok: false } => {
  try { return { ok: true, value: JSON.parse(text) as unknown }; } catch { return { ok: false }; }
};
const optionsFor = (item: SettingItem, meta: EngineMeta | undefined): string[] => {
  const spec = fields[item.key];
  const engine = (meta ?? {}) as unknown as Record<string, unknown>;
  const source = OPTION_FIELDS[item.key] ? engine[OPTION_FIELDS[item.key]!] : spec.enum ?? spec.choices ?? spec.options;
  const choices = Array.isArray(source) ? source.filter((v): v is string | number => typeof v === 'string' || typeof v === 'number').map(String) : [];
  if (!choices.length && (spec.env?.kind === 'tristate' || spec.env?.kind === 'tristate_on')) return ['auto', 'on', 'off'];
  return choices;
};

function Editor({ item, value, options, changed, reset, onChange }: { item: SettingItem; value: unknown; options: string[]; changed: boolean; reset: () => void; onChange: (value: unknown) => void }) {
  const spec = fields[item.key];
  const common = { changed, onReset: reset, hint: item.env ? `Engine setting · ${item.env}` : undefined };
  if (item.type === 'bool') return <Switch {...common} label={item.label} checked={value === true} onChange={onChange} />;
  if ((item.type === 'int' || item.type === 'float') && typeof value === 'number') return <NumberInput {...common} label={item.label} value={value} min={spec.minimum} max={spec.maximum} step={spec.step ?? (item.type === 'int' ? 1 : 0.01)} onCommit={onChange} />;
  if (options.length) return <Select {...common} label={item.label} value={String(value ?? '')} options={options.map((v) => ({ value: v, label: v }))} onChange={onChange} />;
  if (item.type === 'list' || item.type === 'dict') return <TextInput {...common} label={item.label} value={pretty(value)} figures onCommit={(text) => { const parsed = parseJson(text); if (parsed.ok) onChange(parsed.value); else notify(`Could not parse ${item.label}`, 'error'); }} />;
  return <TextInput {...common} label={item.label} value={String(value ?? '')} onCommit={onChange} figures={item.key.includes('path') || item.key.includes('template')} />;
}

function Configuration() {
  const studio = useStudioSettings();
  const defaultsQuery = useSettingsDefaults();
  const meta = useMeta().data;
  const [search, setSearch] = useState('');
  const [section, setSection] = useState('');
  const [changedOnly, setChangedOnly] = useState(false);
  const defaults = defaultsQuery.data ?? studio.defaults;
  const items = SETTING_ITEMS.filter((item) => (!section || item.section === section) && matches(item, search) && (!changedOnly || differsFromDefault(item, studio.settings?.[item.key], defaults)));
  const countChanged = SETTING_ITEMS.filter((item) => differsFromDefault(item, studio.settings?.[item.key], defaults)).length;
  const resetItem = (item: SettingItem) => askFirst({
    title: `Reset “${item.label}” to this machine’s default?`, facts: [`Current: ${pretty(studio.settings?.[item.key])}`, `Default: ${pretty(defaults?.[item.key])}`], verb: 'Reset',
    digest: () => JSON.stringify(studio.settings?.[item.key]), run: async () => { await studio.setSettings({ [item.key]: defaults?.[item.key] }, { confirm: true }); },
  });
  const resetAll = () => {
    if (!defaults) return;
    const patch = Object.fromEntries(SETTING_ITEMS.filter((item) => Object.hasOwn(defaults, item.key) && differsFromDefault(item, studio.settings?.[item.key], defaults)).map((item) => [item.key, defaults[item.key]]));
    if (!Object.keys(patch).length) { notify('All settings are already at this machine’s defaults', 'info'); return; }
    const labels = SETTING_ITEMS.filter((item) => item.key in patch).map((item) => item.label);
    askFirst({ title: `Reset ${labels.length} engine settings?`, facts: [labels.slice(0, 8).join(', '), `${labels.length} setting${labels.length === 1 ? '' : 's'} will be saved to this machine’s defaults.`], verb: 'Reset all',
      digest: () => JSON.stringify(SETTING_ITEMS.map((item) => [item.key, studio.settings?.[item.key]])),
      run: async () => { await studio.setSettings(patch, { confirm: true }); notify(`Reset ${labels.length} settings to default`); },
    });
  };
  useCommands([{ id: 'settings.reset', label: 'Reset engine settings to defaults', group: 'Settings', run: resetAll, disabled: defaults && countChanged ? undefined : 'No known setting differs from its defaults' }]);
  const exportSettings = () => {
    if (!studio.settings) return;
    const doc = exportDoc(SETTING_ITEMS, studio.settings, schema.schema_version);
    const href = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2)], { type: 'application/json' }));
    const link = document.createElement('a'); link.href = href; link.download = 'roop-ultimate-settings.json'; link.click(); URL.revokeObjectURL(href);
  };
  const importSettings = async (file: File) => {
    if (!studio.settings) return;
    const read = await file.text().then((text) => ({ text }), (error: unknown) => ({ error }));
    if ('error' in read) { notify(`Could not read ${file.name}: ${messageOf(read.error)}`, 'error'); return; }
    const plan = parseImport(read.text, SETTING_ITEMS, (key) => studio.settings?.[key], (item) => optionsFor(item, meta), schema.schema_version);
    if ('error' in plan) { notify(plan.error, 'error'); return; }
    if (!plan.changes.length) { notify(`${plan.unchanged} setting${plan.unchanged === 1 ? '' : 's'} already match; ${plan.rejected.length + plan.unknown.length} skipped`); return; }
    const changes = plan.changes;
    askFirst({ title: `Apply ${changes.length} settings from ${file.name}?`, facts: [changes.slice(0, 8).map(({ item }) => item.label).join(', '), `${plan.rejected.length + plan.unknown.length} unknown or invalid values will be skipped.`], verb: 'Apply settings',
      digest: () => JSON.stringify(changes.map(({ item }) => [item.key, studio.settings?.[item.key]])),
      run: async () => { await studio.setSettings(Object.fromEntries(changes.map(({ item, to }) => [item.key, to])), { confirm: true }); notify(`Applied ${changes.length} settings`); },
    });
  };
  if (!studio.settings) return <Empty title="Engine settings are not available">Start or reconnect the engine to read its schema values.</Empty>;
  return (
    <div className="settings-panel">
      <div className="settings-toolbar">
        <SearchBox label="Search settings" value={search} onChange={setSearch} />
        <Select label="Section" value={section} options={[{ value: '', label: 'All sections' }, ...SECTION_OPTIONS]} onChange={setSection} />
        <Button pressed={changedOnly} onClick={() => setChangedOnly((v) => !v)}>Changed · {countChanged}</Button>
        <span className="count">{items.length} shown</span>
        <span className="ml-auto flex flex-wrap gap-2"><Button onClick={exportSettings}>Export</Button><label className="push" data-variant="plain" data-size="md">Import<input className="sr-only" type="file" accept="application/json,.json" aria-label="Import settings file" onChange={(e) => { const file = e.target.files?.[0]; e.currentTarget.value = ''; if (file) void importSettings(file); }} /></label><Button variant="danger" disabled={!defaults || countChanged === 0} why="Nothing differs from the machine defaults" onClick={resetAll}>Reset defaults</Button></span>
      </div>
      {defaultsQuery.isError && <p className="settings-note" role="status">Machine defaults are unavailable; changed marks and reset are hidden until they can be read.</p>}
      {!items.length ? <Empty title="No settings match" /> : <div className="settings-values">
        {items.map((item) => {
          const value = studio.settings?.[item.key] ?? fields[item.key].default;
          const changed = differsFromDefault(item, studio.settings?.[item.key], defaults);
          return <Editor key={item.key} item={item} value={value} options={optionsFor(item, meta)} changed={changed} reset={() => { void resetItem(item); }} onChange={(next) => { void studio.setSettings({ [item.key]: next }); }} />;
        })}
      </div>}
    </div>
  );
}

function useStudioSettings() {
  const settings = useStudio((s) => s.settings);
  const defaults = useStudio((s) => s.settingsDefaults);
  const setSettings = useStudio((s) => s.setSettings);
  return { settings, defaults, setSettings };
}

function StoragePanel() {
  const [scanned, setScanned] = useState(false);
  const storage = useStorageReview(scanned);
  const remove = useMutation(machineWrites.deleteStorageItem);
  const items = storage.data?.items ?? [];
  const deleteItem = (item: (typeof items)[number]) => askFirst({
    title: `Delete ${item.relative_path}?`, facts: [item.reason, `${item.size_bytes.toLocaleString()} bytes · ${item.classification.replaceAll('_', ' ').toLowerCase()}`, item.referenced ? `Referenced ${item.reference_count} time${item.reference_count === 1 ? '' : 's'}` : 'No current reference'], verb: 'Delete permanently',
    digest: () => `${item.id}:${item.size_bytes}:${item.classification}:${item.referenced}`,
    blocked: () => item.classification === 'PROTECTED' ? 'The engine marks this item as protected' : storage.data?.active_work ? 'Storage cannot be changed during active work' : null,
    run: async () => { await remove.mutateAsync(item.id); },
  });
  useCommands([{ id: 'settings.scan-storage', label: 'Scan storage for review', group: 'Settings', run: () => { setScanned(true); }, state: scanned ? 'review visible' : undefined }]);
  return (
    <div className="settings-panel">
      <header className="settings-subhead"><div><h2>Storage review</h2><p>Items and deletion rules reported by the engine.</p></div><Button variant="key" busy={storage.isFetching} onClick={() => { if (scanned) void storage.refetch(); else setScanned(true); }}>Scan storage</Button></header>
      {!scanned ? <Empty title="Storage has not been scanned">The engine reports which files are protected, referenced or safe to remove.</Empty>
        : storage.isPending ? <Skeleton lines={5} height={44} label="Reviewing storage" />
          : storage.isError ? <ErrorState title="Storage could not be reviewed" error={storage.error} onRetry={() => { void storage.refetch(); }} />
            : <>
              {storage.data.active_work && <p className="settings-note" role="status">Deletion is paused during active work: {storage.data.active_reasons.join(', ') || 'the engine is using storage'}.</p>}
              <div className="settings-table" role="table" aria-label="Storage items"><div role="row" className="settings-table-head"><span>Item</span><span>Class</span><span>Size</span><span>Why</span><span /></div>
                {items.map((item) => <div role="row" key={item.id}><span><strong>{item.relative_path}</strong><small>{item.category}</small></span><Tally state={item.classification === 'SAFE_TO_DELETE' ? 'ready' : item.classification === 'PROTECTED' ? 'caution' : 'idle'}>{item.classification.replaceAll('_', ' ').toLowerCase()}</Tally><span className="figures">{item.size_bytes.toLocaleString()} B</span><span>{item.reason}</span><Button variant="danger" size="sm" disabled={item.classification === 'PROTECTED' || storage.data.active_work} why={item.classification === 'PROTECTED' ? 'Protected by the engine' : 'Active work is using storage'} busy={remove.isPending && remove.variables === item.id} onClick={() => deleteItem(item)}>Delete</Button></div>)}
              </div>
              {!items.length && <Empty title="No storage items returned" />}
            </>}
    </div>
  );
}

const plain = (v: unknown) => (v === null || v === undefined || v === '' ? 'not reported' : typeof v === 'object' ? JSON.stringify(v, null, 1) : String(v));

/** Every section of the engine's report as it was sent, for a bug report or a closer look. */
function RuntimeReport() {
  const report = useRuntimeReport();
  const sections = Object.entries(report.data?.sections ?? {});
  return (
    <section className="settings-block" aria-labelledby="report-title"><header className="settings-subhead"><div><h2 id="report-title">Engine report</h2><p>What the engine says about itself and its last run.</p></div>
      <div className="flex gap-2"><Button disabled={!sections.length} why="Nothing was reported" onClick={() => { void copyText(JSON.stringify(report.data, null, 2), 'Copied the engine report'); }}>Copy the report</Button><Button busy={report.isFetching} onClick={() => { void report.refetch(); }}>Read again</Button></div></header>
      {report.isPending ? <Skeleton lines={3} label="Reading the engine report" /> : report.isError ? <ErrorState title="The engine report is unavailable" error={report.error} onRetry={() => { void report.refetch(); }} /> : !sections.length ? <Empty title="The engine reported no sections" />
        : sections.map(([name, s]) => <Section key={name} title={name.charAt(0) + name.slice(1).toLowerCase().replaceAll('_', ' ')} defaultOpen={false} aside={s.status ? <span className="count">{s.status.toLowerCase()}</span> : undefined}>
          <Facts rows={Object.entries(s.values ?? {}).map(([k, v]) => [k.replaceAll('_', ' '), <span key={k} className="report-value">{plain(v)}</span>])} /></Section>)}
    </section>
  );
}

function MachinePanel() {
  const client = useQueryClient();
  const hardware = useHardware();
  const prompt = useBenchmarkPrompt();
  const progress = useBenchmarkProgress();
  const result = useBenchmarkResult();
  const tune = useAutotune();
  const update = useUpdateCheck();
  const terms = useTerms();
  const benchmark = useMutation(tuningWrites.startBenchmark);
  const cancelBench = useMutation(tuningWrites.cancelBenchmark);
  const autotune = useMutation(tuningWrites.startAutotune);
  const cancelTune = useMutation(tuningWrites.cancelAutotune);
  const revertTune = useMutation(tuningWrites.revertAutotune);
  const accept = useMutation(machineWrites.acknowledgeTerms);
  const [faces, setFaces] = useState('');
  const [mode, setMode] = useState('');
  const h = hardware.data;
  const faceValue = faces || prompt.data?.default_faces || '';
  const modeValue = mode || prompt.data?.default_mode || '';
  const startBenchmark = () => { if (faceValue && modeValue) benchmark.mutate({ faces: faceValue, mode: modeValue }); };
  useCommands([
    { id: 'settings.benchmark', label: 'Start benchmark', group: 'Machine', run: startBenchmark, disabled: !prompt.data?.can_run || !!progress.data?.running ? prompt.data?.warnings?.join(' ') || 'Benchmark is not ready' : undefined },
    { id: 'settings.autotune', label: 'Start auto-tune', group: 'Machine', run: () => autotune.mutate(), disabled: tune.data?.ready ? undefined : tune.data?.reason || 'Auto-tune is not ready' },
    { id: 'settings.probe', label: 'Probe hardware again', group: 'Machine', run: () => { void refreshHardware(client).catch((e) => notify(messageOf(e), 'error')); } },
    { id: 'settings.update-check', label: 'Check for an update', group: 'Machine', run: () => { void refreshUpdateCheck(client).catch((e) => notify(messageOf(e), 'error')); } },
  ]);
  return (
    <div className="settings-panel">
      <section className="settings-block" aria-labelledby="machine-title"><header className="settings-subhead"><div><h2 id="machine-title">This machine</h2><p>Hardware facts supplied by the engine.</p></div><Button busy={hardware.isFetching} onClick={() => { void refreshHardware(client).catch((e) => notify(messageOf(e), 'error')); }}>Probe again</Button></header>
        {hardware.isPending ? <Skeleton lines={3} label="Reading hardware" /> : hardware.isError ? <ErrorState title="Hardware is unavailable" error={hardware.error} onRetry={() => { void hardware.refetch(); }} /> : h?.available || h?.gpu_name || h?.gpu ? <Facts rows={[
          ['GPU', h.gpu_name ?? h.gpu], ['VRAM total', showValue(h.vram_total_gb) && `${showValue(h.vram_total_gb)} GB`], ['VRAM free', showValue(h.vram_available_gb ?? h.vram_free_gb) && `${showValue(h.vram_available_gb ?? h.vram_free_gb)} GB`],
          ['CPU', h.cpu_name], ['Physical cores', showValue(h.cpu_physical_cores ?? h.cpu_cores)], ['Logical threads', showValue(h.cpu_logical_cores ?? h.cpu_threads)], ['RAM total', showValue(h.ram_total_gb) && `${showValue(h.ram_total_gb)} GB`],
          ['RAM available', showValue(h.ram_available_gb ?? h.ram_free_gb) && `${showValue(h.ram_available_gb ?? h.ram_free_gb)} GB`], ['CUDA', h.cuda_version], ['TensorRT', h.tensorrt_version], ['ONNX Runtime', h.onnxruntime_version], ['Platform', h.platform],
        ]} /> : <Empty title="Hardware facts are not available">{h?.message ?? 'The engine did not return this machine’s hardware profile.'}</Empty>}
      </section>
      <RuntimeReport />
      <section className="settings-block" aria-labelledby="benchmark-title"><header className="settings-subhead"><div><h2 id="benchmark-title">Benchmark</h2><p>Run the engine’s selected workload and keep its measured result.</p></div></header>
        {prompt.isPending ? <Skeleton lines={2} label="Loading benchmark choices" /> : prompt.isError ? <ErrorState title="Benchmark choices are unavailable" error={prompt.error} onRetry={() => { void prompt.refetch(); }} /> : <>
          <div className="settings-actions"><Select label="Faces" value={faceValue} options={prompt.data?.face_choices?.map((x) => ({ value: x.value, label: x.label })) ?? []} onChange={setFaces} /><Select label="Workload" value={modeValue} options={prompt.data?.mode_choices?.map((x) => ({ value: x.value, label: x.label })) ?? []} onChange={setMode} /><Button variant="key" busy={benchmark.isPending || !!progress.data?.running} disabled={!prompt.data?.can_run || !prompt.data?.face_choices?.length || !prompt.data?.mode_choices?.length || !!progress.data?.running} why={prompt.data?.warnings?.join(' ') || 'The engine did not list benchmark choices'} onClick={startBenchmark}>Start benchmark</Button>{progress.data?.running && <Button variant="danger" busy={cancelBench.isPending} onClick={() => cancelBench.mutate()}>Cancel benchmark</Button>}</div>
          {(!prompt.data?.face_choices?.length || !prompt.data?.mode_choices?.length) && <p className="settings-note" role="status">The engine did not list benchmark faces or workloads.</p>}
          {progress.data?.running && <Meter label={progress.data.status || progress.data.phase || 'Benchmark'} value={progress.data.progress_pct} max={100} text={`${progress.data.frame} / ${progress.data.total_frames} frames · ${numberText(progress.data.current_fps)} FPS`} kind="progress" tone="program" />}
          {result.data?.ready && <Facts rows={[
            ['Score', result.data.score], ['Average FPS', result.data.average_fps], ['Low FPS', result.data.p1_low_fps], ['Peak VRAM', `${Math.round(result.data.peak_vram_mb)} MB`],
            ['Frames measured', result.data.frames_processed], ['Bottleneck', result.data.bottleneck], ['Result', result.data.badge],
          ]} />}
          {benchmark.isError && <p className="settings-note" role="alert">Could not start benchmark: {messageOf(benchmark.error)}</p>}
          {cancelBench.isError && <p className="settings-note" role="alert">Could not cancel benchmark: {messageOf(cancelBench.error)}</p>}
          {result.isError && <p className="settings-note" role="status">No benchmark report could be read: {messageOf(result.error)}</p>}
        </>}
      </section>
      <section className="settings-block" aria-labelledby="autotune-title"><header className="settings-subhead"><div><h2 id="autotune-title">Auto-tune</h2><p>{tune.data?.reason ?? tune.data?.result?.status ?? 'Measured tuning for this machine.'}</p></div><div className="flex gap-2">{tune.data?.progress?.running ? <Button variant="danger" busy={cancelTune.isPending} onClick={() => cancelTune.mutate()}>Cancel auto-tune</Button> : <Button variant="key" busy={autotune.isPending} disabled={!tune.data?.ready} why={tune.data?.reason ?? undefined} onClick={() => autotune.mutate()}>Start auto-tune</Button>}{tune.data?.result && <Button disabled={!tune.data.result.winner?.changed} busy={revertTune.isPending} onClick={() => revertTune.mutate()}>Revert changes</Button>}</div></header>
        {tune.data?.progress?.running && <Tally state="program">{tune.data.progress.phase} · {tune.data.progress.arms_done} of {tune.data.progress.arms_total} arms</Tally>}
        {tune.data?.result?.winner && <Facts rows={[[ 'Winner', tune.data.result.winner.arm ], ['Measured FPS', tune.data.result.winner.fps], ['Changed settings', tune.data.result.winner.changed ? 'Yes' : 'No']]} />}
        {(tune.isError || autotune.isError || cancelTune.isError || revertTune.isError) && <p className="settings-note" role="alert">Auto-tune action failed: {messageOf(tune.error ?? autotune.error ?? cancelTune.error ?? revertTune.error)}</p>}
      </section>
      <section className="settings-block" aria-labelledby="update-title"><header className="settings-subhead"><div><h2 id="update-title">Update check</h2><p>{update.data?.classification ?? 'No check recorded'}</p></div><Button busy={update.isFetching} onClick={() => { void refreshUpdateCheck(client).catch((e) => notify(messageOf(e), 'error')); }}>Check now</Button></header>
        {update.data && <Facts rows={[[ 'Current', showValue(update.data.current.short ?? update.data.current.sha)], ['Candidate', update.data.candidate_sha], ['Candidate date', update.data.candidate_date], ['Channel', update.data.apply_channel], ['Checked', update.data.checked_at ? new Date(update.data.checked_at * 1000).toLocaleString() : null], ['Available', update.data.available ? 'Yes' : 'No']]} />}
        {update.isError && <p className="settings-note" role="status">Update state is unavailable: {messageOf(update.error)}</p>}
      </section>
      <section className="settings-block" aria-labelledby="terms-title"><header className="settings-subhead"><div><h2 id="terms-title">Terms</h2><p>{terms.data?.acknowledged ? `Acknowledged · ${terms.data.version}` : terms.data ? `Version ${terms.data.version}` : 'Terms are unavailable'}</p></div>{terms.data && !terms.data.acknowledged && <Button busy={accept.isPending} onClick={() => accept.mutate(terms.data!.version)}>Acknowledge terms</Button>}</header>
        {terms.data?.text ? <pre className="terms-copy">{terms.data.text}</pre> : terms.isError ? <p className="settings-note" role="status">Could not read terms: {messageOf(terms.error)}</p> : <p className="text-text-3">No terms text was returned.</p>}
        {accept.isError && <p className="settings-note" role="alert">Could not acknowledge terms: {messageOf(accept.error)}</p>}
      </section>
    </div>
  );
}
const numberText = (n: number | null | undefined) => (typeof n === 'number' && Number.isFinite(n) ? n.toFixed(1) : '—');
const showValue = (value: unknown): string | null => (typeof value === 'string' || typeof value === 'number' ? String(value) : null);

function AppearancePanel() {
  const tier = useStore(motionStore, (s) => s.tier);
  const chassis = useShell((s) => s.chassis);
  return <div className="settings-panel">
    <section className="settings-block"><h2>Motion and 3D</h2><p className="text-text-3">The motion tier also governs decorative 3D. The GPU animation loop stops while a render runs, when the window is hidden, or when reduced motion is enabled by the operating system.</p>
      <Segmented label="Motion tier" value={tier} options={[{ value: 'cinematic', label: 'Cinematic' }, { value: 'balanced', label: 'Balanced' }, { value: 'lite', label: 'Lite' }]} onChange={(v) => setMotionTier(v as MotionTier)} />
      <Tally state={tier === 'lite' ? 'idle' : 'ready'}>{tier}</Tally>
    </section>
    <section className="settings-block"><h2>Appearance</h2><p className="text-text-3">Surround gives the picture an 18% grey background for colour judgment.</p>
      <Segmented label="Chassis" value={chassis} options={[{ value: 'carbon', label: 'Carbon' }, { value: 'surround', label: 'Surround' }]} onChange={(v) => setChassis(v as Chassis)} />
    </section>
  </div>;
}

export default function Settings() {
  const { query } = useRoute();
  const tab: Tab = TABS.find((x) => x.id === query.tab)?.id ?? 'settings';
  const commands: Command[] = [
    ...TABS.map((item) => ({ id: `settings.${item.id}`, label: `Settings: ${item.label}`, group: 'Settings', run: () => go('settings', item.id === 'settings' ? {} : { tab: item.id }) })),
    { id: 'settings.storage', label: 'Review storage', group: 'Settings', run: () => go('settings', { tab: 'storage' }) },
  ];
  useCommands(commands);
  useShortcuts(SHORTCUTS);
  return <div className="flex h-full min-h-0 flex-col bg-panel"><h1 className="sr-only">Settings</h1>
    <Tabs label="Settings" className="flex-1 [&>[role=tabpanel]]:@container" value={tab} onChange={(id) => go('settings', id === 'settings' ? {} : { tab: id })} tabs={TABS}>
      {tab === 'settings' ? <Configuration /> : tab === 'machine' ? <MachinePanel /> : tab === 'storage' ? <StoragePanel /> : <AppearancePanel />}
    </Tabs>
  </div>;
}
