// Every choice the engine offers, family by family, and what it says about each one.
import { useRef, useState, type ReactNode } from 'react';
import { Upload } from 'lucide-react';
import { useMutation } from '@tanstack/react-query';
import { notify } from '@state/notices';
import { useDfmModels, useEngines, useMeta, useModelCatalog, useModelIntegrity, writes } from '@state/queries';
import { messageOf, type ChoiceStatus } from '../engine';
import { bytes } from '../engine/models/format';
import { RIGHTS_TEXT } from '../engine/models/modelCapability';
import { useStudio } from '../engine/studio';
import { Bench, Facts, useNarrow } from '../screens/desk';
import { Badge, Button, Empty, ErrorState, SearchBox, Segmented, Select, Skeleton, Tally, VirtualList, type TallyState } from '../ui';
import { FAMILIES, choicesOf, isMode, type Choice } from './choices';
import { useApply } from './useApply';

const STATE: Record<ChoiceStatus, [TallyState, string]> = { ready: ['ready', 'Ready'], unavailable: ['caution', 'Cannot run'], unknown: ['idle', 'Not checked'] };
export const StateTally = ({ state }: { state: ChoiceStatus }) => <Tally state={STATE[state][0]}>{STATE[state][1]}</Tally>;
/** The engine compares sizes here, and the hash when it loads the file. */
const FILE_TEXT: Partial<Record<string, string>> = { ready: 'on disk, right size', missing: 'not on disk', corrupt: 'on disk, wrong size', blocked: 'on disk' };

export function Inventory({ family, onFamily }: { family: string; onFamily: (key: string) => void }) {
  const narrow = useNarrow();
  const { data: meta, error, refetch, isFetching } = useMeta();
  const engines = useEngines();
  const { data: catalog } = useModelCatalog();
  const { data: integrity } = useModelIntegrity();
  const dfm = useDfmModels();
  const settings = useStudio((s) => s.settings);
  const { saving, apply } = useApply();
  const [query, setQuery] = useState('');
  const [only, setOnly] = useState<ChoiceStatus | 'all'>('all');
  const [open, setOpen] = useState('');
  const picker = useRef<HTMLInputElement>(null);
  const importing = useMutation(writes.importDfm);
  if (error && !meta) return <ErrorState title="The model lists could not be read" error={error} retrying={isFetching} onRetry={() => { void refetch(); }} />;
  if (!meta) return <div className="p-3"><Skeleton lines={8} height={28} label="Reading the model lists" /></div>;
  const offered = FAMILIES.filter((f) => meta[f.list]?.length).map((f) => ({ ...f, choices: choicesOf(f, { meta, engines: engines.data, catalog, integrity, dfm: dfm.data?.models }) }));
  const here = offered.find((f) => f.key === family);
  const used = (c: Choice) => String(settings?.[c.family] ?? '') === c.name;
  const needle = query.trim().toLowerCase();
  // A search looks through every family: somebody who types a file name does not know which one it is in.
  const pool = needle || !here ? offered.flatMap((f) => f.choices) : here.choices;
  const shown = pool.filter((c) => (only === 'all' || c.state === only) && (!needle || `${c.familyTitle} ${c.name} ${c.label} ${c.files.map((f) => f.file).join(' ')}`.toLowerCase().includes(needle)));
  const mixed = !!needle || !here;
  const chosen = pool.find((c) => c.id === open);
  const pick = (c: Choice) => { void apply({ [c.family]: c.name }, `${c.familyTitle}: ${c.label}`); };
  const buttonFor = (c: Choice, variant: 'plain' | 'key' = 'plain') => (used(c)
    ? <Badge>In use</Badge>
    : <Button size="sm" variant={variant} disabled={saving || c.state === 'unavailable'} why={c.state === 'unavailable' ? `It cannot run on this PC: ${c.reason}` : undefined} onClick={() => pick(c)}>Use<span className="sr-only"> {c.label}</span></Button>);
  const take = async (file: File) => {
    try { const r = await importing.mutateAsync(file); notify(`Imported ${r.name}${r.size ? `, ${r.size} px` : ''}`); onFamily('swap_model'); setOpen(`swap_model/${r.key}`); } catch (e) { notify(messageOf(e), 'error'); }
  };
  const options = [{ value: 'all', label: 'Every family' }, ...offered.map((f) => ({ value: f.key, label: f.title }))];
  return (
    <div className="flex h-full min-h-0 max-[1101px]:flex-col">
      {!narrow && (
        <nav className="families" aria-label="Model families">
          {offered.map((f) => (
            <button key={f.key} type="button" aria-current={!mixed && f.key === family ? 'true' : undefined} onClick={() => { setQuery(''); onFamily(f.key); }}>
              <span>{f.title}</span><span>{f.choices.find(used)?.label ?? String(settings?.[f.key] ?? 'not set')}</span>
            </button>
          ))}
          <button type="button" aria-current={mixed ? 'true' : undefined} onClick={() => onFamily('all')}><span>Every family</span><span>{offered.reduce((n, f) => n + f.choices.length, 0)} choices</span></button>
        </nav>
      )}
      <Bench id="models" onClose={() => setOpen('')} side={chosen ? { title: chosen.label, padded: true, body: <ChoiceDetails choice={chosen} action={buttonFor(chosen, 'key')} /> } : null}>
        <div className="toolbar">
          {narrow && <Select label="Family" hideLabel className="w-40" value={mixed ? 'all' : family} options={options} onChange={(v) => { setQuery(''); onFamily(v); }} />}
          <SearchBox label="Find a model or file" className="w-56 max-w-full" value={query} onChange={setQuery} />
          <Segmented label="Show" hideLabel value={only} onChange={setOnly} options={[{ value: 'all', label: 'All' }, { value: 'ready', label: 'Ready' }, { value: 'unavailable', label: 'Cannot run' }, { value: 'unknown', label: 'Not checked' }]} />
          {(mixed || family === 'swap_model') && (
            <span className="ml-auto">
              <Button icon={Upload} busy={importing.isPending} tip="A DeepFaceLab model carries its own identity, so the source face is not used while it is selected." onClick={() => picker.current?.click()}>Import a DFM model</Button>
              <input ref={picker} type="file" accept=".dfm" hidden aria-label="DFM model file" onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ''; if (file) void take(file); }} />
            </span>
          )}
        </div>
        {engines.error && <p className="warned px-3 py-2" role="status">The engine did not say which models can run here: {messageOf(engines.error)}</p>}
        {dfm.error && <p className="warned px-3 py-2" role="status">The DFM folder could not be read: {messageOf(dfm.error)}</p>}
        {here?.hint && !mixed && <p className="note border-b border-line px-3 py-2">{here.hint}</p>}
        <div className="choices roll-head" aria-hidden="true"><span>Model</span><span>State</span><span className="wide">Rights</span><span className="wide">Precision</span><span className="num wide">On disk</span><span /></div>
        <div className="min-h-0 flex-1">
          {shown.length ? (
            <VirtualList label="Models" className="choices" items={shown} getKey={(c) => c.id} rowHeight={48} render={(c) => (
              <div className="roll-row" data-open={open === c.id || undefined} data-picked={used(c) || undefined}>
                <button type="button" className="roll-open" aria-pressed={open === c.id} onClick={() => setOpen(open === c.id ? '' : c.id)}>
                  <span className="font-medium">{c.label}</span>
                  <span>{mixed ? c.familyTitle : c.state === 'unavailable' ? c.reason : c.model?.description ?? (c.dfm ? 'DeepFaceLab model with its own identity' : '')}</span>
                </button>
                {isMode(c.family) || c.name === 'None' ? <span /> : <StateTally state={c.state} />}
                <span className="note wide">{c.rights}</span>
                <span className="figures wide">{c.model?.default_precision ?? ''}</span>
                <span className="figures num wide">{c.bytes ? bytes(c.bytes) : ''}</span>
                <span className="num">{buttonFor(c)}</span>
              </div>
            )} />
          ) : <Empty title="Nothing matches" action={<Button onClick={() => { setQuery(''); setOnly('all'); }}>Show all</Button>} />}
        </div>
      </Bench>
    </div>
  );
}

function ChoiceDetails({ choice: c, action }: { choice: Choice; action: ReactNode }) {
  const m = c.model;
  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center justify-between gap-2">{!isMode(c.family) && <StateTally state={c.state} />}{action}</div>
      {c.state !== 'ready' && c.reason && !isMode(c.family) && <p className="warned">{c.reason}</p>}
      {m?.description && <p className="m-0">{m.description}</p>}
      {c.dfm && <p className="m-0">It carries its own identity: the source face is not used while it is selected.</p>}
      <Facts rows={[
        ['Family', c.familyTitle], ['Name in the engine', <span key="n" className="figures break-all">{c.name}</span>], ['Rights', c.rights], ['Licence', m?.license], ['Precision', m?.default_precision],
        ['Input', m && Object.entries(m.inputs ?? {}).map(([k, shape]) => <span key={k} className="figures block">{k} {shape.join(' × ')}</span>)], ['On disk', c.bytes ? bytes(c.bytes) : null],
        ['Settings file', c.dfm && (c.dfm.sidecar ? 'beside the model' : 'none')],
      ]} />
      {c.files.length > 0 && (
        <section>
          <h3 className="m-0 mb-2 text-sm font-medium">Files</h3>
          <ul className="m-0 grid list-none gap-3 p-0">
            {c.files.map((f) => (
              <li key={f.file} className="grid gap-0.5">
                <span className="figures break-all select-text">{f.file}</span>
                <span className="note">{FILE_TEXT[f.state] ?? f.state}, {RIGHTS_TEXT[f.rights ?? ''] ?? RIGHTS_TEXT.BLOCKED}</span>
                {f.sha256 && <span className="figures note break-all select-text">sha256 {f.sha256}</span>}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
