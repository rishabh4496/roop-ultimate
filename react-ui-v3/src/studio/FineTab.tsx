// Every engine control: a short curated set by stage of the work, or all of them, and a search over both.
import { useState } from 'react';
import { driftOf, FIELD_KEYS, FIELDS, fieldOf, gateOpen, hysteresisErrors, patchFor, SECTIONS, sliderValue, switchState, switchValue, type Field as Spec } from '../engine/atier/controls';
import { describe, FINE_TUNE, FINE_TUNE_KEYS, sectionKeys, sectionLabels, type FineTuneItem, type ReadSetting } from '../engine/models/fineTuneSpec';
import { sameValue } from '../engine/presets';
import { useStudio } from '../engine/studio';
import { Empty, SearchBox, Segmented, Select, Slider, Switch } from '../ui';
import { studio } from './actions';
import { One } from './One';
import { decimalsOf } from './rules';
import { SpecItems, toOptions, useReadSetting } from './settingControls';

function Control({ spec }: { spec: Spec }) {
  const read = useReadSetting();
  const meta = useStudio((s) => s.meta);
  const def = useStudio((s) => s.settingsDefaults?.[spec.key]);
  const value = read(spec.key) ?? spec.fallback;
  const write = (v: unknown) => { void studio().setSettings(patchFor(spec.key, v, studio().settings ?? {})); };
  const changed = def !== undefined && !sameValue(spec.key, value, def);
  const shared = { label: spec.label, changed, onReset: def === undefined ? undefined : () => write(def) };
  return (
    <div data-tip={spec.hint}>
      {spec.kind === 'slider'
        ? <Slider label={spec.label} min={spec.min} max={spec.max} step={spec.step} value={sliderValue(spec, value)} defaultValue={typeof def === 'number' ? def : spec.fallback} format={(v) => v.toFixed(decimalsOf(spec.step))} onCommit={write} />
        : spec.kind === 'switch'
          ? <Switch {...shared} checked={switchState(spec, value)} onChange={(on) => write(switchValue(spec, on))} />
          : <Select {...shared} value={String(value)} options={spec.metaList && meta?.enhancers ? toOptions(meta.enhancers) : spec.options} onChange={write} />}
    </div>
  );
}

const count = (n: number) => (n ? <span className="count">{`${n} changed`}</span> : undefined);

function Curated({ read }: { read: ReadSetting }) {
  const defaults = useStudio((s) => s.settingsDefaults);
  const settings = useStudio((s) => s.settings);
  const errors = hysteresisErrors({ max_face_distance: read('max_face_distance'), track_hold_distance: read('track_hold_distance') });
  return SECTIONS.map((section) => {
    const fields = FIELDS.filter((f) => f.section === section.id && gateOpen(f.gate, read));
    const base = Object.fromEntries(fields.flatMap((f) => (defaults && f.key in defaults ? [[f.key, defaults[f.key]]] : [])));
    return (
      <One key={section.id} id={`a-${section.id}`} title={section.title} aside={count(settings ? driftOf(base, read, sameValue).length : 0)}>
        <p className="st-note">{section.hint}</p>
        {section.id === 'detection' && errors.map((e) => <p key={e} className="st-note" data-tone="caution">{e}</p>)}
        {fields.map((f) => <Control key={f.key} spec={f} />)}
      </One>
    );
  });
}

function Everything() {
  const settings = useStudio((s) => s.settings);
  const defaults = useStudio((s) => s.settingsDefaults);
  return FINE_TUNE.map((section) => (
    <One key={section.id} id={`f-${section.id}`} title={section.title} aside={count(sectionKeys(section).filter((k) => settings && defaults && k in defaults && !sameValue(k, settings[k], defaults[k])).length)}>
      <SpecItems items={section.items} />
    </One>
  ));
}

const flat = (items: readonly FineTuneItem[], read: ReadSetting): FineTuneItem[] => items.flatMap((i) => (i.when && !i.when(read) ? [] : i.items ? flat(i.items, read) : [i]));

function Found({ query, read }: { query: string; read: ReadSetting }) {
  const has = (text: string | undefined) => !!text?.toLowerCase().includes(query);
  const items = FINE_TUNE.flatMap((section) => {
    const own = flat(section.items, read);
    return own.filter((i) => (i.key ? has(describe(i).label) || has(i.key) : sectionLabels({ ...section, items: [i] }).some(has)));
  });
  const more = FIELD_KEYS.filter((k) => !FINE_TUNE_KEYS.includes(k)).flatMap((k) => fieldOf(k) ?? []).filter((f) => gateOpen(f.gate, read) && (has(f.label) || has(f.key)));
  if (!items.length && !more.length) return <Empty title="No setting matches">Try part of its name. Settings the current models do not use are left out.</Empty>;
  return (
    <div className="st-found">
      <SpecItems items={items} />
      {more.map((f) => <Control key={f.key} spec={f} />)}
    </div>
  );
}

export function FineTab() {
  const [query, setQuery] = useState('');
  const [all, setAll] = useState<'main' | 'all'>('main');
  const read = useReadSetting();
  const words = query.trim().toLowerCase();
  return (
    <>
      <div className="st-find">
        <SearchBox label="Find a setting" value={query} onChange={setQuery} />
        {!words && <Segmented label="Show" hideLabel value={all} onChange={setAll} options={[{ value: 'main', label: 'Main controls' }, { value: 'all', label: 'Every control' }]} />}
      </div>
      {words ? <Found query={words} read={read} /> : all === 'main' ? <Curated read={read} /> : <Everything />}
    </>
  );
}
