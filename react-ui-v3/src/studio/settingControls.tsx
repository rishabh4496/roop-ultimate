// Inspector controls bound to one engine setting each. The value shown is the one the engine will use.
import { useState, type ReactNode } from 'react';
import { Link2, Unlink2 } from 'lucide-react';
import { FACESWAP_DEFAULTS, TEMPORAL_MODES, temporalModeOf, temporalNote, temporalPatch, type Settings } from '../engine';
import { sameValue } from '../engine/presets';
import { useStudio } from '../engine/studio';
import { describe, patchFor, type FineTuneItem, type ReadSetting } from '../engine/models/fineTuneSpec';
import { Button, IconButton, Segmented, Select, Slider, Switch, TextInput, type Option } from '../ui';
import { decimalsOf, numberOr } from './rules';

/** The stored setting, else the engine's shipped default. */
export const valueOf = (settings: Settings | null, key: string): unknown => settings?.[key] ?? FACESWAP_DEFAULTS[key];

/** Reads any setting; `__video` tells whether the clip moves. */
export function useReadSetting(): ReadSetting {
  const settings = useStudio((s) => s.settings);
  const video = useStudio((s) => (s.targets[s.selectedTarget]?.frames ?? 0) > 1);
  return (key) => (key === '__video' ? video : valueOf(settings, key));
}

function useSetting(key: string, fallback?: unknown) {
  const value = useStudio((s) => valueOf(s.settings, key)) ?? fallback;
  const def = useStudio((s) => s.settingsDefaults?.[key]);
  const write = (v: unknown) => { void useStudio.getState().setSettings(patchFor(key, v)); };
  const known = def !== undefined && def !== null;
  return { value, def, write, changed: known && !sameValue(key, value, def), onReset: known ? () => write(def) : undefined };
}

/** Long help sits in the tooltip, so a section stays short enough to scan. */
function Help({ text, children }: { text?: string; children: ReactNode }) {
  return text ? <div data-tip={text}>{children}</div> : children;
}

interface Bound { setting: string; label: string; help?: string; hint?: string; fallback?: unknown }

export function SettingSlider({ setting, label, help, hint, fallback, min, max, step, format }: Bound & { min: number; max: number; step: number; format?: (v: number) => string }) {
  const { value, def, write } = useSetting(setting, fallback);
  return (
    <Help text={help}>
      <Slider label={label} hint={hint} min={min} max={max} step={step} value={numberOr(value, min)}
        defaultValue={typeof def === 'number' ? def : undefined} format={format} onCommit={write} />
    </Help>
  );
}

export const toOptions = (list: readonly (string | Option)[] | undefined): Option[] =>
  (list ?? []).map((o) => (typeof o === 'string' ? { value: o, label: o || 'None' } : o));

export function SettingSelect({ setting, label, help, hint, fallback, options }: Bound & { options: readonly (string | Option)[] | undefined }) {
  const { value, write, changed, onReset } = useSetting(setting, fallback);
  return (
    <Help text={help}>
      <Select label={label} hint={hint} value={value == null ? '' : String(value)} options={toOptions(options)} onChange={write} changed={changed} onReset={onReset} />
    </Help>
  );
}

export function SettingSwitch({ setting, label, help, hint, fallback }: Bound) {
  const { value, write, changed, onReset } = useSetting(setting, fallback);
  return <Help text={help}><Switch label={label} hint={hint} checked={!!value} onChange={write} changed={changed} onReset={onReset} /></Help>;
}

function SettingText({ setting, label, help, fallback, placeholder }: Bound & { placeholder?: string }) {
  const { value, write, changed, onReset } = useSetting(setting, fallback);
  return <Help text={help}><TextInput label={label} value={String(value ?? '')} placeholder={placeholder} onCommit={write} changed={changed} onReset={onReset} /></Help>;
}

function SpecControl({ item }: { item: FineTuneItem & { key: string } }) {
  const meta = useStudio((s) => s.meta);
  const read = useReadSetting();
  const d = describe(item);
  const shared = { setting: item.key, label: d.label, help: d.info, fallback: d.fallback };
  if (d.kind === 'text') return <SettingText {...shared} placeholder={item.placeholder} />;
  if (d.kind === 'switch') return <SettingSwitch {...shared} />;
  if (d.kind === 'select') return <SettingSelect {...shared} options={typeof item.options === 'function' ? item.options(meta, read) : item.options} />;
  const digits = decimalsOf(d.step);
  return <SettingSlider {...shared} min={d.min ?? 0} max={d.max ?? 1} step={d.step ?? 0.01} format={(v) => v.toFixed(digits)} />;
}

const REGIONS: ReadonlyArray<readonly [string, string, string]> = [
  ['skin', 'Skin', 'The face itself. Without it almost nothing is swapped'],
  ['brows', 'Brows', 'Eyebrow shape carries much of a likeness'],
  ['eyes', 'Eyes', 'The eye openings'],
  ['nose', 'Nose', 'Normally swapped'],
  ['mouth', 'Mouth', 'Inner mouth and both lips'],
  ['glasses', 'Glasses', 'Off keeps the glasses of the clip'],
  ['ears', 'Ears', 'Includes earrings. Alignment is weakest here'],
  ['neck', 'Neck', 'Includes necklaces'],
  ['hair', 'Hair', 'On, the swap covers a fringe instead of stopping at it'],
  ['hat', 'Hat', 'A hat belongs to the clip'],
  ['cloth', 'Clothing', 'Collars and shoulders'],
];
const INNER_FACE = ['skin', 'brows', 'eyes', 'nose', 'mouth'];

function ParserRegions() {
  const regions = useStudio((s) => s.settings?.parser_regions) as string[] | undefined;
  const grow = (useStudio((s) => s.settings?.parser_region_grow) ?? {}) as Record<string, number>;
  const on = Array.isArray(regions) && regions.length ? regions : INNER_FACE;
  const write = (parser_regions: string[], parser_region_grow = grow) => { void useStudio.getState().setSettings({ parser_regions, parser_region_grow }); };
  return (
    <fieldset className="st-set">
      <legend>Parts of the face to swap</legend>
      <div className="st-chips">
        {REGIONS.map(([id, label, tip]) => (
          <Button key={id} size="sm" tip={tip} pressed={on.includes(id)} disabled={on.length === 1 && on[0] === id} why="Keep at least one part"
            onClick={() => write(on.includes(id) ? on.filter((x) => x !== id) : [...on, id])}>{label}</Button>
        ))}
      </div>
      <div className="st-row">
        <Button size="sm" variant="quiet" onClick={() => write(REGIONS.map(([id]) => id))}>All parts</Button>
        <Button size="sm" variant="quiet" onClick={() => write(INNER_FACE, {})}>Inner face only</Button>
      </div>
      {REGIONS.filter(([id]) => on.includes(id)).map(([id, label]) => (
        <Slider key={id} label={`Grow ${label.toLowerCase()}`} min={0} max={30} step={1} value={numberOr(grow[id], 0)} defaultValue={0} format={(v) => `${v} px`}
          onCommit={(px) => write(on, { ...grow, [id]: px })} />
      ))}
    </fieldset>
  );
}

const SIDES = [['mask_top', 'Top'], ['mask_bottom', 'Bottom'], ['mask_left', 'Left'], ['mask_right', 'Right']] as const;

function Padding() {
  const settings = useStudio((s) => s.settings);
  const values = SIDES.map(([k]) => numberOr(valueOf(settings, k), 0));
  const [linked, setLinked] = useState(() => values.every((v) => v === values[0]));
  return (
    <fieldset className="st-set">
      <legend>Mask padding</legend>
      <div className="st-row">
        <span className="st-note">{linked ? 'One value for all four sides' : 'Each side on its own'}</span>
        <IconButton icon={linked ? Link2 : Unlink2} label={linked ? 'Set each side on its own' : 'Use one value for all sides'} pressed={linked} onClick={() => setLinked(!linked)} />
      </div>
      {linked
        ? <Slider label="All sides" min={0} max={2} step={0.01} value={Math.max(...values)} onCommit={(v) => { void useStudio.getState().setSettings(Object.fromEntries(SIDES.map(([k]) => [k, v]))); }} />
        : SIDES.map(([k, label]) => <SettingSlider key={k} setting={k} label={label} min={0} max={2} step={0.01} />)}
    </fieldset>
  );
}

function TemporalMode() {
  const settings = useStudio((s) => s.settings);
  const merged = { ...FACESWAP_DEFAULTS, ...settings };
  const mode = temporalModeOf(merged);
  return (
    <Segmented label="Steadiness" layout="stack" value={mode} hint={TEMPORAL_MODES.find((m) => m.id === mode)?.hint ?? temporalNote(merged)}
      options={TEMPORAL_MODES.map((m) => ({ value: m.id, label: m.label }))}
      onChange={(id) => { void useStudio.getState().setSettings(temporalPatch(id)); }} />
  );
}

const CUSTOM = {
  parser: ParserRegions,
  padding: Padding,
  temporal: TemporalMode,
  mouth: () => <p className="st-note">For a video, choose what happens to the mouth in Look, Audio and mouth.</p>,
};

/** A list of the fine-tune spec: controls, custom blocks and named groups, each only while the engine reads it. */
export function SpecItems({ items }: { items: readonly FineTuneItem[] }) {
  const read = useReadSetting();
  return items.map((item) => {
    if (item.when && !item.when(read)) return null;
    if (item.items) return <details key={item.group} className="st-more"><summary>{item.group}</summary><div className="st-stack"><SpecItems items={item.items} /></div></details>;
    if (item.custom) { const Custom = CUSTOM[item.custom]; return <Custom key={item.custom} />; }
    return item.key ? <SpecControl key={item.key} item={{ ...item, key: item.key }} /> : null;
  });
}
