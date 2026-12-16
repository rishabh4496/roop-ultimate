// The Fine-tune sections of the Studio's right column: React UI 1.0's Inspector, rendered from the spec in
// ./fineTune.js with 2.0's own controls (the changed dot, reset, the control filter, undo). Each control
// writes one engine setting through the store's setSettings, exactly as the Pipeline and Look panels do,
// so the preview and the render pick it up with nothing else to wire.
import React, { useMemo, useState } from 'react';
import { ChevronDown, Link2, Unlink2 } from 'lucide-react';
import { TEMPORAL_MODES, temporalModeOf, temporalPatch, temporalNote } from '@engine/components/faceswap/temporalModes.js';
import { FACESWAP_DEFAULTS } from '@engine/components/faceswap/defaults.js';
import { useStudio } from '../../engine/studio';
import { sameValue } from '../../engine/presets';
import { Section, RSlider, RSelect, RSwitch, SettingText, useFilterHits } from './ui';
import { useStudioUi, matchText } from './uiStore';
import { FINE_TUNE, describe, sectionKeys, sectionLabels, patchFor, RESTORATION_TIERS, restorationTierOf } from './fineTuneSpec';

const decimalsOf = (step) => { const s = String(step ?? ''); return s.includes('.') ? s.split('.')[1].length : 0; };
const numberOr = (x, d) => (Number.isFinite(Number(x)) ? Number(x) : d);

/** The value of `key` as the engine will use it: the stored setting, else 1.0's shipped default. */
export const valueOf = (settings, key) => (settings?.[key] ?? FACESWAP_DEFAULTS[key]);

/** One spec control bound to its setting. */
export function Bound({ item }) {
  const d = describe(item);
  const key = item.key;
  const stored = useStudio((s) => s.settings?.[key]);
  const def = useStudio((s) => s.settingsDefaults?.[key]);
  const meta = useStudio((s) => s.meta);
  const settings = useStudio((s) => s.settings);
  const setSettings = useStudio((s) => s.setSettings);
  const write = (v) => setSettings(patchFor(key, v));
  if (d.kind === 'text') return <SettingText setting={key} fallback={d.fallback ?? ''} label={d.label} placeholder={item.placeholder} info={d.info} />;
  const value = stored ?? d.fallback;
  const changed = def !== undefined && !sameValue(key, value, def);
  const reset = def === undefined ? undefined : () => write(def);
  if (d.kind === 'switch') {
    return <RSwitch label={d.label} info={d.info} checked={!!value} onChange={write} changed={changed} onReset={reset}
      defaultText={def === undefined ? undefined : def ? 'on' : 'off'} testId={`switch-${key}`} />;
  }
  if (d.kind === 'select') {
    const options = typeof item.options === 'function' ? item.options(meta, (k) => valueOf(settings, k)) : item.options;
    return <RSelect label={d.label} info={d.info} value={value == null ? '' : String(value)} options={options} onChange={write}
      changed={changed} onReset={reset} defaultText={def === undefined ? undefined : String(def)} />;
  }
  const dec = decimalsOf(d.step);
  const format = (x) => Number(x).toFixed(dec);
  return <RSlider label={d.label} info={d.info} value={numberOr(value, d.min ?? 0)} min={d.min ?? 0} max={d.max ?? 1} step={d.step ?? 0.01}
    format={format} onChange={write} changed={changed} onReset={reset} defaultText={def === undefined ? undefined : format(def)} />;
}

/** 1.0's Disclosure: a fold-out group inside a section. A filter that hits a label inside opens it. */
function SubGroup({ item, render }) {
  const [open, setOpen] = useState(false);
  const hits = useFilterHits();
  const labels = useMemo(() => sectionLabels({ items: item.items }), [item]);
  const filtered = !!hits && !hits.titleMatch;
  if (filtered && !labels.some((l) => matchText(hits.query, l))) return null;
  const shown = open || !!hits;
  return (
    <div className="ft-group" data-open={shown ? 'true' : 'false'}>
      <button type="button" className="st-subhead" aria-expanded={shown} onClick={() => setOpen((o) => !o)} data-testid={`ft-group-${item.group}`}>
        <ChevronDown size={12} className="st-chev" aria-hidden="true" />{item.group}
      </button>
      {shown && <div className="ft-group-body">{render(item.items)}</div>}
    </div>
  );
}

// ── Composite controls ───────────────────────────────────────────────────────

// React UI 1.0's ParserRegions (faceswap/ParserRegions.jsx): the Face Parser classes the mask counts as
// "swap this", grouped as the engine groups them (Mask_FaceParser.PARSER_REGIONS), and a per-region grow.
const REGION_LABELS = [
  ['skin', 'Skin'], ['brows', 'Brows'], ['eyes', 'Eyes'], ['nose', 'Nose'], ['mouth', 'Mouth & lips'],
  ['glasses', 'Glasses'], ['ears', 'Ears'], ['neck', 'Neck'], ['hair', 'Hair'], ['hat', 'Hat'], ['cloth', 'Clothing'],
];
const REGION_HINTS = {
  skin: 'The face itself. Excluding it makes the mask almost nothing — this is on in every sane configuration.',
  brows: 'Eyebrow shape carries a surprising amount of identity, so this is normally in.',
  eyes: 'The eye openings. Leave in unless you are also using Restore original eyes, which puts the plate back over the top anyway.',
  nose: 'Normally in.',
  mouth: 'Inner mouth and both lips. Leave in unless Restore original mouth is doing that job instead.',
  glasses: "OFF by default, which keeps the target's real glasses. Turn ON only if the source person wears the same frames, or the swap will paint over them.",
  ears: 'Includes earrings. Off by default — ears sit at the silhouette where the alignment is least reliable.',
  neck: 'Includes necklaces. A little neck can help a jawline blend on a low camera angle; too much and the swap runs down the throat.',
  hair: 'OFF by default, and the one that changes the look most. On, the swap covers a fringe hanging over the forehead instead of stopping at it.',
  hat: 'Almost always leave off; a hat belongs to the plate.',
  cloth: 'Collars and shoulders. There is rarely a reason for this.',
};
const DEFAULT_REGIONS = ['skin', 'brows', 'eyes', 'nose', 'mouth'];
const ALL_REGIONS = REGION_LABELS.map(([k]) => k);
const sameSet = (a, b) => a.length === b.length && b.every((k) => a.includes(k));

function ParserRegions() {
  const regions = useStudio((s) => s.settings?.parser_regions);
  const grow = useStudio((s) => s.settings?.parser_region_grow);
  const setSettings = useStudio((s) => s.setSettings);
  const [growOpen, setGrowOpen] = useState(false);
  const on = Array.isArray(regions) && regions.length ? regions : DEFAULT_REGIONS;
  const g = grow && typeof grow === 'object' && !Array.isArray(grow) ? grow : {};
  const write = (r, gr) => setSettings({ parser_regions: r, parser_region_grow: gr });
  // An empty set would give an empty mask (a face that is never swapped), so the last region stays.
  const toggle = (k) => { const next = on.includes(k) ? on.filter((x) => x !== k) : [...on, k]; if (next.length) write(next, g); };
  const noGrow = !Object.values(g).some((v) => Number(v) > 0);
  const isDefault = sameSet(on, DEFAULT_REGIONS) && noGrow;
  const isAll = sameSet(on, ALL_REGIONS);
  return (
    <div className="ft-box" data-testid="ft-parser">
      <div className="flex items-center justify-between gap-2">
        <span className="field-label !mb-0">Parsed regions to swap</span>
        <span className="flex gap-1">
          <button type="button" className={`chip !h-6 ${isAll ? 'on' : ''}`} aria-pressed={isAll} onClick={() => write(ALL_REGIONS, g)}
            title="Swap every parsed region, accessories and clothing included">All</button>
          <button type="button" className={`chip !h-6 ${isDefault ? 'on' : ''}`} aria-pressed={isDefault} onClick={() => write(DEFAULT_REGIONS, {})}
            title="Occlusion only: the inner face is swapped; glasses, hair, hat, ears, neck and clothing stay as the original. The mask the engine has always produced.">Occlusion only</button>
        </span>
      </div>
      <div className="mt-2 flex flex-wrap gap-1" role="group" aria-label="Regions to swap">
        {REGION_LABELS.map(([k, label]) => (
          <button key={k} type="button" className={`chip !h-6 ${on.includes(k) ? 'on' : ''}`} aria-pressed={on.includes(k)} title={REGION_HINTS[k]}
            onClick={() => toggle(k)} data-testid={`ft-region-${k}`}>{label}</button>
        ))}
      </div>
      <button type="button" className="st-subhead mt-2" aria-expanded={growOpen} onClick={() => setGrowOpen((o) => !o)}>
        <ChevronDown size={12} className="st-chev" aria-hidden="true" />Edge growth{noGrow ? '' : ' (active)'}
      </button>
      {growOpen && (
        <div className="mt-1.5 space-y-1.5">
          {REGION_LABELS.filter(([k]) => on.includes(k)).map(([k, label]) => (
            <RSlider key={k} label={`${label} grow`} value={numberOr(g[k], 0)} min={0} max={30} step={1} format={(x) => `${x}px`}
              onChange={(px) => write(on, { ...g, [k]: px })} changed={numberOr(g[k], 0) > 0} onReset={() => write(on, { ...g, [k]: 0 })} defaultText="0px" />
          ))}
          <p className="field-hint">Pixels of the 512² parse, applied to each region before they are combined, so growing the mouth does not also push the face's outer edge out.</p>
        </div>
      )}
    </div>
  );
}

// React UI 1.0's LinkedPaddingControl: one slider for all four sides until they need to differ.
const SIDES = [['mask_top', 'Top'], ['mask_bottom', 'Bottom'], ['mask_left', 'Left'], ['mask_right', 'Right']];

function Padding() {
  const settings = useStudio((s) => s.settings);
  const defaults = useStudio((s) => s.settingsDefaults);
  const setSettings = useStudio((s) => s.setSettings);
  const values = SIDES.map(([k]) => numberOr(valueOf(settings, k), 0));
  const [linked, setLinked] = useState(() => values.every((v) => v === values[0]));
  const defOf = (k) => numberOr(defaults?.[k], numberOr(FACESWAP_DEFAULTS[k], 0));
  const fmt = (x) => Number(x).toFixed(2);
  const info = 'Grows the face mask beyond the landmark hull. Nearly everyone wants the same value on all four sides; unlink to set them separately (a hat brim, a hand).';
  return (
    <div className="ft-box" data-testid="ft-padding">
      <div className="flex items-center justify-between gap-2">
        <span className="field-label !mb-0">Mask padding</span>
        <button type="button" className={`pv-btn !h-6 !min-w-6 ${linked ? 'on' : ''}`} aria-pressed={linked}
          aria-label={linked ? 'Unlink top, bottom, left and right padding' : 'Link top, bottom, left and right padding'}
          title={linked ? 'Linked: one value for all four sides. Click to unlink.' : 'Unlinked: each side on its own. Click to link.'}
          onClick={() => setLinked((l) => !l)} data-testid="ft-padding-link">
          {linked ? <Link2 size={13} /> : <Unlink2 size={13} />}
        </button>
      </div>
      {linked ? (
        <RSlider label="Padding (all sides)" info={info} value={Math.max(...values)} min={0} max={2} step={0.01} format={fmt}
          onChange={(v) => setSettings(Object.fromEntries(SIDES.map(([k]) => [k, v])))}
          changed={SIDES.some(([k], i) => values[i] !== defOf(k))} onReset={() => setSettings(Object.fromEntries(SIDES.map(([k]) => [k, defOf(k)])))} defaultText={fmt(defOf('mask_top'))} />
      ) : SIDES.map(([k, label], i) => (
        <RSlider key={k} label={`Padding ${label.toLowerCase()}`} value={values[i]} min={0} max={2} step={0.01} format={fmt}
          onChange={(v) => setSettings({ [k]: v })} changed={values[i] !== defOf(k)} onReset={() => setSettings({ [k]: defOf(k) })} defaultText={fmt(defOf(k))} />
      ))}
    </div>
  );
}

function RestorationTiers() {
  const enhancer = useStudio((s) => s.settings?.selected_enhancer);
  const setSettings = useStudio((s) => s.setSettings);
  const ultra = useStudio((s) => s.settings?.ultra_diffusion_refiner);
  const current = restorationTierOf(enhancer, ultra);
  return (
    <div className="st-ctl" role="group" aria-label="Restoration tier">
      <span className="field-label">Restoration tier</span>
      <div className="grid grid-cols-2 gap-1.5">
        {RESTORATION_TIERS.map((t) => (
          <button key={t.id} type="button" className={`ft-tier ${current === t.id ? 'on' : ''}`} aria-pressed={current === t.id} title={t.hint}
            onClick={() => setSettings(t.patch)} data-testid={`ft-tier-${t.id}`}>
            <b>{t.label}</b><span>{t.note}</span>
          </button>
        ))}
      </div>
    </div>
  );
}

function TemporalModes() {
  const settings = useStudio((s) => s.settings);
  const setSettings = useStudio((s) => s.setSettings);
  const effective = useMemo(() => ({ ...FACESWAP_DEFAULTS, ...settings }), [settings]);
  const mode = temporalModeOf(effective);
  return (
    <div className="st-ctl" data-testid="ft-temporal-mode">
      <span className="field-label">Temporal mode</span>
      <div className="ft-seg" role="radiogroup" aria-label="Temporal mode">
        {TEMPORAL_MODES.map((m) => (
          <button key={m.id} type="button" role="radio" aria-checked={mode === m.id} className={mode === m.id ? 'on' : ''} title={m.hint}
            onClick={() => setSettings(temporalPatch(m.id))} data-testid={`ft-temporal-${m.id}`}>{m.label}</button>
        ))}
      </div>
      <div className="field-hint mt-1" data-testid="ft-temporal-note">{mode === 'custom' ? temporalNote(effective) : TEMPORAL_MODES.find((m) => m.id === mode)?.hint}</div>
    </div>
  );
}

const CUSTOM = { parser: ParserRegions, padding: Padding, tiers: RestorationTiers, temporal: TemporalModes };

// ── Sections ─────────────────────────────────────────────────────────────────
export function Items({ items, v }) {
  const render = (list) => list.map((item, i) => {
    if (item.when && !item.when(v)) return null;
    if (item.items) return <SubGroup key={item.group} item={item} render={render} />;
    if (item.custom) { const C = CUSTOM[item.custom]; return <C key={item.custom} />; }
    return <Bound key={item.key || i} item={item} />;
  });
  return <div className="space-y-2.5">{render(items)}</div>;
}

function FineTuneSection({ section }) {
  const settings = useStudio((s) => s.settings);
  const keys = useMemo(() => sectionKeys(section), [section]);
  const v = (k) => valueOf(settings, k);
  return (
    <Section id={section.id} title={section.title} keys={keys} data-testid={`ft-${section.id}`}>
      <Items items={section.items} v={v} />
    </Section>
  );
}

/** Every Fine-tune section, in 1.0's Inspector order. */
export default function FineTunePanels() {
  const filter = useStudioUi((s) => s.filter);
  return (
    <>
      {!filter && <div className="ft-divider" aria-hidden="true">Fine-tune</div>}
      {FINE_TUNE.map((s) => <FineTuneSection key={s.id} section={s} />)}
    </>
  );
}
