// The A-tier engine controls that do not have a canonical Studio home yet. The registry remains the
// source of truth for every field; duplicated controls point to their one rendered home instead.
import React, { useState } from 'react';
import { ChevronDown, Zap } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { sameValue } from '../../engine/presets';
import {
  FIELDS, SECTIONS as ATIER_SECTIONS, gateOpen, hysteresisErrors, patchFor, sliderValue, switchState, switchValue,
} from '../../engine/atier/controls';
import { Section, RSlider, RSelect, RSwitch, useFilterHits } from './ui';
import { matchText, useStudioUi } from './uiStore';
import { valueOf } from './FineTune';

const UNIQUE_KEYS = new Set([
  'detector_scale_pyramid', 'track_hold_distance', 'occlusion_grace_frames',
  'prepass_landmark_filter', 'far_cheek_feather',
]);
export const ATIER_KEYS = FIELDS.filter((field) => UNIQUE_KEYS.has(field.key)).map((field) => field.key);
export const ATIER_LABELS = [
  'A-tier engine', 'Multi-scale detector rescue', 'Hold distance', 'Occlusion grace frames',
  'Bidirectional pre-pass smoothing', 'Extreme-yaw safeguard', 'Acquire distance',
  ...FIELDS.filter((field) => !UNIQUE_KEYS.has(field.key)).map((field) => field.label),
  'Look', 'Pipeline', 'Fine-tune',
];

const decimalsOf = (step) => { const s = String(step ?? ''); return s.includes('.') ? s.split('.')[1].length : 0; };

/** One registry field bound to its setting. */
function FieldControl({ field }) {
  const settings = useStudio((s) => s.settings) || {};
  const def = useStudio((s) => s.settingsDefaults?.[field.key]);
  const meta = useStudio((s) => s.meta);
  const setSettings = useStudio((s) => s.setSettings);
  const raw = settings[field.key] ?? field.fallback;
  const write = (v) => setSettings(patchFor(field.key, v, settings));
  const changed = def !== undefined && !sameValue(field.key, raw, def);
  const reset = def === undefined ? undefined : () => write(def);
  if (field.kind === 'switch') {
    return <RSwitch label={field.label} info={field.hint} checked={switchState(field, raw)} onChange={(on) => write(switchValue(field, on))}
      changed={changed} onReset={reset} defaultText={def === undefined ? undefined : switchState(field, def) ? 'on' : 'off'} testId={`atier-${field.key}`} />;
  }
  if (field.kind === 'select') {
    const list = field.metaList && Array.isArray(meta?.[field.metaList])
      ? meta[field.metaList].filter((e) => e !== 'Adaptive').map((e) => ({ value: e, label: e }))
      : field.options;
    return <RSelect label={field.label} info={field.hint} value={String(raw)} options={list} onChange={write}
      changed={changed} onReset={reset} defaultText={def === undefined ? undefined : String(def)} />;
  }
  const dec = field.integer ? 0 : decimalsOf(field.step);
  const format = (x) => Number(x).toFixed(dec);
  return <RSlider label={field.label} info={field.hint} value={sliderValue(field, raw)} min={field.min} max={field.max} step={field.step}
    format={format} onChange={(v) => write(sliderValue(field, v))} changed={changed} onReset={reset} defaultText={def === undefined ? undefined : format(def)} />;
}

/** Similarity readout of the two identity distances, and the hysteresis state. */
function HysteresisNote() {
  const settings = useStudio((s) => s.settings) || {};
  const acquire = Number(valueOf(settings, 'max_face_distance') ?? 0.75);
  const hold = Number(settings.track_hold_distance ?? 0.95);
  const errors = hysteresisErrors({ max_face_distance: acquire, track_hold_distance: hold });
  return (
    <p className={`st-note ${errors.length ? 'st-note-warn' : ''}`} data-testid="atier-hysteresis">
      Acquire at similarity ≥ {(1 - acquire).toFixed(2)}, hold while ≥ {hold > 0 ? (1 - hold).toFixed(2) : 'off'}.
      {errors.length ? ` ${errors[0]}.` : ' Hold ≥ acquire: one decision cannot flip with frame noise.'}
    </p>
  );
}

const HOMES = {
  pipeline: { section: 'pipeline', testId: 'pipeline', label: 'Pipeline' },
  look: { section: 'look', testId: 'look', label: 'Look' },
  detection: { section: 'detection', testId: 'ft-detection', label: 'Fine-tune · Detection' },
  temporal: { section: 'temporal', testId: 'ft-temporal', label: 'Fine-tune · Temporal' },
  masking: { section: 'masking', testId: 'ft-masking', label: 'Fine-tune · Masking' },
  restoration: { section: 'restoration', testId: 'ft-restoration', label: 'Fine-tune · Restoration & colour' },
  face: { section: 'face', testId: 'ft-face', label: 'Fine-tune · Eyes, mouth & expression' },
  pose: { section: 'pose', testId: 'ft-pose', label: 'Fine-tune · Pose, angle & system' },
};
const HOME_BY_KEY = { blend_ratio: 'look', max_face_distance: 'look', stage4_color_mode: 'pipeline' };
const HOME_BY_REGISTRY_SECTION = {
  detection: 'detection', temporal: 'temporal', geometry: 'pose', masking: 'masking', color: 'restoration', expression: 'face',
};
const homeOf = (field) => HOMES[HOME_BY_KEY[field.key] || HOME_BY_REGISTRY_SECTION[field.section] || 'restoration'];

function SectionJump({ home, count }) {
  const setOpen = useStudioUi((s) => s.setOpen);
  return (
    <button type="button" className="chip !h-6" onClick={() => {
      setOpen(home.section, true);
      requestAnimationFrame(() => document.querySelector(`[data-testid="${home.testId}"]`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }));
    }} title={`Open the canonical ${home.label} controls`}>
      {home.label}{count > 1 ? ` · ${count}` : ''}
    </button>
  );
}

function CanonicalHomes({ fields }) {
  const grouped = new Map();
  fields.forEach((field) => {
    const home = homeOf(field);
    grouped.set(home.section, { home, count: (grouped.get(home.section)?.count || 0) + 1 });
  });
  return (
    <div className="st-note flex flex-wrap items-center gap-1.5" data-testid="atier-canonical-homes">
      Duplicate controls live in <span className="sr-only">the canonical panels</span>
      {[...grouped.values()].map(({ home, count }) => <SectionJump key={home.section} home={home} count={count} />)}
    </div>
  );
}

function Accordion({ section, v }) {
  const [open, setOpen] = useState(false);
  const hits = useFilterHits();
  const inSection = FIELDS.filter((field) => field.section === section.id);
  const fields = inSection.filter((field) => UNIQUE_KEYS.has(field.key) && gateOpen(field.gate, v));
  const duplicates = inSection.filter((field) => !UNIQUE_KEYS.has(field.key) && gateOpen(field.gate, v));
  const hidden = inSection.filter((field) => UNIQUE_KEYS.has(field.key)).length - fields.length;
  const homes = [...new Map(duplicates.map((field) => {
    const home = homeOf(field);
    return [home.section, home.label];
  })).values()];
  const labels = [section.title, ...inSection.map((field) => field.label), ...homes];
  const filtered = !!hits && !hits.titleMatch;
  if (filtered && !labels.some((label) => matchText(hits.query, label))) return null;
  const shown = open || !!hits;
  const custom = section.id === 'detection' ? [HysteresisNote] : [];
  return (
    <div className="ft-group" data-open={shown ? 'true' : 'false'} data-testid={`atier-acc-${section.id}`}>
      <button type="button" className="st-subhead" aria-expanded={shown} title={section.hint} onClick={() => setOpen((o) => !o)}>
        <ChevronDown size={12} className="st-chev" aria-hidden="true" />{section.title}
      </button>
      {shown && (
        <div className="ft-group-body space-y-2.5">
          {fields.map((field) => <FieldControl key={field.key} field={field} />)}
          {custom.map((Component) => <Component key="hysteresis" />)}
          {duplicates.length > 0 && <CanonicalHomes fields={duplicates} />}
          {hidden > 0 && <p className="st-note">{hidden} A-tier-only control{hidden === 1 ? ' is' : 's are'} hidden because the current pipeline does not read them.</p>}
        </div>
      )}
    </div>
  );
}

export default function ATierPanel() {
  const settings = useStudio((s) => s.settings);
  const v = (k) => valueOf(settings, k);
  return (
    <Section id="atier" title="A-tier engine" keys={ATIER_KEYS} data-testid="atier-panel"
      actions={<Zap size={13} className="text-[var(--fg-dim)]" aria-hidden="true" />}>
      <div className="mt-3 space-y-1">
        {ATIER_SECTIONS.map((section) => <Accordion key={section.id} section={section} v={v} />)}
      </div>
    </Section>
  );
}
