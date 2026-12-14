// Stage 6: the A-tier engine panel. Four one-click quality presets on top, then the expert controls in
// collapsible accordions, all rendered from engine/atier/controls.ts (one typed registry: the keys, ranges,
// gates and presets). Each control writes one engine setting through the store's setSettings (POST
// /api/settings, debounced, undoable) exactly as every other Studio control does; presets go through
// engine/presets.js fitToMeta, so an enum value this engine does not offer is dropped, never written.
import React, { useMemo, useRef, useState } from 'react';
import { ChevronDown, Images, RotateCcw, ShieldCheck, ShieldAlert, Zap } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { fitToMeta, sameValue } from '../../engine/presets';
import {
  ATIER_PRESETS, FIELDS, SECTIONS as ATIER_SECTIONS, driftOf, fieldOf, gateOpen, hysteresisErrors, patchFor, sliderValue, switchState, switchValue,
} from '../../engine/atier/controls';
import { notify } from '../../ui/controls';
import { Section, RSlider, RSelect, RSwitch, useFilterHits } from './ui';
import { matchText } from './uiStore';
import { valueOf } from './FineTune';

export const ATIER_KEYS = Array.from(new Set(FIELDS.map((f) => f.key)));
export const ATIER_LABELS = [
  'A-tier presets', 'Realtime Preview', 'A-Tier Cinema', 'Extreme Angle', 'Heavy Occlusion', 'Ultra Fast Batch',
  ...ATIER_SECTIONS.map((s) => s.title), ...FIELDS.map((f) => f.label), 'Multi-angle source', 'DFM model', 'TensorRT precision',
];

const decimalsOf = (step) => { const s = String(step ?? ''); return s.includes('.') ? s.split('.')[1].length : 0; };

// The preset the user last applied, so later edits read as "changed from it" and can be undone in one click.
const PRESET_PREF = 'rop2.atier.preset';
const readChosen = () => { try { return localStorage.getItem(PRESET_PREF) || ''; } catch { return ''; } };
const writeChosen = (id) => { try { localStorage.setItem(PRESET_PREF, id); } catch { /* private mode: the choice lasts this session */ } };
const labelOf = (key) => fieldOf(key)?.label || key.replace(/_/g, ' ');

function PresetRow() {
  const meta = useStudio((s) => s.meta);
  const settings = useStudio((s) => s.settings);
  const setSettings = useStudio((s) => s.setSettings);
  const fitted = useMemo(() => ATIER_PRESETS.map((p) => ({ ...p, ...fitToMeta(p.patch, meta) })), [meta]);
  const [chosen, setChosen] = useState(readChosen);
  const current = fitted.find((p) => p.id === chosen);
  const drift = current && settings ? driftOf(current.patch, (k) => valueOf(settings, k), sameValue) : [];
  const apply = (p) => {
    setSettings(p.patch);
    setChosen(p.id);
    writeChosen(p.id);
    const skipped = p.dropped.map((d) => `${d.key} (${d.why})`);
    notify(`${p.name} applied${skipped.length ? `; skipped ${skipped.join(', ')}` : ''}. Ctrl+Z undoes it.`);
  };
  return (
    <>
      <div className="st-presets at-presets" role="group" aria-label="A-tier presets" data-testid="atier-presets">
        {fitted.map((p) => {
          const active = !!settings && Object.keys(p.patch).length > 0 && driftOf(p.patch, (k) => valueOf(settings, k), sameValue).length === 0;
          const dirty = p.id === chosen && drift.length > 0;
          return (
            <button key={p.id} type="button" className="st-preset" aria-pressed={active} title={p.hint}
              onClick={() => apply(p)} data-testid={`atier-preset-${p.id}`} data-dirty={dirty ? 'true' : undefined}>
              <b>{p.name}{p.recommended ? <em className="at-default">default</em> : null}{dirty ? <em className="at-dirty">modified</em> : null}</b>
              <span>{p.hint}</span>
            </button>
          );
        })}
      </div>
      {current && drift.length > 0 && (
        <div className="st-note st-note-warn mt-2 flex items-center gap-2" role="status" data-testid="atier-preset-dirty">
          <span className="min-w-0 flex-1" title={drift.map(labelOf).join(', ')}>
            {drift.length} setting{drift.length === 1 ? '' : 's'} changed from {current.name}: {drift.slice(0, 3).map(labelOf).join(', ')}{drift.length > 3 ? '…' : ''}
          </span>
          <button type="button" className="btn btn-sm" onClick={() => apply(current)} data-testid="atier-preset-reset">
            <RotateCcw size={12} aria-hidden="true" /> Reset to preset
          </button>
        </div>
      )}
    </>
  );
}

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

// ── Custom rows ──────────────────────────────────────────────────────────────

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

/** The cast's multi-angle uploader (POST /api/source/add-folder): several photos of ONE person -> one pose-binned source. */
function MultiAngleSource() {
  const input = useRef(null);
  const busy = useStudio((s) => s.busy === 'sources');
  return (
    <div className="st-ctl" data-testid="atier-multi-angle">
      <span className="field-label">Multi-angle source</span>
      <input ref={input} type="file" accept="image/*" multiple hidden aria-label="Multi-angle source photos"
        onChange={(e) => { useStudio.getState().addSourceSet(Array.from(e.target.files || []).filter((f) => f.type.startsWith('image/'))); e.target.value = ''; }} />
      <button type="button" className="btn btn-sm" disabled={busy} onClick={() => input.current?.click()}>
        <Images size={13} aria-hidden="true" /> {busy ? 'Building…' : 'Add angles of one person'}
      </button>
      <div className="field-hint">Front, three-quarter and profile photos become ONE cast face with a yaw/pitch bank; map it to a person in People.</div>
    </div>
  );
}

/** `dfm:<name>` swappers from /api/meta (models/dfm/*.dfm). Choosing one sets swap_model; none installed = a note, no control. */
function DfmSelector() {
  const models = useStudio((s) => s.meta?.swap_models) || [];
  const current = useStudio((s) => s.settings?.swap_model);
  const fallback = useStudio((s) => s.settingsDefaults?.swap_model) || 'realswap';
  const setSettings = useStudio((s) => s.setSettings);
  const dfm = models.filter((m) => String(m).startsWith('dfm:'));
  if (!dfm.length) {
    return <p className="st-note" data-testid="atier-dfm-none">DFM models: none installed. Import a <code>.dfm</code> file on the Models screen; no restart is needed.</p>;
  }
  const isDfm = String(current || '').startsWith('dfm:');
  const options = [{ value: '', label: `Off (use ${isDfm ? fallback : current || fallback})` }, ...dfm.map((m) => ({ value: m, label: m.slice(4) }))];
  return <RSelect label="DFM model" value={isDfm ? current : ''} options={options}
    onChange={(v) => setSettings({ swap_model: v || fallback })} info="A DeepFaceLive model replaces the swapper; it goes through the same tracking, matte, colour and restorers." />;
}

/** TensorRT precision as the engine reports it: read-only (changing it rebuilds engines on the next launch, in Settings). */
function TrtIndicator() {
  const meta = useStudio((s) => s.meta) || {};
  const precision = useStudio((s) => s.settings?.trt_precision) || 'mixed';
  const active = !!meta.tensorrt_active;
  const safe = !active || precision === 'mixed' || precision === 'fp32';
  const Icon = safe ? ShieldCheck : ShieldAlert;
  const text = !active
    ? `TensorRT not active (${meta.active_provider || meta.admitted_provider || 'CUDA / ORT'}${meta.degradation_reason ? `: ${meta.degradation_reason}` : ''}). Precision does not apply.`
    : precision === 'mixed'
      ? 'TensorRT mixed precision with FP32 safety islands (normalisation ops, XSeg, landmarks and GPEN 256 locked to FP32; PRECISION_POLICY.md).'
      : precision === 'fp32' ? 'TensorRT FP32 throughout.' : `TensorRT ${precision}: no FP32 islands. The unguarded FP16 swapper measured 12.8/255 error (Stage 3).`;
  return (
    <div className={`at-trt ${safe ? 'ok' : 'warn'}`} role="status" data-testid="atier-trt">
      <Icon size={13} aria-hidden="true" /> <span>{text}</span>
    </div>
  );
}

const CUSTOM = {
  detection: [MultiAngleSource, HysteresisNote],
  geometry: [DfmSelector, TrtIndicator],
};

function Accordion({ section, v }) {
  const [open, setOpen] = useState(false);
  const hits = useFilterHits();
  const fields = FIELDS.filter((f) => f.section === section.id && gateOpen(f.gate, v));
  const hidden = FIELDS.filter((f) => f.section === section.id).length - fields.length;
  const labels = [section.title, ...fields.map((f) => f.label)];
  const filtered = !!hits && !hits.titleMatch;
  if (filtered && !labels.some((l) => matchText(hits.query, l))) return null;
  const shown = open || !!hits;
  const custom = CUSTOM[section.id] || [];
  return (
    <div className="ft-group" data-open={shown ? 'true' : 'false'} data-testid={`atier-acc-${section.id}`}>
      <button type="button" className="st-subhead" aria-expanded={shown} title={section.hint} onClick={() => setOpen((o) => !o)}>
        <ChevronDown size={12} className="st-chev" aria-hidden="true" />{section.title}
      </button>
      {shown && (
        <div className="ft-group-body space-y-2.5">
          {fields.map((f) => <FieldControl key={f.key} field={f} />)}
          {custom.map((C, i) => <C key={i} />)}
          {hidden > 0 && <p className="st-note">{hidden} control{hidden === 1 ? ' is' : 's are'} hidden: the current pipeline does not read {hidden === 1 ? 'it' : 'them'}.</p>}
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
      <PresetRow />
      <div className="mt-3 space-y-1">
        {ATIER_SECTIONS.map((s) => <Accordion key={s.id} section={s} v={v} />)}
      </div>
    </Section>
  );
}
