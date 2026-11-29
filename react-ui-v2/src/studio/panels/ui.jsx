// Building blocks of the Studio's side panels: the collapsible, filterable Section; controls that know
// their machine default (a dot when changed, double-click the label or press the reset icon);
// and the small charts of the render deck.
import React, { createContext, useContext, useEffect, useId, useMemo } from 'react';
import { ChevronDown, RotateCcw } from 'lucide-react';
import { Panel } from '../../fx/effects';
import { useStudio } from '../../engine/studio';
import { changedFromDefault, sameValue } from '../../engine/presets';
import { useStudioUi, SECTIONS, sectionHits, matchText } from './uiStore';

const FilterCtx = createContext(null);

/**
 * One filterable control: hidden while the filter is active and neither the section title nor this
 * label matches. Outside a Section (or with no filter) it renders its children untouched.
 */
export function Ctl({ label, children }) {
  const f = useContext(FilterCtx);
  if (f && !f.titleMatch && !matchText(f.query, label)) return null;
  return children;
}

/**
 * A panel section: header button toggles it (open state persisted), the filter can hide it or force it
 * open, and `keys` (settings it owns) drive the "N changed" marker against the machine defaults.
 * `pinned` sections are never hidden by the filter (the Render section while a render runs).
 */
export function Section({ id, title, accent, actions, beam = false, pinned = false, keys, className = '', bodyClass = 'p-3', children, ...rest }) {
  const stored = useStudioUi((s) => s.open[id] !== false);
  const query = useStudioUi((s) => s.filter);
  const toggle = useStudioUi((s) => s.toggle);
  const settings = useStudio((s) => s.settings);
  const defaults = useStudio((s) => s.settingsDefaults);
  const bodyId = useId();
  useEffect(() => { if (keys) useStudio.getState().loadDefaults(); }, [keys]);
  const hits = useMemo(() => sectionHits(query, id), [query, id]);
  const changed = useMemo(() => (keys ? changedFromDefault(settings, defaults, keys) : []), [settings, defaults, keys]);
  if (hits && !hits.any && !pinned) return null;
  const open = hits ? true : stored;
  const label = title ?? SECTIONS[id]?.title ?? id;
  const head = (
    <button type="button" className="st-head" aria-expanded={open} aria-controls={open ? bodyId : undefined} onClick={() => toggle(id)}
      title={open ? `Collapse ${label}` : `Expand ${label}`} data-testid={`section-toggle-${id}`}>
      <ChevronDown size={14} className="st-chev" aria-hidden="true" />
      <span>{label}</span>
      {changed.length > 0 && <span className="st-changed" title={`${changed.length} setting${changed.length === 1 ? '' : 's'} differ${changed.length === 1 ? 's' : ''} from the default`} data-testid={`changed-${id}`}>{changed.length}</span>}
    </button>
  );
  return (
    <FilterCtx.Provider value={hits}>
      <Panel title={head} accent={accent} actions={actions} beam={beam} className={`st-sec ${className}`} bodyClass={open ? bodyClass : 'hidden'} data-open={open ? 'true' : 'false'} {...rest}>
        {open ? <div id={bodyId} className="st-body">{children}</div> : null}
      </Panel>
    </FilterCtx.Provider>
  );
}

// ── Controls with a reset ────────────────────────────────────────────────────
function ResetButton({ label, defaultText, onReset }) {
  return (
    <button type="button" className="st-reset" aria-label="Reset to default" title={`Reset ${label}${defaultText ? ` to ${defaultText}` : ''}`}
      onClick={onReset} data-testid="reset-control"><RotateCcw size={11} aria-hidden="true" /></button>
  );
}

/** Double-clicking the label of a changed control resets it. */
const resetOnLabel = (changed, onReset) => (e) => { if (changed && onReset && e.target.closest?.('label')) onReset(); };

export function RSlider({ label, value, min = 0, max = 1, step = 0.01, onChange, format, hint, changed = false, onReset, defaultText }) {
  const id = useId();
  const v = Number.isFinite(Number(value)) ? Number(value) : min;
  const fill = `${((v - min) / (max - min || 1)) * 100}%`;
  return (
    <Ctl label={label}>
      <div className="st-ctl" data-changed={changed ? 'true' : undefined} onDoubleClick={resetOnLabel(changed, onReset)}>
        <div className="flex items-center justify-between gap-2">
          <label className="field-label !mb-0" htmlFor={id}>{label}</label>
          <span className="flex items-center gap-1">
            {changed && onReset && <ResetButton label={label} defaultText={defaultText} onReset={onReset} />}
            <span className="font-mono text-[11.5px] text-[var(--accent-2)] tnum">{format ? format(v) : v}</span>
          </span>
        </div>
        <input id={id} type="range" className="range" min={min} max={max} step={step} value={v} style={{ '--fill': fill }} onChange={(e) => onChange(Number(e.target.value))} />
        {hint && <div className="field-hint">{hint}</div>}
      </div>
    </Ctl>
  );
}

const asOption = (o) => (typeof o === 'object' ? o : { value: o, label: String(o) });

export function RSelect({ label, value, options = [], onChange, hint, changed = false, onReset, defaultText, className = '' }) {
  const id = useId();
  const grouped = options.length && options.some((o) => o && o.group);
  const flat = (grouped ? options.flatMap((g) => g.options) : options).map(asOption);
  const known = flat.some((o) => String(o.value) === String(value ?? ''));
  return (
    <Ctl label={label}>
      <div className={`st-ctl ${className}`} data-changed={changed ? 'true' : undefined} onDoubleClick={resetOnLabel(changed, onReset)}>
        <div className="mb-1 flex items-center justify-between gap-2">
          <label className="field-label !mb-0" htmlFor={id}>{label}</label>
          {changed && onReset && <ResetButton label={label} defaultText={defaultText} onReset={onReset} />}
        </div>
        <select id={id} className="select" value={value ?? ''} onChange={(e) => onChange(e.target.value)}>
          {!known && value != null && value !== '' && <option value={value}>{String(value)}</option>}
          {grouped
            ? options.map((g) => <optgroup key={g.group} label={g.group}>{g.options.map(asOption).map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}</optgroup>)
            : flat.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>
        {hint && <div className="field-hint mt-1">{hint}</div>}
      </div>
    </Ctl>
  );
}

/** The machine default of `key`, or undefined while it is unknown. */
const useDefault = (key) => useStudio((s) => s.settingsDefaults?.[key]);

/** A slider bound to one setting (read from / written to the store), with its default marker and reset. */
export function SettingSlider({ setting, fallback, label, ...rest }) {
  const value = useStudio((s) => s.settings?.[setting]);
  const set = useStudio((s) => s.setSetting);
  const def = useDefault(setting);
  const shown = value ?? fallback;
  const changed = def !== undefined && !sameValue(setting, shown, def);
  const fmt = rest.format;
  return <RSlider label={label} value={shown} onChange={(v) => set(setting, v)} changed={changed} onReset={() => set(setting, def)} defaultText={fmt && def !== undefined ? fmt(def) : def} {...rest} />;
}

/** A select bound to one setting. */
export function SettingSelect({ setting, fallback, label, ...rest }) {
  const stored = useStudio((s) => s.settings?.[setting]);
  const set = useStudio((s) => s.setSetting);
  const def = useDefault(setting);
  const value = stored ?? fallback;
  const changed = def !== undefined && !sameValue(setting, value, def);
  return <RSelect label={label} value={value} onChange={(v) => set(setting, v)} changed={changed} onReset={() => set(setting, def)} defaultText={def !== undefined ? String(def) : undefined} {...rest} />;
}

// ── Charts ───────────────────────────────────────────────────────────────────
/** A trace of `values` (numbers) as an SVG line + soft area; `mean` draws a dashed reference. */
export function Sparkline({ values, height = 38, mean, label }) {
  const n = values.length;
  const max = Math.max(1e-6, ...values, mean || 0) * 1.1;
  const pts = values.map((v, i) => `${n === 1 ? 50 : (i / (n - 1)) * 100},${height - (v / max) * (height - 3) - 1.5}`);
  const my = mean ? height - (mean / max) * (height - 3) - 1.5 : null;
  return (
    <svg viewBox={`0 0 100 ${height}`} preserveAspectRatio="none" className="st-spark" style={{ height }} role="img" aria-label={label}>
      {n > 1 && <polygon points={`0,${height} ${pts.join(' ')} 100,${height}`} className="st-spark-area" />}
      {my !== null && <line x1="0" x2="100" y1={my} y2={my} className="st-spark-mean" vectorEffect="non-scaling-stroke" />}
      {n > 1 && <polyline points={pts.join(' ')} className="st-spark-line" vectorEffect="non-scaling-stroke" />}
    </svg>
  );
}

/** A used / total meter (GB). Warm above 70 %, hot above 88 %. */
export function Gauge({ label, used, total, unit = 'GB' }) {
  const u = Number(used);
  const t = Number(total);
  if (!(t > 0) || !Number.isFinite(u)) return null;
  const f = Math.min(1, Math.max(0, u / t));
  const tone = f > 0.88 ? 'var(--danger)' : f > 0.7 ? 'var(--warn)' : 'var(--ok)';
  return (
    <div className="st-gauge" role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={Math.round(t * 10) / 10} aria-valuenow={Math.round(u * 10) / 10}>
      <div className="flex items-baseline justify-between font-mono text-[10.5px] text-[var(--fg-dim)]">
        <span>{label}</span><span>{u.toFixed(1)} / {t.toFixed(t >= 100 ? 0 : 1)} {unit}</span>
      </div>
      <div className="bar mt-0.5"><i style={{ width: `${f * 100}%`, background: tone, boxShadow: 'none' }} /></div>
    </div>
  );
}
