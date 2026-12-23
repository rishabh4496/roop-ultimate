import React, { useEffect, useMemo, useState } from 'react';
import { Plus, X, Check, Search, Loader2, TriangleAlert } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { notify } from '../../ui/controls';
import { Stage } from './Stage';
import { Popover } from './Toolbar';
import { GRID_KINDS, MAX_PANES, kindOf, labelOf, optionsFor, useGridPrefs } from './grid';
import { SweepControls } from './SweepView';

// The Grid mode: the frame rendered once per chosen variant of ONE setting, up to four panes. The bar
// under the toolbar picks what to compare and which variants; the panes are Stages registered with the
// viewport's PreviewView, so zoom and pan move all of them together and they stay pixel-aligned (the same
// mechanism as Quad). See grid.js for how the panes are rendered.

const FILL = 'absolute inset-0 h-full w-full select-none';

/** Is `value` what the render would use now? (the pane that needs no "Use"). */
function isCurrent(kind, value, settings) {
  if (!settings || kind.id === 'stages') return false;
  if (kind.id === 'upscale') return !!settings.upscale_after_swap && settings.upscale_model_after === value;
  return settings[kind.key] === value;
}

function applyPane(kind, value) {
  const st = useStudio.getState();
  if (kind.id === 'upscale') {
    st.setSettings({ upscale_after_swap: true, upscale_model_after: value });
    notify(`Upscale after swap: ${labelOf(kind, value)}`);
  } else {
    st.setSetting(kind.key, value);
    notify(`${kind.label}: ${value}`);
  }
}

// ── the bar ─────────────────────────────────────────────────────────────────
function AddMenu({ kind, options, chosen, onClose }) {
  const toggle = useGridPrefs((g) => g.toggle);
  const [q, setQ] = useState('');
  const shown = q ? options.filter((v) => labelOf(kind, v).toLowerCase().includes(q.toLowerCase())) : options;
  const full = chosen.length >= MAX_PANES;
  return (
    <Popover onClose={onClose} label={`${kind.label} variants`} className="pv-pop-grid">
      <div className="pv-sub">{kind.label} · {chosen.length} of {MAX_PANES}</div>
      {options.length > 8 && (
        <label className="pv-grid-search">
          <Search size={13} />
          <input className="input" value={q} autoFocus onChange={(e) => setQ(e.target.value)} placeholder="Filter" aria-label={`Filter ${kind.label.toLowerCase()} variants`} data-testid="pv-grid-filter" />
        </label>
      )}
      <div role="menu" className="pv-grid-list" data-testid="pv-grid-menu">
        {shown.map((v) => {
          const on = chosen.includes(v);
          const blocked = !on && full;
          return (
            <button key={v} type="button" role="menuitemcheckbox" aria-checked={on} className="pv-item" disabled={blocked}
              title={blocked ? `At most ${MAX_PANES} panes: remove one first` : undefined}
              onClick={() => { const why = toggle(v); if (why) notify(why, 'warn'); }}>
              <span className="pv-item-ico">{on ? <Check size={13} /> : null}</span>
              <span className="truncate">{labelOf(kind, v)}</span>
            </button>
          );
        })}
        {!shown.length && <div className="pv-grid-none">Nothing matches “{q}”</div>}
      </div>
    </Popover>
  );
}

function BarStatus({ busy, done, total, processing, scrubbing }) {
  const [cls, text] = processing ? ['text-[var(--warn)]', 'render running · paused']
    : scrubbing ? ['text-[var(--fg-dim)]', 'scrubbing']
      : busy ? ['text-[var(--accent-2)]', `${done} of ${total} · rendering…`]
        : ['text-[var(--fg-dim)]', `${done} of ${total} ready`];
  return <span className={`pv-grid-status tnum ${cls}`} aria-live="polite" data-testid="pv-grid-status">{text}</span>;
}

export function GridBar({ status, sweep }) {
  const meta = useStudio((s) => s.meta);
  const settings = useStudio((s) => s.settings);
  const kindId = useGridPrefs((g) => g.kind);
  const sel = useGridPrefs((g) => g.sel);
  const setKind = useGridPrefs((g) => g.setKind);
  const toggle = useGridPrefs((g) => g.toggle);
  const [menu, setMenu] = useState(false);
  const kind = kindOf(kindId);
  const options = optionsFor(kind, meta);
  const chosen = (sel[kind.id] || []).filter((v) => options.includes(v));
  useEffect(() => setMenu(false), [kindId]);

  return (
    <div className="pv-gridbar" role="toolbar" aria-label="Comparison grid" data-testid="pv-gridbar">
      <div className="pv-grp" role="radiogroup" aria-label="Compare">
        {GRID_KINDS.map((k) => (
          <button key={k.id} type="button" role="radio" aria-checked={k.id === kind.id} className={`chip pv-mode ${k.id === kind.id ? 'on' : ''}`}
            onClick={() => setKind(k.id)} title={k.id === 'upscale' ? 'Upscale: the swap preview upscaled by each model'
              : k.id === 'stages' ? 'Stages: the original, the swap alone, the restored swap and the final preview'
              : k.id === 'sweep' ? 'Sweep: two settings x three values each, on the face (nine swaps in one request)'
                : `${k.label}: the frame rendered with each ${k.label.toLowerCase()}`}
            data-testid={`pv-grid-kind-${k.id}`}>{k.label}</button>
        ))}
      </div>
      {kind.id === 'sweep' ? (
        <SweepControls sweep={sweep} processing={status?.processing} scrubbing={status?.scrubbing} />
      ) : (<>
      <div className="pv-grp pv-grid-chosen" aria-label="Panes">
        {chosen.map((v, i) => (
          <span key={v} className={`chip on pv-grid-chip ${isCurrent(kind, v, settings) ? 'pv-grid-cur' : ''}`} data-testid="pv-grid-chip">
            <b>{i + 1}</b><span className="truncate">{labelOf(kind, v)}</span>
            {chosen.length > 1 && (
              <button type="button" className="pv-grid-x" aria-label={`Remove ${labelOf(kind, v)}`} title="Remove this pane"
                onClick={() => toggle(v)}><X size={11} /></button>
            )}
          </span>
        ))}
      </div>
      {status && <BarStatus {...status} />}
      <button type="button" className={`pv-btn pv-grid-add ${menu ? 'on' : ''}`} data-pv-trigger aria-haspopup="dialog" aria-expanded={menu}
        title={`Choose up to ${MAX_PANES} ${kind.label.toLowerCase()} variants`} onClick={() => setMenu((m) => !m)} data-testid="pv-grid-add">
        <Plus size={13} /><span>Variants</span>
      </button>
      {menu && <AddMenu kind={kind} options={options} chosen={chosen} onClose={() => setMenu(false)} />}
      </>)}
    </div>
  );
}

// ── the panes ───────────────────────────────────────────────────────────────
function Elapsed({ startedAt }) {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    const h = setInterval(() => setNow(performance.now()), 100);
    return () => clearInterval(h);
  }, []);
  return <span className="tnum">{((now - startedAt) / 1000).toFixed(1)} s</span>;
}

function PaneStatus({ pane }) {
  if (!pane) return <span className="text-[var(--fg-faint)]">queued</span>;
  if (pane.loading) return <span className="text-[var(--accent-2)] inline-flex items-center gap-1"><Loader2 size={11} className="animate-spin" /><Elapsed startedAt={pane.startedAt} /></span>;
  if (pane.error) return <span className="text-[var(--danger)] inline-flex items-center gap-1"><TriangleAlert size={11} />{pane.error}</span>;
  if (pane.waiting) return <span className="text-[var(--fg-faint)]">waiting for the swap</span>;
  if (pane.src) return <span className="tnum text-[var(--fg-dim)]">{pane.cached ? 'cached' : `${(pane.ms / 1000).toFixed(2)} s`}</span>;
  return <span className="text-[var(--fg-faint)]">queued</span>;
}

/**
 * @param panes  from useGridPanes (keyed by value)
 * @param rawUrl the untouched frame, shown dimmed under a pane that has no picture yet
 * @param activePane ref the snapshot reads (`g0`..`g3`)
 */
export function GridView({ view, nat, kind, values, panes, rawUrl, activePane, paused }) {
  const settings = useStudio((s) => s.settings);
  const n = Math.max(1, Math.min(MAX_PANES, values.length));
  const tags = useMemo(() => values.map((v) => labelOf(kind, v)), [kind, values]);
  return (
    <div className="pv-gridv" data-n={n} data-testid="pv-grid">
      {values.map((v, i) => {
        const p = panes[v];
        const cur = isCurrent(kind, v, settings);
        return (
          <div key={v} className={`pv-pane ${cur ? 'pv-pane-cur' : ''}`} data-pv-pane={`g${i}`} onPointerEnter={() => { activePane.current = `g${i}`; }} data-testid="pv-grid-pane">
            <Stage view={view} nat={nat} className={p?.src && (p.loading || paused) ? 'pv-stale' : ''}>
              {p?.src
                ? <img src={p.src} alt={`${kind.label}: ${tags[i]}`} className={FILL} draggable={false} data-pv-src="swap" />
                : <img src={rawUrl} alt="" className={`${FILL} opacity-30`} draggable={false} data-pv-src="orig" />}
            </Stage>
            {!p?.src && p?.loading && <div className="pv-skel" aria-hidden="true" />}
            <span className="hud pv-pane-tag pv-grid-tag">
              <b className="text-[var(--accent-2)]">{i + 1}</b>
              <span className="truncate text-white">{tags[i]}</span>
              {cur && <span className="badge badge-accent !py-0">in use</span>}
            </span>
            <span className="hud pv-grid-stat" aria-live="polite"><PaneStatus pane={p} /></span>
            {!cur && p?.src && kind.id !== 'stages' && (
              <button type="button" className="chip pv-grid-use" onClick={() => applyPane(kind, v)}
                title={kind.id === 'upscale' ? `Upscale renders after the swap with ${tags[i]}` : `Render with ${tags[i]}`} data-testid="pv-grid-use">
                <Check size={12} /> Use
              </button>
            )}
          </div>
        );
      })}
    </div>
  );
}
