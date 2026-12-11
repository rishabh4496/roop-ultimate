import React, { useEffect, useState } from 'react';
import { ArrowLeftRight, Check, RefreshCw, TriangleAlert, Loader2, ScanFace, Eye, Smile } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { notify } from '../../ui/controls';
import { Stage } from './Stage';
import { SWEEP_PARAMS, paramOf, isCategorical, optionsOf, fmtValue, recipeOf, useSweepPrefs } from './sweep';

// The Grid mode's "Sweep 3×3": the axis controls that sit in the grid bar, and the 3x3 itself. The nine
// crops are the same size, so they get their own PreviewView (the Viewport routes the toolbar, the zoom
// keys and the gestures to it while the sweep is up): zoom one tile and all nine follow.

const FILL = 'absolute inset-0 h-full w-full select-none';
const same = (p, a, b) => (isCategorical(p) ? String(a) === String(b) : Number(a) === Number(b));

// ── axis controls (in the grid bar) ─────────────────────────────────────────
function NumberCell({ p, value, onCommit, label }) {
  const [text, setText] = useState(fmtValue(value));
  useEffect(() => setText(fmtValue(value)), [value]);
  const commit = () => { const n = Number(text); if (Number.isFinite(n) && text.trim() !== '') onCommit(n); else setText(fmtValue(value)); };
  return (
    <input className="input pv-sweep-num tnum" type="number" inputMode="decimal" min={p.min} max={p.max} step={p.step} value={text} aria-label={label}
      onChange={(e) => setText(e.target.value)} onBlur={commit} onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); commit(); } }} />
  );
}

function Axis({ k }) {
  const meta = useStudio((s) => s.meta);
  const settings = useStudio((s) => s.settings);
  const ax = useSweepPrefs((p) => p[k]);
  const setParam = useSweepPrefs((p) => p.setParam);
  const setValue = useSweepPrefs((p) => p.setValue);
  const p = paramOf(ax.id);
  const why = p.needs?.(settings);
  const name = k.toUpperCase();
  return (
    <div className="pv-grp pv-sweep-axis" data-testid={`pv-sweep-axis-${k}`}>
      <span className="pv-sweep-ax">{name}</span>
      <select className="input pv-sweep-sel" value={ax.id} onChange={(e) => setParam(k, e.target.value)} aria-label={`${name} parameter`} data-testid={`pv-sweep-param-${k}`}>
        {SWEEP_PARAMS.map((o) => <option key={o.id} value={o.id}>{o.label}</option>)}
      </select>
      {ax.values.map((v, i) => (isCategorical(p) ? (
        <select key={i} className="input pv-sweep-sel pv-sweep-cat" value={v} onChange={(e) => setValue(k, i, e.target.value)} aria-label={`${name} value ${i + 1}`}>
          {optionsOf(p, meta).map((o) => <option key={o} value={o}>{o}</option>)}
        </select>
      ) : (
        <NumberCell key={i} p={p} value={v} label={`${name} value ${i + 1}`} onCommit={(n) => setValue(k, i, n)} />
      )))}
      {why && <span className="pv-sweep-warn" title={`${p.label} ${why}: its tiles will look the same`} data-testid={`pv-sweep-warn-${k}`}><TriangleAlert size={12} /> {why}</span>}
    </div>
  );
}

export function SweepControls({ sweep, processing, scrubbing }) {
  const swapAxes = useSweepPrefs((p) => p.swapAxes);
  const [cls, text] = processing ? ['text-[var(--warn)]', 'render running · paused']
    : scrubbing ? ['text-[var(--fg-dim)]', 'scrubbing']
      : sweep.loading ? ['text-[var(--accent-2)]', 'sweeping 9 tiles…']
        : sweep.error ? ['text-[var(--danger)]', 'failed']
          : sweep.result ? ['text-[var(--fg-dim)]', sweep.cached ? '9 tiles · cached' : `9 tiles · ${(sweep.ms / 1000).toFixed(1)} s`]
            : ['text-[var(--fg-faint)]', 'waiting'];
  return (
    <>
      <div className="pv-sweep-axes">
        <Axis k="x" />
        <button type="button" className="pv-btn" onClick={swapAxes} aria-label="Swap the X and Y axes" title="Swap X and Y" data-testid="pv-sweep-swap"><ArrowLeftRight size={13} /></button>
        <Axis k="y" />
      </div>
      <span className={`pv-grid-status tnum ${cls}`} aria-live="polite" data-testid="pv-grid-status">{text}</span>
      <button type="button" className="pv-btn pv-grid-add" onClick={sweep.rerun} disabled={processing || sweep.loading}
        title="Render the nine tiles again (they re-render on their own when the frame or the axes change)" data-testid="pv-sweep-run">
        <RefreshCw size={13} className={sweep.loading ? 'animate-spin' : ''} /><span>Run</span>
      </button>
    </>
  );
}

// ── the 3x3 ─────────────────────────────────────────────────────────────────
function Elapsed({ startedAt }) {
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => { const h = setInterval(() => setNow(performance.now()), 100); return () => clearInterval(h); }, []);
  return <span className="tnum">{((now - startedAt) / 1000).toFixed(1)} s</span>;
}

export function SweepView({ view, sweep, paused, activePane }) {
  const settings = useStudio((s) => s.settings);
  const prefs = { x: useSweepPrefs((p) => p.x), y: useSweepPrefs((p) => p.y) };
  const [nat, setNat] = useState({ w: 0, h: 0 });
  const res = sweep.result;
  // Headers and Use follow the axes the tiles were MADE with, which lag the controls while a run is due.
  const axes = res?.axes || prefs;
  const px = paramOf(axes.x.id);
  const py = paramOf(axes.y.id);
  const tiles = res?.tiles || [];
  const at = (xi, yi) => tiles.find((t) => t.x_index === xi && t.y_index === yi);
  const fc = res?.face_coordinates || null;

  const onNat = (e) => {
    const { naturalWidth: w, naturalHeight: h } = e.currentTarget;
    if (!w || !h) return;
    setNat((n) => (n.w === w && n.h === h ? n : { w, h }));
    view.setNat(w, h);
  };
  // A new sweep starts at Fit.
  useEffect(() => { view.setMode('fit'); }, [res, view]);

  const focus = (pt) => {
    if (!pt || !nat.w) { view.setMode('fit'); return; }
    view.zoomTo(view.limits().fit * 2.6);
    view.panTo(pt[0] / nat.w, pt[1] / nat.h);
  };
  const eyes = fc?.eyes ? [(fc.eyes.left[0] + fc.eyes.right[0]) / 2, (fc.eyes.left[1] + fc.eyes.right[1]) / 2] : null;
  const mouth = fc?.mouth?.center || null;

  const apply = (t) => {
    const recipe = recipeOf(t, axes.x, axes.y);
    useStudio.getState().setSettings(recipe);
    notify(`${px.label} ${fmtValue(t.x_value)} · ${py.label} ${fmtValue(t.y_value)}`);
  };
  const stale = sweep.loading || paused;

  return (
    <div className="pv-sweep" data-testid="pv-sweep">
      <div className="pv-sweep-corner">
        <button type="button" className="pv-btn" onClick={() => focus(null)} aria-label="Fit the face crop" title="Fit the face crop" data-testid="pv-sweep-focus-face"><ScanFace size={13} /></button>
        <button type="button" className="pv-btn" onClick={() => focus(eyes)} disabled={!eyes} aria-label="Zoom on the eyes" title="Zoom on the eyes"><Eye size={13} /></button>
        <button type="button" className="pv-btn" onClick={() => focus(mouth)} disabled={!mouth} aria-label="Zoom on the mouth" title="Zoom on the mouth"><Smile size={13} /></button>
      </div>
      {[0, 1, 2].map((xi) => (
        <div key={`x${xi}`} className="pv-sweep-head" style={{ gridColumn: xi + 2, gridRow: 1 }} data-testid="pv-sweep-colhead">
          <span className="text-[var(--fg-faint)]">{px.label}</span> <b>{fmtValue(at(xi, 0)?.x_value ?? axes.x.values[xi])}</b>
        </div>
      ))}
      {[0, 1, 2].map((yi) => (
        <div key={`y${yi}`} className="pv-sweep-head pv-sweep-rowhead" style={{ gridColumn: 1, gridRow: yi + 2 }} data-testid="pv-sweep-rowhead">
          <span className="text-[var(--fg-faint)]">{py.label}</span> <b>{fmtValue(at(0, yi)?.y_value ?? axes.y.values[yi])}</b>
        </div>
      ))}
      {[0, 1, 2].flatMap((yi) => [0, 1, 2].map((xi) => {
        const i = yi * 3 + xi;
        const t = at(xi, yi);
        const cur = !!t && same(px, settings?.[px.id], t.x_value) && same(py, settings?.[py.id], t.y_value);
        return (
          <div key={i} className={`pv-pane pv-sweep-tile ${cur ? 'pv-pane-cur' : ''}`} style={{ gridColumn: xi + 2, gridRow: yi + 2 }}
            data-pv-pane={`s${i}`} onPointerEnter={() => { activePane.current = `s${i}`; }} data-testid="pv-sweep-tile">
            <Stage view={view} nat={nat} main={i === 0} className={t && stale ? 'pv-stale' : ''}>
              {t && <img src={t.image} alt={`${px.label} ${fmtValue(t.x_value)}, ${py.label} ${fmtValue(t.y_value)}`} className={FILL} draggable={false} data-pv-src="swap" onLoad={i === 0 ? onNat : undefined} />}
            </Stage>
            {!t && sweep.loading && <div className="pv-skel" aria-hidden="true" />}
            <span className="hud pv-pane-tag pv-sweep-tag"><b className="text-[var(--accent-2)]">{i + 1}</b>{cur && <span className="badge badge-accent !py-0">in use</span>}</span>
            {t && !cur && (
              <button type="button" className="chip pv-grid-use" onClick={() => apply(t)} title={`Use ${px.label} ${fmtValue(t.x_value)} and ${py.label} ${fmtValue(t.y_value)}`} data-testid="pv-sweep-use">
                <Check size={12} /> Use
              </button>
            )}
          </div>
        );
      }))}
      {sweep.loading && !tiles.length && (
        <div className="pv-state pv-sweep-msg" role="status"><Loader2 size={18} className="animate-spin text-[var(--accent-2)]" /><b>Sweeping nine tiles</b><Elapsed startedAt={sweep.startedAt} /></div>
      )}
      {sweep.error && !sweep.loading && (
        <div className="pv-state pv-sweep-msg" role="alert" data-testid="pv-sweep-error">
          <TriangleAlert size={18} className="text-[var(--warn)]" /><b>{sweep.error}</b>
          <button type="button" className="chip on" onClick={sweep.rerun}><RefreshCw size={12} /> Try again</button>
        </div>
      )}
      {res && !fc && <span className="hud pv-sweep-note" data-testid="pv-sweep-noface">no face on this frame: the tiles are the centre of the frame, unswapped</span>}
    </div>
  );
}
