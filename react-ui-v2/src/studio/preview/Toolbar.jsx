import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import {
  Sparkles, Image as ImageIcon, SplitSquareHorizontal, LayoutGrid, Columns2, Rows2, Maximize, Minimize, Grid3x3, Camera, Copy,
  Pipette, Repeat, Info, ZoomIn, ZoomOut, Ellipsis, Check, Grid2x2, Activity,
} from 'lucide-react';
import { usePvPrefs, anyGuide, ASPECTS, BACKDROPS, FLICKER_HZ, LOUPE_ZOOMS } from './prefs';
import { useStudio } from '../../engine/studio';
import { INSPECT, applyInspect, inspectOf } from './Diagnostics';
import { useViewSel } from './Stage';
import { MAX_PCT, MIN_PCT } from './view';

// The viewport toolbar: modes on the left, zoom, then a row of actions that collapses into a "..." menu
// as the box narrows (lowest-priority actions go first). Every button has a tooltip with its shortcut.

export const MODES = [
  { id: 'swap', label: 'Swap', icon: Sparkles, tip: 'Swap: the rendered result. Hold \\ to peek at the original' },
  { id: 'original', label: 'Original', icon: ImageIcon },
  { id: 'compare', label: 'Compare', icon: SplitSquareHorizontal, tip: 'Compare: split wipe, alpha blend or difference map (Guides and view options)' },
  { id: 'quad', label: 'Quad', icon: LayoutGrid },
  { id: 'reference', label: 'Ref', icon: Columns2 },
  { id: 'grid', label: 'Grid', icon: Grid2x2, tip: 'Grid: this frame with up to four enhancers, mask engines, swappers or upscalers side by side' },
];

const SLOT = 34;
const tip = (label, short) => (short ? `${label} (${short})` : label);

/** A floating panel under the toolbar (or the grid bar). Esc or a press outside closes it. */
export function Popover({ onClose, label, className = '', children }) {
  const ref = useRef(null);
  // Never taller than the room left in the viewport box (it clips overflow).
  useLayoutEffect(() => {
    const el = ref.current;
    const root = el.closest('.pv-root');
    if (root) el.style.maxHeight = `${Math.max(140, root.getBoundingClientRect().bottom - el.getBoundingClientRect().top - 10)}px`;
  }, []);
  useEffect(() => {
    const out = (e) => { if (!ref.current?.contains(e.target) && !e.target.closest?.('[data-pv-trigger]')) onClose(); };
    const esc = (e) => { if (e.key === 'Escape') { e.stopPropagation(); onClose(); } };
    document.addEventListener('pointerdown', out, true);
    document.addEventListener('keydown', esc, true);
    return () => { document.removeEventListener('pointerdown', out, true); document.removeEventListener('keydown', esc, true); };
  }, [onClose]);
  return <div ref={ref} className={`pv-pop ${className}`} role="dialog" aria-label={label}>{children}</div>;
}

function Row({ label, hint, on, onChange, testid }) {
  return (
    <div className="pv-row">
      <span>{label}{hint && <small>{hint}</small>}</span>
      <button type="button" role="switch" aria-checked={on} aria-label={label} className={`switch ${on ? 'on' : ''}`} onClick={() => onChange(!on)} data-testid={testid}><i /></button>
    </div>
  );
}

function Seg({ label, value, options, onChange, testid }) {
  return (
    <div className="pv-seg-row">
      <span className="pv-sub">{label}</span>
      <div className="pv-seg" role="radiogroup" aria-label={label} data-testid={testid}>
        {options.map(([v, text]) => (
          <button key={String(v)} type="button" role="radio" aria-checked={value === v} className="chip" onClick={() => onChange(v)}>{text}</button>
        ))}
      </div>
    </div>
  );
}

function ViewPanel({ onClose }) {
  const p = usePvPrefs();
  const set = p.set;
  return (
    <Popover onClose={onClose} label="Guides and view options" className="pv-pop-view">
      <div data-testid="pv-view-menu">
        <div className="pv-sub">Guides</div>
        <Row label="Show guides" on={p.guidesOn} onChange={(v) => set({ guidesOn: v })} testid="pv-g-master" />
        <Row label="Rule of thirds" on={p.thirds} onChange={(v) => set({ thirds: v })} testid="pv-g-thirds" />
        <Row label="Centre cross" on={p.cross} onChange={(v) => set({ cross: v })} testid="pv-g-cross" />
        <Row label="Action safe" hint="93%" on={p.action} onChange={(v) => set({ action: v })} testid="pv-g-action" />
        <Row label="Title safe" hint="90%" on={p.title} onChange={(v) => set({ title: v })} testid="pv-g-title" />
        <Seg label="Aspect frame" value={p.aspect} onChange={(v) => set({ aspect: v })} testid="pv-g-aspect"
          options={[['off', 'Off'], ...Object.keys(ASPECTS).map((k) => [k, k])]} />
        <div className="pv-sub">Display</div>
        <Seg label="Backdrop" value={p.bg} onChange={(v) => set({ bg: v })} testid="pv-bg"
          options={BACKDROPS.map((b) => [b, b[0].toUpperCase() + b.slice(1)])} />
        <Row label="Face labels" on={p.labels} onChange={(v) => set({ labels: v })} testid="pv-labels" />
        <Row label="Pixel loupe" hint={`${p.loupeZoom}x, L`} on={p.loupe} onChange={(v) => set({ loupe: v })} testid="pv-loupe-toggle" />
        <Seg label="Loupe magnification" value={p.loupeZoom} onChange={(v) => set({ loupeZoom: v })} testid="pv-loupe-zoom"
          options={LOUPE_ZOOMS.map((z) => [z, `${z}x`])} />
        <Row label="Scopes" hint="parade, waveform, vectorscope" on={p.scopes} onChange={(v) => set({ scopes: v })} testid="pv-scopes-row" />
        <Row label="Navigator" hint="when zoomed in" on={p.minimap} onChange={(v) => set({ minimap: v })} testid="pv-minimap-toggle" />
        <Row label="Info overlay" on={p.hud} onChange={(v) => set({ hud: v })} testid="pv-hud-toggle" />
        <div className="pv-sub">Compare</div>
        <Seg label="Compare as" value={p.compare} onChange={(v) => set({ compare: v })} testid="pv-compare-style"
          options={[['wipe', 'Split wipe'], ['blend', 'Alpha blend'], ['diff', 'Difference']]} />
        <Seg label="Wipe divider" value={p.orient} onChange={(v) => set({ orient: v })} testid="pv-orient"
          options={[['v', 'Vertical'], ['h', 'Horizontal']]} />
        <Seg label="Flicker rate" value={p.flickerHz} onChange={(v) => set({ flickerHz: v })} testid="pv-flicker-rate"
          options={FLICKER_HZ.map((h) => [h, `${h} Hz`])} />
      </div>
    </Popover>
  );
}

const PRESETS = [25, 50, 100, 200, 400, 800];

function ZoomPanel({ view, onClose }) {
  const pct = useViewSel(view, (v) => v.info.pct);
  const [text, setText] = useState(String(pct));
  const apply = (e) => {
    e.preventDefault();
    const n = parseFloat(text);
    if (Number.isFinite(n)) view.setPercent(Math.min(MAX_PCT, Math.max(MIN_PCT, n)));
    onClose();
  };
  const run = (fn) => () => { fn(); onClose(); };
  return (
    <Popover onClose={onClose} label="Zoom" className="pv-pop-zoom">
      <form onSubmit={apply} className="pv-zoomform">
        <label htmlFor="pv-zoom-input" className="pv-sub">Zoom %</label>
        <input id="pv-zoom-input" className="input" inputMode="decimal" value={text} autoFocus onFocus={(e) => e.target.select()}
          onChange={(e) => setText(e.target.value)} aria-label="Zoom percent" data-testid="pv-zoom-input" />
        <button type="submit" className="chip on">Set</button>
      </form>
      <div className="pv-presets">
        <button type="button" className="chip" onClick={run(() => view.setMode('fit'))}>Fit</button>
        <button type="button" className="chip" onClick={run(() => view.setMode('fill'))}>Fill</button>
        {PRESETS.map((n) => <button key={n} type="button" className="chip" onClick={run(() => view.setPercent(n))}>{n}%</button>)}
      </div>
    </Popover>
  );
}

export default function Toolbar({ view, previewMode, onMode, fullscreen, canFullscreen, flicker, onFlicker, onSnapshot, onCopy, canCopy, onFullscreen }) {
  const prefs = usePvPrefs();
  const diagView = useStudio((s) => s.diagView);
  const inspect = inspectOf(previewMode, diagView);
  const zmode = useViewSel(view, (v) => v.info.mode);
  const pct = useViewSel(view, (v) => v.info.pct);
  const [menu, setMenu] = useState(null);
  const [tw, setTw] = useState(1000);
  const bar = useRef(null);
  const close = React.useCallback(() => setMenu(null), []);

  useLayoutEffect(() => {
    const el = bar.current;
    const ro = new ResizeObserver(([e]) => setTw(Math.round(e.contentRect.width)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  useEffect(() => { if (fullscreen) setMenu(null); }, [fullscreen]);

  const wipeMode = (previewMode === 'compare' && prefs.compare === 'wipe') || previewMode === 'reference';
  const items = [
    { id: 'fit', label: 'Fit to view', short: '0', text: 'Fit', pressed: zmode === 'fit', prio: 9, run: () => view.setMode('fit') },
    { id: 'z100', label: 'Actual pixels (100%)', short: '1', text: '1:1', pressed: zmode === 'free' && pct === 100, prio: 8, run: () => view.setPercent(100) },
    wipeMode && { id: 'orient', label: prefs.orient === 'v' ? 'Wipe divider: vertical (switch to horizontal)' : 'Wipe divider: horizontal (switch to vertical)', icon: prefs.orient === 'v' ? Columns2 : Rows2, prio: 7, run: () => prefs.set({ orient: prefs.orient === 'v' ? 'h' : 'v' }) },
    previewMode === 'swap' && { id: 'flicker', label: `Flicker original / swap at ${prefs.flickerHz} Hz`, icon: Repeat, pressed: flicker, prio: 3, run: onFlicker },
    { id: 'guides', label: 'Guides and view options', short: 'G toggles guides', icon: Grid3x3, pressed: menu === 'view' || (prefs.guidesOn && anyGuide(prefs)), prio: 7.5, menu: 'view' },
    { id: 'loupe', label: `Pixel loupe (${prefs.loupeZoom}x)`, short: 'L', icon: Pipette, pressed: prefs.loupe, prio: 4, run: () => prefs.toggle('loupe') },
    { id: 'scopes', label: 'Scopes: RGB parade, waveform, vectorscope', icon: Activity, pressed: prefs.scopes, prio: 3.5, run: () => prefs.toggle('scopes') },
    { id: 'snap', label: 'Save the shown frame as PNG', icon: Camera, prio: 6, run: onSnapshot },
    canCopy && { id: 'copy', label: 'Copy the shown frame to the clipboard', icon: Copy, prio: 5, run: onCopy },
    { id: 'hud', label: 'Info overlay', icon: Info, pressed: prefs.hud, prio: 2, run: () => prefs.toggle('hud') },
    canFullscreen && { id: 'fs', label: fullscreen ? 'Exit fullscreen' : 'Fullscreen', short: fullscreen ? 'Esc' : 'Shift F', icon: fullscreen ? Minimize : Maximize, prio: 10, run: onFullscreen },
  ].filter(Boolean);

  // How many fit inline: toolbar width minus modes, diagnostic toggles, zoom group and padding.
  const modesW = tw >= 900 ? 550 : tw >= 760 ? 464 : 254;
  const rest = tw - 16 - modesW - 120 - 12;
  const all = Math.floor(rest / SLOT) >= items.length;
  const slots = all ? items.length : Math.max(0, Math.floor((rest - SLOT) / SLOT));
  const keep = new Set([...items].sort((a, b) => b.prio - a.prio).slice(0, slots).map((i) => i.id));
  const inline = items.filter((i) => keep.has(i.id));
  const folded = items.filter((i) => !keep.has(i.id));

  const trigger = (it) => (it.menu ? () => setMenu((m) => (m === it.menu ? null : it.menu)) : it.run);

  return (
    <div ref={bar} className="pv-tb" role="toolbar" aria-label="Viewport tools" data-testid="pv-toolbar">
      <div className="pv-grp" role="radiogroup" aria-label="Viewport mode">
        {MODES.map((m) => (
          <button key={m.id} type="button" role="radio" aria-checked={previewMode === m.id} aria-label={m.label} title={m.tip || m.label}
            className={`chip pv-mode ${previewMode === m.id ? 'on' : ''}`} onClick={() => onMode(m.id)} data-testid={`mode-${m.id}`}>
            <m.icon size={14} /><span className={tw >= 760 ? '' : 'pv-lbl-off'}>{m.label}</span>
          </button>
        ))}
      </div>
      <div className="pv-grp" role="group" aria-label="Diagnostic overlays" data-testid="pv-inspect">
        {INSPECT.map((m) => (
          <button key={m.id} type="button" role="switch" aria-checked={inspect === m.id} aria-label={m.tip} title={m.tip}
            className={`chip pv-mode ${inspect === m.id ? 'on' : ''}`} onClick={() => applyInspect(m.id)} data-testid={`inspect-${m.id}`}>
            <m.icon size={13} aria-hidden="true" /><span className={tw >= 900 ? '' : 'pv-lbl-off'}>{m.label}</span>
          </button>
        ))}
      </div>
      <div className="pv-grp pv-zoomgrp">
        <button type="button" className="pv-btn" aria-label="Zoom out" title="Zoom out (-)" onClick={() => view.zoomBy(1 / 1.25)}><ZoomOut size={14} /></button>
        <button type="button" className="pv-btn pv-readout" data-pv-trigger aria-label={`Zoom ${pct}%, click to type a value`} aria-haspopup="dialog" aria-expanded={menu === 'zoom'}
          title="Zoom: click to type a percentage or pick a preset (wheel zooms at the cursor, double-click toggles Fit / 100%)"
          onClick={() => setMenu((m) => (m === 'zoom' ? null : 'zoom'))} data-testid="pv-zoom-chip">
          {zmode === 'free' ? `${pct}%` : `${zmode === 'fit' ? 'Fit' : 'Fill'} ${pct}%`}
        </button>
        <button type="button" className="pv-btn" aria-label="Zoom in" title="Zoom in (+)" onClick={() => view.zoomBy(1.25)}><ZoomIn size={14} /></button>
      </div>
      <div className="pv-grp pv-acts">
        {inline.map((it) => (
          <button key={it.id} type="button" className={`pv-btn ${it.pressed ? 'on' : ''}`} aria-label={it.label} title={tip(it.label, it.short)}
            aria-pressed={it.pressed === undefined || it.menu ? undefined : !!it.pressed} aria-haspopup={it.menu ? 'dialog' : undefined}
            data-pv-trigger={it.menu ? '' : undefined} onClick={trigger(it)} data-testid={`pv-${it.id}`}>
            {it.icon ? <it.icon size={14} /> : <span>{it.text}</span>}
          </button>
        ))}
        {folded.length > 0 && (
          <button type="button" className={`pv-btn ${menu === 'more' ? 'on' : ''}`} data-pv-trigger aria-label="More viewport actions" aria-haspopup="menu" aria-expanded={menu === 'more'}
            title="More" onClick={() => setMenu((m) => (m === 'more' ? null : 'more'))} data-testid="pv-more"><Ellipsis size={14} /></button>
        )}
      </div>
      {menu === 'more' && (
        <Popover onClose={close} label="More viewport actions" className="pv-pop-more">
          <div role="menu">
            {folded.map((it) => (
              <button key={it.id} type="button" role="menuitem" className="pv-item" data-pv-trigger={it.menu ? '' : undefined}
                onClick={() => { if (it.menu) setMenu(it.menu); else { it.run(); close(); } }}>
                {it.icon ? <it.icon size={14} /> : <span className="pv-item-ico">{it.text}</span>}
                <span>{it.label}</span>
                {it.short && <kbd>{it.short}</kbd>}
                {it.pressed && !it.menu && <Check size={13} className="pv-item-on" />}
              </button>
            ))}
          </div>
        </Popover>
      )}
      {menu === 'view' && <ViewPanel onClose={close} />}
      {menu === 'zoom' && <ZoomPanel view={view} onClose={close} />}
    </div>
  );
}
