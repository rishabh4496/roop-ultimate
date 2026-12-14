import React, { useCallback, useEffect, useRef, useState } from 'react';
import { LayoutDashboard, Focus, Tv, Eye, RotateCcw, PanelLeft, PanelRight, PanelBottom, PanelLeftOpen, PanelRightOpen, ChevronLeft, ChevronRight } from 'lucide-react';
import Viewport from './Viewport';
import Timeline from './Timeline';
import RunDeck from './RunDeck';
import ToolsPanel from './Tools';
import PanelsBar from './panels/PanelsBar';
import { AudioPanel, CastPanel, TargetsPanel, AnglePanel, PeoplePanel, PipelinePanel, LookPanel } from './Panels';
import FineTunePanels from './panels/FineTune';
import ATierPanel from './panels/ATierPanel';
import GradePanel from './panels/GradePanel';
import { Panel } from '../fx/effects';
import { Gutter, useElementSize, useMedia, useWindowHeight } from '../ui/Split';
import { useStudio, currentTarget } from '../engine/studio';

// The studio: cast and media on the left, the viewport and its timeline in the middle, the people,
// render and pipeline on the right. Three columns split by draggable gutters; each side column folds
// to a slim rail and the timeline folds to its transport bar. Sizes and folds persist under
// roop.v2.layout.studio. Under 1280px it stacks to one column and the viewport gets a bottom handle.

const STORE = 'roop.v2.layout.studio';
const RAIL = 44;        // a folded side column
const GUT = 16;         // gutter thickness (replaces the 12px gap)
const MIN_L = 220, MAX_L = 520, MIN_R = 260, MAX_R = 560;
const CENTER_MIN = 420; // the middle column never gets narrower than this
const TL_MIN = 156, TL_DEFAULT = 232, VIEW_MIN = 180, BAR = 28;
const SH_MIN = 200;     // stacked viewport height floor
const REVIEW_R = 480;

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const DEFAULTS = { l: null, r: null, t: null, sh: null, lc: false, rc: false, tc: false };

// Stored values are never trusted: numbers are clamped, anything else falls back to the default.
const num = (v, a, b) => (typeof v === 'number' && Number.isFinite(v) ? Math.round(clamp(v, a, b)) : null);
function load() {
  try {
    const o = JSON.parse(localStorage.getItem(STORE) || 'null');
    if (!o || typeof o !== 'object') return DEFAULTS;
    return { l: num(o.l, MIN_L, MAX_L), r: num(o.r, MIN_R, MAX_R), t: num(o.t, TL_MIN, 2000), sh: num(o.sh, SH_MIN, 4000), lc: o.lc === true, rc: o.rc === true, tc: o.tc === true };
  } catch { return DEFAULTS; }
}

const PRESETS = {
  default: { l: null, r: null, t: null, lc: false, rc: false, tc: false },
  focus: { lc: true, rc: true, tc: false },
  theater: { lc: true, rc: true, tc: true },
  review: { lc: true, rc: false, tc: false, r: REVIEW_R },
};
const presetOf = (p) => {
  if (p.lc && p.rc) return p.tc ? 'theater' : 'focus';
  if (p.lc && !p.rc && !p.tc && p.r === REVIEW_R) return 'review';
  if (!p.lc && !p.rc && !p.tc && p.l == null && p.r == null && p.t == null) return 'default';
  return null;
};
const PRESET_BUTTONS = [
  ['default', 'Default', LayoutDashboard, 'Default layout'],
  ['focus', 'Focus', Focus, 'Focus: viewport and timeline only (F)'],
  ['theater', 'Theater', Tv, 'Theater: viewport as large as it gets, timeline folded to its transport (T)'],
  ['review', 'Review', Eye, 'Review: cast folded, the right column wider'],
];

function Rail({ side, label, Icon, onExpand }) {
  return (
    <aside className={`lay-rail lay-rail-${side}`} data-testid={`rail-${side}`} aria-label={`${label} (folded)`}>
      <button type="button" className="lay-rail-btn" aria-label={`Expand ${label}`} data-tip={`Expand ${label}`} onClick={onExpand}><Icon size={16} /></button>
      <span className="lay-rail-label" aria-hidden="true">{label}</span>
    </aside>
  );
}

export default function Studio({ onOpenLibrary }) {
  const [scrubbing, setScrubbing] = useState(false);
  const target = useStudio(currentTarget);

  const [st, setSt] = useState(load);
  const stRef = useRef(st);
  const prevRef = useRef(null); // the layout Focus / Theater replaced, so pressing it again restores it
  const commit = useCallback((patch) => {
    const next = typeof patch === 'function' ? patch(stRef.current) : { ...stRef.current, ...patch };
    stRef.current = next;
    setSt(next);
  }, []);
  useEffect(() => { try { localStorage.setItem(STORE, JSON.stringify(st)); } catch { /* storage unavailable */ } }, [st]);

  const rootRef = useRef(null);
  const box = useElementSize(rootRef);
  const wide = useMedia('(min-width: 1280px)');
  const is3xl = useMedia('(min-width: 1920px)');
  const winH = useWindowHeight();

  // ── Effective sizes, re-derived from the container so a shrunk window never strands a pane.
  const W = box?.w ?? 1200;
  const H = box?.h ?? 700;
  const lc = wide && st.lc;
  const rc = wide && st.rc;
  const room = W - CENTER_MIN - 2 * GUT;
  const capL = Math.max(MIN_L, Math.min(MAX_L, W * 0.45, room - (rc ? RAIL : MIN_R)));
  const L = lc ? RAIL : Math.round(clamp(st.l ?? (is3xl ? 320 : 280), MIN_L, capL));
  const capR = Math.max(MIN_R, Math.min(MAX_R, W * 0.45, room - L));
  const R = rc ? RAIL : Math.round(clamp(st.r ?? (is3xl ? 380 : 340), MIN_R, capR));
  const maxL = Math.round(Math.max(MIN_L, Math.min(MAX_L, W * 0.45, room - (rc ? RAIL : R))));
  const maxR = Math.round(Math.max(MIN_R, Math.min(MAX_R, W * 0.45, room - (lc ? RAIL : L))));
  const maxT = Math.max(TL_MIN, H - BAR - 8 - VIEW_MIN - GUT);
  const T = Math.round(clamp(st.t ?? TL_DEFAULT, TL_MIN, maxT));
  const maxSH = Math.max(SH_MIN, winH - 140);
  const SH = Math.round(clamp(st.sh ?? Math.max(280, Math.round(winH * 0.56)), SH_MIN, maxSH));

  // ── Presets. Focus and Theater toggle.
  const applyPreset = useCallback((name) => {
    const cur = stRef.current;
    const now = presetOf(cur);
    if ((name === 'focus' || name === 'theater') && now === name) {
      const back = prevRef.current || DEFAULTS;
      prevRef.current = null;
      commit((s) => ({ ...back, sh: s.sh }));
      return;
    }
    if ((name === 'focus' || name === 'theater') && now !== 'focus' && now !== 'theater') prevRef.current = cur;
    else if (name === 'default' || name === 'review') prevRef.current = null;
    commit((s) => ({ ...s, ...PRESETS[name] }));
  }, [commit]);

  useEffect(() => {
    const isWide = () => window.matchMedia('(min-width: 1280px)').matches;
    const onEvent = (e) => {
      const a = e.detail?.action;
      if (typeof a === 'string' && a.startsWith('preset:') && PRESETS[a.slice(7)]) applyPreset(a.slice(7));
      else if (a === 'toggle:left' && isWide()) commit((s) => ({ ...s, lc: !s.lc }));
      else if (a === 'toggle:right' && isWide()) commit((s) => ({ ...s, rc: !s.rc }));
      else if (a === 'toggle:timeline') commit((s) => ({ ...s, tc: !s.tc }));
      else if (a === 'reset') { prevRef.current = null; commit({ ...DEFAULTS }); }
    };
    const onKey = (e) => {
      if (e.defaultPrevented || e.repeat || e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || !isWide()) return;
      const k = e.key.toLowerCase();
      if (k !== 'f' && k !== 't') return;
      const t = e.target;
      if (t instanceof Element && (t.isContentEditable || t.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"])'))) return;
      e.preventDefault();
      applyPreset(k === 'f' ? 'focus' : 'theater');
    };
    window.addEventListener('roop:layout', onEvent);
    window.addEventListener('keydown', onKey);
    return () => { window.removeEventListener('roop:layout', onEvent); window.removeEventListener('keydown', onKey); };
  }, [applyPreset, commit]);

  const active = presetOf({ ...st, lc, rc });
  const vars = { '--lay-l': `${L}px`, '--lay-r': `${R}px`, '--lay-t': `${T}px`, '--lay-sh': `${SH}px` };
  const showTimeline = !!target;

  const viewport = (
    <div className="lay-view" data-testid="viewport-slot">
      <div className="lay-view-fill"><Viewport scrubbing={scrubbing} /></div>
    </div>
  );

  return (
    <div ref={rootRef} className="lay-root" style={vars} data-testid="studio" data-lay-wide={wide ? '1' : '0'}>
      {/* Left: cast, media, and capturing more angles of a person */}
      <div className="lay-col lay-col-left" hidden={lc} data-testid="studio-left">
        <CastPanel onOpenLibrary={onOpenLibrary} />
        <TargetsPanel />
        <AnglePanel />
      </div>
      {lc && <Rail side="left" label="Cast and media" Icon={PanelLeftOpen} onExpand={() => commit({ lc: false })} />}

      {wide && (lc ? <div className="lay-gap lay-g1" /> : (
        <div className="lay-gwrap lay-g1">
          <Gutter axis="x" label="Resize the cast and media column" value={L} min={MIN_L} max={maxL} rootRef={rootRef} cssVar="--lay-l"
            onCommit={(v) => commit({ l: v })} onReset={() => commit({ l: null })} data-testid="gutter-left" />
          <button type="button" className="lay-fold" aria-label="Fold the cast and media column" title="Fold the cast and media column" onClick={() => commit({ lc: true })}><ChevronLeft size={12} /></button>
        </div>
      ))}

      {/* Middle: layout bar, viewport, timeline */}
      <div className="lay-centre">
        {wide && (
          <div className="lay-bar" role="toolbar" aria-label="Studio layout" data-testid="layout-bar">
            <span className="lay-bar-title">Layout</span>
            <div className="lay-seg" role="group" aria-label="Layout presets">
              {PRESET_BUTTONS.map(([id, label, Icon, tip]) => (
                <button key={id} type="button" className={`lay-tool ${active === id ? 'is-on' : ''}`} aria-pressed={active === id} title={tip}
                  onClick={() => applyPreset(id)} data-testid={`layout-preset-${id}`}>
                  <Icon size={13} /><span>{label}</span>
                </button>
              ))}
            </div>
            <div className="lay-seg" role="group" aria-label="Show or fold panels">
              <button type="button" className={`lay-tool lay-tool-icon ${lc ? '' : 'is-on'}`} aria-pressed={!lc} aria-label="Cast and media column" title="Show or fold the cast and media column" onClick={() => commit({ lc: !st.lc })} data-testid="layout-toggle-left"><PanelLeft size={14} /></button>
              <button type="button" className={`lay-tool lay-tool-icon ${st.tc ? '' : 'is-on'}`} aria-pressed={!st.tc} aria-label="Timeline" title="Show or fold the timeline" onClick={() => commit({ tc: !st.tc })} data-testid="layout-toggle-timeline"><PanelBottom size={14} /></button>
              <button type="button" className={`lay-tool lay-tool-icon ${rc ? '' : 'is-on'}`} aria-pressed={!rc} aria-label="Render and tools column" title="Show or fold the render and tools column" onClick={() => commit({ rc: !st.rc })} data-testid="layout-toggle-right"><PanelRight size={14} /></button>
            </div>
            <button type="button" className="lay-tool lay-tool-icon" aria-label="Reset layout" title="Reset layout to the default sizes" onClick={() => { prevRef.current = null; commit({ ...DEFAULTS }); }} data-testid="layout-reset"><RotateCcw size={13} /></button>
          </div>
        )}

        {viewport}

        {!wide ? (
          <Gutter axis="y" label="Resize the viewport height" value={SH} min={SH_MIN} max={maxSH} rootRef={rootRef} cssVar="--lay-sh"
            onCommit={(v) => commit({ sh: v })} onReset={() => commit({ sh: null })} data-testid="gutter-viewport" />
        ) : showTimeline && !st.tc ? (
          <Gutter axis="y" reverse label="Resize the timeline height" value={T} min={TL_MIN} max={maxT} rootRef={rootRef} cssVar="--lay-t"
            onCommit={(v) => commit({ t: v })} onReset={() => commit({ t: null })} data-testid="gutter-timeline" />
        ) : <div className="lay-gap lay-gap-y" />}

        {showTimeline && (
          <Panel className={`lay-tl ${st.tc ? 'is-folded' : ''}`} bodyClass="lay-tl-body px-3 pb-3 pt-2.5" data-testid="timeline-panel">
            <Timeline onScrub={setScrubbing} collapsed={st.tc} onToggleCollapsed={() => commit({ tc: !st.tc })} />
          </Panel>
        )}
      </div>

      {wide && (rc ? <div className="lay-gap lay-g2" /> : (
        <div className="lay-gwrap lay-g2">
          <Gutter axis="x" reverse label="Resize the render and tools column" value={R} min={MIN_R} max={maxR} rootRef={rootRef} cssVar="--lay-r"
            onCommit={(v) => commit({ r: v })} onReset={() => commit({ r: null })} data-testid="gutter-right" />
          <button type="button" className="lay-fold" aria-label="Fold the render and tools column" title="Fold the render and tools column" onClick={() => commit({ rc: true })}><ChevronRight size={12} /></button>
        </div>
      ))}

      {/* Right: render, people, tools, pipeline, look */}
      <div className="lay-col lay-col-right" hidden={rc} data-testid="studio-right">
        <PanelsBar />
        <RunDeck />
        <PeoplePanel />
        <ToolsPanel />
        <PipelinePanel />
        <LookPanel />
        <GradePanel />
        <ATierPanel />
        {target?.frames > 1 && <AudioPanel />}
        <FineTunePanels />
      </div>
      {rc && <Rail side="right" label="Render and tools" Icon={PanelRightOpen} onExpand={() => commit({ rc: false })} />}
    </div>
  );
}
