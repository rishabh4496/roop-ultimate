import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { LayoutDashboard, Focus, Tv, Eye, RotateCcw, PanelLeft, PanelRight, PanelBottom, PanelLeftOpen, PanelRightOpen, ChevronLeft, ChevronRight, ChevronUp, ChevronDown } from 'lucide-react';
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
import { useStyle } from '../ui/workstations';
import StageRack from './StageRack';
import { SH_MIN, PRESETS, defaultsOf, isPreset, loadLayout, presetPatch, sameFolds, saveLayout, solve } from './studioLayout';

const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

// The studio: cast and media, the viewport and its timeline, the people, render and pipeline. Where each region goes is the
// workstation style's map (ui/workstations.js), laid out by CSS grid alone, so changing the style moves the same nodes and
// loses nothing. Each region is sized by a splitter and folds: the side regions to a slim rail, the timeline to its transport.
// Sizes and folds are kept per style. Under 1024px it stacks to one column and the viewport gets a bottom handle.

const PRESET_BUTTONS = [
  ['default', 'Default', LayoutDashboard, 'Default layout'],
  ['focus', 'Focus', Focus, 'Focus: viewport and timeline only (F)'],
  ['theater', 'Theater', Tv, 'Theater: viewport as large as it gets, timeline folded to its transport (T)'],
  ['review', 'Review', Eye, 'Review: cast folded, the right column wider'],
];

function Rail({ side, label, rev, flat, onExpand }) {
  const Icon = rev ? PanelRightOpen : PanelLeftOpen;
  return (
    <aside className={`lay-rail lay-rail-${side} ${flat ? 'is-flat' : ''} ${rev && !flat ? 'tip-left' : ''}`} data-testid={`rail-${side}`} aria-label={`${label} (folded)`}>
      <button type="button" className="lay-rail-btn" aria-label={`Expand ${label}`} data-tip={`Expand ${label}`} onClick={onExpand}><Icon size={16} /></button>
      <span className="lay-rail-label" aria-hidden="true">{label}</span>
    </aside>
  );
}

/** The splitter of a side region, with the button that folds it. */
function SideSplit({ n, label, axis = 'x', rev = false, onFold, ...gutter }) {
  const Icon = axis === 'y' ? (rev ? ChevronDown : ChevronUp) : (rev ? ChevronRight : ChevronLeft);
  return (
    <div className={`lay-gwrap lay-g${n} ${axis === 'y' ? 'lay-gwrap-y' : ''}`}>
      <Gutter axis={axis} reverse={rev} label={`Resize the ${label}`} {...gutter} />
      <button type="button" className="lay-fold" aria-label={`Fold the ${label}`} title={`Fold the ${label}`} onClick={onFold}><Icon size={12} /></button>
    </div>
  );
}

export default function Studio({ onOpenLibrary }) {
  const [scrubbing, setScrubbing] = useState(false);
  const target = useStudio(currentTarget);

  const style = useStyle();
  const [kept, setKept] = useState({});   // sizes and folds by style id, as changed in this session
  const st = useMemo(() => kept[style.id] || loadLayout(style), [kept, style]);
  const stRef = useRef(st);
  useLayoutEffect(() => { stRef.current = st; }, [st]);
  const prevRef = useRef(null); // the layout Focus / Theater replaced, so pressing it again restores it
  useEffect(() => { prevRef.current = null; }, [style]);
  const commit = useCallback((patch) => {
    const next = typeof patch === 'function' ? patch(stRef.current) : { ...stRef.current, ...patch };
    stRef.current = next;
    setKept((all) => ({ ...all, [style.id]: next }));
    saveLayout(style, next);
  }, [style]);

  const rootRef = useRef(null);
  const box = useElementSize(rootRef);
  const wide = useMedia('(min-width: 1024px)');
  const is3xl = useMedia('(min-width: 1920px)');
  const winH = useWindowHeight();

  const lc = wide && st.lc;
  const rc = wide && st.rc;
  const { L, R, T, minL, maxL, minR, maxR, minT, maxT } = solve(style, { ...st, lc, rc }, { W: box?.w ?? 1200, H: box?.h ?? 700, big: is3xl });
  const maxSH = Math.max(SH_MIN, winH - 140);
  const SH = Math.round(clamp(st.sh ?? Math.max(280, Math.round(winH * 0.56)), SH_MIN, maxSH));

  // ── Presets. Focus and Theater toggle.
  const reset = useCallback(() => { prevRef.current = null; commit(defaultsOf(style)); }, [commit, style]);
  const applyPreset = useCallback((name) => {
    const cur = stRef.current;
    const toggles = name === 'focus' || name === 'theater';
    if (toggles && sameFolds(cur, PRESETS[name])) {
      const back = prevRef.current || { ...cur, lc: false, rc: false, tc: false };
      prevRef.current = null;
      commit({ ...back, sh: cur.sh });
      return;
    }
    if (!toggles) prevRef.current = null;
    else if (!sameFolds(cur, PRESETS.focus) && !sameFolds(cur, PRESETS.theater)) prevRef.current = cur;
    commit({ ...cur, ...presetPatch(style, name), sh: cur.sh });
  }, [commit, style]);

  useEffect(() => {
    const isWide = () => window.matchMedia('(min-width: 1024px)').matches;
    const onEvent = (e) => {
      const a = e.detail?.action;
      if (typeof a === 'string' && a.startsWith('preset:') && a.slice(7) in PRESETS) applyPreset(a.slice(7));
      else if (a === 'toggle:left' && isWide()) commit((s) => ({ ...s, lc: !s.lc }));
      else if (a === 'toggle:right' && isWide()) commit((s) => ({ ...s, rc: !s.rc }));
      else if (a === 'toggle:timeline') commit((s) => ({ ...s, tc: !s.tc }));
      else if (a === 'reset') reset();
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
  }, [applyPreset, commit, reset]);

  const vars = { '--lay-grid': style.grid, '--lay-l': `${L}px`, '--lay-r': `${R}px`, '--lay-t': `${T}px`, '--lay-sh': `${SH}px` };
  const showTimeline = !!target;

  const viewport = (
    <div className="lay-view" data-testid="viewport-slot">
      <div className="lay-view-fill"><Viewport scrubbing={scrubbing} /></div>
    </div>
  );

  return (
    <div ref={rootRef} className="lay-root" style={vars} data-testid="studio" data-lay-wide={wide ? '1' : '0'} data-lay-overlay={style.overlay || undefined} data-lay-empty={showTimeline ? undefined : ''}>
      {style.stages && <StageRack />}
      {/* Cast, media, and capturing more angles of a person */}
      <div className="lay-col lay-col-left" hidden={lc} data-testid="studio-left">
        <CastPanel onOpenLibrary={onOpenLibrary} />
        <TargetsPanel />
        <AnglePanel />
      </div>
      {lc && <Rail side="left" label="Cast and media" rev={style.l?.rev} flat={style.l?.axis === 'y'} onExpand={() => commit({ lc: false })} />}

      {wide && !lc && (
        <SideSplit n={1} label="cast and media column" axis={style.l?.axis} rev={style.l?.rev} value={L} min={minL} max={maxL} rootRef={rootRef} cssVar="--lay-l"
          onCommit={(v) => commit({ l: v })} onReset={() => commit({ l: null })} onFold={() => commit({ lc: true })} data-testid="gutter-left" />
      )}

      {/* Layout bar, viewport, timeline */}
      <div className="lay-centre">
        {wide && (
          <div className="lay-bar" role="toolbar" aria-label="Studio layout" data-testid="layout-bar">
            <span className="lay-bar-title">Layout</span>
            <div className="lay-seg" role="group" aria-label="Layout presets">
              {PRESET_BUTTONS.map(([id, label, Icon, tip]) => (
                <button key={id} type="button" className={`lay-tool ${isPreset(style, st, id) ? 'is-on' : ''}`} aria-pressed={isPreset(style, st, id)} title={tip}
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
            <button type="button" className="lay-tool lay-tool-icon" aria-label="Reset layout" title="Reset layout to the default sizes" onClick={reset} data-testid="layout-reset"><RotateCcw size={13} /></button>
          </div>
        )}

        {viewport}

        {!wide ? (
          <Gutter axis="y" label="Resize the viewport height" value={SH} min={SH_MIN} max={maxSH} rootRef={rootRef} cssVar="--lay-sh"
            onCommit={(v) => commit({ sh: v })} onReset={() => commit({ sh: null })} data-testid="gutter-viewport" />
        ) : showTimeline && !st.tc ? (
          <Gutter axis="y" reverse={!!style.t?.rev} label="Resize the timeline height" value={T} min={minT} max={maxT} rootRef={rootRef} cssVar="--lay-t"
            onCommit={(v) => commit({ t: v })} onReset={() => commit({ t: null })} data-testid="gutter-timeline" />
        ) : <div className="lay-gap lay-gap-y" />}

        {showTimeline && (
          <Panel className={`lay-tl ${st.tc ? 'is-folded' : ''}`} bodyClass="lay-tl-body px-3 pb-3 pt-2.5" data-testid="timeline-panel">
            <Timeline onScrub={setScrubbing} collapsed={st.tc} onToggleCollapsed={() => commit({ tc: !st.tc })} />
          </Panel>
        )}
      </div>

      {wide && !rc && (
        <SideSplit n={2} label="render and tools column" rev={style.r?.rev} value={R} min={minR} max={maxR} rootRef={rootRef} cssVar="--lay-r"
          onCommit={(v) => commit({ r: v })} onReset={() => commit({ r: null })} onFold={() => commit({ rc: true })} data-testid="gutter-right" />
      )}

      {/* Render, people, tools, pipeline, look */}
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
      {rc && <Rail side="right" label="Render and tools" rev={style.r?.rev} onExpand={() => commit({ rc: false })} />}
    </div>
  );
}
