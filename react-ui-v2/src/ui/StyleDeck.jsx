// The workstation style deck: previous / next, and a drawer of twelve static thumbnails.
// Alt+[ and Alt+] step, Alt+S opens the drawer; the drawer is always a button, the steps are from 1536 px up. Thumbnails are
// static (no running workstation), so the drawer costs nothing while it is closed.
import React, { useEffect, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Palette } from 'lucide-react';
import { WORKSTATIONS, useWorkstation } from './workstations';
import { useFxStore } from '../fx/fxStore';
import { MOTION_MODES, useEffectiveMotion, useMotionReason } from '../fx/motionGovernor';
import { isTyping } from '../shell/shortcuts';
import { playDetent } from '../fx/detent';

// The style's own layout map in miniature, so the picture is the layout and cannot drift from it.
function Map({ w }) {
  const small = { gridTemplate: w.grid, '--lay-l': w.folds ? '5px' : w.l?.over === 'r' ? '20px' : '13px', '--lay-r': w.folds ? '5px' : '16px', '--lay-t': '11px', '--lay-g': '2px', '--lay-vmin': '0px', '--lay-bar': '5px', '--lay-flat': '5px' };
  return (
    <span className="ws-thumb" style={small} aria-hidden="true">
      {['l', 'bar', 'view', 'tl', 'r', ...(w.stages ? ['st'] : [])].map((a) => <i key={a} data-area={a} style={{ gridArea: a }} />)}
    </span>
  );
}

export default function StyleDeck() {
  const id = useWorkstation((s) => s.id);
  const go = useWorkstation((s) => s.go);
  const choose = useWorkstation((s) => s.choose);
  const [open, setOpen] = useState(false);
  const wrap = useRef(null);
  const button = useRef(null);
  const detentAudio = useFxStore((s) => s.detentAudio);
  const motion = useFxStore((s) => s.motionMode);
  const setFx = useFxStore((s) => s.setFx);
  const effective = useEffectiveMotion();
  const why = useMotionReason();

  useEffect(() => {
    const onKey = (e) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || isTyping(e.target)) return;
      if (open && e.key === 'Escape') {
        if (wrap.current?.contains(document.activeElement)) button.current?.focus();
        setOpen(false);
        return;
      }
      if (!e.altKey || e.shiftKey) return;
      if (e.code === 'BracketLeft') { e.preventDefault(); go(-1); }
      else if (e.code === 'BracketRight') { e.preventDefault(); go(1); }
      else if (e.code === 'KeyS') { e.preventDefault(); setOpen((o) => !o); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [go, open]);

  useEffect(() => {
    if (!open) return undefined;
    const onDown = (e) => { if (!wrap.current?.contains(e.target)) setOpen(false); };
    document.addEventListener('pointerdown', onDown);
    return () => document.removeEventListener('pointerdown', onDown);
  }, [open]);

  const current = WORKSTATIONS.find((w) => w.id === id);
  const pick = (fn) => { fn(); playDetent(); };

  return (
    <section ref={wrap} className="ws-deck" aria-label="Workstation style">
      <button type="button" className="btn btn-sm btn-icon max-2xl:!hidden" aria-label="Previous style" title="Previous style (Alt+[)"
        onClick={() => pick(() => go(-1))}><ChevronLeft size={14} /></button>
      <button ref={button} type="button" className="btn btn-sm" aria-expanded={open} aria-controls={open ? 'ws-drawer' : undefined}
        aria-label={`Style drawer: ${current.id} ${current.name}`} title={`${current.name} - style drawer (Alt+S)`} onClick={() => setOpen((o) => !o)}>
        <Palette size={14} /> <span className="max-2xl:hidden"><span className="tnum">{current.id}</span> {current.name}</span>
      </button>
      <button type="button" className="btn btn-sm btn-icon max-2xl:!hidden" aria-label="Next style" title="Next style (Alt+])"
        onClick={() => pick(() => go(1))}><ChevronRight size={14} /></button>
      {open && (
        <div id="ws-drawer" className="ws-drawer" role="group" aria-label="Workstation styles">
          {WORKSTATIONS.map((w) => (
            <button key={w.id} type="button" data-workstation={w.id} className="ws-option"
              aria-pressed={w.id === id} onClick={() => pick(() => choose(w.id))}>
              <Map w={w} />
              <span className="ws-option-name" style={{ fontFamily: w.fonts.sans }}>{w.id} {w.name}</span>
            </button>
          ))}
          <label className="ws-row">
            <span>Motion</span>
            <select className="select" value={motion} onChange={(e) => setFx({ motionMode: e.target.value })}>
              {MOTION_MODES.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          </label>
          {why && (
            <p className="ws-why" role="status" data-testid="motion-why">Now {MOTION_MODES.find((m) => m.id === effective).label}. {why}.</p>
          )}
          <label className="ws-row">
            <input type="checkbox" checked={detentAudio} onChange={(e) => setFx({ detentAudio: e.target.checked })} />
            <span>Detent sound (off by default)</span>
          </label>
        </div>
      )}
    </section>
  );
}
