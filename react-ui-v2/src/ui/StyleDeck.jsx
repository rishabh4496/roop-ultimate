// The workstation style deck: previous / next, and a drawer of twelve static thumbnails.
// Alt+[ and Alt+] step, Alt+S opens the drawer; all three are also visible buttons. Thumbnails are
// static (no running workstation), so the drawer costs nothing while it is closed.
import React, { useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, Palette } from 'lucide-react';
import { WORKSTATIONS, useWorkstation } from './workstations';
import { useFxStore } from '../fx/fxStore';
import { MOTION_MODES, useEffectiveMotion } from '../fx/motionGovernor';
import { isTyping } from '../shell/shortcuts';
import { playDetent } from '../fx/detent';

export default function StyleDeck() {
  const id = useWorkstation((s) => s.id);
  const go = useWorkstation((s) => s.go);
  const choose = useWorkstation((s) => s.choose);
  const [open, setOpen] = useState(false);
  const detentAudio = useFxStore((s) => s.detentAudio);
  const motion = useFxStore((s) => s.motionMode);
  const setFx = useFxStore((s) => s.setFx);
  useEffectiveMotion(); // keeps <html data-motion> in step with the requested mode and reduced motion

  useEffect(() => {
    const onKey = (e) => {
      if (e.defaultPrevented || e.ctrlKey || e.metaKey || isTyping(e.target)) return;
      if (open && e.key === 'Escape') { setOpen(false); return; }
      if (!e.altKey || e.shiftKey) return;
      if (e.code === 'BracketLeft') { e.preventDefault(); go(-1); }
      else if (e.code === 'BracketRight') { e.preventDefault(); go(1); }
      else if (e.code === 'KeyS') { e.preventDefault(); setOpen((o) => !o); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [go, open]);

  const current = WORKSTATIONS.find((w) => w.id === id);
  const pick = (fn) => { fn(); playDetent(); };

  return (
    <section className="ws-deck" aria-label="Workstation style">
      <button type="button" className="btn btn-sm btn-icon" aria-label="Previous style" title="Previous style (Alt+[)"
        onClick={() => pick(() => go(-1))}><ChevronLeft size={14} /></button>
      <button type="button" className="btn btn-sm" aria-expanded={open} aria-controls="ws-drawer"
        title="Style drawer (Alt+S)" onClick={() => setOpen((o) => !o)}>
        <Palette size={13} /> <span className="tnum">{current.id}</span> {current.name}
      </button>
      <button type="button" className="btn btn-sm btn-icon" aria-label="Next style" title="Next style (Alt+])"
        onClick={() => pick(() => go(1))}><ChevronRight size={14} /></button>
      {open && (
        <div id="ws-drawer" className="ws-drawer" role="group" aria-label="Workstation styles">
          {WORKSTATIONS.map((w) => (
            <button key={w.id} type="button" data-workstation={w.id} className="ws-option"
              aria-pressed={w.id === id} onClick={() => pick(() => choose(w.id))}>
              <span className="ws-thumb" aria-hidden="true"><i /><i /><i /><i /></span>
              <span className="ws-option-name">{w.id} {w.name}</span>
            </button>
          ))}
          <label className="ws-row">
            <span>Motion</span>
            <select className="select" value={motion} onChange={(e) => setFx({ motionMode: e.target.value })}>
              {MOTION_MODES.map((m) => <option key={m.id} value={m.id}>{m.label}</option>)}
            </select>
          </label>
          <label className="ws-row">
            <input type="checkbox" checked={detentAudio} onChange={(e) => setFx({ detentAudio: e.target.checked })} />
            <span>Detent sound (off by default)</span>
          </label>
        </div>
      )}
    </section>
  );
}
