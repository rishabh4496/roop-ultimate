import React, { useEffect, useMemo, useRef, useState } from 'react';
import { X, Search, Keyboard } from 'lucide-react';
import { onShell } from './events';
import { shortcutGroups, isTyping } from './shortcuts';

// The keyboard cheat-sheet: `?` (when not typing) or the palette's "Keyboard shortcuts". Rendered
// from shortcuts.js, the same list the palette's hints come from.

function Caps({ chord }) {
  return (
    <span className="inline-flex items-center gap-1">
      {chord.map((k, i) => <kbd key={`${k}-${i}`} className="sh-kbd">{k}</kbd>)}
    </span>
  );
}

export default function ShortcutsOverlay({ screens, disabled }) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState('');
  const box = useRef(null);
  const input = useRef(null);
  const opener = useRef(null);

  useEffect(() => {
    const onKey = (e) => {
      if (disabled || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === '?' && !isTyping(e.target)) { e.preventDefault(); setOpen((o) => !o); }
    };
    window.addEventListener('keydown', onKey);
    const off = onShell((a) => { if (a === 'shortcuts') setOpen(true); });
    return () => { window.removeEventListener('keydown', onKey); off(); };
  }, [disabled]);

  useEffect(() => {
    if (!open) return undefined;
    opener.current = document.activeElement;
    setQ('');
    const t = setTimeout(() => input.current?.focus(), 0);
    return () => { clearTimeout(t); const el = opener.current; if (el instanceof HTMLElement && el.isConnected) el.focus(); };
  }, [open]);

  const groups = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return shortcutGroups(screens)
      .map((g) => ({ ...g, items: g.items.filter((i) => !needle || `${g.title} ${i.label} ${i.keys.map((c) => c.join(' ')).join(' ')}`.toLowerCase().includes(needle)) }))
      .filter((g) => g.items.length);
  }, [screens, q]);

  if (!open) return null;
  const onKeyDown = (e) => {
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); setOpen(false); return; }
    if (e.key !== 'Tab') return;
    const f = box.current?.querySelectorAll('button, input');
    if (!f?.length) return;
    const first = f[0]; const last = f[f.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  };
  return (
    <div className="sh-scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) setOpen(false); }}>
      <div ref={box} className="panel sh-keys" role="dialog" aria-modal="true" aria-label="Keyboard shortcuts" data-testid="shortcuts" onKeyDown={onKeyDown}>
        <div className="sh-keys-head">
          <Keyboard size={16} className="text-[var(--accent-2)]" />
          <h2 className="text-[14px] font-semibold">Keyboard shortcuts</h2>
          <label className="sh-keys-search">
            <Search size={13} aria-hidden="true" />
            <input ref={input} value={q} onChange={(e) => setQ(e.target.value)} placeholder="Filter shortcuts" aria-label="Filter shortcuts" />
          </label>
          <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Close shortcuts" onClick={() => setOpen(false)}><X size={15} /></button>
        </div>
        <div className="sh-keys-body">
          {groups.map((g) => (
            <section key={g.title} className="sh-keys-group" aria-label={g.title}>
              <h3 className="sh-keys-title">{g.title}</h3>
              {g.note && <p className="sh-keys-note">{g.note}</p>}
              <ul>
                {g.items.map((i) => (
                  <li key={i.label + i.keys[0].join('')} className="sh-keys-row">
                    <span className="sh-keys-label">{i.label}{i.note && <span className="sh-keys-itemnote">{i.note}</span>}</span>
                    <span className="sh-keys-caps">
                      {i.keys.map((c, n) => <React.Fragment key={c.join('+')}>{n > 0 && <i aria-hidden="true">/</i>}<Caps chord={c} /></React.Fragment>)}
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          ))}
          {!groups.length && <p className="px-2 py-6 text-center text-[12.5px] text-[var(--fg-faint)]">No shortcut matches “{q}”.</p>}
        </div>
      </div>
    </div>
  );
}
