import React, { useEffect, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Search, CornerDownLeft } from 'lucide-react';
import { notify } from './controls';
import { rank, segments } from '../shell/fuzzy';
import { useCommands, GROUP_ORDER } from '../shell/commands';
import { SETTINGS_CATALOG } from '../shell/settingsCatalog';
import { onShell } from '../shell/events';

// ── Command palette: Ctrl+K (Cmd+K) ──
// Every screen, Studio layout and preview action, render control, appearance preference, Settings
// page and (while you type) any engine setting by name. Fuzzy ranking with the match highlighted,
// grouped, recent commands first. Arrows move, Enter runs, Escape closes. An action that cannot run
// right now is listed with the reason instead of being hidden.

const RECENT_KEY = 'roop.v2.shell.recent';
const RECENT_MAX = 8;
const SETTING_PENALTY = 0.5;  // a setting named like a command must not outrank the command
const SETTING_LIMIT = 8;

const loadRecent = () => {
  try {
    const v = JSON.parse(window.localStorage.getItem(RECENT_KEY) || '[]');
    return Array.isArray(v) ? v.filter((x) => typeof x === 'string').slice(0, RECENT_MAX) : [];
  } catch { return []; }
};
const pushRecent = (id) => {
  try { window.localStorage.setItem(RECENT_KEY, JSON.stringify([id, ...loadRecent().filter((x) => x !== id)].slice(0, RECENT_MAX))); } catch { /* storage blocked */ }
};

function Highlight({ text, ranges }) {
  return segments(text, ranges).map((s, i) => (s.hit ? <mark key={i} className="sh-hit">{s.text}</mark> : <React.Fragment key={i}>{s.text}</React.Fragment>));
}

/** [{ title, items: [{ c, ranges }] }] for the query: recent + every group when empty, ranked groups otherwise. */
function buildSections(commands, q) {
  const needle = q.trim();
  if (!needle) {
    const byId = new Map(commands.map((c) => [c.id, c]));
    const recent = loadRecent().map((id) => byId.get(id)).filter(Boolean).slice(0, 5);
    const out = recent.length ? [{ title: 'Recent', items: recent.map((c) => ({ c, ranges: [] })) }] : [];
    GROUP_ORDER.forEach((g) => {
      const items = commands.filter((c) => c.group === g).map((c) => ({ c, ranges: [] }));
      if (items.length) out.push({ title: g, items });
    });
    return out;
  }
  const ranked = [];
  commands.forEach((c) => { const r = rank(needle, c); if (r) ranked.push({ c, ranges: r.ranges, score: r.score }); });
  if (needle.length >= 2) {
    SETTINGS_CATALOG
      .map((s) => ({ s, r: rank(needle, { label: s.label, group: s.section, keywords: [s.key, 'setting'] }) }))
      .filter((x) => x.r)
      .sort((a, b) => b.r.score - a.r.score)
      .slice(0, SETTING_LIMIT)
      .forEach(({ s, r }) => ranked.push({
        c: { id: `setting:${s.key}`, group: 'Settings', label: s.label, hint: s.key, dynamic: true, run: () => { window.location.hash = `#/settings?q=${encodeURIComponent(s.key)}`; } },
        ranges: r.ranges, score: r.score * SETTING_PENALTY,
      }));
  }
  const groups = new Map();
  ranked.forEach((x) => { if (!groups.has(x.c.group)) groups.set(x.c.group, []); groups.get(x.c.group).push(x); });
  return [...groups.entries()]
    .map(([title, items]) => ({ title, items: items.sort((a, b) => b.score - a.score), best: Math.max(...items.map((i) => i.score)) }))
    .sort((a, b) => b.best - a.best);
}

function Palette({ onClose, ...ctx }) {
  const [q, setQ] = useState('');
  const [at, setAt] = useState(0);
  const id = useId();
  const input = useRef(null);
  const list = useRef(null);
  const commands = useCommands(ctx);
  const sections = useMemo(() => buildSections(commands, q), [commands, q]);
  const flat = useMemo(() => sections.flatMap((s) => s.items), [sections]);
  const activeIndex = Math.min(at, flat.length - 1);
  const active = flat[activeIndex];

  useLayoutEffect(() => {
    const opener = document.activeElement;
    const field = input.current;
    field?.focus();
    return () => {
      if (opener instanceof HTMLElement && opener.isConnected &&
          (document.activeElement === field || document.activeElement === document.body)) opener.focus();
    };
  }, []);
  useEffect(() => { list.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' }); }, [activeIndex, q]);

  const run = (it) => {
    const c = it?.c;
    if (!c) return;
    if (c.disabled) { notify(`${c.label}: ${c.disabled}`, 'warn'); return; }
    if (!c.dynamic) pushRecent(c.id);
    onClose();
    c.run();
  };
  let n = -1;
  return (
    <div className="fixed inset-0 z-[150] grid place-items-start justify-center bg-black/60 pt-[10vh] backdrop-blur-[2px]" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div className="panel w-[min(660px,94vw)] overflow-hidden" role="dialog" aria-modal="true" aria-label="Command palette" data-testid="palette">
        <div className="flex items-center gap-2 border-b border-[var(--rule)] px-3">
          <Search size={15} className="text-[var(--fg-faint)]" aria-hidden="true" />
          <input ref={input} className="h-12 flex-1 bg-transparent text-[14px] text-white outline-none" placeholder="Type a screen, an action or a setting…" value={q}
            role="combobox" aria-label="Search commands" aria-expanded="true" aria-controls={id} aria-autocomplete="list"
            aria-activedescendant={active ? `${id}-${activeIndex}` : undefined}
            onChange={(e) => { setQ(e.target.value); setAt(0); }} data-testid="palette-input"
            onKeyDown={(e) => {
              if (e.key === 'Escape') { e.preventDefault(); onClose(); }
              else if (e.key === 'Tab') e.preventDefault(); // The combobox is the dialog's only tab stop.
              else if (e.key === 'ArrowDown') { e.preventDefault(); setAt(Math.max(0, Math.min(flat.length - 1, activeIndex + 1))); }
              else if (e.key === 'ArrowUp') { e.preventDefault(); setAt(Math.max(0, activeIndex - 1)); }
              else if (e.key === 'PageDown') { e.preventDefault(); setAt(Math.max(0, Math.min(flat.length - 1, activeIndex + 8))); }
              else if (e.key === 'PageUp') { e.preventDefault(); setAt(Math.max(0, activeIndex - 8)); }
              else if (e.key === 'Enter') { e.preventDefault(); run(active); }
            }} />
          <kbd className="sh-kbd">Esc</kbd>
        </div>
        <ul id={id} ref={list} role="listbox" aria-label="Commands" className="sh-pal-list">
          {sections.map((s) => (
            <React.Fragment key={s.title}>
              <li role="presentation" className="sh-pal-group">{s.title}</li>
              {s.items.map((it) => {
                n += 1;
                const i = n;
                const c = it.c;
                return (
                  <li key={`${s.title}-${c.id}`} id={`${id}-${i}`} role="option" aria-selected={i === activeIndex} aria-disabled={!!c.disabled || undefined}
                    onMouseMove={() => { if (activeIndex !== i) setAt(i); }} onClick={() => run(it)} data-testid="palette-item"
                    className={`sh-pal-item ${i === activeIndex ? 'is-active' : ''} ${c.disabled ? 'is-disabled' : ''}`}>
                    <span className="min-w-0 flex-1 truncate text-white"><Highlight text={c.label} ranges={it.ranges} /></span>
                    {c.disabled && <span className="sh-pal-note truncate">{c.disabled}</span>}
                    {!c.disabled && c.state && <span className="sh-pal-state">{c.state}</span>}
                    {!c.disabled && c.hint && <kbd className="sh-kbd">{c.hint}</kbd>}
                    {i === activeIndex && !c.disabled && <CornerDownLeft size={12} className="shrink-0 text-[var(--fg-faint)]" aria-hidden="true" />}
                  </li>
                );
              })}
            </React.Fragment>
          ))}
          {!flat.length && <li role="presentation" className="px-3 py-6 text-center text-[12.5px] text-[var(--fg-faint)]">Nothing matches “{q}”.</li>}
        </ul>
        <div className="sh-pal-foot" aria-hidden="true">
          <span><kbd className="sh-kbd">↑</kbd> <kbd className="sh-kbd">↓</kbd> move</span>
          <span><kbd className="sh-kbd">Enter</kbd> run</span>
          <span className="ml-auto">{flat.length} result{flat.length === 1 ? '' : 's'}</span>
        </div>
      </div>
    </div>
  );
}

export default function CommandPalette(props) {
  const [open, setOpen] = useState(false);
  useEffect(() => {
    const onKey = (e) => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && e.key.toLowerCase() === 'k') { e.preventDefault(); setOpen((o) => !o); }
    };
    window.addEventListener('keydown', onKey);
    const off = onShell((a) => { if (a === 'palette') setOpen(true); });
    return () => { window.removeEventListener('keydown', onKey); off(); };
  }, []);
  return open ? <Palette {...props} onClose={() => setOpen(false)} /> : null;
}
