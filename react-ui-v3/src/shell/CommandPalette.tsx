import { Fragment, useEffect, useId, useRef, useState, type KeyboardEvent } from 'react';
import { AnimatePresence } from 'framer-motion';
import { Search } from 'lucide-react';
import schema from '@schema';
import { notify } from '@state/notices';
import { Kbd } from '../ui';
import { Modal } from '../ui/Dialog';
import { paletteSections, recentCommands, registeredCommands, rememberCommand, useRegistry, type Command, type SettingEntry } from './commands';
import { segments } from './fuzzy';
import { showShell, useShell } from './shellStore';

// The engine settings that have a control, by name, from the file the Settings page is made of.
const entries = schema.settings as Record<string, { ui?: { label?: string; section?: string } | null }>;
const SETTINGS: SettingEntry[] = (schema.ui_order as string[]).flatMap((key) => {
  const ui = entries[key]?.ui;
  return ui?.label ? [{ key, label: ui.label, section: ui.section ?? '' }] : [];
});
const close = () => showShell({ palette: false });

function Palette() {
  const id = useId();
  const input = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const [query, setQuery] = useState('');
  const [at, setAt] = useState(0);
  const [recent] = useState(recentCommands);
  const sections = paletteSections(registeredCommands(useRegistry((s) => s.commands)), query, recent, SETTINGS);
  const flat = sections.flatMap((s) => s.items);
  const active = Math.min(at, flat.length - 1);
  useEffect(() => { input.current?.focus(); }, []);
  useEffect(() => { list.current?.querySelector('[aria-selected=true]')?.scrollIntoView({ block: 'nearest' }); }, [active, query]);

  const run = (c: Command | undefined) => {
    if (!c) return;
    if (c.disabled) { notify(`${c.label}: ${c.disabled}`, 'warn'); return; }
    if (!c.id.startsWith('setting:')) rememberCommand(c.id);
    close();
    c.run();
  };
  const key = (e: KeyboardEvent) => {
    const to = { ArrowDown: active + 1, ArrowUp: active - 1, PageDown: active + 8, PageUp: active - 8 }[e.key];
    if (to !== undefined) { e.preventDefault(); setAt(Math.max(0, Math.min(flat.length - 1, to))); }
    if (e.key === 'Enter') { e.preventDefault(); run(flat[active]?.command); }
  };
  const starts = sections.map((_, i) => sections.slice(0, i).reduce((n, s) => n + s.items.length, 0));
  return (
    <Modal className="palette" label="Find a page, an action or a setting" onClose={close}>
      <div className="palette-ask">
        <Search aria-hidden="true" />
        <input ref={input} value={query} placeholder="Find a page, an action or a setting" autoComplete="off" spellCheck={false}
          role="combobox" aria-label="Find a page, an action or a setting" aria-expanded="true" aria-controls={id} aria-autocomplete="list" aria-activedescendant={flat.length ? `${id}${active}` : undefined}
          onChange={(e) => { setQuery(e.target.value); setAt(0); }} onKeyDown={key} data-testid="palette-input" />
        <Kbd keys="Esc" />
      </div>
      <div ref={list} id={id} role="listbox" aria-label="Results" className="palette-list">
        {sections.map((section, s) => (
          <Fragment key={section.title}>
            <h3 role="presentation" className="m-0">{section.title}</h3>
            {section.items.map(({ command: c, ranges }, i) => {
              const n = starts[s] + i;
              return (
                <button key={c.id} type="button" id={`${id}${n}`} role="option" tabIndex={-1} aria-selected={n === active} aria-disabled={c.disabled ? true : undefined} className="palette-item"
                  onMouseMove={() => { if (n !== active) setAt(n); }} onClick={() => run(c)} data-testid="palette-item">
                  <span>{segments(c.label, ranges).map((p, k) => (p.hit ? <mark key={k}>{p.text}</mark> : p.text))}</span>
                  {(c.disabled || c.state) && <small>{c.disabled ?? c.state}</small>}
                  {!c.disabled && c.hint && <Kbd keys={c.hint} />}
                </button>
              );
            })}
          </Fragment>
        ))}
        {!flat.length && <p className="m-0 px-2 py-6 text-text-2">Nothing is called “{query.trim()}”</p>}
      </div>
      <div className="palette-foot" aria-hidden="true"><span><Kbd keys="↑ ↓" /> move</span><span><Kbd keys="Enter" /> run</span><span className="ml-auto count">{flat.length}</span></div>
    </Modal>
  );
}

/** Ctrl+K. Loaded on its first use, because it brings the settings list with it. */
export default function CommandPalette() {
  const open = useShell((s) => s.palette);
  return <AnimatePresence>{open && <Palette />}</AnimatePresence>;
}
