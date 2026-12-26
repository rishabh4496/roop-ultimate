import { useId, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from 'react';
import type { LucideIcon } from 'lucide-react';

/** Spread this on the Button or IconButton that opens the popover. */
export interface PopoverTrigger { popoverTarget: string; 'aria-expanded': boolean; 'aria-haspopup': 'dialog' | 'menu'; style: CSSProperties }
export interface PopoverProps {
  label: string;
  /** `trigger={(t) => <IconButton {...t} icon={Bell} label="Notices" />}` */
  trigger: (props: PopoverTrigger) => ReactNode;
  /** Mounted only while open. */
  children: (close: () => void) => ReactNode;
  role?: 'dialog' | 'menu';
  /** Which edges line up with the button. */
  align?: 'start' | 'end';
  side?: 'below' | 'above';
  onOpenChange?: (open: boolean) => void;
  onKeyDown?: (e: KeyboardEvent<HTMLDivElement>) => void;
}

/** A small panel beside its button. The browser's popover: it closes on Escape or a press outside, and focus goes back. */
export function Popover({ label, trigger, children, role = 'dialog', align = 'end', side = 'below', onOpenChange, onKeyDown }: PopoverProps) {
  const id = useId();
  const anchor = `--${id.replace(/\W/g, '')}`;
  const [open, setOpen] = useState(false);
  return (
    <>
      {trigger({ popoverTarget: id, 'aria-expanded': open, 'aria-haspopup': role, style: { anchorName: anchor } })}
      {/* oxlint-disable-next-line jsx-a11y/no-static-element-interactions -- the role is one of two, both interactive */}
      <div id={id} popover="auto" role={role} aria-label={label} tabIndex={-1} className="pop glass" onKeyDown={onKeyDown}
        style={{ positionAnchor: anchor, positionArea: `${side === 'below' ? 'bottom' : 'top'} ${align === 'end' ? 'span-left' : 'span-right'}` }}
        onBeforeToggle={(e) => { if (e.newState === 'open') { setOpen(true); onOpenChange?.(true); } }}
        onToggle={(e) => {
          if (e.newState === 'closed') { setOpen(false); onOpenChange?.(false); return; }
          (e.currentTarget.querySelector<HTMLElement>('[role=menuitem]') ?? e.currentTarget).focus();
        }}>
        {open && children(() => document.getElementById(id)?.hidePopover())}
      </div>
    </>
  );
}

export interface MenuItem { label: string; icon?: LucideIcon; onSelect: () => void; /** Set in red. Still ask first with askFirst(). */ danger?: boolean; disabled?: boolean; /** Why it is disabled, shown under the label. */ why?: string | null; /** The key that does the same. */ hint?: string }
export interface MenuProps extends Pick<PopoverProps, 'label' | 'trigger' | 'align' | 'side'> { /** `'-'` draws a rule. */ items: readonly (MenuItem | '-')[] }

/** Actions behind a button. Up, Down, Home, End and a first letter move; Enter runs. */
export function Menu({ items, ...props }: MenuProps) {
  const move = (e: KeyboardEvent<HTMLDivElement>) => {
    const all = [...e.currentTarget.querySelectorAll<HTMLElement>('[role=menuitem]')];
    const at = all.indexOf(document.activeElement as HTMLElement);
    let to = { ArrowDown: (at + 1) % all.length, ArrowUp: (at - 1 + all.length) % all.length, Home: 0, End: all.length - 1 }[e.key];
    if (to === undefined && e.key.length === 1 && e.key !== ' ' && !e.ctrlKey && !e.metaKey && !e.altKey) {
      const letter = e.key.toLowerCase();
      to = [...all.keys()].map((i) => (at + 1 + i) % all.length).find((i) => all[i].textContent?.trim().toLowerCase().startsWith(letter));
    }
    if (e.key === 'Tab') e.currentTarget.hidePopover();
    if (to === undefined) return;
    e.preventDefault();
    all[to]?.focus();
  };
  return (
    <Popover {...props} role="menu" onKeyDown={move}>
      {(close) => items.map((item, i) => (item === '-' ? <hr key={i} /> : (
        <button key={item.label} type="button" role="menuitem" tabIndex={-1} className="menu-item" data-danger={item.danger && !item.disabled ? '' : undefined} aria-disabled={item.disabled || undefined}
          onClick={() => { if (item.disabled) return; close(); item.onSelect(); }}>
          {item.icon && <item.icon aria-hidden="true" />}
          <span className="min-w-0 flex-1">{item.label}{item.disabled && item.why && <small>{item.why}</small>}</span>
          {item.hint && <kbd className="cap">{item.hint}</kbd>}
        </button>
      )))}
    </Popover>
  );
}
