import { useId, type KeyboardEvent, type ReactNode } from 'react';

export interface TabsProps<V extends string> { /** What the tabs switch between. */ label: string; tabs: readonly { id: V; label: string; count?: number }[]; value: V; onChange: (id: V) => void; /** At the right end of the bar. */ actions?: ReactNode; /** The open tab's content. */ children: ReactNode; className?: string }

/** A tab bar and the open tab's panel. Arrow keys, Home and End move. */
export function Tabs<V extends string>({ label, tabs, value, onChange, actions, children, className = '' }: TabsProps<V>) {
  const id = useId();
  const move = (e: KeyboardEvent<HTMLDivElement>) => {
    const at = tabs.findIndex((t) => t.id === value);
    const to = { ArrowRight: (at + 1) % tabs.length, ArrowLeft: (at - 1 + tabs.length) % tabs.length, Home: 0, End: tabs.length - 1 }[e.key];
    if (to === undefined) return;
    e.preventDefault();
    onChange(tabs[to].id);
    e.currentTarget.querySelectorAll<HTMLElement>('[role=tab]')[to]?.focus();
  };
  return (
    <div className={`flex min-h-0 min-w-0 flex-col ${className}`}>
      <div className="tabs">
        <div role="tablist" aria-label={label} tabIndex={-1} onKeyDown={move}>
          {tabs.map((t) => (
            <button key={t.id} type="button" role="tab" id={`${id}${t.id}`} aria-selected={t.id === value} aria-controls={`${id}p`} tabIndex={t.id === value ? 0 : -1} onClick={() => onChange(t.id)}>
              {t.label}{t.count !== undefined && <span className="count">{t.count.toLocaleString()}</span>}
            </button>
          ))}
        </div>
        {actions && <div className="flex items-center gap-1">{actions}</div>}
      </div>
      <div role="tabpanel" id={`${id}p`} aria-labelledby={`${id}${value}`} className="min-h-0 flex-1 overflow-auto">{children}</div>
    </div>
  );
}
