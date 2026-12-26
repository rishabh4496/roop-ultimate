import { useId, useState, type ReactNode } from 'react';
import { ChevronRight } from 'lucide-react';

interface Foldable { open?: boolean; defaultOpen?: boolean; onOpenChange?: (open: boolean) => void }
function useFold({ open, defaultOpen = true, onOpenChange }: Foldable): [boolean, () => void] {
  const [own, setOwn] = useState(defaultOpen);
  const now = open ?? own;
  return [now, () => { setOwn(!now); onOpenChange?.(!now); }];
}

export interface PaneProps extends Foldable {
  title: string;
  /** Beside the title: IconButtons, a count. */
  actions?: ReactNode;
  collapsible?: boolean;
  /** 12 px inside. Turn off for lists, pictures and Sections, which bring their own. */
  padded?: boolean;
  className?: string;
  children: ReactNode;
}

/** One pane of the workstation: a title bar and a body that scrolls. Panes meet on hairlines; the parent lays them out. */
export function Pane({ title, actions, collapsible = false, padded = true, className = '', children, ...fold }: PaneProps) {
  const id = useId();
  const [open, toggle] = useFold(fold);
  const shown = open || !collapsible;
  return (
    <section className={`pane ${className}`} aria-labelledby={`${id}t`}>
      <div className="pane-bar">
        <h2 id={`${id}t`}>{collapsible ? <button type="button" className="fold" aria-expanded={open} onClick={toggle}><ChevronRight aria-hidden="true" />{title}</button> : title}</h2>
        {actions}
      </div>
      {shown && <div className="pane-body" data-padded={padded || undefined}>{children}</div>}
    </section>
  );
}

export interface SectionProps extends Foldable { title: string; /** Beside the title: a count, a state, a button. */ aside?: ReactNode; collapsible?: boolean; children: ReactNode }

/** A titled group inside a pane. Give `open` and `onOpenChange` to keep one open at a time; a closed section is not mounted. */
export function Section({ title, aside, collapsible = true, children, ...fold }: SectionProps) {
  const id = useId();
  const [open, toggle] = useFold(fold);
  return (
    <section className="section" aria-labelledby={`${id}t`}>
      <div className="section-bar">
        <h3 id={`${id}t`}>{collapsible ? <button type="button" className="fold" aria-expanded={open} onClick={toggle}><ChevronRight aria-hidden="true" />{title}</button> : title}</h3>
        {aside}
      </div>
      {(open || !collapsible) && <div className="section-body">{children}</div>}
    </section>
  );
}
