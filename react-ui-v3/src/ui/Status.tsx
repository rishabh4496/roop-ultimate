import type { ReactNode } from 'react';
import { CircleAlert, type LucideIcon } from 'lucide-react';
import { Button } from './Button';
import { ratioOf } from './scale';

export type TallyState = 'program' | 'ready' | 'caution' | 'idle';

/** A light and a word. Red: running or failed. Green: ready or passed. Amber: needs attention. The word is required. */
export function Tally({ state, children, className = '' }: { state: TallyState; children: ReactNode; className?: string }) {
  return <span className={`tally ${className}`} data-state={state}>{children}</span>;
}

/** A quiet count or tag in figures: "12", "FP16". It has no fill. */
export function Badge({ children }: { children: ReactNode }) { return <span className="count">{children}</span>; }

/** A key cap. `<Kbd keys="Ctrl K" />` draws two. */
export function Kbd({ keys }: { keys: string }) {
  return <span className="inline-flex items-center gap-1">{keys.split(' ').map((k) => <kbd key={k} className="cap">{k}</kbd>)}</span>;
}

export interface MeterProps { label: string; /** Null: working, with no total to count to. */ value: number | null; max?: number; /** The figures at the right: "5.2 of 12 GB". */ text?: string; tone?: TallyState; /** `progress` for work that ends, `meter` for a level. */ kind?: 'meter' | 'progress'; className?: string }
/** A level or a progress bar, with its name and figures. */
export function Meter({ label, value, max = 1, text, tone = 'idle', kind = 'meter', className = '' }: MeterProps) {
  const at = value === null ? null : ratioOf(value, 0, max);
  const known = at === null ? {} : { 'aria-valuenow': Math.round(at * 100), 'aria-valuemin': 0, 'aria-valuemax': 100 };
  return (
    <div className={`meter ${className}`} data-tone={tone}>
      <span className="min-w-0 truncate">{label}</span>
      <span className="figures">{text ?? (at === null ? '' : `${Math.round(at * 100)}%`)}</span>
      <div className="meter-track" role={kind === 'progress' || at === null ? 'progressbar' : 'meter'} aria-label={label} aria-valuetext={text} {...known}>
        <span className="meter-fill" data-unknown={at === null ? '' : undefined} style={at === null ? undefined : { transform: `scaleX(${at})` }} />
      </div>
    </div>
  );
}

/** Nothing here yet: say what would be here, and offer the next action. */
export function Empty({ title, icon: Icon, children, action }: { title: string; icon?: LucideIcon; children?: ReactNode; action?: ReactNode }) {
  return <div className="blank">{Icon && <Icon aria-hidden="true" />}<h3>{title}</h3>{children && <p>{children}</p>}{action && <div className="blank-actions">{action}</div>}</div>;
}

/** Something failed: what, the reason as the engine gave it, and a way to try again. */
export function ErrorState({ title, error, onRetry, retrying = false, action }: { title: string; error?: unknown; onRetry?: () => void; retrying?: boolean; action?: ReactNode }) {
  const why = error instanceof Error ? error.message : error ? String(error) : '';
  return (
    <div className="blank" role="alert">
      <CircleAlert aria-hidden="true" />
      <h3>{title}</h3>
      {why && <p>{why}</p>}
      {(onRetry || action) && <div className="blank-actions">{onRetry && <Button busy={retrying} onClick={onRetry}>Try again</Button>}{action}</div>}
    </div>
  );
}

/** Holds the place of `lines` rows while they load, so nothing jumps. */
export function Skeleton({ lines = 3, height = 12, gap = 20, label = 'Loading' }: { lines?: number; height?: number; gap?: number; label?: string }) {
  return (
    <div role="status" className="grid" style={{ gap }}>
      <span className="sr-only">{label}</span>
      {Array.from({ length: lines }, (_, i) => <span key={i} aria-hidden="true" className="bones" style={{ height, width: i % 3 === 2 ? '62%' : '100%' }} />)}
    </div>
  );
}
