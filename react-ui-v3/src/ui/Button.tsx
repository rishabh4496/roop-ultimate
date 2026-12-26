import type { ComponentProps, MouseEvent, PointerEvent } from 'react';
import { LoaderCircle, type LucideIcon } from 'lucide-react';
import { decorativeAllowed, motionStore } from '@motion3d/motionGovernor';

export interface ButtonProps extends Omit<ComponentProps<'button'>, 'disabled'> {
  /** `key` is the one primary action of a region. `quiet` has no edge until hovered. */
  variant?: 'key' | 'plain' | 'quiet' | 'danger';
  /** 24, 28 or 32 px. A `key` is 32 by default, the others 28. */
  size?: 'sm' | 'md' | 'lg';
  icon?: LucideIcon;
  /** Working on it: the icon turns and presses are ignored. */
  busy?: boolean;
  disabled?: boolean;
  /** Why it is disabled, in words. Shown on hover and focus, and read out. */
  why?: string | null;
  /** A hint while it is enabled. */
  tip?: string;
  /** For a button that stays down. */
  pressed?: boolean;
}

// The primary button leans up to 3 px towards the pointer. Written to the element, so it costs no render.
const lean = (e: PointerEvent<HTMLButtonElement>) => {
  if (!decorativeAllowed(motionStore.getState())) return;
  const box = e.currentTarget.getBoundingClientRect();
  e.currentTarget.style.setProperty('--lean-x', `${(((e.clientX - box.left) / box.width - 0.5) * 6).toFixed(1)}px`);
  e.currentTarget.style.setProperty('--lean-y', `${(((e.clientY - box.top) / box.height - 0.5) * 6).toFixed(1)}px`);
};
const rest = (e: PointerEvent<HTMLButtonElement>) => { e.currentTarget.style.removeProperty('--lean-x'); e.currentTarget.style.removeProperty('--lean-y'); };

/**
 * A push button. Disabled is `aria-disabled`, never the attribute: focus is not lost while it works, and the keyboard can reach
 * the reason.
 */
export function Button({ variant = 'plain', size, icon: Icon, busy = false, disabled = false, why, tip, pressed, onClick, children, className = '', type = 'button', ...others }: ButtonProps) {
  const off = disabled || busy;
  const words = disabled ? why : tip;
  const press = (e: MouseEvent<HTMLButtonElement>) => { if (off) { e.preventDefault(); e.stopPropagation(); } else onClick?.(e); };
  const glyph = busy ? <LoaderCircle className="turning" aria-hidden="true" /> : Icon ? <Icon aria-hidden="true" /> : null;
  return (
    <button {...others} type={type} className={`push ${className}`} data-variant={variant} data-size={size ?? (variant === 'key' ? 'lg' : 'md')} onClick={press}
      aria-disabled={off || undefined} aria-busy={busy || undefined} aria-pressed={pressed} {...(words ? { 'aria-description': words, 'data-tip': words } : {})}
      onPointerMove={variant === 'key' && !off ? lean : undefined} onPointerLeave={variant === 'key' ? rest : undefined}>
      {glyph}{children}
    </button>
  );
}

export interface IconButtonProps extends Omit<ButtonProps, 'aria-label' | 'tip'> { icon: LucideIcon; /** The name. Also its tooltip. */ label: string }

/** A button that is only an icon. The label is required: it is the accessible name and the tooltip. */
export function IconButton({ label, variant = 'quiet', ...props }: IconButtonProps) {
  return <Button {...props} variant={variant} aria-label={label} data-tip={label} data-icon-only="" />;
}
