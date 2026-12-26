import { useEffect, useId, useLayoutEffect, useRef, type CSSProperties, type KeyboardEvent, type ReactNode } from 'react';
import { AnimatePresence, motion, type TargetAndTransition } from 'framer-motion';
import { X } from 'lucide-react';
import { IconButton } from './Button';

const EASE = [0.2, 0.8, 0.2, 1] as const;
const FOCUSABLE = 'a[href], button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex]:not([tabindex="-1"])';

// Native modal dialogs keep the page behind inert, but Tab can still walk into the browser's own bars. This keeps it inside.
function keepInside(e: KeyboardEvent<HTMLDialogElement>) {
  if (e.key !== 'Tab') return;
  const checkedGroups = new Set<string>();
  for (const r of e.currentTarget.querySelectorAll<HTMLInputElement>('input[type="radio"]:checked[name]')) checkedGroups.add(r.name);
  const all = [...e.currentTarget.querySelectorAll<HTMLElement>(FOCUSABLE)].filter((el) => {
    if (el.tabIndex < 0 || !el.checkVisibility()) return false;
    if (el instanceof HTMLInputElement && el.type === 'radio' && el.name && !el.checked && checkedGroups.has(el.name)) return false;
    return true;
  });
  if (!all.length) { e.preventDefault(); return; }
  const from = document.activeElement;
  const [first, last] = [all[0], all[all.length - 1]];
  if (e.shiftKey ? from === first || from === e.currentTarget : from === last) { e.preventDefault(); (e.shiftKey ? last : first).focus(); }
}

interface ModalProps { onClose: () => void; className: string; from?: TargetAndTransition; children: ReactNode; style?: CSSProperties; role?: 'dialog' | 'alertdialog'; side?: 'left' | 'right'; size?: 'md' | 'lg' | 'xl'; label?: string; labelledBy?: string; describedBy?: string }
/** The bare modal under Dialog, Sheet and the command palette: Escape or a press outside calls onClose, and focus goes back where it was. Mount it inside AnimatePresence. */
export function Modal({ onClose, className, from = { opacity: 0, y: 8 }, children, style, role, side, size, label, labelledBy, describedBy }: ModalProps) {
  const box = useRef<HTMLDialogElement>(null);
  const close = useRef(onClose);
  useEffect(() => { close.current = onClose; }, [onClose]);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    el.showModal();
    el.focus();
    return () => {
      el.close();
      // The button that opened it may be gone (its row was deleted): never leave the keyboard nowhere.
      if (document.activeElement === document.body) document.getElementById('main')?.focus({ preventScroll: true });
    };
  }, []);
  return (
    <motion.dialog ref={box} tabIndex={-1} className={`floating glass ${className}`} style={style} role={role} data-side={side} data-size={size} aria-label={label} aria-labelledby={labelledBy} aria-describedby={describedBy} aria-modal="true"
      initial={from} animate={{ opacity: 1, x: 0, y: 0, transition: { duration: 0.28, ease: EASE } }} exit={{ ...from, transition: { duration: 0.09, ease: EASE } }}
      onCancel={(e) => { if (e.target === e.currentTarget) { e.preventDefault(); close.current(); } }}
      onClose={(e) => { if (e.target === e.currentTarget && !box.current?.open) close.current(); }}
      onMouseDown={(e) => { if (e.target === e.currentTarget && outside(e.currentTarget, e.clientX, e.clientY)) close.current(); }}
      onKeyDown={keepInside}>
      {children}
    </motion.dialog>
  );
}
const outside = (el: Element, x: number, y: number) => { const r = el.getBoundingClientRect(); return x < r.left || x > r.right || y < r.top || y > r.bottom; };

interface Framed { open: boolean; /** Escape, the cross, or a press outside. */ onClose: () => void; title: string; children: ReactNode; /** Buttons, right-aligned, the primary one last. */ footer?: ReactNode }
const Inside = ({ id, title, onClose, children, footer }: Omit<Framed, 'open'> & { id: string }) => (
  <>
    <div className="floating-bar"><h2 id={id}>{title}</h2><IconButton icon={X} label="Close" onClick={onClose} /></div>
    <div className="floating-body">{children}</div>
    {footer && <div className="floating-foot">{footer}</div>}
  </>
);

/** A modal in the middle. For a question before something destructive use askFirst(), not this. */
export function Dialog({ open, size = 'md', ...props }: Framed & { size?: 'md' | 'lg' | 'xl' }) {
  const id = useId();
  return <AnimatePresence>{open && <Modal className="dialog" size={size} onClose={props.onClose} labelledBy={id}><Inside {...props} id={id} /></Modal>}</AnimatePresence>;
}

/** A drawer from the side, for the bin and the inspector under 1100 px and for long forms. */
export function Sheet({ open, side = 'right', width = 400, ...props }: Framed & { side?: 'left' | 'right'; width?: number }) {
  const id = useId();
  return (
    <AnimatePresence>
      {open && <Modal className="sheet" side={side} style={{ '--sheet-width': `${width}px` } as CSSProperties} from={{ opacity: 0, x: side === 'left' ? -24 : 24 }} onClose={props.onClose} labelledBy={id}><Inside {...props} id={id} /></Modal>}
    </AnimatePresence>
  );
}
