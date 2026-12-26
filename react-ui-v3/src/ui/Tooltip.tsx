import { useEffect, useRef, type ReactNode } from 'react';

const GAP = 6;

/** Mounted once by the shell: shows the `data-tip` of whatever the pointer rests on or the keyboard reaches. No React state, so no render. */
export function TooltipLayer() {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const tip = box.current;
    if (!tip) return;
    let timer = 0;
    let on: Element | null = null;
    const hide = () => { clearTimeout(timer); on = null; if (tip.matches(':popover-open')) tip.hidePopover(); };
    const show = (el: Element, wait: number) => {
      if (el === on) return;
      hide();
      on = el;
      timer = window.setTimeout(() => {
        const words = el.getAttribute('data-tip');
        if (!words || !el.isConnected) return;
        tip.textContent = words;
        tip.showPopover();
        const at = el.getBoundingClientRect();
        const own = tip.getBoundingClientRect();
        const left = Math.min(window.innerWidth - own.width - 8, Math.max(8, at.left + (at.width - own.width) / 2));
        const top = at.bottom + GAP + own.height > window.innerHeight - 8 ? at.top - GAP - own.height : at.bottom + GAP;
        tip.style.translate = `${Math.round(left)}px ${Math.round(top)}px`;
      }, wait);
    };
    const find = (t: EventTarget | null) => (t instanceof Element ? t.closest('[data-tip]') : null);
    const over = (e: PointerEvent) => { const el = find(e.target); if (el) show(el, 400); else hide(); };
    const focus = (e: FocusEvent) => { const el = find(e.target); if (el?.matches(':focus-visible')) show(el, 0); };
    const key = (e: KeyboardEvent) => { if (e.key === 'Escape') hide(); };
    const stop = new AbortController();
    const { signal } = stop;
    document.addEventListener('pointerover', over, { signal });
    document.addEventListener('pointerdown', hide, { signal });
    document.addEventListener('focusin', focus, { signal });
    document.addEventListener('focusout', hide, { signal });
    document.addEventListener('keydown', key, { signal });
    document.addEventListener('scroll', hide, { signal, capture: true, passive: true });
    return () => { stop.abort(); hide(); };
  }, []);
  return <div ref={box} popover="manual" className="tip glass" aria-hidden="true" />;
}

/** Explains something that is not a button, such as a cut-off path. Buttons have `tip` and `why` of their own. */
export function Tooltip({ text, children }: { text: string; children: ReactNode }) {
  return <span data-tip={text} className="min-w-0">{children}<span className="sr-only">{text}</span></span>;
}
