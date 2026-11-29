import { useEffect, useRef } from 'react';

// Viewport shortcuts. They act while the pointer is over the viewport or focus is inside it, and never
// while typing. Space is the timeline's play/pause, so over the viewport it is held back: a tap still
// plays/pauses (replayed on release), holding it turns a drag into a pan.

const TYPING = 'input,textarea,select,[contenteditable]:not([contenteditable="false"]),[role="slider"],[role="separator"],[role="dialog"]';
const ACTIVATES = 'button,[role="button"],a[href],summary';
let replaying = false;

const KEYS = {
  0: 'fit', 9: 'fill', 1: 'zoom100', 2: 'zoom200', 4: 'zoom400',
  '+': 'zoomin', '=': 'zoomin', '-': 'zoomout', _: 'zoomout',
  f: 'fullscreen', l: 'loupe', g: 'guides',
};

export const isBackslash = (e) => e.key === '\\' || e.code === 'Backslash';

/**
 * @param rootRef the viewport root
 * @param space   ref `{ held, used }` shared with the gesture hook
 * @param onAction(action)  runs a named action (see Viewport)
 * @param onPeek(bool)      the hold-to-peek key
 */
export function useViewportKeys(rootRef, space, onAction, onPeek) {
  const hover = useRef(false);
  const latest = useRef({ onAction, onPeek });
  useEffect(() => { latest.current = { onAction, onPeek }; });

  useEffect(() => {
    const root = rootRef.current;
    const active = () => hover.current || root.contains(document.activeElement);
    const enter = () => { hover.current = true; };
    const leave = () => { hover.current = false; };
    root.addEventListener('pointerenter', enter);
    root.addEventListener('pointerleave', leave);

    const spaceDown = (e) => {
      if (replaying || e.code !== 'Space' || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.target.closest?.(`${TYPING},${ACTIVATES}`) || !active()) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      if (!e.repeat && !space.current.held) space.current = { held: true, used: false };
    };
    const spaceUp = (e) => {
      if (e.code !== 'Space' || !space.current.held) return;
      const { used } = space.current;
      space.current = { held: false, used: false };
      e.preventDefault();
      if (!used) {
        replaying = true;
        try { document.body.dispatchEvent(new KeyboardEvent('keydown', { key: ' ', code: 'Space', bubbles: true, cancelable: true })); } finally { replaying = false; }
      }
    };
    const down = (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.(TYPING) || !active()) return;
      if (isBackslash(e)) { if (!e.repeat) latest.current.onPeek(true); e.preventDefault(); return; }
      const action = KEYS[e.key?.toLowerCase()];
      // Plain F is the Studio's Focus layout; the viewport's full screen is Shift+F.
      if (action === 'fullscreen' && !e.shiftKey) return;
      if (action && !e.repeat) { e.preventDefault(); latest.current.onAction(action); }
    };
    const up = (e) => { if (isBackslash(e)) latest.current.onPeek(false); };
    const blur = () => { latest.current.onPeek(false); space.current = { held: false, used: false }; };

    window.addEventListener('keydown', spaceDown, true);
    window.addEventListener('keyup', spaceUp, true);
    window.addEventListener('keydown', down);
    window.addEventListener('keyup', up);
    window.addEventListener('blur', blur);
    return () => {
      root.removeEventListener('pointerenter', enter);
      root.removeEventListener('pointerleave', leave);
      window.removeEventListener('keydown', spaceDown, true);
      window.removeEventListener('keyup', spaceUp, true);
      window.removeEventListener('keydown', down);
      window.removeEventListener('keyup', up);
      window.removeEventListener('blur', blur);
    };
  }, [rootRef, space]);
}
