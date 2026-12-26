// Ctrl+Z / Ctrl+Shift+Z (and Ctrl+Y) walk the pipeline / look / output settings history, but only
// while the Studio is on screen and focus is not somewhere text is edited (there the browser's own
// undo must win). Installed once, as a side effect of importing this module.
import { useStudio } from '../studio';
import { describeStep } from '../presets';
import { notify } from '@state/notices';

const TEXTUAL = new Set(['text', 'search', 'number', 'url', 'email', 'password', 'tel', 'date', 'time', '']);
function typingIn(el: Element | null): boolean {
  if (!el) return false;
  if ((el as HTMLElement).isContentEditable) return true;
  const tag = el.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  return tag === 'INPUT' && TEXTUAL.has((el.getAttribute('type') || '').toLowerCase());
}

/** Undo (`redo` false) or redo one step; says what it did. Returns whether a step was taken. */
export function stepSettings(redo = false): boolean {
  const store = useStudio.getState();
  const entry = redo ? store.redoSettings() : store.undoSettings();
  if (!entry) { notify(redo ? 'Nothing to redo' : 'Nothing to undo', 'info'); return false; }
  notify(`${redo ? 'Redid' : 'Undid'} ${describeStep(entry, redo ? 'to' : 'from')}`, 'info');
  return true;
}

function onKeyDown(e: KeyboardEvent) {
  if (e.defaultPrevented || e.altKey || !(e.ctrlKey || e.metaKey)) return;
  const k = e.key.toLowerCase();
  if (k !== 'z' && k !== 'y') return;
  if (typingIn(document.activeElement)) return;
  if (!document.querySelector('[data-testid="studio"]')) return;
  e.preventDefault();
  stepSettings(k === 'y' || e.shiftKey);
}

declare global { interface Window { __roopStudioKeys?: boolean } }
if (typeof window !== 'undefined' && !window.__roopStudioKeys) {
  window.__roopStudioKeys = true;
  window.addEventListener('keydown', onKeyDown);
}
