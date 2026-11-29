// Ctrl+Z / Ctrl+Shift+Z (and Ctrl+Y) walk the pipeline / look / output settings history, but only
// while the Studio is on screen and focus is not somewhere text is edited (there the browser's own
// undo must win). Installed once, as a side effect of importing this module.
import { useStudio } from '../../engine/studio';
import { describeStep } from '../../engine/presets';
import { notify } from '../../ui/controls';

const TEXTUAL = new Set(['text', 'search', 'number', 'url', 'email', 'password', 'tel', 'date', 'time', '']);
function typingIn(el) {
  if (!el) return false;
  if (el.isContentEditable) return true;
  const tag = el.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  return tag === 'INPUT' && TEXTUAL.has((el.getAttribute('type') || '').toLowerCase());
}

/** Undo (`redo` false) or redo one step; says what it did. Returns whether a step was taken. */
export function stepSettings(redo = false) {
  const store = useStudio.getState();
  const entry = redo ? store.redoSettings() : store.undoSettings();
  if (!entry) { notify(redo ? 'Nothing to redo' : 'Nothing to undo', 'info'); return false; }
  notify(`${redo ? 'Redid' : 'Undid'} ${describeStep(entry, redo ? 'to' : 'from')}`, 'info');
  return true;
}

function onKeyDown(e) {
  if (e.defaultPrevented || e.altKey || !(e.ctrlKey || e.metaKey)) return;
  const k = e.key.toLowerCase();
  if (k !== 'z' && k !== 'y') return;
  if (typingIn(document.activeElement)) return;
  if (!document.querySelector('[data-testid="studio"]')) return;
  e.preventDefault();
  stepSettings(k === 'y' || e.shiftKey);
}

if (typeof window !== 'undefined' && !window.__roopStudioKeys) {
  window.__roopStudioKeys = true;
  window.addEventListener('keydown', onKeyDown);
}
