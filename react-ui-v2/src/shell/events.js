// Window events between the shell's parts and the Studio. `roop:layout` and `roop:preview` are the
// contract Layout and Preview listen on; `roop:shell` is the shell's own (open the palette or the
// shortcut sheet from anywhere, the terminal's `palette` command included).

export const emit = (name, action) => window.dispatchEvent(new CustomEvent(name, { detail: { action } }));
export const emitShell = (action) => emit('roop:shell', action);

/** Run `fn(action)` for every `roop:shell` event; returns the unsubscribe. */
export function onShell(fn) {
  const h = (e) => { const a = e.detail?.action; if (typeof a === 'string') fn(a); };
  window.addEventListener('roop:shell', h);
  return () => window.removeEventListener('roop:shell', h);
}
