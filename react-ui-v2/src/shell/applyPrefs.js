// Writes the shell preferences onto <html>, where CSS reads them (shell.css):
//   font-size  the UI scale (rem-based sizes follow it)
//   data-density="compact"  tighter controls
//   .sh-lite   Performance mode in effect: no backdrop blur, transitions or animation
//   .sh-has-status  the status bar is shown (sets --sh-status-h)
import { useEffect } from 'react';
import { useShellPrefs } from './prefs';

const toggle = (cls, on) => document.documentElement.classList.toggle(cls, !!on);

/** Mount once (App). `lite` is the effective Performance mode (see useLite). */
export function useApplyPrefs(lite) {
  const density = useShellPrefs((s) => s.density);
  const uiScale = useShellPrefs((s) => s.uiScale);
  const statusbar = useShellPrefs((s) => s.statusbar);

  useEffect(() => {
    const root = document.documentElement;
    root.style.fontSize = uiScale === 100 ? '' : `${uiScale}%`;
    root.style.setProperty('--sh-scale', String(uiScale / 100));
    return () => { root.style.fontSize = ''; root.style.removeProperty('--sh-scale'); };
  }, [uiScale]);
  useEffect(() => { document.documentElement.dataset.density = density; }, [density]);
  useEffect(() => { toggle('sh-lite', lite); return () => toggle('sh-lite', false); }, [lite]);
  useEffect(() => { toggle('sh-has-status', statusbar); return () => toggle('sh-has-status', false); }, [statusbar]);
}
