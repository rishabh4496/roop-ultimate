// The shell's own keys, and its own lines in the palette and the shortcut sheet.
import { useEffect } from 'react';
import { motionStore, setMotionTier, type MotionTier } from '@motion3d/motionGovernor';
import { registerCommands, registerShortcuts, type Command } from './commands';
import { PAGES, pageKey } from './pages';
import { go, PAGE_IDS } from './router';
import { setChassis, showShell, toggleTerminal, useShell, type Chassis } from './shellStore';

const isMac = /Mac|iPhone|iPad/.test(navigator.userAgent);
/** "Ctrl K", or "⌘ K" on a Mac. */
export const mod = (key: string): string => `${isMac ? '⌘' : 'Ctrl'} ${key}`;

/** Is the keyboard in something that takes text? Single-letter shortcuts must not fire there. */
export const isTyping = (target: EventTarget | null): boolean =>
  target instanceof HTMLElement && (target.isContentEditable || !!target.closest('textarea, select, input:not([type=range], [type=checkbox], [type=radio])'));

export const TIERS: { value: MotionTier; label: string }[] = [{ value: 'cinematic', label: 'Cinematic' }, { value: 'balanced', label: 'Balanced' }, { value: 'lite', label: 'Lite' }];
export const CHASSIS: { value: Chassis; label: string }[] = [{ value: 'carbon', label: 'Carbon' }, { value: 'surround', label: 'Surround' }];

const commands = (): Command[] => {
  const { tier } = motionStore.getState();
  const { chassis } = useShell.getState();
  return [
    ...PAGE_IDS.map((id, i) => ({ id: `go-${id}`, label: PAGES[id].label, group: 'Pages', keywords: ['go', 'open', 'page', 'screen'], hint: pageKey(i), run: () => go(id) })),
    { id: 'go-readiness', label: 'Model readiness', group: 'Pages', keywords: ['go', 'open', 'models', 'integrity'], hint: 'Alt M', run: () => go('models', { tab: 'readiness' }) },
    ...CHASSIS.map((c) => ({ id: `chassis-${c.value}`, label: `Chassis: ${c.label}`, group: 'Look', keywords: ['theme', 'grey', 'colour', 'color'], state: chassis === c.value ? 'current' : undefined, run: () => setChassis(c.value) })),
    ...TIERS.map((t) => ({ id: `motion-${t.value}`, label: `Motion: ${t.label}`, group: 'Look', keywords: ['animation', '3d', 'effects'], state: tier === t.value ? 'current' : undefined, run: () => setMotionTier(t.value) })),
    { id: 'terminal', label: 'Show or hide the terminal', group: 'Help', keywords: ['log', 'console'], hint: mod('`'), run: toggleTerminal },
    { id: 'shortcuts', label: 'Keyboard shortcuts', group: 'Help', keywords: ['keys', 'hotkeys', 'help'], hint: '?', run: () => showShell({ shortcuts: true }) },
    { id: 'api', label: 'Engine API reference', group: 'Help', keywords: ['docs', 'swagger'], run: () => { window.open('/docs', '_blank', 'noopener'); } },
  ];
};

const keyDown = (e: KeyboardEvent) => {
  // While the terms are not accepted the app is inert, and so are its keys.
  if (document.querySelector('[data-gate]')) return;
  const ctrl = (e.ctrlKey || e.metaKey) && !e.altKey;
  const { palette, shortcuts } = useShell.getState();
  if (ctrl && !e.shiftKey && e.key.toLowerCase() === 'k') { e.preventDefault(); showShell({ palette: !palette, shortcuts: false }); return; }
  const dialogOpen = !!document.querySelector('dialog[open]');
  if (ctrl && e.code === 'Backquote') { if (!dialogOpen) { e.preventDefault(); toggleTerminal(); } return; }
  if (e.altKey && !e.ctrlKey && !e.metaKey && !e.shiftKey) {
    if (dialogOpen) return;
    // `code`, because Alt and a digit types a symbol on some layouts.
    const digit = /^Digit(\d)$/.exec(e.code)?.[1];
    if (digit) { e.preventDefault(); go(PAGE_IDS[(Number(digit) + 9) % 10]); } else if (e.code === 'KeyM') { e.preventDefault(); go('models', { tab: 'readiness' }); }
    return;
  }
  if (e.key === '?' && !ctrl && !isTyping(e.target) && !dialogOpen) { e.preventDefault(); showShell({ shortcuts: !shortcuts }); }
};

/** Mounted once by App. */
export function useShellCommands(): void {
  useEffect(() => {
    // The list says what is current, so it is made again when that changes.
    let off = registerCommands(commands());
    const again = () => { off(); off = registerCommands(commands()); };
    const offMotion = motionStore.subscribe((s, was) => { if (s.tier !== was.tier) again(); });
    const offChassis = useShell.subscribe((s, was) => { if (s.chassis !== was.chassis) again(); });
    const offKeys = registerShortcuts([
      { title: 'Everywhere', items: [
        { keys: [mod('K')], label: 'Find a page, an action or a setting' },
        { keys: ['?'], label: 'This list' },
        { keys: [mod('`')], label: 'Show or hide the terminal' },
        { keys: ['Esc'], label: 'Close what is on top' },
      ] },
      { title: 'Controls', items: [
        { keys: ['←', '→'], label: 'Move a slider, a tab, or the line between two panes' },
        { keys: ['Home', 'End'], label: 'To the lowest or highest value' },
      ] },
      { title: 'Pages', items: [
        ...PAGE_IDS.map((id, i) => ({ keys: [pageKey(i)], label: PAGES[id].label })),
        { keys: ['Alt M'], label: 'Model readiness' },
      ] },
    ]);
    window.addEventListener('keydown', keyDown);
    return () => { off(); offMotion(); offChassis(); offKeys(); window.removeEventListener('keydown', keyDown); };
  }, []);
}
