// Every real keyboard shortcut in React UI 2.0, in one list: the cheat-sheet overlay renders it and
// the command palette reads the same hints, so they cannot drift apart. Only keys that a handler in
// the source really listens for belong here:
//   App.jsx            Alt+1..9, Alt+0 (screens)
//   shell/*            Ctrl/Cmd+K (palette), ? (this sheet), Esc
//   fx/TerminalDock    Ctrl/Cmd+` (terminal)
//   studio/Studio.jsx  F, T (layout presets)
//   studio/preview/keys.js  0 9 1 2 4 + - F L G \\ Space (viewport, pointer over it or focus inside)
//   studio/Timeline    arrows, Home, End, Space, I, O, M, [ ]
//   studio/Tools.jsx   B
//   studio/panels/keys.js   Ctrl+Z / Ctrl+Y (settings history); CastPanel / TargetsPanel list keys
// A chord is an array of key caps; an entry lists alternative chords.

export const isMac = () => {
  try { return /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || ''); } catch { return false; }
};
/** The label of the primary modifier on this platform. */
export const modKey = () => (isMac() ? '⌘' : 'Ctrl');

/** Is the keyboard focus in something that takes typed text? Shortcuts must not fire there. */
export function isTyping(target) {
  if (!(target instanceof Element)) return false;
  return target.isContentEditable || !!target.closest('input, textarea, select, [contenteditable]:not([contenteditable="false"])');
}

/** [{ title, items: [{ keys: [[cap, ...], ...], label, note? }] }]. `screens` supplies the Alt+N list. */
export function shortcutGroups(screens = []) {
  const mod = modKey();
  return [
    {
      title: 'Global',
      items: [
        { keys: [[mod, 'K']], label: 'Command palette: every screen, setting and action by name' },
        { keys: [['?']], label: 'This keyboard cheat-sheet' },
        { keys: [[mod, '`']], label: 'Show or hide the terminal' },
        { keys: [['Esc']], label: 'Close the palette, a popover or a dialog' },
      ],
    },
    {
      title: 'Screens',
      items: screens.map((s) => ({ keys: [s.kbd.split(' ')], label: s.label })),
    },
    {
      title: 'Studio layout',
      items: [
        { keys: [['F']], label: 'Focus: viewport and timeline only (press again to go back)' },
        { keys: [['T']], label: 'Theater: the largest viewport, timeline folded (press again to go back)' },
      ],
    },
    {
      title: 'Viewport',
      note: 'Active while the pointer is over the viewport or focus is inside it, and you are not typing.',
      items: [
        { keys: [['0']], label: 'Fit the frame' },
        { keys: [['9']], label: 'Fill the viewport' },
        { keys: [['1'], ['2'], ['4']], label: 'Zoom to 100% / 200% / 400%' },
        { keys: [['+'], ['-']], label: 'Zoom in / out' },
        { keys: [['Shift', 'F']], label: 'Full-screen preview' },
        { keys: [['L']], label: 'Loupe' },
        { keys: [['G']], label: 'Guides' },
        { keys: [['B']], label: 'Mask brush on / off (anywhere on the Studio screen)' },
        { keys: [['\\']], label: 'Hold to peek at the original' },
        { keys: [['Space']], label: 'Hold and drag to pan (a tap still plays or pauses)' },
      ],
    },
    {
      title: 'Timeline',
      note: 'Active on the Studio screen while you are not typing in a field.',
      items: [
        { keys: [['←'], ['→']], label: 'Previous / next frame' },
        { keys: [['Shift', '←'], ['Shift', '→']], label: 'Back / forward 10 frames' },
        { keys: [['Home'], ['End']], label: 'Jump to the In / Out point' },
        { keys: [['Space']], label: 'Play or pause the clip (video targets)' },
        { keys: [['I'], ['O']], label: 'Set the In / Out point at this frame (video targets)' },
        { keys: [['M']], label: 'Add a scene keyframe marker at this frame (video targets)' },
        { keys: [['['], [']']], label: 'Jump to the previous / next marker' },
      ],
    },
    {
      title: 'Studio panels',
      items: [
        { keys: [[mod, 'Z']], label: 'Undo the last pipeline, look or output settings change' },
        { keys: [[mod, 'Y'], [mod, 'Shift', 'Z']], label: 'Redo' },
        { keys: [['←'], ['→'], ['↑'], ['↓']], label: 'Cast: move between source tiles (Shift selects a range, Alt reorders)' },
        { keys: [['Home'], ['End']], label: 'Cast: first / last source' },
        { keys: [['↑'], ['↓']], label: 'Media list: move between targets (Shift selects a range)' },
        { keys: [['Delete']], label: 'Cast and media: remove the focused or selected items' },
      ],
    },
  ];
}

/** Display hints the palette shows beside the commands that have a key. */
export const HINTS = {
  palette: () => `${modKey()} K`,
  terminal: () => `${modKey()} \``,
  shortcuts: () => '?',
  'layout-focus': () => 'F',
  'layout-theater': () => 'T',
  'pv-fit': () => '0',
  'pv-100': () => '1',
  'pv-in': () => '+',
  'pv-out': () => '-',
  'pv-guides': () => 'G',
  'pv-fullscreen': () => 'Shift F',
};
