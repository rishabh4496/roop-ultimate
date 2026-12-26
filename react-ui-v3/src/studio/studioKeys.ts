// The Studio's keys and palette commands.
import { useEffect } from 'react';
import type { ViewMode, ViewTool } from '@state/contracts';
import { useCommands, useShortcuts, type Command, type ShortcutGroup } from '../shell/commands';
import { isTyping } from '../shell/shellCommands';
import { clipFrames, jumpMarker, markHere, pickMedia, saveFrame, seek, setEnd, startRender, studio, togglePlay } from './actions';
import { setDeck, useDeck, type InspectorTab } from './deck';
import { openSection } from './One';

const toggleTool = (tool: ViewTool) => { const s = studio(); s.setTool(s.tool === tool ? 'pick' : tool); if (s.tool !== tool) setDeck({ tab: 'clip' }); };
const view = (mode: ViewMode) => { void studio().setPreviewMode(mode); };

const KEYS: Record<string, (e: KeyboardEvent) => void> = {
  ArrowLeft: (e) => seek(studio().frame - (e.shiftKey ? 10 : 1)),
  ArrowRight: (e) => seek(studio().frame + (e.shiftKey ? 10 : 1)),
  Home: () => seek(clipFrames().a),
  End: () => seek(clipFrames().b),
  ' ': togglePlay,
  i: () => setEnd('start'),
  o: () => setEnd('end'),
  m: markHere,
  '[': () => jumpMarker(-1),
  ']': () => jumpMarker(1),
  b: () => toggleTool('mask'),
};

/** Left alone: typing, a control that uses the key itself, and anything behind an open dialog. */
const busy = (e: KeyboardEvent): boolean => e.ctrlKey || e.metaKey || e.altKey || e.defaultPrevented || isTyping(e.target) || !!document.querySelector('dialog[open]')
  || (e.target instanceof HTMLElement && !!e.target.closest('input, [role=slider], [role=tablist], [role=menu], [popover]'))
  || (e.key === ' ' && e.target instanceof HTMLElement && !!e.target.closest('button, a, summary'));

const SHORTCUTS: ShortcutGroup[] = [{
  title: 'Studio', items: [
    { keys: ['Space'], label: 'Play or hold the clip' },
    { keys: ['←', '→'], label: 'One frame back or on' },
    { keys: ['Shift', '←', '→'], label: 'Ten frames back or on' },
    { keys: ['Home', 'End'], label: 'Go to In or Out' },
    { keys: ['I', 'O'], label: 'Set In or Out here' },
    { keys: ['M'], label: 'Split the scene here' },
    { keys: ['[', ']'], label: 'Previous or next scene' },
    { keys: ['B'], label: 'Mask brush' },
    { keys: ['0'], label: 'Fit the picture' },
    { keys: ['9'], label: 'Fill the viewport' },
    { keys: ['1', '2', '4'], label: 'Set 100%, 200% or 400% zoom' },
    { keys: ['+', '−'], label: 'Zoom in or out' },
    { keys: ['L'], label: 'Toggle the pixel loupe' },
    { keys: ['G'], label: 'Toggle picture guides' },
    { keys: ['Shift', 'F'], label: 'Toggle fullscreen' },
    { keys: ['\\'], label: 'Hold to peek at the original' },
  ],
}];

const open = (tab: InspectorTab, section: string) => { setDeck({ tab, sheet: 'inspector' }); openSection(section); };
const command = (id: string, label: string, run: () => void, keywords: string[] = [], hint?: string): Command => ({ id: `studio.${id}`, label, group: 'Studio', run, keywords, hint });
const COMMANDS: Command[] = [
  command('add-face', 'Add face photos', () => { void pickMedia('source'); }, ['source', 'import']),
  command('add-clip', 'Add clips', () => { void pickMedia('target'); }, ['target', 'video', 'import']),
  command('start', 'Start render', () => { void startRender(); }, ['run', 'export', 'swap']),
  command('swap', 'View: swap', () => view('swap'), ['preview']),
  command('original', 'View: original', () => view('original')),
  command('compare', 'View: compare', () => view('compare'), ['wipe', 'before after']),
  command('quad', 'View: quad', () => view('quad')),
  command('grid', 'View: grid', () => view('grid'), ['upscale', 'sweep', 'models']),
  command('mask', 'Mask brush', () => toggleTool('mask'), ['paint'], 'B'),
  command('roto', 'Draw zones', () => toggleTool('roto'), ['roto']),
  command('mesh', '3D inspector', () => setDeck({ mesh: !useDeck.getState().mesh }), ['mesh', 'geometry']),
  command('frame', 'Save this frame', saveFrame, ['screenshot', 'still']),
  command('presets', 'Presets', () => open('setup', 'presets')),
  command('grade', 'Colour grade', () => open('setup', 'grade'), ['lut', 'color']),
  command('mouth', 'Sound and mouth', () => open('setup', 'mouth'), ['lipsync', 'audio']),
  command('output', 'Output file settings', () => open('render', 'output'), ['codec', 'name', 'quality']),
  command('advice', 'Ask what suits this clip', () => open('render', 'advice'), ['advisor', 'estimate']),
];

export function useStudioKeys(): void {
  useCommands(COMMANDS);
  useShortcuts(SHORTCUTS);
  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      const act = busy(e) ? undefined : KEYS[e.key.length === 1 ? e.key.toLowerCase() : e.key];
      if (!act) return;
      e.preventDefault();
      act(e);
    };
    window.addEventListener('keydown', press);
    return () => window.removeEventListener('keydown', press);
  }, []);
}
