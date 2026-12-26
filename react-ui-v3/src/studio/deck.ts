// What the Studio's panes share about themselves. Nothing here reaches the engine.
import { create } from 'zustand';

export type InspectorTab = 'setup' | 'clip' | 'fine' | 'render';
export type BinTab = 'faces' | 'clips' | 'people';

interface Deck {
  tab: InspectorTab;
  bin: BinTab;
  /** The pane shown as a sheet while the window is too narrow for three columns. */
  sheet: 'bin' | 'inspector' | null;
  playing: boolean;
  scrubbing: boolean;
  /** Show the running render's frames in the viewport. */
  watch: boolean;
  mesh: boolean;
  zone: string | null;
  drawing: boolean;
  newZone: { mode: 'exclude' | 'include'; feather: number };
}

export const useDeck = create<Deck>()(() => ({
  tab: 'setup', bin: 'faces', sheet: null, playing: false, scrubbing: false, watch: true, mesh: false,
  zone: null, drawing: true, newZone: { mode: 'exclude', feather: 8 },
}));
export const setDeck = useDeck.setState;

/** Below this the bin and the inspector open as sheets. */
export const NARROW = '(max-width: 1099px)';
