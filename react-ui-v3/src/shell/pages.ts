// The ten pages in page-bar order. Each is its own chunk, loaded on the first visit.
import { lazy, type ComponentType, type LazyExoticComponent } from 'react';
import { Boxes, Clapperboard, FolderOpen, History, Layers, LibraryBig, ScanFace, Settings2, SlidersHorizontal, Video, type LucideIcon } from 'lucide-react';
import type { PageId } from './router';

export interface Page { label: string; icon: LucideIcon; View: LazyExoticComponent<ComponentType> }

export const PAGES: Record<PageId, Page> = {
  studio: { label: 'Studio', icon: Clapperboard, View: lazy(() => import('../screens/Studio')) },
  batch: { label: 'Batch', icon: Layers, View: lazy(() => import('../screens/Batch')) },
  library: { label: 'Library', icon: LibraryBig, View: lazy(() => import('../screens/Library')) },
  faces: { label: 'Faces', icon: ScanFace, View: lazy(() => import('../screens/FaceManager')) },
  models: { label: 'Models', icon: Boxes, View: lazy(() => import('../screens/Models')) },
  editor: { label: 'Editor', icon: SlidersHorizontal, View: lazy(() => import('../screens/Editor')) },
  outputs: { label: 'Outputs', icon: FolderOpen, View: lazy(() => import('../screens/Outputs')) },
  history: { label: 'History', icon: History, View: lazy(() => import('../screens/History')) },
  settings: { label: 'Settings', icon: Settings2, View: lazy(() => import('../screens/Settings')) },
  live: { label: 'Live', icon: Video, View: lazy(() => import('../screens/Live')) },
};
/** The key cap for a page: the tenth is 0. */
export const pageKey = (index: number): string => `Alt ${(index + 1) % 10}`;
