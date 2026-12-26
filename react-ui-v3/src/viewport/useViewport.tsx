import { createContext, useContext } from 'react';
import type { ViewportController } from './ViewportController';

const ViewportContext = createContext<ViewportController | null>(null);
export const ViewportProvider = ViewportContext.Provider;

/** Overlay components share the picture transform without subscribing React to frame updates. */
export function useViewport(): ViewportController {
  const controller = useContext(ViewportContext);
  if (!controller) throw new Error('useViewport must be used inside a viewport host');
  return controller;
}
