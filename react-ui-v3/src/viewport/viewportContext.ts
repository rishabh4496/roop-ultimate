import { useMemo } from 'react';
import { useViewport as useController } from './useViewport';
import type { ViewportController } from './ViewportController';

export interface ViewportContext {
  toScreen(x: number, y: number): { x: number; y: number };
  toWorld(x: number, y: number): { x: number; y: number };
  subscribe(fn: () => void): () => void;
  element: HTMLElement | null;
}

const adapters = new WeakMap<ViewportController, ViewportContext>();

function adapt(controller: ViewportController): ViewportContext {
  const existing = adapters.get(controller);
  if (existing) return existing;
  const next: ViewportContext = {
    toScreen: (x, y) => controller.worldToScreen({ x, y }),
    toWorld: (x, y) => controller.screenToWorld({ x, y }),
    subscribe: (fn) => controller.subscribe(fn),
    element: null,
  };
  adapters.set(controller, next);
  return next;
}

/** Stable screen/world adapter over the viewport controller for canvas overlays such as RotoCanvas. */
export function useViewport(): ViewportContext {
  const controller = useController();
  return useMemo(() => adapt(controller), [controller]);
}
