// The imperative hosts, loaded lazily with direct static imports so TypeScript verifies every contract.
import { lazy } from 'react';

export const StudioViewportHost = lazy(() => import('../viewport/StudioViewportHost'));
export const LiveViewportHost = lazy(() => import('../viewport/LiveViewportHost'));
export const UpscaleGridHost = lazy(() => import('../viewport/UpscaleGridHost'));
export const SweepGridHost = lazy(() => import('../viewport/SweepGridHost'));
export const TimelineCanvas = lazy(() => import('./timeline/TimelineCanvas'));
export const RotoCanvas = lazy(() => import('./roto/RotoCanvas'));
export const KineticStage3D = lazy(() => import('../motion3d/KineticStage3D'));
export const Mesh3DInspector = lazy(() => import('../motion3d/Mesh3DInspector'));
