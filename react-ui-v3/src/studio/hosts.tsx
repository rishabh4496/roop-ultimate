// The imperative hosts, by contract. MERGE: they are found by pattern while two branches build them; then plain imports replace this.
import { lazy, type ComponentType, type ReactNode } from 'react';
import type {
  KineticStageProps, LiveViewportProps, MeshInspectorProps, RotoProps, StudioViewportProps, SweepGridProps, TimelineProps, UpscaleGridProps,
} from '@state/contracts';

const found = import.meta.glob(['../viewport/*Host.tsx', './timeline/TimelineCanvas.tsx', './roto/RotoCanvas.tsx', '../motion3d/KineticStage3D.tsx', '../motion3d/Mesh3DInspector.tsx']);
function host<P extends object>(path: string, testId: string) {
  const Placeholder = (props: P) => (
    <div data-testid={testId} className="grid h-full min-h-24 place-items-center" style={{ color: 'var(--text-3)' }}>{testId}{'children' in props ? props.children as ReactNode : null}</div>
  );
  return lazy<ComponentType<P>>(async () => (found[path] ? (await found[path]()) as { default: ComponentType<P> } : { default: Placeholder }));
}

export const StudioViewportHost = host<StudioViewportProps>('../viewport/StudioViewportHost.tsx', 'StudioViewportHost');
export const LiveViewportHost = host<LiveViewportProps>('../viewport/LiveViewportHost.tsx', 'LiveViewportHost');
export const UpscaleGridHost = host<UpscaleGridProps>('../viewport/UpscaleGridHost.tsx', 'UpscaleGridHost');
export const SweepGridHost = host<SweepGridProps>('../viewport/SweepGridHost.tsx', 'SweepGridHost');
export const TimelineCanvas = host<TimelineProps>('./timeline/TimelineCanvas.tsx', 'TimelineCanvas');
export const RotoCanvas = host<RotoProps>('./roto/RotoCanvas.tsx', 'RotoCanvas');
export const KineticStage3D = host<KineticStageProps>('../motion3d/KineticStage3D.tsx', 'KineticStage3D');
export const Mesh3DInspector = host<MeshInspectorProps>('../motion3d/Mesh3DInspector.tsx', 'Mesh3DInspector');
