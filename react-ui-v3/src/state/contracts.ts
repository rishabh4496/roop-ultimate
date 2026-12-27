// The props between the screens (Pillar 1) and the imperative hosts (Pillar 2). docs/UI_2027_CONTRACTS.md explains them.
// Low-frequency data travels as props. Anything that changes per frame goes through transientStore.
export type ViewMode = 'swap' | 'original' | 'compare' | 'quad' | 'reference' | 'grid';
export type ViewTool = 'pick' | 'mask' | 'roto' | 'pin';

/** A detected face, in source-frame pixels. */
export interface FaceBox {
  index: number;
  bbox: [number, number, number, number];
  label?: string;
  /** Who this face becomes, in words, or undefined when it is left untouched. */
  becomes?: string;
  state: 'selected' | 'known' | 'new';
}

/** Mounted by the Studio screen: src/viewport/StudioViewportHost.tsx, default export. */
export interface StudioViewportProps {
  original: string | null;
  swap: string | null;
  reference: string | null;
  /** The difference picture for quad view, when the engine sent one. */
  diagnostic?: string | null;
  mode: ViewMode;
  tool: ViewTool;
  faces: FaceBox[];
  frameWidth: number;
  frameHeight: number;
  busy: boolean;
  error: string | null;
  /** Stream the clip over /ws/frames while true. The played frame lands in transientStore.playheadFrame. */
  playing: boolean;
  targetIndex: number;
  range: [number, number];
  fps: number;
  /** Show the running render's newest frame (LIVE stream) instead of the preview. */
  live: boolean;
  onPickFace: (index: number) => void;
  onPlayEnd: () => void;
  /** Overlays that follow the picture (RotoCanvas). They read ViewportController through useViewport(). */
  children?: React.ReactNode;
}

/** src/viewport/LiveViewportHost.tsx: the Live camera screen's picture. */
export interface LiveViewportProps { active: boolean; fallbackUrl: string | null; label: string }

export interface GridPane { id: string; label: string; url: string | null; busy: boolean; error: string | null; note?: string }
/** src/viewport/UpscaleGridHost.tsx: panes share one zoom and pan. */
export interface UpscaleGridProps { panes: GridPane[]; onPick?: (id: string) => void; pickedId?: string | null }
/** src/viewport/SweepGridHost.tsx: 3 x 3, row-major. */
export interface SweepGridProps { cells: GridPane[]; rowLabel: string; rowValues: string[]; colLabel: string; colValues: string[]; onPick: (row: number, col: number) => void }

export interface PresenceLane { id: string; name: string; intervals: [number, number][]; muted?: boolean }
export interface TimelineKeyframe { id: string; frame: number; lane: string; label?: string }
export interface TimelineMarker { id: string; frame: number; label: string; kind: 'scene' | 'user' }

/** src/studio/timeline/TimelineCanvas.tsx, default export. Frames are 1-based UI numbers, ends included. */
export interface TimelineProps {
  frames: number;
  fps: number;
  range: [number, number];
  lanes: PresenceLane[];
  markers: TimelineMarker[];
  keyframes: TimelineKeyframe[];
  /** 0..1 peaks over the whole clip, or null when the clip has no audio. */
  audioPeaks: Float32Array | null;
  /** A URL for a small still, for the filmstrip and the hover thumbnail. */
  thumbUrl: (frame: number, width: number) => string;
  /** Committed on release only; while dragging the playhead lives in transientStore. */
  onSeek: (frame: number) => void;
  onRange: (range: [number, number]) => void;
  onMoveKeyframe?: (id: string, frame: number) => void;
  onMoveMarker?: (id: string, frame: number) => void;
  onScrubbing?: (scrubbing: boolean) => void;
}

export interface RotoPoint { x: number; y: number; hin: { x: number; y: number } | null; hout: { x: number; y: number } | null }
/** A zone exactly as @engine/components/faceswap/rotoModel.js makes it. */
export interface RotoZone { id: string; mode: 'exclude' | 'include'; enabled: boolean; closed: boolean; feather: number; frames: [number, number] | null; pin: object | null; points: RotoPoint[] }
/** src/studio/roto/RotoCanvas.tsx, default export. A child of StudioViewportHost. */
export interface RotoProps {
  zones: RotoZone[];
  selectedId: string | null;
  drawing: boolean;
  newZone: { mode: 'exclude' | 'include'; feather: number; frames: [number, number] | null };
  onSelect: (id: string | null) => void;
  /** Called on pointer release or key action, never during a drag. */
  onCommit: (zones: RotoZone[]) => void;
}

export type StagePhase = 'idle' | 'ready' | 'working';
/** src/motion3d/KineticStage3D.tsx, default export. Always loaded with React.lazy. */
export interface KineticStageProps { phase: StagePhase; className?: string }
/** src/motion3d/Mesh3DInspector.tsx, default export. Always loaded with React.lazy. */
export interface MeshInspectorProps { onClose?: () => void }

/** GET /api/v2/engine3d/mesh-preview */
export interface MeshPreview {
  vertices: [number, number, number][];
  faces: [number, number, number][];
  normals: [number, number, number][];
  poseEuler: { yaw: number; pitch: number; roll: number };
  shCoeffs: number[];
  landmarks3d: [number, number, number][];
  sourceHash: string;
  mode: 'live' | 'fallback';
}
