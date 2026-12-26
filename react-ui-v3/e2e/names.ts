// Single source for accessible names and test IDs in React UI 3.0 E2E specs.
// Guaranteed contract names are kept here too for clarity; the orchestrator can
// align any UI-specific labels in this one file after merge.

export const PAGE_BUTTONS = [
  { key: '1', name: 'Studio', route: 'studio' },
  { key: '2', name: 'Batch', route: 'batch' },
  { key: '3', name: 'Library', route: 'library' },
  { key: '4', name: 'Faces', route: 'faces' },
  { key: '5', name: 'Models', route: 'models' },
  { key: '6', name: 'Editor', route: 'editor' },
  { key: '7', name: 'Outputs', route: 'outputs' },
  { key: '8', name: 'History', route: 'history' },
  { key: '9', name: 'Settings', route: 'settings' },
  { key: '0', name: 'Live', route: 'live' },
] as const;

export const HOST_TEST_IDS = {
  viewport: 'StudioViewportHost',
  timeline: 'TimelineCanvas',
  roto: 'RotoCanvas',
  telemetryHud: 'TelemetryHudCanvas',
  kineticStage: 'KineticStage3D',
  meshInspector: 'Mesh3DInspector',
} as const;

export const NAMES = {
  // Timeline (guaranteed contract)
  timelineSlider: 'Timeline',
  inPointSlider: /in point/i,
  outPointSlider: /out point/i,

  // Terms gate
  termsDialog: /terms|intended use/i,
  termsCheckbox: /right to use|agree|accept|acknowledge/i,
  termsAcceptButton: /accept|continue/i,

  // Studio media intake & face picking
  addSourceInputLabel: /add source|upload source|source image/i,
  addTargetButton: /add target|target media|select clip/i,
  pickFaceButton: /pick|use face/i,

  // Preview consent / two-step dialog
  twoStepDialog: /confirm|authorize|are you sure/i,
  twoStepConfirmButton: /authorize|confirm|proceed|yes|delete/i,
  twoStepCancelButton: /cancel|dismiss|close/i,

  // Run controls
  startRenderButton: /start render|start swap|^start$/i,
  pauseRenderButton: /pause/i,
  resumeRenderButton: /resume/i,
  stopRenderButton: /stop/i,

  // Roto tool
  rotoToolButton: /roto/i,

  // 3D inspector
  open3dInspectorButton: /3d inspector|inspect 3d|mesh inspector/i,

  // Viewport modes (grid / upscale / sweep)
  gridModeButton: /^grid$/i,
  upscaleGridButton: /upscale/i,
  sweepGridButton: /sweep/i,

  // Shell chrome
  commandPaletteButton: /command palette|commands|find/i,
  commandPaletteDialog: /command palette|commands|find a page/i,
  terminalButton: /^terminal$/i,
  styleDeckButton: /style deck|chassis|appearance|theme/i,
  surroundChassisOption: /surround/i,
  carbonChassisOption: /carbon/i,
} as const;
