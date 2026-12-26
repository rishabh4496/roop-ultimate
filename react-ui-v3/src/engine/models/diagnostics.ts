// The viewport's diagnostic overlays, as data. They belong inside the stage, in frame-pixel coordinates, so zoom, pan, the loupe
// and the wipe keep them registered.
//
//   Mask        the swap + the mattes the preview swap ACTUALLY pasted with (roop/preview_diagnostics.py):
//               green = swap weight, red = XSeg occlusion carve, blue = BiSeNet-preserved plate (hair, glasses,
//               mouth), yellow = the manual brush.
//   Tracker     per face: track / person id, the identity gate's similarity (the face against the selected
//               person's captured angles) and verdict (ACQUIRED / HELD / GRACE / OUT / UNGATED / NOT SWAPPED),
//               the similarity to the source photo, yaw / pitch / roll, and the detector's 5 landmarks
//               (hollow) against the ones the swap aligned with (filled).
import { useStudio } from '../studio';

export type InspectId = 'mask' | 'hud';
export const INSPECT: ReadonlyArray<{ id: InspectId; label: string; tip: string }> = [
  { id: 'mask', label: 'Mask', tip: 'Mask overlay: green swap, red XSeg carve, blue BiSeNet preserved, yellow brush' },
  { id: 'hud', label: 'Tracker', tip: 'Tracker & pose HUD: track id, similarity, lock state, yaw/pitch/roll, raw vs aligned landmarks' },
];

/** Which diagnostic overlay toggle is lit for the current mode + diagnostic view. */
export function inspectOf(previewMode: string, diagView: string): InspectId | null {
  if (previewMode === 'swap' && (diagView === 'mask' || diagView === 'hud')) return diagView;
  return null;
}

export function applyInspect(id: InspectId | 'none'): void {
  const st = useStudio.getState();
  if (id === 'none') { st.setDiagView('none'); return; }
  if (st.previewMode === 'swap' && st.diagView === id) { st.setDiagView('none'); return; }
  st.setPreviewMode('swap');
  st.setDiagView(id);
}
