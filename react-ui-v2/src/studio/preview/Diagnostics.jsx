// Stage 6 Diagnostic View: a quick inspector over the existing viewport modes.
//
//   Final       the swap (previewMode 'swap')
//   Split wipe  the existing Compare wipe (previewMode 'compare')
//   Mask        the swap + the mattes the preview swap ACTUALLY pasted with (roop/preview_diagnostics.py):
//               green = swap weight, red = XSeg occlusion carve, blue = BiSeNet-preserved plate (hair, glasses,
//               mouth), yellow = the manual brush. Drawn under the brush editor, so a stroke being painted sits
//               on top of the layers it will change.
//   Tracker     per face: track / person id, the identity gate's similarity (the face against the selected
//               person's captured angles) and verdict (ACQUIRED / HELD / GRACE / OUT / UNGATED / NOT SWAPPED),
//               the similarity to the source photo, yaw / pitch / roll, and the detector's 5 landmarks
//               (hollow) against the ones the swap aligned with (filled).
//
// The overlays live INSIDE the Stage, in frame-pixel coordinates (an <img> stretched like the picture, an SVG with
// the frame's viewBox), so zoom, pan, the loupe and the wipe all keep them registered, like the face reticles.
import React from 'react';
import { Sparkles, SplitSquareHorizontal, Layers, Crosshair } from 'lucide-react';
import { useStudio } from '../../engine/studio';

export const INSPECT = [
  { id: 'final', label: 'Final', icon: Sparkles, tip: 'Final output' },
  { id: 'wipe', label: 'Wipe', icon: SplitSquareHorizontal, tip: 'Before / after split wipe' },
  { id: 'mask', label: 'Mask', icon: Layers, tip: 'Mask overlay: green swap, red XSeg carve, blue BiSeNet preserved, yellow brush' },
  { id: 'hud', label: 'Tracker', icon: Crosshair, tip: 'Tracker & pose HUD: track id, similarity, lock state, yaw/pitch/roll, raw vs aligned landmarks' },
];

/** Which inspector button is lit for the current mode + diagnostic view. */
export function inspectOf(previewMode, diagView) {
  if (previewMode === 'compare') return 'wipe';
  if (previewMode === 'swap') return diagView === 'mask' ? 'mask' : diagView === 'hud' ? 'hud' : 'final';
  return null;
}

export function applyInspect(id) {
  const st = useStudio.getState();
  if (id === 'wipe') { st.setDiagView('none'); st.setPreviewMode('compare'); return; }
  st.setPreviewMode('swap');
  st.setDiagView(id === 'mask' ? 'mask' : id === 'hud' ? 'hud' : 'none');
}

export function InspectorBar() {
  const previewMode = useStudio((s) => s.previewMode);
  const diagView = useStudio((s) => s.diagView);
  const current = inspectOf(previewMode, diagView);
  return (
    <div className="pv-inspect" role="radiogroup" aria-label="Diagnostic view" data-testid="pv-inspect">
      {INSPECT.map((m) => {
        const Icon = m.icon;
        return (
          <button key={m.id} type="button" role="radio" aria-checked={current === m.id} title={m.tip} aria-label={m.tip}
            className={`chip pv-mode ${current === m.id ? 'on' : ''}`} onClick={() => applyInspect(m.id)} data-testid={`inspect-${m.id}`}>
            <Icon size={12} aria-hidden="true" /><span>{m.label}</span>
          </button>
        );
      })}
    </div>
  );
}

const FILL = 'absolute inset-0 h-full w-full select-none pointer-events-none';

export function MaskOverlay({ diagnostics }) {
  if (!diagnostics?.mask_overlay) return null;
  return <img src={diagnostics.mask_overlay} alt="" aria-hidden="true" className={FILL} draggable={false} data-pv-src="diag-mask" data-testid="pv-diag-mask" />;
}

const LOCK_COLOR = { ACQUIRED: '#3fb950', HELD: '#d29922', GRACE: '#58a6ff', OUT: '#f85149', UNGATED: '#c9d1d9', NOT_SWAPPED: '#8b949e' };

export function TrackerHud({ diagnostics, nat }) {
  const rows = diagnostics?.faces || [];
  if (!nat.w || !rows.length) return null;
  const unit = Math.max(nat.w, nat.h) / 1000;
  const fs = Math.max(11, 13 * unit);
  return (
    <svg className="absolute inset-0 h-full w-full pointer-events-none" viewBox={`0 0 ${nat.w} ${nat.h}`} preserveAspectRatio="none" data-testid="pv-diag-hud">
      {rows.map((r) => {
        const [x1, y1, x2, y2] = r.bbox;
        const color = LOCK_COLOR[r.lock] || '#ffffff';
        const lines = [
          `${r.track_id != null ? `track ${r.track_id}` : 'no track'}${r.person_id != null ? ` · person ${r.person_id}` : ''}${r.source_index != null ? ` · src ${r.source_index + 1}` : ''}`,
          `${r.lock}${r.similarity != null ? ` · sim ${r.similarity.toFixed(3)}` : ''}${r.distance != null ? ` (d ${r.distance.toFixed(3)})` : ''}${r.source_similarity != null ? ` · src sim ${r.source_similarity.toFixed(2)}` : ''}`,
          r.pose ? `yaw ${r.pose[0]}° · pitch ${r.pose[1]}° · roll ${r.pose[2]}°` : 'pose n/a',
        ];
        const top = y1 - (lines.length * fs * 1.25 + 6) < 0 ? y2 + fs * 1.2 : y1 - lines.length * fs * 1.25;
        return (
          <g key={r.face} data-testid="pv-diag-face" data-lock={r.lock}>
            <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={color} strokeWidth={2 * unit} strokeDasharray={r.lock === 'NOT_SWAPPED' ? `${6 * unit} ${4 * unit}` : undefined} />
            {(r.kps_raw || []).map(([x, y], i) => <circle key={`r${i}`} cx={x} cy={y} r={3.2 * unit} fill="none" stroke="#ffffff" strokeWidth={1.2 * unit} />)}
            {(r.kps_used || []).map(([x, y], i) => <circle key={`u${i}`} cx={x} cy={y} r={2 * unit} fill={color} />)}
            <g fontFamily="var(--font-mono, monospace)" fontSize={fs} paintOrder="stroke" stroke="#000" strokeWidth={3 * unit} fill="#fff">
              {lines.map((t, i) => <text key={i} x={x1} y={top + i * fs * 1.25}>{t}</text>)}
            </g>
          </g>
        );
      })}
    </svg>
  );
}

/** TensorRT, or what the engine fell back to, plus the fallbacks and downgrades it has recorded. */
export function executionState(e) {
  if (!e?.provider || e.provider === 'unknown') return null;
  const fallbacks = e.fallbacks || 0;
  const down = e.downgrades || 0;
  const trt = e.provider === 'tensorrt';
  const label = trt ? 'TensorRT' : e.provider === 'cuda' ? 'CUDA fallback' : `${e.provider.toUpperCase()} fallback`;
  const notes = [down && `${down} downgrade${down === 1 ? '' : 's'}`, fallbacks && `${fallbacks} GPU-path fallback${fallbacks === 1 ? '' : 's'}`].filter(Boolean);
  const why = e.last_downgrade ? `${e.last_downgrade.requested} -> ${e.last_downgrade.active}: ${e.last_downgrade.reason}` : '';
  return { ok: trt && !down && !fallbacks, label: notes.length ? `${label} · ${notes.join(' · ')}` : label, why };
}

function ExecutionPill({ execution }) {
  const state = executionState(execution);
  if (!state) return null;
  return <span className={`badge ${state.ok ? 'badge-ok' : 'badge-warn'}`} title={state.why || undefined} data-testid="pv-diag-execution">{state.label}</span>;
}

/** Where the picture under the layers comes from: always a preview of one frame, never a finished render. */
function MadeWith({ from }) {
  const made = [`frame ${from.frame} · ${from.time}`, 'preview, not a finished render', from.source && `source ${from.source}`, from.model,
    `restorer ${from.restorer || 'none'}`, `mask ${from.mask || 'none'}`, `in frame pixels, ${from.size}`, `setup ${from.setup}`];
  return <span className="pv-diag-from" data-testid="pv-diag-from">{made.filter(Boolean).join(' · ')}</span>;
}

export function DiagLegend({ view, diagnostics, loading, from }) {
  if (view === 'none') return null;
  const faces = diagnostics?.faces || [];
  const noLayers = view === 'mask' && diagnostics && !diagnostics.mask_overlay;
  const why = !diagnostics
    ? (loading ? 'measuring…' : 'needs a swap preview with a source face')
    : diagnostics.error ? diagnostics.error
      : noLayers ? (faces.some((f) => f.lock !== 'NOT_SWAPPED') ? 'no mask layers: the hybrid compositor (RealityUX, not legacy) builds them' : 'no face was swapped on this frame') : null;
  return (
    <div className="hud pv-diag-legend" data-testid="pv-diag-legend">
      {view === 'mask' ? (
        <>
          <span><i style={{ background: '#00c800' }} />swap</span>
          <span><i style={{ background: '#e60000' }} />XSeg carve</span>
          <span><i style={{ background: '#003ce6' }} />BiSeNet preserved</span>
          <span><i style={{ background: '#ffdc00' }} />brush</span>
          <span className="text-[var(--fg-faint)]">vacated edge and inner mouth: not reported by the engine</span>
        </>
      ) : (
        <>
          {Object.entries(LOCK_COLOR).map(([k, c]) => <span key={k}><i style={{ background: c }} />{k.replace('_', ' ').toLowerCase()}</span>)}
          <span>○ detector · ● aligned</span>
          {diagnostics?.thresholds && <span className="tnum">acquire ≤ {diagnostics.thresholds.acquire.toFixed(2)} · hold ≤ {diagnostics.thresholds.hold.toFixed(2)}</span>}
        </>
      )}
      {view === 'hud' && <ExecutionPill execution={diagnostics?.execution} />}
      {why && <span className="text-[var(--warn)]">{why}</span>}
      {from && diagnostics && <MadeWith from={from} />}
    </div>
  );
}
