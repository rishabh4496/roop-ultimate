import React, { useEffect, useMemo, useRef, useState } from 'react';
import ClipFrame from '../ui/ClipFrame';
import { Upload, Scissors, Trash2, Eraser, PackageCheck, Download, Loader2, Sparkles, FlaskConical, Save, Eye, ShieldOff, FolderInput, CheckCheck, Check } from 'lucide-react';
import { getJSON, postFile, postFiles, postJSON, fileUrl } from '@engine/api';
import { useStudio } from '../engine/studio';
import { confirmAuthorization } from '../engine/consent';
import { confirmFirst } from '../engine/ask';
import { Panel, SplitText, NumberTicker } from '../fx/effects';
import { Select, Slider, Switch, notify } from '../ui/controls';
import { SplitPane, ResizeBox } from './b/Splitter';
import { useZoomPan, ZoomBar } from './b/ZoomPan';
import { numPref, writePref } from './b/prefs';
import { PoseSummary, SwapPairs, bucketsByIndex } from './FacePairs';

// ── Face Manager: build facesets, see their pose coverage, blend identities ──
//   Builder    - images or a clip in, faces cut and scored, prune, build a .fsz  (/api/facemgr/*)
//   Pose radar - where the faceset's faces point; auto-prune blurry / duplicate faces
//   Morph Lab  - blend saved identities (slerp / linear), optional de-identification, preview, save

const clampIndex = (i, n) => Math.max(0, Math.min(i, n - 1));

function Builder({ detectors, onChanged, focus, setFocus, buckets }) {
  const [faces, setFaces] = useState([]);
  const [scores, setScores] = useState([]);
  const [meta, setMeta] = useState([]);
  const [video, setVideo] = useState(null);
  const [frame, setFrame] = useState(1);
  const [detector, setDetector] = useState('scrfd');
  const [restore, setRestore] = useState(false);
  const [threshold, setThreshold] = useState(0.35);
  const [picked, setPicked] = useState(() => new Set());
  const [anchor, setAnchor] = useState(0);
  const [thumb, setThumb] = useState(() => numPref('facemgr.thumb', 84, 48, 220));
  const [busy, setBusy] = useState('');
  const [built, setBuilt] = useState(null);
  const add = useRef(null);
  const fsz = useRef(null);
  const grid = useRef(null);
  const zp = useZoomPan({ resetKey: `${focus}:${faces[focus] ? faces[focus].length : 0}` });
  const apply = (r) => { setFaces(r.faces || []); setScores(r.scores || []); setMeta(r.meta || []); onChanged?.(); };
  // The faceset being built lives in the engine and outlives this screen. Index -1 removes nothing and
  // answers with the current set, so coming back to the screen shows the faces that are still there.
  useEffect(() => {
    let alive = true;
    postJSON('/api/facemgr/remove', { index: -1 }).then((r) => {
      if (!alive || !Array.isArray(r?.faces) || !r.faces.length) return;
      setFaces(r.faces); setScores(r.scores || []); setMeta(r.meta || []);
    }).catch(() => {});
    return () => { alive = false; };
  }, []);
  const call = async (what, fn) => { setBusy(what); try { await fn(); } catch (e) { notify(e.message, 'error'); } finally { setBusy(''); } };
  const focusIdx = faces.length ? clampIndex(focus, faces.length) : -1;
  const pickedList = Array.from(picked).filter((i) => i < faces.length).sort((x, y) => x - y);

  const onThumb = (v) => { setThumb(v); writePref('facemgr.thumb', v); };
  const selectOnly = (i) => { setPicked(new Set([i])); setAnchor(i); setFocus(i); };
  const clickFace = (i, e) => {
    setFocus(i);
    if (e.shiftKey) {
      const [lo, hi] = [Math.min(anchor, i), Math.max(anchor, i)];
      setPicked(new Set(Array.from({ length: hi - lo + 1 }, (_, k) => lo + k)));
    } else if (e.ctrlKey || e.metaKey) {
      setPicked((p) => { const n = new Set(p); if (n.has(i)) n.delete(i); else n.add(i); return n; });
      setAnchor(i);
    } else selectOnly(i);
  };
  const lowQuality = faces.map((_, i) => i).filter((i) => typeof scores[i] === 'number' && scores[i] < threshold);

  // Remove several faces: the engine removes one index at a time and renumbers, so go from the last to the first.
  const removeMany = async (indices, question = `Remove ${indices.length} faces?`) => {
    if (!indices.length) return;
    if (indices.length > 1 && !await confirmFirst({ title: question, verb: 'Remove' })) return;
    call('remove', async () => {
      let last = null;
      for (const index of [...indices].sort((x, y) => y - x)) last = await postJSON('/api/facemgr/remove', { index });
      if (last) { apply(last); const n = (last.faces || []).length; setFocus(clampIndex(focusIdx, n)); }
      setPicked(new Set());
      notify(`Removed ${indices.length} face${indices.length === 1 ? '' : 's'}`);
    });
  };
  const onGridKey = (e) => {
    if (!faces.length) return;
    const el = grid.current;
    const cols = el && el.firstElementChild ? Math.max(1, Math.round(el.clientWidth / (el.firstElementChild.getBoundingClientRect().width + 6))) : 1;
    const move = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols }[e.key];
    if (move !== undefined) {
      e.preventDefault();
      const to = clampIndex((focusIdx < 0 ? 0 : focusIdx) + move, faces.length);
      setFocus(to);
      if (e.shiftKey) { const [lo, hi] = [Math.min(anchor, to), Math.max(anchor, to)]; setPicked(new Set(Array.from({ length: hi - lo + 1 }, (_, k) => lo + k))); } else { setPicked(new Set([to])); setAnchor(to); }
      document.getElementById(`fm-face-${to}`)?.scrollIntoView({ block: 'nearest' });
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a') { e.preventDefault(); setPicked(new Set(faces.map((_, i) => i))); } else if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); removeMany(pickedList.length ? pickedList : [focusIdx]); } else if (e.key === 'Escape') setPicked(new Set());
  };
  const detail = focusIdx >= 0 ? { src: faces[focusIdx], score: scores[focusIdx], m: meta[focusIdx] || {} } : null;
  const tone = (s) => (typeof s !== 'number' ? 'var(--fg-faint)' : s >= 0.6 ? 'var(--ok)' : s >= threshold ? 'var(--warn)' : 'var(--danger)');

  return (
    <Panel title="Faceset builder" accent={`${faces.length} faces`} data-testid="facemgr-builder"
      actions={faces.length > 0 && <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Clear" title="Clear" onClick={() => call('clear', async () => { apply(await postJSON('/api/facemgr/clear', {})); setVideo(null); setBuilt(null); setPicked(new Set()); setFocus(0); })}><Eraser size={14} /></button>}>
      <div className="grid grid-cols-2 gap-2.5">
        <Select label="Detector" value={detector} options={detectors?.length ? detectors : ['scrfd']} onChange={setDetector} />
        <div className="flex items-end"><Switch label="Restore faces" checked={restore} onChange={setRestore} /></div>
      </div>
      <div className="mt-2.5 flex flex-wrap gap-2">
        <button type="button" className="btn flex-1" disabled={!!busy} onClick={() => add.current?.click()}>{busy === 'add' ? <Loader2 size={14} className="animate-spin" /> : <Upload size={14} />} Add images or a clip</button>
        <button type="button" className="btn" disabled={!!busy} onClick={() => fsz.current?.click()}><FolderInput size={14} /> Open .fsz</button>
      </div>
      <input ref={add} type="file" multiple accept="image/*,video/*" className="hidden" onChange={(e) => {
        const files = Array.from(e.target.files || []); e.target.value = ''; if (!files.length) return;
        call('add', async () => {
          const r = await postFiles('/api/facemgr/add', files, { detector, restore: String(restore) }, { timeout: 0 });
          apply(r); setBuilt(null); setPicked(new Set());
          if (r.video) { setVideo({ name: files[0].name, frames: Math.max(1, r.frames || 1), at: Date.now() }); setFrame(1); }
        });
      }} />
      <input ref={fsz} type="file" accept=".fsz,.fsz3d" className="hidden" onChange={(e) => {
        const f = e.target.files?.[0]; e.target.value = ''; if (!f) return;
        call('fsz', async () => { apply(await postFile('/api/facemgr/faceset', f, undefined, { timeout: 0 })); setPicked(new Set()); notify('Faceset opened'); });
      }} />

      {video && (
        <div className="mt-3 rounded-xl border border-[var(--rule)] bg-black/30 p-2.5">
          <div className="mb-1 font-mono text-[11px] text-[var(--fg-dim)]">{video.name} · {video.frames} frames</div>
          <div className="mb-2"><ClipFrame frame={frame} clip={video} /></div>
          <Slider label="Frame" value={frame} min={1} max={video.frames} step={1} onChange={setFrame} />
          <button type="button" className="btn btn-sm mt-1 w-full" disabled={!!busy} onClick={() => call('cut', async () => { apply(await postJSON('/api/facemgr/cut', { frame, detector, restore }, { timeout: 0 })); setPicked(new Set()); notify(`Faces cut from frame ${frame}`); })}>
            {busy === 'cut' ? <Loader2 size={13} className="animate-spin" /> : <Scissors size={13} />} Cut faces from frame {frame}
          </button>
        </div>
      )}

      {faces.length > 0 && (
        <div className="mt-3 flex flex-wrap items-center gap-1.5" role="toolbar" aria-label="Selection" data-testid="facemgr-bulk">
          <span className="mr-1 font-mono text-[11px] text-[var(--fg-dim)]" aria-live="polite"><b className="text-white tnum">{pickedList.length}</b> of {faces.length} selected</span>
          <button type="button" className="chip !h-7" onClick={() => setPicked(new Set(faces.map((_, i) => i)))}><CheckCheck size={12} /> All</button>
          <button type="button" className="chip !h-7" onClick={() => setPicked(new Set())} disabled={!pickedList.length}>None</button>
          <button type="button" className="chip !h-7" onClick={() => setPicked(new Set(faces.map((_, i) => i).filter((i) => !picked.has(i))))}>Invert</button>
          <button type="button" className="chip !h-7" disabled={!lowQuality.length} onClick={() => setPicked(new Set(lowQuality))} title="Select the faces scoring below the prune threshold">Below {threshold.toFixed(2)} <b>{lowQuality.length}</b></button>
          <span className="ml-auto flex gap-1.5">
            <button type="button" className="btn btn-sm" disabled={!!busy || !pickedList.length || pickedList.length === faces.length} onClick={() => { const rest = faces.map((_, i) => i).filter((i) => !picked.has(i)); removeMany(rest, `Keep the ${pickedList.length} selected and remove the other ${rest.length}?`); }}>Keep only selected</button>
          </span>
        </div>
      )}

      <PoseSummary buckets={buckets} />

      <SplitPane id="facemgr-detail" side="second" initial={280} min={200} max={560} label="Resize the face grid and the face view" className="mt-2">
        <div className="min-w-0">
          <ResizeBox id="facemgr-grid" initial={300} min={140} max={900} label="Resize the face grid">
            <div ref={grid} className="sb-facegrid" style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${thumb}px, 1fr))` }} {...(faces.length ? { role: 'listbox', 'aria-multiselectable': true, 'aria-label': 'Faces in the faceset', tabIndex: 0 } : {})}
              aria-activedescendant={focusIdx >= 0 ? `fm-face-${focusIdx}` : undefined} onKeyDown={onGridKey} data-testid="facemgr-grid">
              {faces.map((src, i) => {
                const s = scores[i];
                const m = meta[i] || {};
                return (
                  <div key={i} id={`fm-face-${i}`} role="option" aria-selected={picked.has(i)} onClick={(e) => clickFace(i, e)}
                    className={`tile sb-face aspect-square ${picked.has(i) ? 'selected' : ''} ${i === focusIdx ? 'sb-focus' : ''}`} title={`${m.face_px ? `${m.face_px}px · ` : ''}${m.frontality != null ? `frontal ${(m.frontality * 100).toFixed(0)}% · ` : ''}${typeof s === 'number' ? `quality ${s.toFixed(2)}` : ''}`}>
                    <img src={src} alt={`Face ${i + 1}`} className="h-full w-full object-cover" draggable={false} />
                    {buckets[i] && <span className="absolute left-0.5 top-0.5 rounded bg-black/75 px-1 font-mono text-[9px] text-white" data-testid="face-pose">{buckets[i]}</span>}
                    {typeof s === 'number' && <span className="absolute bottom-0.5 right-0.5 rounded bg-black/75 px-1 font-mono text-[9.5px]" style={{ color: tone(s) }}>{s.toFixed(2)}</span>}
                    {picked.has(i) && <span className="sb-face-check" aria-hidden="true"><Check size={11} /></span>}
                  </div>
                );
              })}
              {!faces.length && <div className="col-span-full py-6 text-center text-[12px] text-[var(--fg-faint)]">No faces yet - add photos of one person, or a clip and cut frames.</div>}
            </div>
          </ResizeBox>
          {faces.length > 0 && <div className="mt-1.5 max-w-[320px]"><Slider label="Thumbnail size" value={thumb} min={48} max={220} step={4} format={(v) => `${v}px`} onChange={onThumb} /></div>}
          {faces.length > 0 && <p className="field-hint">Click selects, Ctrl/Shift extends, arrows move, Delete removes, Ctrl+A selects all.</p>}
        </div>

        <div className="min-w-0 rounded-xl border border-[var(--rule)] bg-black/30 p-2" data-testid="facemgr-detail">
          {!detail && <div className="grid min-h-[160px] place-items-center text-center text-[12px] text-[var(--fg-faint)]">Select a face to inspect it.</div>}
          {detail && (
            <>
              <div className="mb-1.5 flex items-center gap-2">
                <span className="font-mono text-[11px] text-[var(--fg-dim)]">face {focusIdx + 1} of {faces.length}</span>
                <ZoomBar zoom={zp.zoom} zoomBy={zp.zoomBy} reset={zp.reset} className="ml-auto" />
              </div>
              <div {...zp.surfaceProps} className="sb-zoom-surface" aria-label="Selected face. Ctrl and wheel to zoom, drag to pan.">
                <div ref={zp.layerRef} className="sb-cmp-zoom"><img src={detail.src} alt={`Face ${focusIdx + 1}`} className="h-full w-full object-contain" draggable={false} /></div>
              </div>
              <dl className="mt-2 grid grid-cols-3 gap-1.5 font-mono text-[10.5px]">
                <div className="rounded-lg border border-[var(--rule)] px-1.5 py-1"><dt className="text-[var(--fg-faint)]">quality</dt><dd style={{ color: tone(detail.score) }}>{typeof detail.score === 'number' ? detail.score.toFixed(2) : '—'}</dd></div>
                <div className="rounded-lg border border-[var(--rule)] px-1.5 py-1"><dt className="text-[var(--fg-faint)]">size</dt><dd>{detail.m.face_px ? `${detail.m.face_px}px` : '—'}</dd></div>
                <div className="rounded-lg border border-[var(--rule)] px-1.5 py-1"><dt className="text-[var(--fg-faint)]">frontal</dt><dd>{detail.m.frontality != null ? `${(detail.m.frontality * 100).toFixed(0)}%` : '—'}</dd></div>
              </dl>
            </>
          )}
        </div>
      </SplitPane>

      {faces.length > 0 && (
        <>
          <div className="mt-3 flex items-end gap-2">
            <div className="flex-1"><Slider label="Prune below quality" value={threshold} min={0} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={setThreshold} /></div>
            <button type="button" className="btn btn-sm" disabled={!!busy} onClick={() => call('prune', async () => { const r = await postJSON('/api/facemgr/prune', { threshold }); apply(r); setPicked(new Set()); notify(r.removed ? `Removed ${r.removed} low-quality face${r.removed === 1 ? '' : 's'}` : 'Nothing below the threshold'); })}>Prune</button>
          </div>
          <div className="mt-3 flex gap-2">
            <button type="button" className="btn btn-sm" disabled={!!busy} onClick={() => removeMany(pickedList.length ? pickedList : [focusIdx])}><Trash2 size={13} /> Remove selected{pickedList.length > 1 ? ` (${pickedList.length})` : ''}</button>
            <button type="button" className="btn btn-primary btn-sm ml-auto" disabled={!!busy} onClick={() => call('build', async () => { setBuilt(await postJSON('/api/facemgr/build', {})); notify('Faceset file created'); })} data-testid="facemgr-build">
              {busy === 'build' ? <Loader2 size={13} className="animate-spin" /> : <PackageCheck size={13} />} Build .fsz
            </button>
          </div>
          {built?.path && (
            <div className="mt-2 flex flex-wrap gap-2">
              <a className="btn btn-sm" href={fileUrl(built.path)} download><Download size={13} /> {built.name || 'faceset.fsz'}</a>
            </div>
          )}
        </>
      )}
    </Panel>
  );
}

function PoseRadar({ radar, onPruned, focus, onPick }) {
  const [busy, setBusy] = useState(false);
  const pts = (radar?.faces || []).filter((f) => Number.isFinite(f.yaw) && Number.isFinite(f.pitch));
  const R = 110;
  const autoPrune = async () => {
    setBusy(true);
    try {
      const dry = await postJSON('/api/facemgr/auto_prune', { dry_run: true });
      const rm = dry.plan?.remove || [];
      const blurry = rm.filter((d) => d.reason === 'blurry').length;
      if (!rm.length) { notify('Nothing to prune - no blurry or duplicate faces', 'info'); return; }
      if (!await confirmFirst({ title: `Remove ${rm.length} face${rm.length === 1 ? '' : 's'}?`, facts: [`${blurry} blurry, ${rm.length - blurry} duplicate`], verb: 'Remove' })) return;
      const res = await postJSON('/api/facemgr/auto_prune', {});
      notify(`Removed ${res.removed} face${res.removed === 1 ? '' : 's'}`);
      onPruned?.();
    } catch (e) { notify(e.message, 'error'); } finally { setBusy(false); }
  };
  return (
    <Panel title="Pose radar" accent={`${pts.length} faces`} data-testid="facemgr-radar"
      actions={<button type="button" className="btn btn-sm" disabled={busy || !pts.length} onClick={autoPrune}><Sparkles size={13} /> Auto-prune</button>}>
      <div className="flex flex-col items-center">
        <svg width={R * 2 + 20} height={R * 2 + 20} viewBox={`${-R - 10} ${-R - 10} ${R * 2 + 20} ${R * 2 + 20}`} role="img" aria-label="Face poses: yaw left-right, pitch up-down">
          {[1, 0.66, 0.33].map((k) => <circle key={k} r={R * k} fill="none" stroke="rgba(255,255,255,.1)" strokeDasharray="3 4" />)}
          <line x1={-R} x2={R} y1={0} y2={0} stroke="rgba(255,255,255,.12)" /><line y1={-R} y2={R} x1={0} x2={0} stroke="rgba(255,255,255,.12)" />
          <text x={R - 2} y={-4} textAnchor="end" fontSize="9" fill="var(--fg-faint)">right</text>
          <text x={-R + 2} y={-4} fontSize="9" fill="var(--fg-faint)">left</text>
          <text x={4} y={-R + 10} fontSize="9" fill="var(--fg-faint)">up</text>
          {pts.map((f, i) => {
            const x = Math.max(-1, Math.min(1, f.yaw / 90)) * R;
            const y = Math.max(-1, Math.min(1, -f.pitch / 60)) * R;
            const sharp = Number.isFinite(f.sharpness) ? Math.min(1, f.sharpness / 200) : 0.6;
            const idx = Number.isInteger(f.index) ? f.index : i;
            const on = idx === focus;
            return (
              <circle key={i} cx={x} cy={y} r={on ? 6 : 4} fill="var(--accent-2)" stroke={on ? '#fff' : 'none'} strokeWidth={on ? 1.5 : 0} opacity={0.35 + sharp * 0.65} style={{ filter: 'drop-shadow(0 0 4px var(--accent-2))', cursor: 'pointer' }}
                role="button" tabIndex={0} aria-label={`Show face ${idx + 1}`} onClick={() => onPick?.(idx)} onKeyDown={(e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onPick?.(idx); } }}>
                <title>{`face ${idx} · yaw ${f.yaw.toFixed(0)}° · pitch ${f.pitch.toFixed(0)}°`}</title>
              </circle>
            );
          })}
        </svg>
        {radar?.missing?.length > 0 && <div className="mt-1 text-center text-[12px] text-[var(--warn)]">No faces looking {radar.missing.map((m) => String(m).replace(/_/g, ' ')).join(', ')} - swaps at those angles fall back to the nearest face.</div>}
        {!pts.length && <div className="text-[12px] text-[var(--fg-faint)]">Add faces in the builder to see their pose coverage.</div>}
      </div>
    </Panel>
  );
}

function MorphLab() {
  const [cands, setCands] = useState(null);
  const [picked, setPicked] = useState([]);
  const [weights, setWeights] = useState({});
  const [mode, setMode] = useState('slerp');
  const [deid, setDeid] = useState({ enabled: false, references: [], max_cosine: 0.3 });
  const [summary, setSummary] = useState(null);
  const [name, setName] = useState('');
  const [busy, setBusy] = useState('');
  const load = async () => { try { setCands((await getJSON('/api/facemgr/morph/candidates')).candidates || []); } catch (e) { notify(e.message, 'error'); setCands([]); } };
  useEffect(() => { load(); }, []);
  const body = useMemo(() => ({
    components: picked.map((id) => ({ id, weight: weights[id] ?? 1 })),
    mode,
    deidentify: deid.enabled && deid.references.length ? deid : { enabled: false, references: [] },
  }), [picked, weights, mode, deid]);
  const usable = picked.length >= 2;
  const req = useRef(0);
  useEffect(() => {
    if (!usable) { setSummary(null); return undefined; }
    const id = ++req.current;
    const t = setTimeout(async () => {
      try { const r = await postJSON('/api/facemgr/morph/blend', body); if (req.current === id) setSummary(r); }
      catch (e) { if (req.current === id) setSummary({ error: e.message }); }
    }, 250);
    return () => clearTimeout(t);
  }, [JSON.stringify(body), usable]); // eslint-disable-line react-hooks/exhaustive-deps
  const toggle = (id) => setPicked((p) => (p.includes(id) ? p.filter((x) => x !== id) : [...p, id]));
  const byId = Object.fromEntries((cands || []).map((c) => [c.id, c]));

  return (
    <Panel title="Identity Morph (offline .fsz)" accent="identity blending" beam={usable} data-testid="facemgr-morph">
      <p className="text-[12px] text-[var(--fg-dim)]">Pick two or more identities and weigh them. Slerp keeps the blend on the identity sphere; linear averages.</p>
      <div className="mt-2 grid max-h-[220px] grid-cols-3 gap-1.5 overflow-y-auto sm:grid-cols-4">
        {(cands || []).map((c) => (
          <button key={c.id} type="button" aria-pressed={picked.includes(c.id)} disabled={c.available === false} title={c.reason || c.label}
            onClick={() => toggle(c.id)} className={`tile flex flex-col items-center gap-1 p-1.5 ${picked.includes(c.id) ? 'selected' : ''} ${c.available === false ? 'opacity-40' : ''}`}>
            {c.thumb ? <img src={c.thumb} alt="" className="h-12 w-12 rounded-full object-cover" /> : <span className="grid h-12 w-12 place-items-center rounded-full bg-white/5"><FlaskConical size={16} /></span>}
            <span className="w-full truncate text-center text-[10.5px]">{c.label}</span>
            <span className="font-mono text-[9.5px] text-[var(--fg-faint)]">{c.kind === 'source' ? 'cast' : c.kind}{c.faces ? ` · ${c.faces}` : ''}</span>
          </button>
        ))}
        {cands && !cands.length && <div className="col-span-full py-4 text-center text-[12px] text-[var(--fg-faint)]">No identities yet: add cast faces or save facesets.</div>}
      </div>
      {picked.length > 0 && (
        <div className="mt-3 space-y-2">
          {picked.map((id) => (
            <Slider key={id} label={byId[id]?.label || id} value={weights[id] ?? 1} min={0} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => setWeights((w) => ({ ...w, [id]: v }))} />
          ))}
          <div className="flex gap-1.5" role="radiogroup" aria-label="Blend mode">
            {[['slerp', 'Slerp'], ['linear', 'Linear']].map(([m, l]) => <button key={m} type="button" role="radio" aria-checked={mode === m} className={`chip !h-7 ${mode === m ? 'on' : ''}`} onClick={() => setMode(m)}>{l}</button>)}
          </div>
          <div className="rounded-xl border border-[var(--rule)] bg-black/30 p-2">
            <Switch label="De-identify" hint="Keep the blend away from chosen identities" checked={deid.enabled} onChange={(v) => setDeid((d) => ({ ...d, enabled: v }))} />
            {deid.enabled && (
              <>
                <div className="mt-1 flex flex-wrap gap-1">
                  {(cands || []).map((c) => <button key={c.id} type="button" aria-pressed={deid.references.includes(c.id)} className={`chip ${deid.references.includes(c.id) ? 'on' : ''}`}
                    onClick={() => setDeid((d) => ({ ...d, references: d.references.includes(c.id) ? d.references.filter((x) => x !== c.id) : [...d.references, c.id] }))}><ShieldOff size={11} /> {c.label}</button>)}
                </div>
                <div className="mt-2"><Slider label="Max similarity to them" value={deid.max_cosine} min={0} max={1} step={0.01} format={(v) => v.toFixed(2)} onChange={(v) => setDeid((d) => ({ ...d, max_cosine: v }))} /></div>
              </>
            )}
          </div>
        </div>
      )}
      {summary && (
        <div className="mt-3 rounded-xl border border-[var(--rule)] bg-black/40 p-2.5 text-[12px]" data-testid="morph-summary">
          {summary.error ? <span className="text-[var(--danger)]">{summary.error}</span> : (
            <>
              <div className="mb-1 font-mono text-[10.5px] uppercase tracking-[0.14em] text-[var(--fg-faint)]">similarity of the blend to each input</div>
              {(summary.cosine_to_each || []).map((c, i) => (
                <div key={i} className="flex items-center gap-2">
                  <span className="w-28 truncate">{byId[picked[i]]?.label || picked[i]}</span>
                  <div className="bar flex-1"><i style={{ width: `${Math.max(0, c) * 100}%` }} /></div>
                  <span className="w-12 text-right font-mono tnum"><NumberTicker value={c} decimals={3} /></span>
                </div>
              ))}
              {summary.warning && <div className="mt-1 text-[var(--warn)]">{summary.warning}</div>}
            </>
          )}
        </div>
      )}
      <div className="mt-3 flex flex-wrap items-end gap-2">
        <button type="button" className="btn btn-sm" disabled={!usable || !!busy} onClick={async () => {
          const labels = picked.map((id) => byId[id]?.label || id);
          if (!await confirmAuthorization('previewing this identity morph', [labels.join(', ')])) return;
          setBusy('preview');
          try {
            await postJSON('/api/facemgr/morph/preview', { ...body, consent_attested: true }, { timeout: 0 });
            await useStudio.getState().refresh();
            notify('Blend set as the live identity - open the Studio to see it', 'info');
          }
          catch (e) { notify(e.message, 'error'); } finally { setBusy(''); }
        }}><Eye size={13} /> Preview in Studio</button>
        <input className="input !h-8 flex-1 text-[12px]" placeholder="blend name" value={name} onChange={(e) => setName(e.target.value)} aria-label="Blend name" />
        <button type="button" className="btn btn-primary btn-sm" disabled={!usable || !name.trim() || !!busy} onClick={async () => {
          const labels = picked.map((id) => byId[id]?.label || id);
          if (!await confirmAuthorization('saving this blended identity', [labels.join(', ')])) return;
          setBusy('save');
          try { const r = await postJSON('/api/facemgr/morph/save', { ...body, name: name.trim(), consent_attested: true }); notify(`Saved “${r.saved}.fsz” to the faceset library`); setName(''); load(); }
          catch (e) { notify(e.message, 'error'); } finally { setBusy(''); }
        }}><Save size={13} /> Save</button>
      </div>
    </Panel>
  );
}

export default function FaceManager({ meta }) {
  const [key, setKey] = useState(0);
  const [focus, setFocus] = useState(0);
  const bump = () => setKey((k) => k + 1);
  // The radar is read once here: the builder's pose badges and the radar show the same poses.
  const [radar, setRadar] = useState(null);
  useEffect(() => {
    let alive = true;
    getJSON('/api/facemgr/radar').then((r) => { if (alive) setRadar(r); }).catch(() => { if (alive) setRadar(null); });
    return () => { alive = false; };
  }, [key]);
  const buckets = useMemo(() => bucketsByIndex(radar?.faces), [radar]);
  return (
    <div className="mx-auto max-w-[1800px] space-y-3" data-testid="facemgr">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight"><SplitText text="Face Manager" className="gradient-text" /></h1>
        <p className="text-[13px] text-[var(--fg-dim)]">Build facesets, check their pose coverage, and blend identities.</p>
      </div>
      <SplitPane id="facemgr" side="second" initial={520} min={360} max={900} label="Resize the builder and the pose and morph panels">
        <Builder detectors={meta?.detector_engines} onChanged={bump} focus={focus} setFocus={setFocus} buckets={buckets} />
        <div className="flex min-w-0 flex-col gap-3">
          <PoseRadar radar={radar} onPruned={bump} focus={focus} onPick={setFocus} />
          <SwapPairs />
          <MorphLab />
        </div>
      </SplitPane>
    </div>
  );
}
