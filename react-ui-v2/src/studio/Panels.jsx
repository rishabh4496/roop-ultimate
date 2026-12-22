import React, { useEffect, useRef, useState } from 'react';
import { useShallow } from 'zustand/react/shallow';
import { Cpu, Wand2, Layers, Crosshair, Clapperboard } from 'lucide-react';
import { getJSON, postFile, postJSON } from '@engine/api';
import { swapperOptions } from '@engine/components/faceswap/pipelineRules.js';
import { AUDIO_ACCEPT, MODES, MODE_LABELS, MODE_HINTS, OFFSET_LIMIT_MS, clampOffset, modeOf, modePatch, offsetText } from '@engine/components/faceswap/mouthCustody.js';
import { useStudio } from '../engine/studio';
import { useRun } from '../engine/run';
import { PIPELINE_KEYS, LOOK_KEYS } from '../engine/presets';
import { clipFxOf, clipKeyOf } from '../engine/payload';
import { PipelineBeams } from '../fx/effects';
import { notify } from '../ui/controls';
import UltraMaxRealismSection from '../ui/UltraMaxRealismSection';
import { Section, SettingSelect, SettingSlider, RSelect, RSlider, Ctl } from './panels/ui';
import { Items, valueOf } from './panels/FineTune';
import { hybrid, HYBRID_COLOR_MODES, LIPSYNC_ITEMS } from './panels/fineTuneSpec';
import './panels/keys';

// The cast, media and people panels live in ./panels; re-exported so the Studio imports them from here.
export { CastPanel } from './panels/CastPanel';
export { TargetsPanel } from './panels/TargetsPanel';
export { PeoplePanel } from './panels/PeoplePanel';
export { AnglePanel } from './panels/AnglePanel';

// ── Pipeline: the models, as a flowing diagram + selectors ───────────────────
export function PipelinePanel() {
  const meta = useStudio((s) => s.meta);
  const settings = useStudio((s) => s.settings) || {};
  const live = useRun((r) => r.progress.processing && !r.progress.paused);
  const nodes = [
    { id: 'detect', label: 'Detect', icon: Crosshair, value: settings.detector_engine },
    { id: 'swap', label: 'Swap', icon: Wand2, value: settings.swap_model },
    { id: 'mask', label: 'Mask', icon: Layers, value: settings.mask_engine },
    { id: 'restore', label: 'Restore', icon: Cpu, value: settings.selected_enhancer },
    // The codec setting is output_video_codec; `video_codec` does not exist, so this node always read "file".
    { id: 'out', label: 'Output', icon: Clapperboard, value: settings.output_video_codec || settings.output_method || 'file' },
  ];
  return (
    <Section id="pipeline" title="Pipeline" accent={live ? 'live' : undefined} beam={live} keys={PIPELINE_KEYS} data-testid="pipeline">
      <PipelineBeams nodes={nodes} live={live} className="mb-3 px-1" />
      <div className="st-grid2">
        <SettingSelect setting="swap_model" label="Swapper" options={swapperOptions(meta?.swap_models, settings.swap_model)} />
        <SettingSelect setting="selected_enhancer" label="Restorer" options={meta?.enhancers || []} />
        <SettingSelect setting="mask_engine" label="Mask" options={meta?.mask_engines || []} />
        <SettingSelect setting="detector_engine" label="Detector" options={meta?.detector_engines || []} />
        <SettingSelect setting="subsample_upscale" label="Swap resolution" options={meta?.upscale || []} />
        {hybrid((key) => valueOf(settings, key)) ? (
          <SettingSelect setting="stage4_color_mode" label="Masked colour match" options={HYBRID_COLOR_MODES} fallback="DFL_MKL" />
        ) : (
          <SettingSelect setting="color_transfer_mode" label="Colour match" options={meta?.color_transfer_modes || []} />
        )}
      </div>
      <UltraMaxRealismSection className="mt-3" testId="studio-ultramax-realism" />
    </Section>
  );
}

// ── Look: the sliders people actually reach for ──────────────────────────────
const pct = (v) => `${Math.round(v * 100)}%`;
const fixed2 = (v) => Number(v).toFixed(2);

export function LookPanel() {
  return (
    <Section id="look" title="Look" keys={LOOK_KEYS} data-testid="look">
      <div className="space-y-2.5">
        <SettingSlider setting="blend_ratio" fallback={0.8} label="Blend" min={0} max={1} step={0.01} format={pct} />
        <SettingSlider setting="max_face_distance" fallback={0.75} label="Identity distance" hint="How unlike the source a face may be and still swap" min={0.2} max={1.5} step={0.01} format={fixed2} />
        <SettingSlider setting="face_mask_blend" fallback={25} label="Mask feather" min={0} max={100} step={1} />
        <SettingSlider setting="merger_sharpen" fallback={0} label="Sharpen" min={0} max={1} step={0.01} format={pct} />
        <SettingSlider setting="face_detector_threshold" fallback={0.5} label="Detection threshold" min={0.1} max={0.95} step={0.01} format={fixed2} />
      </div>
    </Section>
  );
}

const AUDIO_KEYS = ['mouth_custody_mode', 'lipsync_model', ...LIPSYNC_ITEMS.map((i) => i.key)];

export function AudioPanel() {
  const view = useStudio(useShallow((s) => ({ clipFx: s.clipFx, targetMediaId: s.targetMediaId, selectedTarget: s.selectedTarget })));
  const settings = useStudio((s) => s.settings) || {};
  const defaults = useStudio((s) => s.settingsDefaults);
  const lipsyncModels = useStudio((s) => s.meta?.lipsync_models) || [];
  const [uploading, setUploading] = useState(false);
  const input = useRef(null);
  const act = useStudio.getState();
  const fx = clipFxOf(view);
  const mode = modeOf(settings);
  const defaultMode = defaults ? modeOf(defaults) : null;
  const track = fx.audio?.override_audio_path;
  const offset = clampOffset(fx.audio?.audio_offset_ms ?? settings.audio_offset_ms);
  const upload = async (event) => {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file) return;
    const key = clipKeyOf(view);
    setUploading(true);
    try {
      const result = await postFile('/api/lipsync/audio/add', file, undefined, { timeout: 0 });
      act.updateClipFx((current) => ({ audio: { ...current.audio, override_audio_path: result.path } }), key);
    } catch (error) {
      notify(error.message, 'error');
    } finally {
      setUploading(false);
    }
  };
  return (
    <Section id="audio" title="Audio & mouth" keys={AUDIO_KEYS} data-testid="studio-audio">
      <div className="space-y-2.5">
        <RSelect label="Mouth mode" hint={MODE_HINTS[mode]} value={mode}
          options={MODES.map((value) => ({ value, label: MODE_LABELS[value] }))}
          changed={defaultMode !== null && mode !== defaultMode} onReset={() => act.setSettings(modePatch(defaultMode))} defaultText={defaultMode ? MODE_LABELS[defaultMode] : undefined}
          onChange={(value) => act.setSettings(modePatch(value))} />
        {mode === 'audio_driven_sync' && <SettingSelect setting="lipsync_model" fallback="wav2lip" label="Lip-sync model" options={lipsyncModels} />}
        {mode === 'audio_driven_sync' && <Items items={LIPSYNC_ITEMS} v={(k) => valueOf(settings, k)} />}
        <Ctl label="External audio">
          <div className="flex flex-wrap items-center gap-2">
            <input ref={input} type="file" accept={AUDIO_ACCEPT} hidden onChange={upload} aria-label="External audio file" />
            <button type="button" className="btn btn-sm" disabled={uploading} onClick={() => input.current?.click()}>
              {uploading ? 'Uploading…' : track ? 'Replace audio' : 'Add external audio'}
            </button>
            {track && <button type="button" className="btn btn-ghost btn-sm" onClick={() => act.updateClipFx((current) => ({ audio: { ...current.audio, override_audio_path: null } }))}>Use original audio</button>}
          </div>
          {track && <div className="mt-1.5 break-all text-[12px] text-[var(--fg-dim)]">{track.split(/[\\/]/).pop()}</div>}
        </Ctl>
        <RSlider label="Audio offset" min={-OFFSET_LIMIT_MS} max={OFFSET_LIMIT_MS} step={1} format={offsetText} value={offset}
          changed={offset !== 0} defaultText="0" onReset={() => act.updateClipFx((current) => ({ audio: { ...current.audio, audio_offset_ms: 0 } }))}
          onChange={(value) => act.updateClipFx((current) => ({ audio: { ...current.audio, audio_offset_ms: value } }))} />
      </div>
    </Section>
  );
}

// ── Library drawer content (also the Library screen's data) ──────────────────
export function useFacesetLibrary() {
  const [entries, setEntries] = useState(null);
  const [error, setError] = useState(null);
  const load = async () => {
    try { const r = await getJSON('/api/faceset/library'); setEntries(Array.isArray(r?.entries) ? r.entries : []); setError(null); }
    catch (e) { setError(e.message); setEntries([]); }
  };
  useEffect(() => { load(); }, []);
  const act = async (path, body, msg) => {
    try {
      const r = await postJSON(path, body, { timeout: 0 });
      if (r?.entries) setEntries(r.entries); else await load();
      if (msg) notify(typeof msg === 'function' ? msg(r) : msg);
      return r;
    } catch (e) { notify(e.message, 'error'); return null; }
  };
  return {
    entries, error, reload: load,
    loadInto: async (e) => { const r = await act('/api/faceset/library/load', { filename: e.filename }, `Loaded “${e.name}” into the cast`); await useStudio.getState().refresh(); return r; },
    save: (name) => act('/api/faceset/library/save', { name }, (r) => `Saved “${r?.saved || name}” to the library`),
    remove: (e) => act('/api/faceset/library/delete', { filename: e.filename }, `Deleted “${e.name}”`),
    rename: (e, name) => act('/api/faceset/library/rename', { filename: e.filename, name }, `Renamed to “${name}”`),
  };
}
