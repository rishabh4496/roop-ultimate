// The choices most clips need: a preset, the models, the look, the sound and the colour.
import { useEffect, useRef, useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { Download, Ellipsis, Plus, Upload } from 'lucide-react';
import { confirmFirst } from '@state/ask';
import { notify } from '@state/notices';
import { useLuts, writes } from '@state/queries';
import {
  mouthAdvisory, mouthClampOffset, MOUTH_AUDIO_ACCEPT, MOUTH_MODE_HINTS, MOUTH_MODE_LABELS, MOUTH_MODES, MOUTH_OFFSET_LIMIT_MS, mouthModeOf, mouthModePatch,
  mouthOffsetMeaning, mouthOffsetText, restorerNote, swapperOptions, type SettingsPatch,
} from '../engine';
import { builtinPresets, changedFromDefault, fitToMeta, LOOK_KEYS, matchesPatch, PIPELINE_KEYS, SLOT_IDS, slotDistance, ULTRAMAX_REALISM_KEYS } from '../engine/presets';
import { usePresets } from '../engine/presetStore';
import { HYBRID_COLOR_MODES, hybrid, LIPSYNC_ITEMS } from '../engine/models/fineTuneSpec';
import { baseName, downloadText } from '../engine/models/format';
import { currentTarget, useStudio } from '../engine/studio';
import { Button, Field, IconButton, Menu, Select, Slider, TextInput } from '../ui';
import { applyPatch, replaceAudio, studio } from './actions';
import { One } from './One';
import { SettingSelect, SettingSlider, SettingSwitch, SpecItems, valueOf } from './settingControls';

/** How many settings of a section differ from the engine's defaults, and a way back. */
function Changed({ settingKeys, title }: { settingKeys: readonly string[]; title: string }) {
  const settings = useStudio((s) => s.settings);
  const defaults = useStudio((s) => s.settingsDefaults);
  const changed = changedFromDefault(settings, defaults, settingKeys);
  if (!changed.length || !defaults) return null;
  return <Button size="sm" variant="quiet" tip={`Put ${title.toLowerCase()} back to the engine's defaults`} onClick={() => { void applyPatch(`the defaults for ${title.toLowerCase()}`, Object.fromEntries(changed.map((k) => [k, defaults[k]]))); }}>{`${changed.length} changed`}</Button>;
}

// ── presets and the two setups ──────────────────────────────────────────────
function PresetRow({ name, hint, patch, menu }: { name: string; hint?: string; patch: SettingsPatch; menu?: React.ReactNode }) {
  const used = useStudio((s) => matchesPatch(s.settings, patch));
  return (
    <div className="st-preset" data-selected={used || undefined}>
      <div className="st-words"><span>{name}</span>{hint && <span className="st-wrap">{hint}</span>}</div>
      {used ? <span className="count">In use</span> : <Button size="sm" onClick={() => { void applyPatch(name, patch); }}>Apply</Button>}
      {menu}
    </div>
  );
}

function Presets() {
  const meta = useStudio((s) => s.meta);
  const own = usePresets((s) => s.list);
  const synced = usePresets((s) => s.synced);
  const loadPresets = usePresets((s) => s.load);
  const savePreset = usePresets((s) => s.save);
  const removePreset = usePresets((s) => s.remove);
  const importPresets = usePresets((s) => s.importText);
  const exportPresets = usePresets((s) => s.exportText);
  const [name, setName] = useState('');
  const [all, setAll] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  useEffect(() => { void loadPresets(); }, [loadPresets]);
  const save = () => { const why = savePreset(name, studio().settings); if (why) notify(why, 'warn'); else { notify(`${name.trim()} saved`); setName(''); } };
  const built = builtinPresets(meta);
  const shown = all ? built : built.filter((p) => !p.secondary);
  return (
    <One id="presets" title="Presets" aside={own.length ? <span className="count">{own.length}</span> : undefined}>
      {shown.map((p) => <PresetRow key={p.id} name={p.name} patch={p.patch} hint={[p.hint.replace(/\.$/, ''), p.heavy ? 'Slow' : '', p.dropped.length ? `Without ${p.dropped.length} parts this engine does not have` : ''].filter(Boolean).join('. ')} />)}
      {built.length > shown.length && <Button size="sm" variant="quiet" onClick={() => setAll(true)}>{`Show ${built.length - shown.length} more`}</Button>}
      {own.length > 0 && <h4>Yours</h4>}
      {own.map((p) => {
        const { patch, dropped } = fitToMeta(p.settings, meta);
        return (
          <PresetRow key={p.name} name={p.name} patch={patch} hint={dropped.length ? `Without ${dropped.length} parts this engine does not have` : undefined}
            menu={<Menu label={`Actions for ${p.name}`} align="end" trigger={(t) => <IconButton {...t} size="sm" icon={Ellipsis} label={`Actions for ${p.name}`} />} items={[
              { label: 'Replace with the current settings', onSelect: () => { void confirmFirst({ title: `Replace ${p.name}?`, facts: ['The settings saved in it are overwritten'], verb: 'Replace' }).then((ok) => { if (ok) { const why = savePreset(p.name, studio().settings); if (why) notify(why, 'warn'); } }); } },
              { label: 'Delete', danger: true, onSelect: () => { void confirmFirst({ title: `Delete ${p.name}?`, facts: ['It cannot be brought back unless you exported it'], verb: 'Delete' }).then((ok) => { if (ok) removePreset(p.name); }); } },
            ]} />} />
        );
      })}
      <div className="st-row">
        <TextInput label="Name for a new preset" hideLabel className="st-grow" value={name} onChange={setName} placeholder="Name for the current settings" />
        <Button icon={Plus} disabled={!name.trim()} why="Name it first" onClick={save}>Save</Button>
      </div>
      <div className="st-row">
        <input ref={file} type="file" accept="application/json,.json" hidden aria-label="Preset file" onChange={(e) => {
          const chosen = e.target.files?.[0];
          e.target.value = '';
          void chosen?.text().then((text) => { const n = importPresets(text); notify(n ? `${n} presets added` : 'That file holds no presets', n ? 'success' : 'warn'); });
        }} />
        <Button size="sm" variant="quiet" icon={Upload} onClick={() => file.current?.click()}>Import</Button>
        <Button size="sm" variant="quiet" icon={Download} disabled={!own.length} why="None saved yet" onClick={() => downloadText('roop-presets.json', exportPresets(), 'application/json')}>Export</Button>
      </div>
      {synced === false && <p className="st-note">The engine did not answer, so your presets are kept in this browser only.</p>}
      <Setups />
    </One>
  );
}

function Setups() {
  const slots = useStudio((s) => s.slots);
  const active = useStudio((s) => s.activeSlot);
  const settings = useStudio((s) => s.settings);
  const s = studio();
  return (
    <Field label="Two setups to compare" layout="stack" hint="Keep one setup in A and another in B, then switch between them on the same frame">
      {() => (
        <div className="st-chips">
          {SLOT_IDS.map((id) => {
            const held = slots[id];
            const away = slotDistance(settings, held);
            return (
              <span key={id} className="st-row">
                <Button size="sm" pressed={active === id && !!held && away === 0} disabled={!held} why={`Nothing kept in ${id} yet`} onClick={() => { s.recallSlot(id); }}>{`Setup ${id}`}</Button>
                <Button size="sm" variant="quiet" onClick={() => s.storeSlot(id)}>{held && away ? `Keep here, ${away} differ` : 'Keep here'}</Button>
              </span>
            );
          })}
          <Button size="sm" variant="quiet" disabled={!slots.A || !slots.B} why="Keep a setup in both first" onClick={() => { s.swapSlots(); }}>Switch</Button>
        </div>
      )}
    </Field>
  );
}

// ── models ──────────────────────────────────────────────────────────────────
function Models() {
  const meta = useStudio((s) => s.meta);
  const settings = useStudio((s) => s.settings);
  const video = useStudio((s) => (s.targets[s.selectedTarget]?.frames ?? 0) > 1);
  const read = (key: string) => (key === '__video' ? video : valueOf(settings, key));
  const swappers = swapperOptions(meta?.swap_models, settings?.swap_model).flatMap((g) => g.options.map((o) => ({ ...o, group: g.group })));
  return (
    <One id="model" title="Models" aside={<Changed title="Models" settingKeys={PIPELINE_KEYS} />}>
      <SettingSelect setting="swap_model" label="Swapper" help="The network that paints the new face" options={swappers} />
      <SettingSelect setting="selected_enhancer" label="Restorer" help="Sharpens the swapped face" options={meta?.enhancers} hint={restorerNote(settings) || undefined} />
      <SettingSelect setting="mask_engine" label="Mask" help="Decides where the swap ends and the clip begins" options={meta?.mask_engines} />
      <SettingSelect setting="detector_engine" label="Face finder" options={meta?.detector_engines} />
      <SettingSelect setting="subsample_upscale" label="Face detail" help="The size a face is worked on. Larger is slower" options={meta?.upscale} />
      {hybrid(read)
        ? <SettingSelect setting="stage4_color_mode" label="Colour match" options={HYBRID_COLOR_MODES} />
        : <SettingSelect setting="color_transfer_mode" label="Colour match" options={meta?.color_transfer_modes} />}
    </One>
  );
}

// ── look ────────────────────────────────────────────────────────────────────
const percent = (v: number) => `${Math.round(v * 100)}%`;
function Look() {
  const ultra = useStudio((s) => s.settings?.selected_enhancer === 'UltraMax');
  return (
    <>
      <One id="look" title="Look" aside={<Changed title="Look" settingKeys={LOOK_KEYS} />}>
        <SettingSlider setting="blend_ratio" label="Blend" help="How much of the swapped face shows. Lower lets the original through" min={0} max={1} step={0.01} format={percent} />
        <SettingSlider setting="max_face_distance" label="Match tolerance" help="How different a face may look and still count as the same person. Higher swaps more frames, and may swap the wrong person" min={0.2} max={1.5} step={0.01} format={(v) => v.toFixed(2)} />
        <SettingSlider setting="face_mask_blend" label="Edge softness" min={0} max={100} step={1} />
        <SettingSlider setting="merger_sharpen" label="Sharpen" min={0} max={1} step={0.01} format={percent} />
        <SettingSlider setting="face_detector_threshold" label="Face finder strictness" help="Lower finds hidden and tiny faces, and more false ones" min={0.1} max={0.95} step={0.01} format={(v) => v.toFixed(2)} />
      </One>
      {ultra && (
        <One id="ultramax" title="UltraMax realism" aside={<Changed title="UltraMax realism" settingKeys={ULTRAMAX_REALISM_KEYS} />}>
          <SettingSlider setting="ultramax_texture_detail" fallback={0.42} label="Skin texture" help="Pores and fine lines carried over from the clip" min={0} max={1} step={0.01} format={percent} />
          <SettingSlider setting="ultramax_grain_match" fallback={0.3} label="Grain" help="Adds the clip's own grain to the restored face" min={0} max={1} step={0.01} format={percent} />
          <SettingSlider setting="ultramax_eye_protect" fallback={0.65} label="Protect the eyes" help="Keeps the restorer from redrawing the eyes" min={0} max={1} step={0.01} format={percent} />
          <SettingSwitch setting="ultramax_local_color" fallback label="Match colour by area" help="Matches cheeks, brow and chin on their own instead of the whole face at once" />
        </One>
      )}
    </>
  );
}

// ── sound and mouth ─────────────────────────────────────────────────────────
const NO_AUDIO: Record<string, unknown> = {};
function Mouth() {
  const settings = useStudio((s) => s.settings);
  const meta = useStudio((s) => s.meta);
  const target = useStudio(currentTarget);
  const audio = useStudio((s) => s.clipFx[s.targetMediaId ?? '']?.audio) ?? NO_AUDIO;
  const [busy, setBusy] = useState(false);
  const file = useRef<HTMLInputElement>(null);
  const mode = mouthModeOf(settings);
  const path = typeof audio.override_audio_path === 'string' ? audio.override_audio_path : '';
  const offset = mouthClampOffset(audio.audio_offset_ms);
  const advice = mouthAdvisory({ ...settings, ...audio }, { isImage: (target?.frames ?? 0) <= 1 });
  const set = (patch: Record<string, unknown>) => studio().updateClipFx((fx) => ({ audio: { ...fx.audio, ...patch } }));
  return (
    <One id="mouth" title="Sound and mouth">
      <Select label="Mouth" layout="stack" value={mode} hint={MOUTH_MODE_HINTS[mode]} onChange={(v) => { void studio().setSettings(mouthModePatch(v)); }} options={MOUTH_MODES.map((m) => ({ value: m, label: MOUTH_MODE_LABELS[m] }))} />
      {mode === 'audio_driven_sync' && <SettingSelect setting="lipsync_model" label="Lip-sync model" options={meta?.lipsync_models} />}
      {mode === 'audio_driven_sync' && <SpecItems items={LIPSYNC_ITEMS} />}
      {advice && <p className="st-note" data-tone="caution">{advice.text}</p>}
      <input ref={file} type="file" accept={MOUTH_AUDIO_ACCEPT} hidden aria-label="Sound file" onChange={(e) => {
        const chosen = e.target.files?.[0];
        e.target.value = '';
        if (chosen) { setBusy(true); void replaceAudio(chosen).finally(() => setBusy(false)); }
      }} />
      <Field label="Sound" hint={path ? 'This file replaces the sound of the clip' : 'The clip keeps its own sound'}>
        {() => (
          <div className="st-row">
            <span className="st-grow figures">{path ? baseName(path) : 'From the clip'}</span>
            {path && <Button size="sm" variant="quiet" onClick={() => set({ override_audio_path: null })}>Remove</Button>}
            <Button size="sm" busy={busy} disabled={!target} why="Add a clip first" onClick={() => file.current?.click()}>Replace</Button>
          </div>
        )}
      </Field>
      <Slider label="Sound offset" min={-MOUTH_OFFSET_LIMIT_MS} max={MOUTH_OFFSET_LIMIT_MS} step={10} value={offset} defaultValue={0} format={mouthOffsetText} hint={mouthOffsetMeaning(offset)} disabled={!target} why="Add a clip first" onCommit={(v) => set({ audio_offset_ms: v })} />
    </One>
  );
}

// ── colour ──────────────────────────────────────────────────────────────────
const GRADE: SettingsPatch = { lut_path: '', lut_opacity: 1, color_temperature: 0, color_tint: 0, color_vibrance: 0, color_skin_protect: 1, lift_m: 0, gamma_m: 1, gain_m: 1 };
const signed = (v: number) => `${v > 0 ? '+' : ''}${v.toFixed(2)}`;
const plain = (v: number) => v.toFixed(2);
function Grade() {
  const settings = useStudio((s) => s.settings);
  const { data: luts = [], error } = useLuts();
  const upload = useMutation(writes.uploadLut);
  const file = useRef<HTMLInputElement>(null);
  const lut = String(valueOf(settings, 'lut_path') ?? '');
  const bake = !!settings?.lut_bake;
  const graded = Object.entries(GRADE).some(([k, v]) => (settings?.[k] ?? v) !== v);
  const slider = (setting: string, label: string, min: number, max: number, step: number, format = signed) => <SettingSlider setting={setting} fallback={GRADE[setting]} label={label} min={min} max={max} step={step} format={format} />;
  return (
    <One id="grade" title="Colour grade" aside={graded ? <Button size="sm" variant="quiet" onClick={() => { void applyPatch('a neutral grade', GRADE); }}>Clear</Button> : undefined}>
      <SettingSwitch setting="lut_bake" fallback={false} label="Put the grade in the render" hint={graded && !bake ? 'The grade shows in the preview only' : undefined} />
      <Select label="LUT" value={lut} error={error ? 'The list of LUTs did not load' : null} onChange={(v) => { void studio().setSetting('lut_path', v); }} options={[{ value: '', label: 'None' }, ...luts.map((l) => ({ value: l.path, label: l.name })), ...(lut && !luts.some((l) => l.path === lut) ? [{ value: lut, label: baseName(lut) }] : [])]} />
      <input ref={file} type="file" accept=".cube" hidden aria-label="LUT file" onChange={(e) => {
        const chosen = e.target.files?.[0];
        e.target.value = '';
        if (chosen) upload.mutate(chosen, { onSuccess: (r) => { void studio().setSetting('lut_path', r.path); }, onError: (e2) => notify(e2.message, 'error') });
      }} />
      <Button size="sm" icon={Upload} busy={upload.isPending} onClick={() => file.current?.click()}>Add a LUT file</Button>
      {lut && slider('lut_opacity', 'LUT strength', 0, 1, 0.01, percent)}
      {slider('color_temperature', 'Temperature', -1, 1, 0.02)}
      {slider('color_tint', 'Tint', -1, 1, 0.02)}
      {slider('color_vibrance', 'Vibrance', -1, 1, 0.02)}
      {slider('color_skin_protect', 'Protect skin', 0, 1, 0.05, percent)}
      {slider('lift_m', 'Lift', -0.5, 0.5, 0.01)}
      {slider('gamma_m', 'Gamma', 0.2, 2.5, 0.01, plain)}
      {slider('gain_m', 'Gain', 0, 2.5, 0.01, plain)}
    </One>
  );
}

export function SetupTab() {
  return <><Presets /><Models /><Look /><Mouth /><Grade /></>;
}
