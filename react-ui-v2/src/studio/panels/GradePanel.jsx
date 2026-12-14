// The frame colour grade (app/roop/color_grade.py): a 3D .cube LUT, temperature / tint, lift / gamma /
// gain and skin-protected vibrance. The engine composes all of it into one LUT, applies it to the
// preview, and with "Bake into the render" writes it into the output.
//
// A browser never learns a picked file's absolute path, so a LUT is uploaded to the engine
// (POST /api/lut/upload) and `lut_path` holds the stored copy's path.
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { RotateCcw, Upload, X } from 'lucide-react';
import { getJSON, postFile } from '@engine/api';
import { useStudio } from '../../engine/studio';
import { notify } from '../../ui/controls';
import { Ctl, RSelect, Section, SettingSlider, SettingSwitch } from './ui';

export const GRADE_DEFAULTS = {
  lut_opacity: 1, color_temperature: 0, color_tint: 0, color_vibrance: 0, color_skin_protect: 1,
  lift_m: 0, gamma_m: 1, gain_m: 1,
};
export const GRADE_KEYS = ['lut_path', 'lut_bake', ...Object.keys(GRADE_DEFAULTS)];

const signed = (v) => `${v > 0 ? '+' : ''}${Number(v).toFixed(2)}`;
const plain = (v) => Number(v).toFixed(2);
const percent = (v) => `${Math.round(v * 100)}%`;
const baseName = (p) => String(p || '').split(/[/\\]/).pop();

/** Whether the grade changes any pixel (the engine's color_grade.is_neutral, plus a loaded LUT). */
export function gradeActive(settings) {
  const v = (k) => Number(settings?.[k] ?? GRADE_DEFAULTS[k]);
  const sliders = ['color_temperature', 'color_tint', 'color_vibrance', 'lift_m', 'gamma_m', 'gain_m']
    .some((k) => Math.abs(v(k) - GRADE_DEFAULTS[k]) > 1e-6);
  return sliders || (!!settings?.lut_path && v('lut_opacity') > 0);
}

function LutPicker() {
  const path = useStudio((s) => s.settings?.lut_path) || '';
  const setSetting = useStudio((s) => s.setSetting);
  const [luts, setLuts] = useState([]);
  const [busy, setBusy] = useState(false);
  const input = useRef(null);
  const load = useCallback(() => getJSON('/api/lut/list').then((r) => setLuts(r?.luts || [])).catch(() => setLuts([])), []);
  useEffect(() => { load(); }, [load]);

  const upload = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setBusy(true);
    try {
      const r = await postFile('/api/lut/upload', file);
      setSetting('lut_path', r.path);
      await load();
      notify(`LUT loaded: ${r.name} (${r.size}³)`);
    } catch (err) { notify(err.message, 'error'); } finally { setBusy(false); }
  };

  const options = [{ value: '', label: 'No LUT' }, ...luts.map((l) => ({ value: l.path, label: l.name }))];
  if (path && !luts.some((l) => l.path === path)) options.push({ value: path, label: baseName(path) });
  return (
    <>
      <RSelect label="3D LUT (.cube)" value={path} options={options} onChange={(v) => setSetting('lut_path', v)} />
      <Ctl label="Load .cube LUT">
        <div className="flex gap-1.5">
          <input ref={input} type="file" accept=".cube" hidden aria-label="LUT file" onChange={upload} data-testid="grade-lut-file" />
          <button type="button" className="btn btn-sm flex-1" disabled={busy} onClick={() => input.current?.click()} data-testid="grade-lut-load">
            <Upload size={13} aria-hidden="true" /> {busy ? 'Loading…' : 'Load .cube file'}
          </button>
          {path && (
            <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Remove the LUT" title="Remove the LUT" onClick={() => setSetting('lut_path', '')}>
              <X size={13} />
            </button>
          )}
        </div>
      </Ctl>
    </>
  );
}

export default function GradePanel() {
  const settings = useStudio((s) => s.settings);
  const setSettings = useStudio((s) => s.setSettings);
  const active = gradeActive(settings);
  const bake = !!settings?.lut_bake;
  const slider = (key, label, min, max, step, format) => (
    <SettingSlider setting={key} fallback={GRADE_DEFAULTS[key]} label={label} min={min} max={max} step={step} format={format} />
  );
  return (
    <Section id="grade" title="Colour grade" keys={GRADE_KEYS} data-testid="grade-panel" accent={active ? (bake ? 'in render' : 'preview only') : undefined}>
      <div className="space-y-2.5">
        <LutPicker />
        {settings?.lut_path ? slider('lut_opacity', 'LUT strength', 0, 1, 0.01, percent) : null}
        {slider('color_temperature', 'Temperature', -1, 1, 0.02, signed)}
        {slider('color_tint', 'Tint', -1, 1, 0.02, signed)}
        {slider('color_vibrance', 'Vibrance', -1, 1, 0.02, signed)}
        {slider('color_skin_protect', 'Protect skin from vibrance', 0, 1, 0.05, percent)}
        {slider('lift_m', 'Lift (shadows)', -0.5, 0.5, 0.01, signed)}
        {slider('gamma_m', 'Gamma (midtones)', 0.2, 2.5, 0.01, plain)}
        {slider('gain_m', 'Gain (highlights)', 0, 2.5, 0.01, plain)}
        <SettingSwitch setting="lut_bake" fallback={false} label="Bake into the render" />
        {active && !bake && (
          <p className="st-note st-note-warn" data-testid="grade-preview-only">The grade shows on the preview only. Turn on “Bake into the render” to write it into the output.</p>
        )}
        <Ctl label="Reset grade">
          <button type="button" className="btn btn-ghost btn-sm" disabled={!active} onClick={() => setSettings({ ...GRADE_DEFAULTS, lut_path: '' })} data-testid="grade-reset">
            <RotateCcw size={12} aria-hidden="true" /> Reset grade
          </button>
        </Ctl>
      </div>
    </Section>
  );
}
