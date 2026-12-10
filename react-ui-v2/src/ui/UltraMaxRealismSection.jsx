import React from 'react';
import { useStudio } from '../engine/studio';
import { Slider, Switch } from './controls';

const pct = (v) => `${Math.round(Number(v) * 100)}%`;

/**
 * Collapsed-by-default sub-section for UltraMax Realism settings.
 * Renders ONLY when the active enhancer is UltraMax so panel density stays unchanged otherwise.
 */
export default function UltraMaxRealismSection({
  className = 'mt-3',
  testId = 'ultramax-realism-section',
  disabled = false,
}) {
  const settings = useStudio((s) => s.settings) || {};
  const defaults = useStudio((s) => s.settingsDefaults) || {};
  const setSetting = useStudio((s) => s.setSetting);

  if (settings.selected_enhancer !== 'UltraMax') {
    return null;
  }

  const textureDetail = settings.ultramax_texture_detail ?? defaults.ultramax_texture_detail ?? 0.42;
  const grainMatch = settings.ultramax_grain_match ?? defaults.ultramax_grain_match ?? 0.30;
  const localColor = settings.ultramax_local_color ?? defaults.ultramax_local_color ?? true;
  const eyeProtect = settings.ultramax_eye_protect ?? defaults.ultramax_eye_protect ?? 0.65;

  return (
    <details
      className={`${className} rounded-xl border border-[var(--rule)] bg-black/20 p-2.5`}
      data-testid={testId}
    >
      <summary className="cursor-pointer select-none text-[12px] font-semibold text-white">
        UltraMax Realism
      </summary>
      <fieldset disabled={disabled} className="mt-2.5 space-y-2.5 border-0 p-0">
        <Slider
          label="Texture detail"
          value={textureDetail}
          min={0}
          max={1}
          step={0.01}
          format={pct}
          onChange={(v) => setSetting('ultramax_texture_detail', v)}
        />
        <Slider
          label="Grain match"
          value={grainMatch}
          min={0}
          max={1}
          step={0.01}
          format={pct}
          onChange={(v) => setSetting('ultramax_grain_match', v)}
        />
        <Switch
          label="Local color transfer"
          hint="Oklab illumination & chroma match"
          checked={!!localColor}
          onChange={(v) => setSetting('ultramax_local_color', !!v)}
        />
        <Slider
          label="Eye protection"
          value={eyeProtect}
          min={0}
          max={1}
          step={0.01}
          format={pct}
          onChange={(v) => setSetting('ultramax_eye_protect', v)}
        />
      </fieldset>
    </details>
  );
}
