import React, { useEffect, useId, useState } from 'react';
import { ChevronDown, RotateCcw, FileOutput } from 'lucide-react';
import { useStudio, currentTarget } from '../../engine/studio';
import { sameValue } from '../../engine/presets';
import { Ctl, SettingSelect, SettingSlider } from './ui';
import { TEMPLATE_TOKENS, previewName, templateProblem } from './output';
import { useStudioUi, sectionHits } from './uiStore';

// Output format, codec, quality and file name. Each one is a persisted engine setting
// (settings.schema.json: output_video_format / output_video_codec / video_quality / output_image_format /
// output_template); the render reads them from the engine's config, and the swap request carries them too.
function NameTemplate() {
  const value = useStudio((s) => s.settings?.output_template);
  const def = useStudio((s) => s.settingsDefaults?.output_template);
  const ext = useStudio((s) => s.settings?.output_video_format) || 'mp4';
  const targetName = useStudio((s) => currentTarget(s)?.name);
  const [draft, setDraft] = useState(value ?? '');
  const id = useId();
  useEffect(() => { setDraft(value ?? ''); }, [value]);
  const problem = templateProblem(draft);
  const commit = () => { if (!problem && draft !== value) useStudio.getState().setSetting('output_template', draft); };
  const changed = def !== undefined && !sameValue('output_template', value, def);
  return (
    <Ctl label="File name template">
      <div className="st-ctl" data-changed={changed ? 'true' : undefined}>
        <div className="mb-1 flex items-center justify-between gap-2">
          <label className="field-label !mb-0" htmlFor={id}>File name</label>
          {changed && <button type="button" className="st-reset" aria-label="Reset to default" title={`Reset the file name to ${def}`} onClick={() => useStudio.getState().setSetting('output_template', def)} data-testid="reset-control"><RotateCcw size={11} aria-hidden="true" /></button>}
        </div>
        <input id={id} className="input !h-8 font-mono text-[12px]" value={draft} spellCheck={false} aria-invalid={!!problem} aria-describedby={`${id}-help`}
          onChange={(e) => setDraft(e.target.value)} onBlur={commit} onKeyDown={(e) => { if (e.key === 'Enter') commit(); }} data-testid="output-template" />
        <div className="st-tokens" role="group" aria-label="Insert into the file name">
          {TEMPLATE_TOKENS.map((t) => <button key={t} type="button" className="chip" onClick={() => setDraft((d) => `${d}${t}`)}>{t}</button>)}
        </div>
        <div id={`${id}-help`} className={`field-hint mt-1 ${problem ? 'st-bad' : ''}`} data-testid="output-preview">
          {problem || <>Next file: <span className="font-mono text-[var(--fg-dim)]">{previewName(draft, targetName, ext)}</span></>}
        </div>
      </div>
    </Ctl>
  );
}

export default function OutputControls() {
  const [openLocal, setOpen] = useState(false);
  const query = useStudioUi((s) => s.filter);
  const hits = sectionHits(query, 'run');
  const open = openLocal || !!hits?.labels.some((l) => /output|codec|quality|file name/i.test(l));
  const meta = useStudio((s) => s.meta);
  const body = useId();
  return (
    <div className="st-output" data-testid="run-output">
      <button type="button" className="st-subhead" aria-expanded={open} aria-controls={open ? body : undefined} onClick={() => setOpen((v) => !v)}>
        <ChevronDown size={13} className="st-chev" aria-hidden="true" /> <FileOutput size={13} aria-hidden="true" /> Output
      </button>
      {open && (
        <div id={body} className="space-y-2.5 pt-2">
          <div className="st-grid2">
            <SettingSelect setting="output_video_format" fallback="mp4" label="Video format" options={meta?.video_formats || []} />
            <SettingSelect setting="output_video_codec" fallback="libx264" label="Video codec" options={meta?.video_codecs || []} />
          </div>
          <SettingSlider setting="video_quality" fallback={14} label="Video quality (CRF)" hint="Lower is cleaner and bigger" min={0} max={51} step={1} />
          <SettingSelect setting="output_image_format" fallback="png" label="Still image format" options={meta?.image_formats || []} />
          <NameTemplate />
        </div>
      )}
    </div>
  );
}
