// Everything about the render itself: what will happen, what could be better, and how the file is written.
import { useState } from 'react';
import { AlertTriangle, Check, Sparkles } from 'lucide-react';
import { notify } from '@state/notices';
import { usePreflight } from '@state/queries';
import { labelFor, messageOf, postJSON, useQueue, type AdvisorReply, type PreflightFix, type SettingsPatch } from '../engine';
import { useRunPrefs, setNotifyOptIn } from '../engine/runStats';
import { mappedSource } from '../engine/models/people';
import { previewName, TEMPLATE_TOKENS, templateProblem } from '../engine/models/output';
import { inOutOf, MAX_SPLIT, sourceNameAt } from '../engine/payload';
import { useRun } from '../engine/run';
import { currentTarget, useStudio } from '../engine/studio';
import { Button, NumberInput, Skeleton, Switch, TextInput } from '../ui';
import { applyPatch, splitIntoBatch, studio } from './actions';
import { setDeck, useDeck } from './deck';
import { LastRun, LiveMonitor, NewestFrame, Timing } from './Monitor';
import { One } from './One';
import { SettingSelect, SettingSlider, SettingSwitch } from './settingControls';
import { useEstimate } from './useEstimate';
import { usePeople } from './usePeople';

const patchOf = (fix: PreflightFix): SettingsPatch => (fix.action === 'switch_nvenc'
  ? { output_video_codec: fix.codec || 'h264_nvenc' }
  : { selected_enhancer: fix.enhancer || 'Restore Ultra', restore_ultra_frequency_blend: true, auto_bypass_restorer_native_swap: false });

function CheckRow({ ok, name, children }: { ok: boolean; name: string; children: React.ReactNode }) {
  return <div className="st-check" data-ok={ok || undefined}>{ok ? <Check aria-hidden="true" /> : <AlertTriangle aria-hidden="true" />}<dt>{name}</dt><dd>{children}</dd></div>;
}

function Checklist() {
  const target = useStudio(currentTarget);
  const people = usePeople();
  const mapping = useStudio((s) => s.faceMapping);
  const info = useStudio((s) => s.sourcesInfo);
  const sources = useStudio((s) => s.sources);
  const selected = useStudio((s) => s.selectedSource);
  const settings = useStudio((s) => s.settings);
  const { a, b, total } = inOutOf(target);
  const video = total > 1;
  const view = { faceMapping: mapping, sourcesInfo: info, sources };
  const left = people.filter((p) => mappedSource(view, p.id) === -1).length;
  const preflight = usePreflight(target && settings ? { max_frames: Math.max(1, b - a + 1), codec: String(settings.output_video_codec ?? ''), selected_enhancer: String(settings.selected_enhancer ?? '') } : null, String(settings?.face_detection_mode ?? ''));
  const mode = String(settings?.face_detection_mode ?? '');
  const picks = /^Selected/.test(mode);
  return (
    <One id="check" title="Before you start" aside={preflight.data?.warnings.length ? <span className="count">{`${preflight.data.warnings.length} to look at`}</span> : undefined}>
      <dl>
        <CheckRow ok={sources.length > 0} name="Face">{sourceNameAt(view, selected) ?? 'Add one'}</CheckRow>
        <CheckRow ok={!!target} name="Clip">{target?.name ?? 'Add one'}</CheckRow>
        <CheckRow ok={!picks || people.length > 0} name="Swaps">{[mode, picks && people.length ? `${people.length} ${people.length === 1 ? 'person' : 'people'}${left ? `, ${left} left as is` : ''}` : ''].filter(Boolean).join(', ')}</CheckRow>
        {video && <CheckRow ok name="Frames">{a === 1 && b === total ? `All ${total.toLocaleString()}` : `${a.toLocaleString()} to ${b.toLocaleString()}, ${(b - a + 1).toLocaleString()} of ${total.toLocaleString()}`}</CheckRow>}
        <CheckRow ok name="Models">{[settings?.swap_model, settings?.selected_enhancer].filter((x) => x && x !== 'None').join(', ')}</CheckRow>
      </dl>
      {preflight.isPending && target && <Skeleton lines={1} label="Checking disk, models and encoder" />}
      {preflight.error && <p className="st-note" data-tone="caution">{`The check did not answer: ${messageOf(preflight.error)}`}</p>}
      {preflight.data?.warnings.map((w) => {
        const fix = preflight.data.auto_fixes.find((f) => f.action === (w.check === 'encoder' ? 'switch_nvenc' : w.check === 'resolution' ? 'enable_restore_ultra' : ''));
        return (
          <div key={w.check + w.message} className="st-row st-warning">
            <p className="st-grow">{w.message}</p>
            {fix && <Button size="sm" onClick={() => { void applyPatch(fix.label, patchOf(fix)); }}>{fix.label}</Button>}
          </div>
        );
      })}
      {preflight.data && !preflight.data.warnings.length && <p className="st-note">Disk space, models and encoder are ready.</p>}
      {settings?.clear_output ? <div className="st-row st-warning"><p className="st-grow">Starting deletes your earlier renders from the output folder.</p><Button size="sm" onClick={() => { void studio().setSetting('clear_output', false); }}>Keep my files</Button></div> : null}
    </One>
  );
}

function Advisor() {
  const index = useStudio((s) => s.selectedTarget);
  const mediaId = useStudio((s) => s.targetMediaId);
  const target = useStudio(currentTarget);
  const processing = useRun((s) => s.progress.processing);
  const { estimate, words } = useEstimate();
  const [asked, setAsked] = useState<{ clip: string | null; reply: AdvisorReply } | null>(null);
  const [busy, setBusy] = useState(false);
  const ask = () => {
    setBusy(true);
    void postJSON<AdvisorReply>('/api/advisor', { index, settings: studio().settings }, { timeout: 0 }).then((reply) => setAsked({ clip: mediaId, reply })).catch((e: unknown) => notify(messageOf(e), 'error')).finally(() => setBusy(false));
  };
  const reply = asked?.clip === mediaId ? asked.reply : null;
  const apply = (recs: AdvisorReply['recommendations'], name: string) => { void applyPatch(name, Object.fromEntries(recs.map((r) => [r.key, r.value]))); };
  return (
    <One id="advice" title="Time and advice">
      <p className="st-note">{words ? `${words}. ${estimate.estLearned ? 'Measured on this computer with these settings' : 'A first guess. It gets better after one render with these settings'}` : 'Add a clip for an estimate.'}</p>
      <Button icon={Sparkles} busy={busy} disabled={!target || processing} why={processing ? 'A render is running' : 'Add a clip first'} onClick={() => { void ask(); }}>Ask what suits this clip</Button>
      {reply && !reply.recommendations.length && <p className="st-note">{reply.message || 'Nothing to change for this clip.'}</p>}
      {reply?.recommendations.map((r) => (
        <div key={r.key} className="st-preset">
          <div className="st-words"><span>{`${labelFor(r.key)}: ${String(r.value)}`}</span><span className="st-wrap">{r.reason}</span></div>
          <Button size="sm" onClick={() => apply([r], labelFor(r.key))}>Apply</Button>
        </div>
      ))}
      {reply && reply.recommendations.length > 1 && <Button size="sm" variant="quiet" onClick={() => apply(reply.recommendations, 'the advice')}>Apply all</Button>}
    </One>
  );
}

function Output() {
  const meta = useStudio((s) => s.meta);
  const target = useStudio(currentTarget);
  const template = String(useStudio((s) => s.settings?.output_template) ?? '');
  const video = (target?.frames ?? 2) > 1;
  const ext = String(useStudio((s) => (video ? s.settings?.output_video_format : s.settings?.output_image_format)) ?? 'mp4');
  const [draft, setDraft] = useState<string | null>(null);
  const shown = draft ?? template;
  const problem = templateProblem(shown);
  const commit = (v: string) => { if (!templateProblem(v)) { void studio().setSetting('output_template', v); setDraft(null); } };
  return (
    <One id="output" title="Output">
      <SettingSelect setting="output_video_format" label="Video file" options={meta?.video_formats} />
      <SettingSelect setting="output_video_codec" label="Video codec" options={meta?.video_codecs} />
      <SettingSlider setting="video_quality" label="Compression" help="Lower keeps more detail and makes a bigger file" min={0} max={51} step={1} />
      <SettingSelect setting="output_image_format" label="Picture file" options={meta?.image_formats} />
      <TextInput label="File name" layout="stack" figures value={shown} onChange={setDraft} onCommit={commit} error={problem} hint={<>Next file: <span className="figures">{previewName(shown, target?.name, ext)}</span></>} />
      <div className="st-chips">{TEMPLATE_TOKENS.map((t) => <Button key={t} size="sm" variant="quiet" className="figures" tip="Add to the file name" onClick={() => commit(`${shown}${t}`)}>{t}</Button>)}</div>
      <SettingSwitch setting="clear_output" fallback={false} label="Empty the output folder first" hint="Deletes earlier renders when a render starts" />
    </One>
  );
}

function Split() {
  const queue = useQueue();
  const target = useStudio(currentTarget);
  const { a, b, total } = inOutOf(target);
  const most = Math.min(MAX_SPLIT, b - a + 1);
  const [parts, setParts] = useState(4);
  const video = total > 1 && most > 1;
  return (
    <One id="split" title="Render in parts">
      <p className="st-note">Sends the clip to the batch in equal parts. One that fails can be done again without the others.</p>
      <div className="st-row">
        <div className="st-grow"><NumberInput label="Parts" value={Math.min(parts, Math.max(2, most))} min={2} max={Math.max(2, most)} step={1} onCommit={setParts} /></div>
        <Button busy={queue.busy} disabled={!video} why="Needs a video with two frames or more" onClick={() => { void splitIntoBatch(queue.addMany, Math.min(parts, most)); }}>Add parts</Button>
      </div>
    </One>
  );
}

export function RenderTab() {
  const processing = useRun((s) => s.progress.processing);
  const watch = useDeck((s) => s.watch);
  const notifyDone = useRunPrefs((s) => s.notifyDone);
  const tell = async (on: boolean) => { const r = await setNotifyOptIn(on); if (on && !r.on) notify(r.reason ?? 'This browser does not allow notifications', 'warn'); };
  return (
    <>
      {processing && (
        <One id="monitor" title="Running now">
          <LiveMonitor />
          <Switch label="Show new frames in the picture" checked={watch} onChange={(v) => setDeck({ watch: v })} />
          {!watch && <NewestFrame />}
        </One>
      )}
      <Checklist /><Advisor /><Output /><Split />
      <Timing />
      <div className="st-lead st-stack">
        <Switch label="Tell me when a render ends" hint="A notification from this computer while the window is in the background" checked={notifyDone} onChange={(v) => { void tell(v); }} />
        {!processing && <LastRun />}
      </div>
    </>
  );
}
