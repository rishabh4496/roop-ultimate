// The running render in figures, and the report of the last one. Every number comes from the engine.
import { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import { useQuery } from '@tanstack/react-query';
import { queries, useStageProfile, useTracking } from '@state/queries';
import { engineTextOf, framesOf, fpsBasisWord, headPoseModel, selectRenderProgress, useTelemetryStore, videoIoTextOf, type StageId } from '../engine';
import { clock, downloadText, dur } from '../engine/models/format';
import { boundHint, useSystemTelemetry } from '../engine/models/telemetry';
import { STAGE_NAME, stageStatus } from '../engine/models/stageStatus';
import { timingReport, timingStats, trackingRows, useFrameTiming } from '../engine/models/runMonitor';
import { summarise, useRunStats } from '../engine/runStats';
import { useRun } from '../engine/run';
import { useStudio } from '../engine/studio';
import { Button, FrameImg, Meter, Section, Spark } from '../ui';

const STAGES: StageId[] = ['S1', 'S2', 'S3', 'S4'];

/** The telemetry store changes many times a second; the panel reads it once a second. */
function useEachSecond<T>(read: () => T): T {
  const [value, setValue] = useState(read);
  useEffect(() => {
    const timer = setInterval(() => { if (!document.hidden) setValue(read()); }, 1000);
    return () => clearInterval(timer);
  }, [read]);
  return value;
}

const readRun = () => {
  const t = useTelemetryStore.getState();
  return { run: t.run, progress: selectRenderProgress(t), stages: t.dashboard.active ? t.dashboard.stages : undefined, now: Date.now() / 1000 };
};

export function LiveMonitor() {
  const { run, progress, stages, now } = useEachSecond(readRun);
  const samples = useRunStats((s) => s.samples);
  const system = useSystemTelemetry();
  const speed = summarise(samples);
  const frames = framesOf(run);
  const hint = boundHint(system.samples, system.last?.gpu);
  const elapsed = run.started_at > 1e9 ? now - run.started_at : 0;
  const gb = (used?: number, total?: number) => (used !== undefined && total ? { value: used, max: total, text: `${used.toFixed(1)} of ${total.toFixed(0)} GB` } : null);
  const [vram, ram] = [gb(system.last?.vram_used, system.last?.vram_total), gb(system.last?.ram_used, system.last?.ram_total)];
  return (
    <div className="st-stack">
      <Meter kind="progress" tone="program" label={progress.label || 'Working'} value={progress.fraction} max={1} text={frames ? `${frames.done.toLocaleString()} of ${frames.total.toLocaleString()} frames` : undefined} />
      <dl className="st-facts">
        <dt>Speed</dt><dd className="figures">{speed ? `${speed.last.toFixed(1)} fps ${fpsBasisWord(run.fps_basis)}` : 'Not measured yet'}</dd>
        <dt>Average</dt><dd className="figures">{speed ? `${speed.mean.toFixed(1)} fps` : ''}</dd>
        <dt>Running for</dt><dd className="figures">{elapsed > 0 ? clock(elapsed) : ''}</dd>
        <dt>Left</dt><dd className="figures">{progress.etaMs > 0 ? dur(progress.etaMs / 1000) : 'Not known yet'}</dd>
        {engineTextOf(run) && <><dt>Now</dt><dd>{engineTextOf(run)}</dd></>}
        {videoIoTextOf(run) && <><dt>Video</dt><dd>{videoIoTextOf(run)}</dd></>}
      </dl>
      {samples.length > 1 && <Spark values={samples.map((s) => s.v)} label="Frames per second over the last two minutes" width={240} height={32} />}
      {stages && STAGES.map((id) => {
        const s = stages[id];
        if (!s?.state) return null;
        const { pct, text } = stageStatus({ state: s.state, pct: s.pct });
        return <Meter key={id} kind="progress" label={STAGE_NAME[id]} value={s.state === 'RUNNING' && pct === null ? null : pct ?? 0} max={100} text={text} />;
      })}
      {vram && <Meter label="Graphics memory" {...vram} />}
      {ram && <Meter label="Memory" {...ram} />}
      {hint && <p className="st-note" data-tone={hint.tone === 'warn' ? 'caution' : undefined}>{hint.text}</p>}
    </div>
  );
}

export function LastRun() {
  const summary = useTelemetryStore((s) => s.pipeline.summary);
  const num = (v: unknown) => (Number(v) > 0 ? Number(v) : null);
  const wall = num(summary.total_wall_s);
  if (!wall) return null;
  const main = (summary.stages as Record<string, Record<string, unknown>> | undefined)?.STAGE_3_MAIN_SWAP;
  const [fps, faces, peak] = [num(summary.effective_fps), num(main?.faces_swapped), num(main?.peak_vram_gb)];
  return (
    <dl className="st-facts">
      <dt>Last render took</dt><dd className="figures">{dur(wall)}</dd>
      {fps && <><dt>Speed</dt><dd className="figures">{`${fps.toFixed(1)} fps`}</dd></>}
      {faces && <><dt>Faces swapped</dt><dd className="figures">{faces.toLocaleString()}</dd></>}
      {peak && <><dt>Graphics memory at most</dt><dd className="figures">{`${peak.toFixed(1)} GB`}</dd></>}
    </dl>
  );
}

const frameNow = () => Math.max(0, Math.floor(useTelemetryStore.getState().run.current_frame || 0));

/** How the heads near the frame being rendered are turned: the angles the swap works with, not a second guess. */
function HeadPose() {
  const pose = useQuery(queries.headPose(frameNow));
  const view = headPoseModel(pose.isError ? { available: false, reason: 'The head angles could not be read.' } : pose.data);
  return (
    <>
      {view.faces.map((f) => <dl key={f.track} className="st-facts" aria-label={f.label}><dt>{f.label}</dt><dd>{f.note || 'seen'}</dd>{f.dials.map((d) => <div key={d.name} className="contents"><dt>{POSE_WORDS[d.name]}</dt><dd className="figures">{d.text}</dd></div>)}</dl>)}
      <p className="st-note">{view.caption}{view.faces.length > 0 && ' + is to your right, down, or clockwise.'}</p>
    </>
  );
}
const POSE_WORDS = { yaw: 'Turned', pitch: 'Tilted', roll: 'Leaning' };

/** Where the time of a frame goes, what the tracker did, and a report file to share when a render is slow. */
export function Timing() {
  const windows = useFrameTiming((s) => s.windows);
  const startedAt = useFrameTiming((s) => s.startedAt);
  const processing = useRun((s) => s.progress.processing);
  const progress = useRun((s) => s.progress);
  const tracking = useTracking(processing);
  const profile = useStageProfile(processing);
  const stats = timingStats(windows);
  const rows = trackingRows(tracking.data);
  const share = () => downloadText('roop-timing.json', JSON.stringify(timingReport({ windows, startedAt, settings: useStudio.getState().settings, summary: useTelemetryStore.getState().pipeline.summary, progress }), null, 2), 'application/json');
  return (
    <>
      <Section title="Time per frame" defaultOpen={false}>
        {stats.length === 0 ? <p className="st-note">Measured while a render runs.</p> : (
          <table className="st-table">
            <thead><tr><th scope="col">Step</th><th scope="col">Average</th><th scope="col">Slowest 5%</th></tr></thead>
            <tbody>{stats.map((s) => <tr key={s.key}><th scope="row" data-tip={s.where}>{s.label}</th><td>{`${s.avg.toFixed(1)} ms`}</td><td>{`${s.p95.toFixed(1)} ms`}</td></tr>)}</tbody>
          </table>
        )}
        {profile.data?.enabled && profile.data.stages.slice(0, 8).map((s) => <Meter key={s.stage} label={s.stage} value={s.share} max={1} text={`${s.ms_per_call.toFixed(1)} ms`} />)}
        <Button size="sm" icon={Download} disabled={!stats.length} why="Nothing measured yet" onClick={share}>Save the timing report</Button>
      </Section>
      {processing && <Section title="Head angles" defaultOpen={false}><HeadPose /></Section>}
      {rows.length > 0 && <Section title="Tracking" defaultOpen={false}><dl className="st-facts">{rows.map(([k, v]) => <div key={k} className="contents"><dt>{k}</dt><dd>{v}</dd></div>)}</dl></Section>}
    </>
  );
}

/** The newest finished frame, for when the viewport shows something else. */
export function NewestFrame() {
  const seq = useEachSecond(readSeq);
  return seq ? <div className="st-newest"><FrameImg src={`/api/live_frame?seq=${seq}`} alt="Newest rendered frame" fit="contain" /></div> : null;
}
const readSeq = () => useTelemetryStore.getState().run.live_seq;
