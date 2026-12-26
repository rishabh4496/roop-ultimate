// The clip in time: transport, In and Out, the canvas, and the cut list for other editors.
import { Suspense, useEffect, useRef } from 'react';
import { ArrowLeftToLine, ArrowRightToLine, ChevronLeft, ChevronRight, Ear, Ellipsis, Flag, Play, SkipBack, SkipForward, Square, Volume2, VolumeX } from 'lucide-react';
import { askFirst } from '@state/ask';
import type { TimelineKeyframe } from '@state/contracts';
import { notify } from '@state/notices';
import { useTimelineTracks } from '@state/queries';
import { transientStore } from '@state/transientStore';
import { DIRECT_PARAMS, messageOf, moveCurveKey, postJSON } from '../engine';
import { auditionTime } from '../engine/audition';
import { cutListDocument, downloadText } from '../engine/interchange';
import { frameUrl, mappedSource, timecode } from '../engine/models/people';
import { usePref } from '../engine/models/prefs';
import { clipFxOf, inOutOf } from '../engine/payload';
import { currentTarget, isVideoTarget, useStudio } from '../engine/studio';
import { IconButton, Menu, NumberInput, Skeleton, useDraft } from '../ui';
import { jumpMarker, markHere, moveMarker, seek, setEnd, studio, togglePlay } from './actions';
import { setDeck, useDeck } from './deck';
import { TimelineCanvas } from './hosts';
import { moveKeyframe, uiFrameOf } from './identityTrack';
import { trimmed } from './rules';
import { useClipSound, type ClipSound } from './useAudioPeaks';
import { usePeople } from './usePeople';

/** Frame and timecode at the playhead, written straight to the page: moving along the clip costs no render. */
function Readout({ fps, total }: { fps: number; total: number }) {
  const out = useRef<HTMLOutputElement>(null);
  useEffect(() => transientStore.subscribe((s) => s.playheadFrame, (f) => {
    if (out.current) out.current.textContent = `${timecode(f, fps)}  ${f} / ${total}`;
  }, { fireImmediately: true }), [fps, total]);
  return <output ref={out} className="st-time figures" aria-label="Position" />;
}

/** The two ends as sliders. They move on their own while held and reach the engine on release. */
function Ends({ a, b, total }: { a: number; b: number; total: number }) {
  const start = useDraft(a, undefined, (v) => { void studio().setRange('start', trimmed([a, b], 'start', v)[0]); });
  const end = useDraft(b, undefined, (v) => { void studio().setRange('end', trimmed([a, b], 'end', v)[1]); });
  const [from, to] = [Math.min(start.shown, b), Math.max(end.shown, a)];
  const slider = (name: string, d: typeof start, shown: number) => (
    <input type="range" min={1} max={total} step={1} value={shown} aria-label={name} aria-valuetext={`Frame ${shown}`} onChange={(e) => d.edit(Number(e.target.value))} onPointerUp={d.commit} onKeyUp={d.commit} onBlur={d.commit} />
  );
  return (
    <div className="st-ends">
      <span className="figures">{from}</span>
      <div className="st-rail" style={{ '--from': (from - 1) / Math.max(1, total - 1), '--to': (to - 1) / Math.max(1, total - 1) } as React.CSSProperties}>
        {slider('In point', start, from)}
        {slider('Out point', end, to)}
      </div>
      <span className="figures">{to}</span>
    </div>
  );
}

/** Keeps the sound with the picture while the clip plays, and plays a short piece on request. */
function Sound({ sound, fps }: { sound: ClipSound; fps: number }) {
  const audio = useRef<HTMLAudioElement>(null);
  const timer = useRef(0);
  const [on, setOn] = usePref('roop.v3.studio.sound', true, (v) => typeof v === 'boolean');
  const playing = useDeck((d) => d.playing);
  const { url, offsetMs } = sound;
  const failed = () => notify('The sound could not be played', 'warn');
  useEffect(() => {
    const el = audio.current;
    if (!el || !playing || !on || !url) return undefined;
    const follow = (frame: number) => {
      const at = auditionTime(frame, fps, offsetMs);
      if (at < 0 || at >= (el.duration || Infinity)) { el.pause(); return; }
      if (Math.abs(el.currentTime - at) > 0.25) el.currentTime = at;
      if (el.paused) el.play().catch(() => {});
    };
    const off = transientStore.subscribe((s) => s.playheadFrame, follow, { fireImmediately: true });
    return () => { off(); el.pause(); };
  }, [playing, on, url, fps, offsetMs]);
  useEffect(() => () => clearTimeout(timer.current), []);
  const hear = () => {
    const el = audio.current;
    if (!el) return;
    clearTimeout(timer.current);
    el.currentTime = Math.max(0, auditionTime(transientStore.getState().playheadFrame, fps, offsetMs));
    el.play().then(() => { timer.current = window.setTimeout(() => el.pause(), 2000); }, failed);
  };
  if (!url) return null;
  return (
    <>
      {/* No captions: this is the user's own clip, played to check its timing. */}
      <audio ref={audio} src={url} preload="none"><track kind="captions" /></audio>
      <IconButton size="sm" icon={on ? Volume2 : VolumeX} label="Sound with the picture" pressed={on} onClick={() => setOn(!on)} />
      <IconButton size="sm" icon={Ear} label="Hear two seconds from here" disabled={playing} why="The clip is playing" onClick={hear} />
    </>
  );
}

/** Keys that live on the clip, one lane per track that has any. */
function useKeyLanes() {
  const id = useStudio((s) => s.targetMediaId);
  const all = useStudio((s) => s.clipFx);
  const blend = useStudio((s) => s.identityBlend);
  const fx = clipFxOf({ clipFx: all, targetMediaId: id });
  const curves = DIRECT_PARAMS.filter((p) => fx.curves[p.id]?.length);
  const keyframes: TimelineKeyframe[] = [
    ...curves.flatMap((p) => fx.curves[p.id].map((k) => ({ id: `curve|${p.id}|${k.frame}`, frame: k.frame, lane: `curve|${p.id}`, label: `${p.label} ${k.value.toFixed(p.digits)}` }))),
    ...(blend.enabled ? blend.keyframes.map((k) => ({ id: `blend||${k.frame_index}`, frame: uiFrameOf(k), lane: 'blend', label: 'Blend' })) : []),
    ...fx.pins.map((p) => ({ id: `pin||${p.id}`, frame: p.frame, lane: 'pins', label: 'Pinned face' })),
  ];
  const lane = (laneId: string, name: string) => ({ id: laneId, name, intervals: [] as [number, number][] });
  return {
    keyframes, markers: fx.markers,
    lanes: [...curves.map((p) => lane(`curve|${p.id}`, p.label)), ...(blend.enabled && blend.keyframes.length ? [lane('blend', 'Blend')] : []), ...(fx.pins.length ? [lane('pins', 'Pins')] : [])],
  };
}

function moveKey(id: string, frame: number): void {
  const [kind, param, key] = id.split('|');
  const s = studio();
  const { total } = inOutOf(currentTarget(s));
  if (kind === 'curve') {
    const spec = DIRECT_PARAMS.find((p) => p.id === param);
    if (spec) s.updateClipFx((fx) => ({ curves: { ...fx.curves, [param]: moveCurveKey(fx.curves[param] ?? [], spec, Number(key), frame, undefined, total) } }));
  } else if (kind === 'blend') s.setIdentityBlend({ ...s.identityBlend, keyframes: moveKeyframe(s.identityBlend.keyframes, Number(key), frame, total) });
  else notify('A pin stays on the frame it was set on', 'info');
}

const scrub = (scrubbing: boolean) => setDeck({ scrubbing, ...(scrubbing ? { playing: false } : {}) });
const setRange = ([a, b]: [number, number]) => {
  const now = inOutOf(currentTarget(studio()));
  if (a !== now.a) void studio().setRange('start', a);
  if (b !== now.b) void studio().setRange('end', b);
};

export function ClipTimeline() {
  const target = useStudio(currentTarget);
  return isVideoTarget(target) ? <VideoTimeline /> : null;
}

function VideoTimeline() {
  const target = useStudio(currentTarget);
  const index = useStudio((s) => s.selectedTarget);
  const mediaId = useStudio((s) => s.targetMediaId);
  const frame = useStudio((s) => s.frame);
  const cuts = useStudio((s) => s.sceneCuts);
  const mapping = useStudio((s) => s.faceMapping);
  const info = useStudio((s) => s.sourcesInfo);
  const threshold = useStudio((s) => Number(s.settings?.max_face_distance) || undefined);
  const playing = useDeck((d) => d.playing);
  const people = usePeople();
  const tracks = useTimelineTracks(mediaId, threshold);
  const sound = useClipSound();
  const own = useKeyLanes();
  const { a, b, total } = inOutOf(target);
  const fps = target?.fps || 30;
  // The store says where the clip is; the canvas and the read-out follow the transient playhead.
  useEffect(() => { if (!useDeck.getState().playing) transientStore.setState({ playheadFrame: frame }); }, [frame, index]);

  const scan = () => askFirst({
    title: 'Scan the clip?', facts: ['Finds the scene cuts and where each person is on screen', 'Uses the graphics card for a while. Your people stay as they are'], verb: 'Scan', safe: true, digest: () => mediaId ?? '',
    run: async () => {
      await postJSON('/api/target/face_bank', { index, target_media_id: mediaId, apply: false }, { timeout: 0 });
      await studio().refresh();
    },
  });
  const save = (kind: 'edl' | 'otio') => {
    const { fps: rate, document } = cutListDocument(target, tracks.data?.presence, { a, b });
    void (kind === 'edl' ? postJSON<{ edl?: string; otio?: string; filename: string }>('/api/timeline/export_edl', { document, fps: rate }) : postJSON<{ edl?: string; otio?: string; filename: string }>('/api/timeline/export_otio', { document, fps: rate })).then((res) => {
      downloadText(res.edl ?? res.otio ?? '', res.filename);
    }).catch((e: unknown) => notify(messageOf(e), 'error'));
  };
  const nameOf = (id: string | number, name?: string) => people.find((p) => String(p.id) === String(id))?.name ?? name ?? `Person ${id}`;
  const lanes = [
    ...(tracks.data?.presence ?? []).map((p) => ({ id: String(p.person_id), name: nameOf(p.person_id, p.name), intervals: p.intervals, muted: mappedSource({ faceMapping: mapping, sourcesInfo: info }, p.person_id) === -1 })),
    ...own.lanes,
  ];
  return (
    <section className="st-timeline" aria-label="Timeline of the clip">
      <div className="st-bar">
        <div className="st-group">
          <IconButton size="sm" icon={SkipBack} label="Go to In" onClick={() => seek(a)} />
          <IconButton size="sm" icon={ChevronLeft} label="One frame back" onClick={() => seek(frame - 1)} />
          <IconButton size="sm" icon={playing ? Square : Play} label="Play clip" pressed={playing} onClick={togglePlay} />
          <IconButton size="sm" icon={ChevronRight} label="One frame on" onClick={() => seek(frame + 1)} />
          <IconButton size="sm" icon={SkipForward} label="Go to Out" onClick={() => seek(b)} />
        </div>
        <Readout fps={fps} total={total} />
        <NumberInput label="Go to frame" hideLabel className="st-goto" value={frame} min={1} max={total} step={1} onCommit={seek} />
        <div className="st-group">
          <IconButton size="sm" icon={ArrowLeftToLine} label="Set In here" onClick={() => setEnd('start')} />
          <Ends a={a} b={b} total={total} />
          <IconButton size="sm" icon={ArrowRightToLine} label="Set Out here" onClick={() => setEnd('end')} />
        </div>
        <div className="st-group st-push">
          <Sound sound={sound} fps={fps} />
          <IconButton size="sm" icon={Flag} label="Split the scene here" onClick={markHere} />
          <Menu label="More for the timeline" align="end" side="above" trigger={(p) => <IconButton {...p} size="sm" icon={Ellipsis} label="More for the timeline" />} items={[
            { label: 'Previous scene', hint: '[', onSelect: () => jumpMarker(-1) },
            { label: 'Next scene', hint: ']', onSelect: () => jumpMarker(1) },
            { label: 'Find scenes and people', onSelect: scan },
            { label: 'Render the whole clip', disabled: a === 1 && b === total, why: 'It does already', onSelect: () => setRange([1, total]) },
            '-',
            { label: 'Save the cut list as EDL', onSelect: () => { void save('edl'); } },
            { label: 'Save the cut list as OTIO', onSelect: () => { void save('otio'); } },
          ]} />
        </div>
      </div>
      <div className="st-track">
        <Suspense fallback={<Skeleton lines={3} label="Loading the timeline" />}>
          <TimelineCanvas frames={total} fps={fps} range={[a, b]} lanes={lanes} audioPeaks={sound.peaks} keyframes={own.keyframes}
            markers={[...cuts.map((f, i) => ({ id: `cut-${f}`, frame: f, label: `Scene ${i + 2}`, kind: 'scene' as const })), ...own.markers.map((f) => ({ id: `mark-${f}`, frame: f, label: `Frame ${f}`, kind: 'user' as const }))]}
            thumbUrl={(f, w) => frameUrl(index, f, w)} onSeek={seek} onRange={setRange} onMoveKeyframe={moveKey}
            onMoveMarker={(id, to) => { if (id.startsWith('mark-')) moveMarker(Number(id.slice(5)), to); else notify('A cut found in the clip cannot be moved', 'info'); }} onScrubbing={scrub} />
        </Suspense>
      </div>
      {tracks.isError && <p className="st-note st-lead">Where people are on screen did not load. <button type="button" className="st-link" onClick={() => { void tracks.refetch(); }}>Try again</button></p>}
    </section>
  );
}
