// Going through what one render left open: the original and the finished file frame by frame, an answer for each question, and one range
// put right in a new file.
import { useEffect, useRef, useState, type ReactNode } from 'react';
import { ArrowLeft, ChevronLeft, ChevronRight, Download, Pause, Play, Trash2, Undo2, Wrench } from 'lucide-react';
import { useMutation } from '@tanstack/react-query';
import { askFirst, confirmFirst } from '@state/ask';
import { notify } from '@state/notices';
import { useReview, useReviewFaces, writes } from '@state/queries';
import { getJSON, messageOf, type QueueJobDraft, type Review, type ReviewEvent, type ReviewFace } from '../engine';
import { confirmAuthorization, consentScope } from '../engine/consent';
import { clock, downloadText } from '../engine/models/format';
import { ANSWER_TEXT, itemsFor, loopOf, nextOpen, planFacts, repairOf, spanOf, statusText, statusTone, summaryOf, titleOf } from '../engine/models/reviewBench';
import { buildQueueJob, readiness } from '../engine/payload';
import { useStudio } from '../engine/studio';
import { isTyping } from '../shell/shellCommands';
import { Button, CheckBox, ErrorState, IconButton, Kbd, Segmented, Skeleton, Tally, VirtualList, type TallyState } from '../ui';
import { MediaStage } from './MediaStage';
import { createPictures, type Pictures, type ReviewLayer } from './pictures';

type View = 'wipe' | ReviewLayer;
const LAYERS: Record<View, ReviewLayer[]> = { wipe: ['output', 'original'], original: ['original'], output: ['output'], diff: ['diff'] };
const NAMES: Record<ReviewLayer, string> = { original: 'Original', output: 'Finished', diff: 'Changed pixels' };
const LIGHT: Record<ReturnType<typeof statusTone>, TallyState> = { ok: 'ready', dim: 'idle', warn: 'caution' };
type Tab = 'left' | 'swapped';

export function ReviewBench({ id, onClose }: { id: string; onClose: () => void }) {
  const { data, error, refetch, isFetching } = useReview(id);
  if (data) return <Bench review={data} reread={refetch} onClose={onClose} />;
  return error ? <ErrorState title="This review could not be read" error={error} retrying={isFetching} onRetry={() => { void refetch(); }} action={<Button onClick={onClose}>Back to the list</Button>} /> : <div className="p-3"><Skeleton lines={8} label="Reading the review" /></div>;
}

function Bench({ review, reread, onClose }: { review: Review; reread: () => Promise<unknown>; onClose: () => void }) {
  const { id } = review;
  const [tab, setTab] = useState<Tab>(() => (itemsFor(review, 'left').length ? 'left' : 'swapped'));
  const items = itemsFor(review, tab);
  const first = nextOpen(items, 0) ?? items[0];
  const [at, setAt] = useState(() => ({ seq: first?.seq ?? 0, frame: first?.frame ?? review.first_frame }));
  const [view, setView] = useState<View>('wipe');
  const [boxes, setBoxes] = useState(true);
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const [pictures] = useState(() => createPictures(id));
  const { data: faces, error: noFaces } = useReviewFaces(id, at.frame);
  const resolve = useMutation(writes.resolveReview);
  const plan = useMutation(writes.planRepair);
  const send = useMutation(writes.repairReview);
  const forget = useMutation(writes.deleteReview);
  const item = items.find((e) => e.seq === at.seq);
  const last = review.first_frame + review.frames - 1;
  useEffect(() => () => pictures.forget(), [pictures]);

  const pick = (e: ReviewEvent | null | undefined) => { setPlaying(false); setAt((was) => ({ seq: e?.seq ?? 0, frame: e?.frame ?? was.frame })); };
  const show = (frame: number) => { setPlaying(false); setAt((was) => ({ ...was, frame: Math.min(last, Math.max(review.first_frame, frame)) })); };
  const move = (by: number) => { const i = items.findIndex((e) => e.seq === at.seq); pick(items[Math.min(items.length - 1, Math.max(0, i + by))]); };
  const turn = (next: Tab) => { setTab(next); const all = itemsFor(review, next); pick(nextOpen(all, 0) ?? all[0]); };
  const during = async (work: () => Promise<void>) => {
    if (busy) return;
    setBusy(true);
    try { await work(); } catch (e) { notify(messageOf(e), 'error'); await reread(); }
    setBusy(false);
  };
  const answer = (resolution: string) => item && during(async () => {
    const now = await resolve.mutateAsync({ id, revision: review.revision, seqs: [item.seq], resolution });
    // These leave something to do about this one, so it stays open.
    if (resolution === 'reopened' || resolution === 'original' || (resolution === 'approved_selection' && item.kind === 'review')) return;
    const next = nextOpen(itemsFor(now, tab), item.seq);
    if (next) pick(next);
  });
  const fix = repairOf(item);
  const repair = () => item && fix && during(async () => {
    const st = useStudio.getState();
    let job: QueueJobDraft | undefined;
    if (fix.mode === 'swap') {
      const unsaved = await st.settle();
      if (unsaved.length) { notify(`Not started: ${unsaved.join(', ')} could not be saved`, 'error'); return; }
      const why = readiness(useStudio.getState());
      if (why) { notify(`In the Studio first: ${why}`, 'warn'); return; }
      job = buildQueueJob(useStudio.getState());
    }
    const body = { id, revision: review.revision, seq: item.seq, ...(job ? { job } : {}) };
    const facts = planFacts(await plan.mutateAsync(body), review);
    const yes = job ? await confirmAuthorization('rendering this range again', [`${consentScope(job, useStudio.getState())}\n${facts.join('\n')}`])
      : await confirmFirst({ title: `Put the original back in ${spanOf(item)}?`, facts, verb: 'Put back', safe: true });
    if (!yes) return;
    const sent = await send.mutateAsync({ ...body, ...(job ? { consent_attested: true as const } : {}) });
    notify(sent.started ? 'The repair is running. Its file appears in the list when it is done.' : 'The repair is queued and runs with the others in Batch');
  });
  const save = () => during(async () => { downloadText(`roop-review-${id}.json`, JSON.stringify(await getJSON(`/api/reviews/export?id=${encodeURIComponent(id)}`, { timeout: 30000 }), null, 2), 'application/json'); });
  const remove = () => askFirst({
    title: 'Delete this review?', verb: 'Delete review', facts: ['Your answers and the list of open questions go. This cannot be undone.', `${review.output.name} and the clip stay where they are.`],
    digest: () => id, run: async () => { await forget.mutateAsync(id); onClose(); },
  });

  // The loop shows a frame only once its picture is here, so it may run slower than the clip but never skips one.
  const loop = useRef({ item, frame: at.frame });
  useEffect(() => { loop.current = { item, frame: at.frame }; });
  useEffect(() => {
    const { item: around, frame } = loop.current;
    if (!playing || !around) return;
    const [from, to] = loopOf(review, around);
    let live = true;
    let timer = 0;
    let now = frame >= from && frame <= to ? frame : from;
    const step = async () => {
      const next = now >= to ? from : now + 1;
      const due = performance.now() + 1000 / Math.max(1, review.fps);
      try { await Promise.all(LAYERS[view].map((l) => pictures.get(next, l))); } catch { if (live) setPlaying(false); return; }
      if (!live) return;
      timer = window.setTimeout(() => { if (!live) return; now = next; setAt((was) => ({ ...was, frame: next })); void step(); }, Math.max(0, due - performance.now()));
    };
    void step();
    return () => { live = false; clearTimeout(timer); };
  }, [playing, view, review, pictures]);

  const keys: Record<string, (big: boolean) => void> = {
    ArrowDown: () => move(1), ArrowUp: () => move(-1), ArrowRight: (big) => show(at.frame + (big ? 10 : 1)), ArrowLeft: (big) => show(at.frame - (big ? 10 : 1)), ' ': () => { if (item) setPlaying(!playing); },
    1: () => { if (item?.answers[0]) void answer(item.answers[0]); }, 2: () => { if (item?.answers[1]) void answer(item.answers[1]); }, u: () => { if (item?.answer) void answer('reopened'); },
  };
  const act = useRef(keys);
  useEffect(() => { act.current = keys; });
  useEffect(() => {
    const press = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey || isTyping(e.target) || document.querySelector('dialog[open], :popover-open')) return;
      const on = e.target instanceof Element ? e.target : null;
      if (on?.closest('input, select, [role=slider], [role=separator], [role=tablist]') || (e.key === ' ' && on?.closest('button, a'))) return;
      const does = act.current[e.key];
      if (!does) return;
      e.preventDefault();
      does(e.shiftKey);
    };
    window.addEventListener('keydown', press);
    return () => window.removeEventListener('keydown', press);
  }, []);

  const [w, h] = review.size;
  return (
    <div className="review-bench">
      <div className="toolbar">
        <Button variant="quiet" icon={ArrowLeft} onClick={onClose}>All reviews</Button>
        <h2 className="m-0 min-w-0 truncate text-sm font-medium">{review.output.name}{review.output.exists ? '' : ' (the file is gone)'}</h2>
        <span className="ml-auto flex items-center gap-1">
          <Button icon={Download} disabled={busy} tip="Answers, counts and file hashes. No names, folders or pictures." onClick={() => { void save(); }}>Export</Button>
          <Button variant="danger" icon={Trash2} disabled={busy} onClick={remove}>Delete review</Button>
        </span>
      </div>
      <div className="review-list">
        <div className="toolbar"><Segmented label="Which faces" hideLabel value={tab} onChange={turn} options={[{ value: 'left', label: `Left alone ${itemsFor(review, 'left').length}` }, { value: 'swapped', label: `Swapped ${itemsFor(review, 'swapped').length}` }]} /></div>
        <div className="min-h-0 flex-1">
          {items.length ? (
            <VirtualList label="Items to look at" className="review-items" items={items} getKey={(e) => e.seq} rowHeight={56} activeIndex={items.findIndex((e) => e.seq === at.seq)} render={(e) => (
              <div className="roll-row" data-open={e.seq === at.seq || undefined}>
                <button type="button" className="roll-open" aria-current={e.seq === at.seq ? 'true' : undefined} onClick={() => pick(e)}><span>{titleOf(e)}</span><span>{spanOf(e)}{e.seconds != null ? `, ${clock(e.seconds)}` : ''}</span></button>
                <Tally state={e.answer ? 'ready' : 'idle'}>{e.answer ? 'Answered' : 'Open'}</Tally>
              </div>
            )} />
          ) : <p className="note p-3">{tab === 'left' ? 'No face was left alone that may belong to someone you chose.' : 'No face was swapped.'}</p>}
        </div>
        <p className="note border-t border-line p-3" aria-live="polite">{summaryOf(review.metrics)}</p>
      </div>
      <div className="review-frame">
        <Frame key={view} pictures={pictures} frame={at.frame} view={view} size={review.size}
          overlay={boxes && w > 0 ? <Boxes faces={faces ?? []} track={item?.track} width={w} height={h} /> : null} />
        <div className="toolbar">
          <IconButton icon={ChevronLeft} label="Previous frame" onClick={() => show(at.frame - 1)} />
          <Button icon={playing ? Pause : Play} disabled={!item} aria-pressed={playing} onClick={() => setPlaying(!playing)}>Loop</Button>
          <IconButton icon={ChevronRight} label="Next frame" onClick={() => show(at.frame + 1)} />
          <span className="figures">frame {at.frame.toLocaleString()} of {last.toLocaleString()}</span>
          <Segmented label="Show" hideLabel value={view} onChange={setView} options={[{ value: 'wipe', label: 'Wipe' }, { value: 'original', label: 'Original' }, { value: 'output', label: 'Finished' }, { value: 'diff', label: 'Changes' }]} />
          <CheckBox label="Face boxes" checked={boxes} onChange={setBoxes} />
        </div>
        <div className="grid gap-3 p-3 md:grid-cols-2">
          <div>
            {item ? (
              <>
                <p className="m-0 font-medium">{titleOf(item)}, {spanOf(item)}</p>
                <p className="note mb-3">{item.detail ? `The render noted: ${item.detail}` : 'The render noted nothing more.'}</p>
                <div className="flex flex-wrap gap-2">
                  {item.answers.map((a, i) => <Button key={a} variant={item.answer === a ? 'key' : 'plain'} aria-pressed={item.answer === a} disabled={busy} onClick={() => { void answer(a); }}>{ANSWER_TEXT[a]?.[item.kind as 'review' | 'qc'] ?? a.replace(/_/g, ' ')} <Kbd keys={String(i + 1)} /></Button>)}
                  {item.answer && <Button variant="quiet" icon={Undo2} disabled={busy} onClick={() => { void answer('reopened'); }}>Take it back</Button>}
                </div>
                {fix && (
                  <div className="mt-3 grid justify-items-start gap-2">
                    <Button icon={Wrench} busy={busy} disabled={!!review.unrepairable} why={review.unrepairable ? `Cannot be repaired: ${review.unrepairable}` : null} onClick={() => { void repair(); }}>{fix.verb}</Button>
                    {review.unrepairable ? <p className="warned">Cannot be repaired: {review.unrepairable}</p> : fix.mode === 'swap' && <p className="note">The same settings will most likely give the same result. Change the person, reference or settings in the Studio first.</p>}
                  </div>
                )}
              </>
            ) : <p className="note">Pick an item on the list.</p>}
          </div>
          <div>
            <p className="m-0 mb-1 font-medium">Faces in this frame</p>
            <ul className="m-0 grid list-none gap-1 p-0">
              {faces?.map((f) => <li key={`${f.track}${f.x0}${f.y0}`} className="flex flex-wrap items-center gap-x-3"><Tally state={LIGHT[statusTone(f.status)]}>{f.track == null ? 'No track' : `Track ${f.track}`}</Tally><span className="note">{statusText(f.status)}{f.protected ? `, ${f.protected.toLocaleString()} pixels kept` : ''}</span></li>)}
            </ul>
            {noFaces ? <p className="note">The faces of this frame could not be read.</p> : !faces?.length && <p className="note">No face is on record in this frame.</p>}
            <p className="note mt-2 max-md:hidden"><Kbd keys="↑" /> <Kbd keys="↓" /> item, <Kbd keys="←" /> <Kbd keys="→" /> frame, <Kbd keys="Space" /> loop, <Kbd keys="U" /> take back</p>
          </div>
        </div>
      </div>
    </div>
  );
}

function Boxes({ faces, track, width, height }: { faces: readonly ReviewFace[]; track: number | string | undefined; width: number; height: number }) {
  return (
    <svg className="boxes" viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      {faces.map((f) => <rect key={`${f.track}${f.x0}${f.y0}`} data-tone={statusTone(f.status)} data-on={String(f.track) === String(track) || undefined} x={f.x0} y={f.y0} width={Math.max(1, f.x1 - f.x0)} height={Math.max(1, f.y1 - f.y0)} vectorEffect="non-scaling-stroke" />)}
    </svg>
  );
}

function Frame({ pictures, frame, view, size: [w, h], overlay }: { pictures: Pictures; frame: number; view: View; size: [number, number]; overlay: ReactNode }) {
  const [shown, setShown] = useState<{ urls: string[]; error: string }>({ urls: [], error: '' });
  useEffect(() => {
    let live = true;
    // The last frame stays until this one is here.
    Promise.all(LAYERS[view].map((l) => pictures.get(frame, l))).then((urls) => { if (live) setShown({ urls, error: '' }); }, (e: unknown) => { if (live) setShown({ urls: [], error: messageOf(e) }); });
    return () => { live = false; };
  }, [pictures, frame, view]);
  const [main, other] = shown.urls;
  return (
    <div className="review-picture" style={{ aspectRatio: w && h ? `${w} / ${h}` : '16 / 9' }}>
      {main ? <MediaStage kind="image" mode="wipe" main={{ url: main, label: `${NAMES[LAYERS[view][0]]}` }} other={other ? { url: other, label: NAMES.original } : null} overlay={overlay} />
        : <div className="grid h-full place-items-center p-4">{shown.error ? <p className="warned" role="status">{shown.error}</p> : <Skeleton lines={1} label="Reading the frame" />}</div>}
    </div>
  );
}
