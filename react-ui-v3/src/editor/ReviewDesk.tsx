import { useEffect, useRef, useState } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { ArrowLeft, ArrowRight, CircleCheck, RotateCcw, Wrench } from 'lucide-react';
import { messageOf, postJSON, sendOnce } from '../engine/api';
import { useStudio } from '../engine/studio';
import { buildQueueJob, readiness } from '../engine/payload';
import { consentScope, confirmAuthorization } from '../engine/consent';
import { itemsFor, planFacts, repairOf, spanOf, summaryOf, titleOf } from '../engine/models/reviewBench';
import { useReview, useReviews, fileWrites } from '../state/queries/files';
import { keys } from '../state/queries/keys';
import { transientStore, setTransient } from '../state/transientStore';
import { askFirst } from '../state/ask';
import { Button, Empty, ErrorState, Segmented, Skeleton } from '../ui';
import type { Review, ReviewEvent, ReviewPlan } from '../engine/server';

type View = 'original' | 'output' | 'diff';
type RepairBody = { id: string; revision: number; seq: number; job?: ReturnType<typeof buildQueueJob> };

function Picture({ review, view, first, last }: { review: Review; view: View; first: number; last: number }) {
  const image = useRef<HTMLImageElement>(null);
  useEffect(() => {
    const update = (frame: number) => {
      const safe = Math.max(first, Math.min(last, Math.round(frame || first)));
      if (image.current) image.current.src = `/api/reviews/frame?id=${encodeURIComponent(review.id)}&frame=${safe}&view=${view}&width=1280`;
    };
    update(transientStore.getState().playheadFrame);
    const off = transientStore.subscribe((s) => s.playheadFrame, update);
    return off;
  }, [review.id, view, first, last]);
  return <div className="ed-review-frame"><img ref={image} className="ed-review-picture" alt={`${view} frame from ${review.output.name}`} onLoad={(e) => { delete e.currentTarget.dataset.failed; const note = e.currentTarget.nextElementSibling; if (note instanceof HTMLElement) note.hidden = true; }} onError={(e) => { e.currentTarget.dataset.failed = 'true'; const note = e.currentTarget.nextElementSibling; if (note instanceof HTMLElement) note.hidden = false; }} /><span role="status" hidden>Frame preview unavailable</span></div>;
}

function ReviewDetail({ review, onRefresh }: { review: Review; onRefresh: () => void }) {
  const client = useQueryClient();
  const resolve = useMutation(fileWrites.resolveReview);
  const repair = useMutation(fileWrites.repairReview);
  const [seq, setSeq] = useState<number | null>(null);
  const frameRange = useRef<HTMLInputElement>(null);
  const [view, setView] = useState<View>('diff');
  const [plan, setPlan] = useState<ReviewPlan | null>(null);
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const items = [...itemsFor(review, 'left'), ...itemsFor(review, 'swapped').filter((e) => e.kind === 'qc')].sort((a, b) => a.frame - b.frame || a.seq - b.seq);
  const event = items.find((e) => e.seq === seq) || items[0] || null;
  const eventFrame = event?.frame;
  const first = review.first_frame;
  const last = first + Math.max(0, review.frames - 1);
  const choose = (item: ReviewEvent) => { setSeq(item.seq); setPlan(null); setTransient({ playheadFrame: item.frame }); };
  useEffect(() => { if (eventFrame != null) setTransient({ playheadFrame: eventFrame }); }, [review.id, eventFrame]);
  useEffect(() => {
    const update = (frame: number) => { if (frameRange.current) frameRange.current.value = String(Math.max(first, Math.min(last, frame))); };
    update(transientStore.getState().playheadFrame);
    return transientStore.subscribe((s) => s.playheadFrame, update);
  }, [first, last]);

  const answer = (resolution: string) => {
    if (!event) return;
    setBusy('answer'); setError('');
    void resolve.mutateAsync({ id: review.id, revision: review.revision, seqs: [event.seq], resolution }).then(() => client.invalidateQueries({ queryKey: keys.reviews })).then(() => {
      setPlan(null); onRefresh();
    }).catch((e: unknown) => setError(messageOf(e))).finally(() => setBusy(''));
  };

  const bodyFor = async (mode: 'swap' | 'original'): Promise<RepairBody | null> => {
    const body: RepairBody = { id: review.id, revision: review.revision, seq: event?.seq ?? 0 };
    if (mode === 'swap') {
      const st = useStudio.getState();
      const unsaved = await st.settle();
      if (unsaved.length) throw new Error(`Save these Studio settings before the repair: ${unsaved.join(', ')}`);
      const current = useStudio.getState();
      const why = readiness(current);
      if (why) throw new Error(`${why} in Studio before rendering this range again.`);
      body.job = buildQueueJob(current);
    }
    return body;
  };

  const propose = () => {
    if (!event) return;
    const fix = repairOf(event);
    if (!fix) return;
    setBusy('plan'); setError('');
    void bodyFor(fix.mode).then((body) => body ? postJSON<ReviewPlan>('/api/reviews/plan', body, { timeout: 120000 }) : null).then((answer) => { if (answer) setPlan(answer); }).catch((e: unknown) => setError(messageOf(e))).finally(() => setBusy(''));
  };

  const applyProposal = () => {
    if (!event || !plan) return;
    const fix = repairOf(event);
    if (!fix) return;
    setBusy('repair'); setError('');
    void bodyFor(fix.mode).then(async (body) => {
      if (!body) return;
      const currentPlan = await postJSON<ReviewPlan>('/api/reviews/plan', body, { timeout: 120000 });
      const facts = planFacts(currentPlan, review);
      if (fix.mode === 'swap') {
        const st = useStudio.getState();
        if (!body.job || !await confirmAuthorization('rendering this range again', [`${consentScope({ payload: body.job.payload }, st)}\n${facts.join('\n')}`])) return;
        await repair.mutateAsync({ ...body, consent_attested: true });
      } else {
        await new Promise<void>((resolveQuestion) => askFirst({ title: `Put the original back in ${spanOf(event)}?`, facts, verb: 'Put back', safe: true,
          digest: () => `${review.id}:${review.revision}:${event.seq}`, run: async () => { await sendOnce('/api/reviews/repair', body, (b) => postJSON('/api/reviews/repair', b, { timeout: 120000 })); resolveQuestion(); },
          closed: resolveQuestion,
        }));
      }
      setPlan(null); onRefresh();
    }).catch((e: unknown) => setError(messageOf(e))).finally(() => setBusy(''));
  };

  const remove = () => askFirst({ title: 'Delete this review?', facts: [`${review.metrics.items} review items and their answers will be removed.`, `${review.output.name} and the source clip stay in place.`], verb: 'Delete', digest: () => `${review.id}:${review.revision}`,
    run: async () => { await postJSON('/api/reviews/delete', { id: review.id }); await client.invalidateQueries({ queryKey: keys.reviews }); onRefresh(); },
  });

  return (
    <section className="ed-review-detail" aria-label={`Review of ${review.output.name}`}>
      <div className="ed-review-head"><div><h2>{review.output.name}</h2><p>{summaryOf(review.metrics)}</p></div><Button size="sm" variant="danger" onClick={remove}>Delete review</Button></div>
      {review.unrepairable && <p className="ed-error">Repair unavailable: {review.unrepairable}</p>}
      <div className="ed-review-grid">
        <div className="ed-review-list"><h3>Frames to review</h3>{items.length ? items.map((item) => <button className="ed-review-item" type="button" key={item.seq} aria-current={item.seq === event?.seq ? 'true' : undefined} onClick={() => choose(item)}><strong>{titleOf(item)}</strong><span>{spanOf(item)}{item.answer ? ` · ${item.answer}` : ''}</span></button>) : <Empty title="No flagged frames" icon={CircleCheck}>The review has no open face frames.</Empty>}</div>
        <div className="ed-review-image"><Picture review={review} view={view} first={first} last={last} /><div className="ed-transport"><Button size="sm" icon={ArrowLeft} aria-label="Previous frame" onClick={() => setTransient({ playheadFrame: Math.max(first, transientStore.getState().playheadFrame - 1) })} /><input ref={frameRange} className="ed-frame" type="range" min={first} max={last} defaultValue={event?.frame || first} aria-label="Review frame" onInput={(e) => setTransient({ playheadFrame: Number(e.currentTarget.value) })} /><Button size="sm" icon={ArrowRight} aria-label="Next frame" onClick={() => setTransient({ playheadFrame: Math.min(last, transientStore.getState().playheadFrame + 1) })} /></div>
          <Segmented label="Frame view" value={view} onChange={setView} options={[{ value: 'original', label: 'Source' }, { value: 'output', label: 'Output' }, { value: 'diff', label: 'Pixel diff' }]} />
          {event && <div className="ed-review-actions"><p><strong>{titleOf(event)}</strong> · {spanOf(event)}</p><p>{event.detail || 'The engine recorded no more detail for this frame.'}</p><div className="ed-row">{event.answers.map((choice) => <Button key={choice} size="sm" busy={busy === 'answer'} pressed={event.answer === choice} onClick={() => { void answer(choice); }}>{choice.replaceAll('_', ' ')}</Button>)}{event.answer && <Button size="sm" icon={RotateCcw} onClick={() => { void answer('reopened'); }}>Undo answer</Button>}</div>
            {repairOf(event) && !review.unrepairable && <div className="ed-proposal"><Button size="sm" icon={Wrench} busy={busy === 'plan'} onClick={() => { void propose(); }}>Preview repair proposal</Button>{plan && <><ul>{planFacts(plan, review).map((fact) => <li key={fact}>{fact}</li>)}</ul><Button variant="key" size="sm" busy={busy === 'repair'} onClick={() => { void applyProposal(); }}>{repairOf(event)?.verb}</Button></>}</div>}
          </div>}
        </div>
      </div>
      {error && <p className="ed-error" role="alert">{error}</p>}
    </section>
  );
}

export function ReviewDesk() {
  const reviews = useReviews();
  const [id, setId] = useState('');
  const selected = reviews.data?.find((r) => r.id === id) || reviews.data?.[0] || null;
  const detail = useReview(selected?.id || null);
  const refresh = () => { void reviews.refetch(); };
  if (reviews.isPending) return <Skeleton lines={4} label="Loading saved reviews" />;
  if (reviews.error) return <ErrorState title="Reviews could not be read" error={reviews.error} onRetry={() => { void reviews.refetch(); }} />;
  if (!reviews.data?.length) return <Empty title="Nothing to review yet" icon={CircleCheck}>Completed renders with flagged frames appear here.</Empty>;
  return <div id="editor-review" tabIndex={-1} className="ed-review-desk"><div className="ed-review-tabs">{reviews.data.map((review) => <Button key={review.id} size="sm" pressed={selected?.id === review.id} onClick={() => setId(review.id)}>{review.output.name} · {review.open} open</Button>)}</div>{detail.isPending ? <Skeleton lines={5} label="Loading review details" /> : detail.error ? <ErrorState title="Review details could not be read" error={detail.error} onRetry={() => { void detail.refetch(); }} /> : detail.data && <ReviewDetail key={detail.data.id} review={detail.data} onRefresh={refresh} />}</div>;
}
