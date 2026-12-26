// What needs a look before a render is called finished: faces left alone that may not have been meant to be, and problems the engine
// found in the files it wrote. Nothing here changes a file.
import { Download, ScanEye } from 'lucide-react';
import { useEngines, useHistory, useQualityExceptions, useReviews } from '@state/queries';
import { notify } from '@state/notices';
import type { Review } from '../engine';
import { ago, downloadText, when } from '../engine/models/format';
import { deriveReviewItems, reviewReceipt, targetFor, videosToReview, type Severity, type VideoToReview } from '../engine/models/reviewDesk';
import { useStudio } from '../engine/studio';
import { go } from '../shell/router';
import { Button, Empty, ErrorState, Section, Skeleton, Tally, type TallyState } from '../ui';
import { ReviewBench } from './ReviewBench';

const LIGHT: Record<Severity, TallyState> = { high: 'program', medium: 'caution', low: 'idle' };
const RANGES = 6;

async function showInStudio(video: string, frame: number) {
  const st = useStudio.getState();
  const index = targetFor(video, st.targets);
  if (index < 0) { notify(`Load “${video}” in the Studio first, once.`, 'warn'); return; }
  if (index !== st.selectedTarget) await st.selectTarget(index);
  useStudio.getState().setFrame(frame);
  go('studio');
}

export function ReviewDesk({ open }: { open: string | undefined }) {
  const saved = useReviews();
  const history = useHistory();
  const quality = useQualityExceptions();
  const { data: engines } = useEngines();
  const show = (id?: string) => go('outputs', { tab: 'review', review: id });
  if (open) return <ReviewBench key={open} id={open} onClose={() => show()} />;
  if (saved.isPending || history.isPending || quality.isPending) return <div className="p-3"><Skeleton lines={6} label="Reading what needs a look" /></div>;
  if (saved.error && history.error) return <ErrorState title="What needs a look could not be read" error={saved.error} onRetry={() => { void saved.refetch(); void history.refetch(); void quality.refetch(); }} />;
  const review = deriveReviewItems(history.data);
  const videos = videosToReview(quality.data);
  const reviews = saved.data ?? [];
  const save = () => {
    const { settings, meta } = useStudio.getState();
    const created = new Date().toISOString();
    downloadText(`roop-review-${created.slice(0, 19).replace(/[T:]/g, '-')}.json`, JSON.stringify(reviewReceipt({ review, videos, settings: settings ?? {}, engines, meta: meta ?? {}, created }), null, 2), 'application/json');
  };
  if (!reviews.length && !videos.length && !review.runs) return <Empty title="Nothing to look at yet" icon={ScanEye}>After a render, the frames where a face was left alone or may be wrong are listed here.</Empty>;
  return (
    <div className="review-desk">
      <div>
        <Section title="Go through a render" collapsible={false} aside={<Button icon={Download} tip="Verdicts, counts, settings and model hashes. No file names, folders or pictures." onClick={save}>Save a report</Button>}>
          {reviews.length ? <SavedReviews reviews={reviews} onOpen={show} /> : <p className="note">No render has a list of open questions.</p>}
          <p className="note mt-3">The last 50 videos can be gone through, until you delete their review. “Swapped” means pixels were changed; how it looks is yours to judge.</p>
        </Section>
      </div>
      <div>
        {videos.map((v) => <LastRender key={v.index} video={v} />)}
        <Section title="Problems in finished files" collapsible={false} aside={<span className="count">{review.items.length}</span>}>
          {!review.items.length && <p className="note">None was found.</p>}
          {review.items.length > 0 && (
            <ul className="m-0 grid list-none p-0">
              {review.items.map((it) => (
                <li key={it.key} className="border-b border-line py-2 last:border-0">
                  <Tally state={LIGHT[it.severity]}>{it.title}</Tally>
                  <div className="truncate" title={it.output ?? undefined}>{it.output ?? 'A run without a file'}</div>
                  <div className="note">{[it.detail, it.time ? ago(it.time) : 'time unknown'].filter(Boolean).join(', ')}</div>
                </li>
              ))}
            </ul>
          )}
          {review.unverifiedRuns > 0 && <p className="note mt-2">{review.unverifiedRuns} earlier run{review.unverifiedRuns === 1 ? ' has' : 's have'} no file report, so nothing is known about {review.unverifiedRuns === 1 ? 'its file' : 'their files'}.</p>}
        </Section>
      </div>
    </div>
  );
}

function SavedReviews({ reviews, onOpen }: { reviews: readonly Review[]; onOpen: (id: string) => void }) {
  return (
    <div className="overflow-x-auto">
      <table className="ledger">
        <thead><tr><th>File</th><th>Left to look at</th><th data-num>Answered</th><th data-num>Made</th></tr></thead>
        <tbody>
          {reviews.map((r) => (
            <tr key={r.id}>
              <td><button type="button" className="roll-open" aria-label={`Go through ${r.output.name}`} onClick={() => onOpen(r.id)}><span className="font-medium">{r.output.name}</span>{!r.output.exists && <span>The file is gone</span>}</button></td>
              <td className="whitespace-nowrap"><Tally state={r.open ? 'caution' : 'ready'}>{r.open ? `${r.open} open` : 'None'}</Tally></td>
              <td data-num className="figures whitespace-nowrap">{r.metrics.answered} of {r.metrics.items}</td>
              <td data-num className="count whitespace-nowrap">{typeof r.created === 'number' ? ago(r.created) : when(r.created)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function LastRender({ video: v }: { video: VideoToReview }) {
  const rest = [v.outcome.no_face && `${v.outcome.no_face.toLocaleString()} without a face`, v.outcome.nobody_selected && `${v.outcome.nobody_selected.toLocaleString()} with only people you did not choose`, v.outcome.not_recorded && `${v.outcome.not_recorded.toLocaleString()} not on record`].filter(Boolean);
  return (
    <Section title="Left alone in the last render" collapsible={false}>
      <p className="m-0"><span className="font-medium">{v.video}</span></p>
      <p className="note mb-2">{(v.outcome.swapped || 0).toLocaleString()} of {v.frames.toLocaleString()} frames swapped{rest.length ? `, ${rest.join(', ')}` : ''}</p>
      {!v.exceptions.length && <p className="note">No face was left alone that may belong to someone you chose.</p>}
      <ul className="m-0 grid list-none gap-3 p-0">
        {v.exceptions.map((e) => (
          <li key={`${e.reason}${e.track}${e.ranges[0]?.[0]}`}>
            <div>{e.reason.charAt(0).toUpperCase() + e.reason.slice(1).replace(/_/g, ' ')}{e.track != null ? `, face track ${e.track}` : ''}, {e.frames.toLocaleString()} frame{e.frames === 1 ? '' : 's'}</div>
            <div className="mt-1 flex flex-wrap items-center gap-1">
              {e.ranges.slice(0, RANGES).map(([a, b]) => <Button key={a} size="sm" tip="Open this frame in the Studio" onClick={() => { void showInStudio(v.video, a); }}>{a === b ? `Frame ${a}` : `Frames ${a} to ${b}`}</Button>)}
              {e.ranges.length > RANGES && <span className="count">and {e.ranges.length - RANGES} more</span>}
            </div>
          </li>
        ))}
      </ul>
    </Section>
  );
}
