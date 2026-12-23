// What needs a look before a render is called finished: the frame ranges of the last render where a face was left alone and may not
// have been meant to be, and problems the engine found in the files it wrote. It changes no file. Hidden while there is nothing on record.
import React, { useCallback, useEffect, useState } from 'react';
import { Download, Eye, ScanEye } from 'lucide-react';
import { getJSON } from '@engine/api';
import { useStudio } from '../engine/studio';
import { Panel } from '../fx/effects';
import { notify } from '../ui/controls';
import { ago, downloadText } from './a/format';
import { useEngines } from './engineInventory';
import ReviewWorkbench from './ReviewWorkbench.jsx';
import { deriveReviewItems, reviewReceipt, targetFor, videosToReview } from './reviewDesk';

const TONE = { high: 'var(--danger)', medium: 'var(--warn)', low: 'var(--fg-dim)' };
const SHOWN_RANGES = 6;

async function showInStudio(video, frame) {
  const st = useStudio.getState();
  const index = targetFor(video, st.targets);
  if (index < 0) { notify(`Load “${video}” in the Studio first, once.`, 'warn'); return; }
  if (index !== st.selectedTarget) await st.selectTarget(index);
  if (useStudio.getState().targets[useStudio.getState().selectedTarget]?.name !== video) { notify(`Could not open “${video}” in the Studio.`, 'warn'); return; }
  useStudio.getState().setFrame(frame);
  window.location.hash = '#/studio';
}

const NOTHING = { review: deriveReviewItems([]), videos: [] };

export default function ReviewDesk({ processing }) {
  const [state, setState] = useState(null);
  const [error, setError] = useState('');
  const [saved, setSaved] = useState([]);
  const [open, setOpen] = useState('');
  const engines = useEngines(processing);
  const readSaved = useCallback(() => getJSON('/api/reviews', { timeout: 30000 }).then((r) => setSaved(Array.isArray(r?.reviews) ? r.reviews : []), () => setSaved([])), []);
  useEffect(() => { if (!processing) readSaved(); }, [processing, readSaved]);
  useEffect(() => {
    if (processing) return undefined;
    let live = true;
    Promise.all([getJSON('/api/history', { timeout: 30000 }), getJSON('/api/quality/exceptions', { timeout: 15000 })])
      .then(([h, q]) => { if (live) { setState({ review: deriveReviewItems(h?.entries), videos: videosToReview(q) }); setError(''); } })
      .catch((e) => { if (live) setError(e.message || 'the engine did not answer'); });
    return () => { live = false; };
  }, [processing]);

  if (processing && !saved.length) return null;       // a saved review stays open while the engine works
  if (error) return <Panel title="Review" data-testid="review-desk"><p className="text-[12px] text-[var(--warn)]" role="status">Could not read what needs review: {error}.</p></Panel>;
  if (!saved.length && (!state || (!state.review.runs && !state.videos.length))) return null;
  const { review, videos } = state || NOTHING;
  const ranges = videos.reduce((n, v) => n + v.exceptions.reduce((m, e) => m + e.ranges.length, 0), 0);
  const save = () => {
    const { settings, meta } = useStudio.getState();
    const created = new Date().toISOString();
    downloadText(`roop-review-${created.slice(0, 19).replace(/[T:]/g, '-')}.json`,
      JSON.stringify(reviewReceipt({ review, videos, settings: settings || {}, engines, meta: meta || {}, created }), null, 2), 'application/json');
  };

  return (
    <Panel title="Review" accent={ranges + review.items.length ? `${ranges + review.items.length} to look at` : 'nothing flagged'} data-testid="review-desk"
      actions={<button type="button" className="btn btn-sm" onClick={save} title="Verdicts, counts, settings and model hashes. No file names, folders or pictures."><Download size={13} /> Save report</button>}>
      <div className="max-h-[300px] overflow-y-auto pr-1">
        {videos.map((v) => (
          <section key={v.index} aria-label={v.video} data-testid="review-video">
            <p className="text-[12.5px] text-[var(--fg-dim)]"><b className="text-white">{v.video}</b>, last render: {(v.outcome.swapped || 0).toLocaleString()} of {v.frames.toLocaleString()} frames swapped
              {v.outcome.no_face ? `, ${v.outcome.no_face.toLocaleString()} without a face` : ''}{v.outcome.nobody_selected ? `, ${v.outcome.nobody_selected.toLocaleString()} with only people you did not choose` : ''}
              {v.outcome.not_recorded ? `, ${v.outcome.not_recorded.toLocaleString()} not recorded` : ''}.</p>
            <ul>
              {v.exceptions.map((e, i) => (
                <li key={i} className="mc-choice" data-testid="review-exception">
                  <div className="text-white">Left alone in {e.frames.toLocaleString()} frame{e.frames === 1 ? '' : 's'}: {e.reason}{e.track != null ? ` (face track ${e.track})` : ''}</div>
                  <div className="mt-1 flex flex-wrap gap-1.5">
                    {e.ranges.slice(0, SHOWN_RANGES).map(([a, b]) => (
                      <button key={a} type="button" className="btn btn-sm" onClick={() => showInStudio(v.video, a)} title="Open this frame in the Studio"><Eye size={12} /> {a === b ? `frame ${a}` : `frames ${a}–${b}`}</button>
                    ))}
                    {e.ranges.length > SHOWN_RANGES && <span className="self-center text-[12px] text-[var(--fg-dim)]">and {e.ranges.length - SHOWN_RANGES} more ranges</span>}
                  </div>
                </li>
              ))}
            </ul>
          </section>
        ))}
        <ul data-testid="review-desk-items">
          {review.items.map((it) => (
            <li key={it.key} className="mc-choice">
              <div className="mc-row"><span className="min-w-0 flex-1 truncate text-white" title={it.output || 'run'}>{it.output || 'run'}</span><span className="shrink-0 text-[var(--fg-dim)]">{it.time ? ago(it.time) : 'time unknown'}</span></div>
              <p className="mc-why" style={{ color: TONE[it.severity] }}>{it.severity} priority · {it.title}{it.detail ? `: ${it.detail}` : ''}</p>
            </li>
          ))}
        </ul>
      </div>
      {saved.length > 0 && (
        <ul className="mt-2 max-h-[220px] overflow-y-auto pr-1" aria-label="Saved reviews" data-testid="saved-reviews">
          {saved.map((r) => (
            <li key={r.id} className="mc-choice mc-row flex-wrap">
              <span className="min-w-[120px] flex-1 truncate text-white" title={r.output.name}>{r.output.name}</span>
              <span className="text-[var(--fg-dim)]">{r.open ? `${r.open} left alone to look at` : 'nothing left open'} · {r.metrics.answered} of {r.metrics.items} answered · {ago(r.created)}</span>
              <button type="button" className="btn btn-sm shrink-0" aria-expanded={open === r.id} aria-label={`Go through ${r.output.name}`} onClick={() => setOpen(open === r.id ? '' : r.id)}><ScanEye size={13} /> {open === r.id ? 'Close' : 'Go through'}</button>
            </li>
          ))}
        </ul>
      )}
      {open && <ReviewWorkbench key={open} id={open} onClose={() => setOpen('')} onChanged={readSaved} />}
      <p className="mt-2 text-[12px] text-[var(--fg-dim)]">
        “Swapped” means pixels were changed; how it looks is yours to judge.
        {review.unverifiedRuns > 0 && ` ${review.unverifiedRuns} earlier run${review.unverifiedRuns === 1 ? ' has' : 's have'} no file report, so ${review.unverifiedRuns === 1 ? 'it is' : 'they are'} unverified, not clean.`}
        {saved.length > 0 && ' The last 50 videos can be gone through, until you delete their review.'}
      </p>
    </Panel>
  );
}
