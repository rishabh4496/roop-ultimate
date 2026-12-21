// Read-only review desk (P5E E3): lists finalize problems the engine recorded per render (GET /api/history).
// It edits, deletes and re-runs nothing. Frames are not reported by any endpoint, so each item says "frame unknown".
import React, { useEffect, useState } from 'react';
import { getJSON } from '@engine/api';
import { Panel } from '../fx/effects';
import { ago } from './a/format';
import { deriveReviewItems } from './reviewDesk';

const SEVERITY_TONE = { high: 'text-[var(--warn)]', medium: 'text-[var(--fg)]', low: 'text-[var(--fg-dim)]' };

export default function ReviewDesk() {
  const [state, setState] = useState({ status: 'loading' });
  useEffect(() => {
    let live = true;
    getJSON('/api/history', { timeout: 30000 })
      .then((r) => { if (live) setState({ status: 'ready', review: deriveReviewItems(r?.entries) }); })
      .catch((e) => { if (live) setState({ status: 'error', message: e.message || 'the engine did not answer' }); });
    return () => { live = false; };
  }, []);

  const body = () => {
    if (state.status === 'loading') return <p className="text-[12px] text-[var(--fg-faint)]">Loading run history…</p>;
    if (state.status === 'error') {
      return (
        <p className="text-[12px] text-[var(--warn)]" role="status">
          Review data unavailable: {state.message}. No endpoint exposes per-frame QC; this desk reads the finalize reports in /api/history.
        </p>
      );
    }
    const { items, runs, verifiedRuns, unverifiedRuns } = state.review;
    if (runs === 0) return <p className="text-[12px] text-[var(--fg-dim)]">No renders are recorded yet, so there is nothing to review.</p>;
    const note = `${verifiedRuns} of ${runs} run${runs === 1 ? '' : 's'} carry a finalize report.${unverifiedRuns ? ` ${unverifiedRuns} run${unverifiedRuns === 1 ? ' has' : 's have'} no finalize report: unverified, not clean.` : ''}`;
    if (!items.length) return <p className="text-[12px] text-[var(--fg-dim)]">No review items in the runs that carry a finalize report. {note}</p>;
    return (
      <>
        <p className="mb-2 text-[12px] text-[var(--fg-dim)]">{items.length} item{items.length === 1 ? '' : 's'}. {note}</p>
        <ul className="space-y-1 font-mono text-[11px]" data-testid="review-desk-items">
          {items.map((it) => (
            <li key={it.key} className="flex flex-wrap justify-between gap-3 border-b border-[var(--rule)] py-1 last:border-0">
              <span className="min-w-0 truncate text-[var(--fg)]" title={it.output || 'run'}>{it.output || 'run'}</span>
              <span className="shrink-0 text-[var(--fg-faint)]">
                {it.time ? ago(it.time) : 'time unknown'} · frame unknown
              </span>
              <span className={`shrink-0 ${SEVERITY_TONE[it.severity]}`}>{it.severity} · {it.title} <span className="text-[var(--fg-faint)]">({it.reason})</span></span>
              {it.detail && <span className="w-full text-[var(--fg-dim)]">{it.detail}</span>}
            </li>
          ))}
        </ul>
      </>
    );
  };

  return (
    <Panel title="Review desk" accent={state.status === 'ready' ? `${state.review.items.length} to review` : state.status} data-testid="review-desk">
      <p className="mb-2 text-[12px] text-[var(--fg-dim)]">Read-only. Derived from recorded finalize reports; perceptual metrics are not used as verdicts.</p>
      {body()}
    </Panel>
  );
}
