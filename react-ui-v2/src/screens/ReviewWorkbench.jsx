// Go through what one render left open: look at the original and the finished file frame by frame, say what is right, and have one range
// put right in a new file. The pictures come from the two files on this PC and are kept in memory only while this is open.
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Download, Pause, Play, Trash2, Undo2, Wrench, X } from 'lucide-react';
import { getJSON, postJSON } from '@engine/api';
import { sendOnce } from '@engine/sendOnce';
import { useStudio } from '../engine/studio';
import { buildQueueJob, readiness } from '../engine/payload';
import { consentScope, confirmAuthorization } from '../engine/consent';
import { confirmFirst } from '../engine/ask';
import { askFirst } from '../ui/TwoStep';
import { notify } from '../ui/controls';
import { clock, downloadText } from './a/format';
import { WipeHandle } from './b/WipeCompare';
import { ANSWER_TEXT, itemsFor, loopOf, nextOpen, planFacts, repairOf, spanOf, statusText, statusTone, summaryOf, titleOf } from './reviewBench';

const VIEWS = [['wipe', 'Wipe'], ['original', 'Original'], ['output', 'Finished'], ['diff', 'Changes']];
const LAYERS = { wipe: ['original', 'output'], original: ['original'], output: ['output'], diff: ['diff'] };
const KEPT = 400;       // pictures in memory

/** Pictures by frame and view, fetched once and forgotten when the workbench closes. */
function usePictures(id) {
  const kept = useRef(new Map());
  useEffect(() => {
    const map = kept.current;
    return () => { map.forEach((p) => p.then((url) => URL.revokeObjectURL(url), () => {})); map.clear(); };
  }, [id]);
  return useCallback((frame, view) => {
    const map = kept.current;
    const key = `${frame}|${view}`;
    if (!map.has(key)) {
      const picture = fetch(`/api/reviews/frame?id=${id}&frame=${frame}&view=${view}&width=1280`, { signal: AbortSignal.timeout(15000) }).then(async (r) => {
        if (!r.ok) throw new Error((await r.json().catch(() => null))?.message || 'the frame could not be read');
        return URL.createObjectURL(await r.blob());
      });
      picture.catch(() => map.delete(key));
      map.set(key, picture);
      if (map.size > KEPT) { const [old, url] = map.entries().next().value; map.delete(old); url.then((u) => URL.revokeObjectURL(u), () => {}); }
    }
    return map.get(key);
  }, [id]);
}

function Stage({ review, frame, view, boxes, faces, track, pictures }) {
  const [shown, setShown] = useState({ urls: [], error: '' });
  const [pos, setPos] = useState(50);
  const stage = useRef(null);
  useEffect(() => {
    let live = true;
    Promise.all(LAYERS[view].map((v) => pictures(frame, v)))
      .then((urls) => { if (live) setShown({ urls, view, error: '' }); }, (e) => { if (live) setShown({ urls: [], view, error: e.message }); });
    return () => { live = false; };
  }, [frame, view, pictures]);
  const [w, h] = review.size;
  const wipe = shown.view === 'wipe' && shown.urls.length === 2;
  return (
    <div ref={stage} className="sb-cmp-stage" style={{ '--sb-wipe': `${pos}%`, aspectRatio: w && h ? `${w} / ${h}` : '16 / 9', height: 'auto', maxHeight: '62vh' }} data-testid="review-stage">
      {shown.error && <p className="absolute inset-0 grid place-items-center p-4 text-center text-[13px] text-[var(--warn)]" role="status">{shown.error}</p>}
      {shown.urls.map((url, i) => (
        <div key={LAYERS[shown.view][i]} className={`sb-cmp-layer ${wipe && i === 0 ? 'sb-cmp-before' : ''}`} style={{ zIndex: wipe && i === 0 ? 2 : 1 }}>
          <img src={url} alt={`${{ original: 'Original', output: 'Finished', diff: 'Changed pixels' }[LAYERS[shown.view][i]]}, frame ${frame}`} className="h-full w-full object-contain" draggable={false} />
        </div>
      ))}
      {boxes && w > 0 && (
        <svg className="pointer-events-none absolute inset-0 h-full w-full" viewBox={`0 0 ${w} ${h}`} style={{ zIndex: 3 }} aria-hidden="true">
          {(faces || []).map((f, i) => <rect key={i} x={f.x0} y={f.y0} width={Math.max(1, f.x1 - f.x0)} height={Math.max(1, f.y1 - f.y0)} fill="none" stroke={statusTone(f.status)} strokeWidth={String(f.track) === track ? 3 : 1.5} strokeDasharray={String(f.track) === track ? undefined : '5 4'} vectorEffect="non-scaling-stroke" />)}
        </svg>
      )}
      {wipe && <><span className="sb-cmp-tag left-2">Original</span><span className="sb-cmp-tag right-2">Finished</span><WipeHandle stageRef={stage} pos={pos} onCommit={setPos} /></>}
    </div>
  );
}

export default function ReviewWorkbench({ id, onClose, onChanged }) {
  const [review, setReview] = useState(null);
  const [error, setError] = useState('');
  const [tab, setTab] = useState('left');
  const [seq, setSeq] = useState(0);
  const [frame, setFrame] = useState(0);
  const [view, setView] = useState('wipe');
  const [boxes, setBoxes] = useState(true);
  const [faces, setFaces] = useState([]);
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const box = useRef(null);
  const list = useRef(null);
  const pictures = usePictures(id);
  const items = useMemo(() => itemsFor(review, tab), [review, tab]);
  const item = items.find((e) => e.seq === seq) || null;

  const pick = useCallback((e) => { setPlaying(false); setSeq(e?.seq || 0); if (e) setFrame(e.frame); }, []);
  const read = useCallback(() => getJSON(`/api/reviews?id=${id}`, { timeout: 30000 }).then((r) => { setReview(r); setError(''); return r; }), [id]);
  useEffect(() => {
    let live = true;
    read().then((r) => {
      if (!live) return;
      const start = itemsFor(r, 'left').length ? 'left' : 'swapped';
      setTab(start);
      const all = itemsFor(r, start);
      pick(nextOpen(all, 0) || all[0]);
    }).catch((e) => { if (live) setError(e.message); });
    return () => { live = false; };
  }, [read, pick]);
  useEffect(() => {
    if (!frame) return undefined;
    let live = true;
    getJSON(`/api/reviews/faces?id=${id}&frame=${frame}`, { timeout: 15000 }).then((r) => { if (live) setFaces(r.faces || []); }, () => { if (live) setFaces(null); });
    return () => { live = false; };
  }, [id, frame]);
  const ready = !!review;
  useEffect(() => { if (ready) box.current?.focus({ preventScroll: true }); }, [ready]);      // the keys work at once
  useEffect(() => { list.current?.querySelector('[aria-current="true"]')?.scrollIntoView({ block: 'nearest' }); }, [seq]);

  // The loop shows a frame only once its picture is there, so it may run slower than the clip but never skips one.
  useEffect(() => {
    if (!playing || !item || !review) return undefined;
    const [from, to] = loopOf(review, item);
    let live = true;
    let at = frame >= from && frame <= to ? frame : from;
    let timer = 0;
    const step = async () => {
      const next = at >= to ? from : at + 1;
      const due = performance.now() + 1000 / Math.max(1, review.fps);
      try { await Promise.all(LAYERS[view].map((v) => pictures(next, v))); } catch { if (live) setPlaying(false); return; }
      if (!live) return;
      timer = setTimeout(() => { if (!live) return; at = next; setFrame(next); step(); }, Math.max(0, due - performance.now()));
    };
    step();
    return () => { live = false; clearTimeout(timer); };
    // `frame` is where the loop starts, not a reason to start it again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, seq, view, review, pictures]);

  if (error) return <div className="mt-2" data-testid="review-bench"><p className="text-[12.5px] text-[var(--warn)]" role="status">{error}</p><button type="button" className="btn btn-sm mt-2" onClick={onClose}>Close</button></div>;
  if (!review) return <p className="mt-2 text-[12.5px] text-[var(--fg-dim)]" role="status">Reading the review…</p>;

  const last = review.first_frame + review.frames - 1;
  const go = (n) => { setPlaying(false); setFrame(Math.min(last, Math.max(review.first_frame, n))); };
  const move = (by) => { const at = items.findIndex((e) => e.seq === seq); pick(items[Math.min(items.length - 1, Math.max(0, at + by))]); };
  const change = async (work) => {
    if (busy) return;
    setBusy(true);
    try { await work(); } catch (e) { notify(e.message, 'error'); await read().catch(() => {}); } finally { setBusy(false); }
  };
  const answer = (resolution) => item && change(async () => {
    const now = await postJSON('/api/reviews/resolve', { id, revision: review.revision, seqs: [item.seq], resolution });
    setReview(now);
    onChanged?.();
    if (resolution === 'reopened' || resolution === 'original' || (resolution === 'approved_selection' && item.kind === 'review')) return;    // there is something to do about it
    const next = nextOpen(itemsFor(now, tab), item.seq);
    if (next) pick(next);
  });
  const repair = () => change(async () => {
    const { mode } = repairOf(item);
    const body = { id, revision: review.revision, seq: item.seq };
    if (mode === 'swap') {
      const unsaved = await useStudio.getState().settle();
      if (unsaved.length) { notify(`Not started: ${unsaved.join(', ')} not saved.`, 'error'); return; }
      const st = useStudio.getState();
      const why = readiness(st);
      if (why) { notify(`${why} in the Studio first.`, 'warn'); return; }
      body.job = buildQueueJob(st);
    }
    const plan = await postJSON('/api/reviews/plan', body, { timeout: 120000 });
    const facts = planFacts(plan, review);
    const yes = mode === 'swap'
      ? await confirmAuthorization('rendering this range again', [`${consentScope(body.job, useStudio.getState())}\n${facts.join('\n')}`])
      : await confirmFirst({ title: `Put the original back in ${spanOf(item)}?`, facts, verb: 'Put back', safe: true });
    if (!yes) return;
    const sent = await sendOnce('/api/reviews/repair', { ...body, ...(mode === 'swap' ? { consent_attested: true } : {}) }, (b) => postJSON('/api/reviews/repair', b, { timeout: 120000 }));
    notify(sent.started ? 'The repair is running. Its file appears here when it is done.' : 'The repair is queued. It runs with the others in Batch.');
  });
  const save = () => change(async () => {
    const made = await getJSON(`/api/reviews/export?id=${id}`, { timeout: 30000 });
    downloadText(`roop-review-${id}.json`, JSON.stringify(made, null, 2), 'application/json');
  });
  const forget = () => askFirst({
    title: 'Delete this review?', facts: ['Your answers and the list of open questions go. This cannot be undone.', `${review.output.name} and the clip stay where they are.`],
    verb: 'Delete', digest: () => id,
    run: async () => { await postJSON('/api/reviews/delete', { id }); onChanged?.(); onClose(); },
  });
  const onKeyDown = (e) => {
    if (e.defaultPrevented || e.ctrlKey || e.altKey || e.metaKey || e.target.closest('input, select, textarea, [role="separator"]')) return;
    if (e.key === ' ' && e.target.closest('button')) return;
    const act = { ArrowDown: () => move(1), ArrowUp: () => move(-1), ArrowRight: () => go(frame + (e.shiftKey ? 10 : 1)), ArrowLeft: () => go(frame - (e.shiftKey ? 10 : 1)), ' ': () => item && setPlaying((p) => !p),
      1: () => item?.answers[0] && answer(item.answers[0]), 2: () => item?.answers[1] && answer(item.answers[1]), u: () => item?.answer && answer('reopened') }[e.key];
    if (!act) return;
    e.preventDefault();
    e.stopPropagation();
    act();
  };
  const fix = repairOf(item);

  return (
    <section ref={box} tabIndex={-1} className="mt-3 border-t border-[var(--rule)] pt-3 outline-none" aria-label={`Review of ${review.output.name}`} onKeyDown={onKeyDown} data-testid="review-bench">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="min-w-0 flex-1 truncate text-[14px] font-semibold text-white" title={review.output.name}>{review.output.name}{review.output.exists ? '' : ' (file is gone)'}</h3>
        <button type="button" className="btn btn-sm" onClick={save} title="Answers, counts and file hashes. No names, folders or pictures."><Download size={13} /> Export</button>
        <button type="button" className="btn btn-sm" onClick={forget}><Trash2 size={13} /> Delete review</button>
        <button type="button" className="btn btn-sm" onClick={onClose}><X size={13} /> Close</button>
      </div>
      <p className="mt-1 text-[12px] text-[var(--fg-dim)]" aria-live="polite" data-testid="review-summary">{summaryOf(review.metrics)}</p>
      {review.left_out > 0 && <p className="text-[12px] text-[var(--warn)]">{review.left_out.toLocaleString()} more items did not fit on the list.</p>}

      <div className="mt-2 grid gap-3 lg:grid-cols-[minmax(230px,300px)_minmax(0,1fr)]">
        <div className="min-w-0">
          <div className="flex gap-1" role="group" aria-label="Which items">
            {[['left', 'Left alone'], ['swapped', 'Swapped']].map(([t, label]) => (
              <button key={t} type="button" className={`chip !h-8 ${tab === t ? 'on' : ''}`} aria-pressed={tab === t} onClick={() => { setTab(t); const all = itemsFor(review, t); pick(nextOpen(all, 0) || all[0]); }}>{label} <b>{itemsFor(review, t).length}</b></button>
            ))}
          </div>
          <ul ref={list} className="mt-2 max-h-[62vh] overflow-y-auto pr-1" data-testid="review-items">
            {items.map((e) => (
              <li key={e.seq} className="mc-choice">
                <button type="button" className={`w-full text-left ${e.seq === seq ? 'text-white' : 'text-[var(--fg-dim)]'}`} aria-current={e.seq === seq} onClick={() => pick(e)}
                  style={e.seq === seq ? { boxShadow: 'inset 2px 0 0 var(--accent)', paddingLeft: 8 } : { paddingLeft: 8 }}>
                  <span className="block">{titleOf(e)}</span>
                  <span className="block text-[12px]">{spanOf(e)} · {clock(e.seconds)}{e.answer ? ` · ${ANSWER_TEXT[e.answer]?.[e.kind] || e.answer}` : ''}</span>
                </button>
              </li>
            ))}
            {!items.length && <li className="py-2 text-[12.5px] text-[var(--fg-dim)]">{tab === 'left' ? 'No face was left alone that may belong to someone you chose.' : 'No face was swapped.'}</li>}
          </ul>
        </div>

        <div className="min-w-0">
          <Stage review={review} frame={frame || review.first_frame} view={view} boxes={boxes} faces={faces} track={item?.track} pictures={pictures} />
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            <button type="button" className="btn btn-sm" onClick={() => go(frame - 1)} aria-label="Previous frame"><ChevronLeft size={14} /></button>
            <button type="button" className="btn btn-sm" onClick={() => setPlaying((p) => !p)} disabled={!item} aria-pressed={playing}>{playing ? <Pause size={13} /> : <Play size={13} />} Loop</button>
            <button type="button" className="btn btn-sm" onClick={() => go(frame + 1)} aria-label="Next frame"><ChevronRight size={14} /></button>
            <span className="mx-1 font-mono text-[12px] text-[var(--fg-dim)]" data-testid="review-frame">frame {frame} / {last}</span>
            <span className="flex gap-1" role="group" aria-label="What to show">
              {VIEWS.map(([v, label]) => <button key={v} type="button" className={`chip !h-8 ${view === v ? 'on' : ''}`} aria-pressed={view === v} onClick={() => setView(v)}>{label}</button>)}
            </span>
            <label className="ml-1 flex min-h-[24px] items-center gap-1.5 text-[12px] text-[var(--fg-dim)]"><input type="checkbox" checked={boxes} onChange={(e) => setBoxes(e.target.checked)} /> Face boxes</label>
          </div>

          {item && (
            <div className="mt-2" data-testid="review-item">
              <p className="text-[13px] text-white">{titleOf(item)}, {spanOf(item)}.</p>
              <p className="text-[12.5px] text-[var(--fg-dim)]">What the render noted: {item.detail || 'nothing more'}.</p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {item.answers.map((a, i) => <button key={a} type="button" className={`btn btn-sm ${item.answer === a ? 'btn-primary' : ''}`} aria-pressed={item.answer === a} disabled={busy} onClick={() => answer(a)}>{ANSWER_TEXT[a][item.kind]} <kbd>{i + 1}</kbd></button>)}
                {item.answer && <button type="button" className="btn btn-sm" disabled={busy} onClick={() => answer('reopened')}><Undo2 size={13} /> Undo</button>}
                {fix && <button type="button" className="btn btn-sm btn-primary" disabled={busy || !!review.unrepairable} onClick={repair} data-testid="review-repair"><Wrench size={13} /> {busy ? 'Working…' : fix.verb}</button>}
              </div>
              {fix && review.unrepairable && <p className="mt-1 text-[12px] text-[var(--warn)]">Cannot be repaired: {review.unrepairable}.</p>}
              {fix?.mode === 'swap' && !review.unrepairable && <p className="mt-1 text-[12px] text-[var(--fg-dim)]">The same settings will most likely give the same result. Change the person, reference or settings in the Studio first.</p>}
            </div>
          )}
          <ul className="mt-2 text-[12px] text-[var(--fg-dim)]" aria-label="Faces in this frame" data-testid="review-faces">
            {(faces || []).map((f, i) => <li key={i}><span aria-hidden="true" style={{ color: statusTone(f.status) }}>■</span> {f.track == null ? 'Face without a track' : `Face track ${f.track}`}: {statusText(f.status)}{f.protected ? `, ${f.protected.toLocaleString()} protected pixels kept` : ''}</li>)}
            {!faces?.length && <li>{faces ? 'No face on record in this frame.' : 'The faces of this frame could not be read.'}</li>}
          </ul>
          <p className="mt-1 text-[12px] text-[var(--fg-faint)]">Whether a face was seen is on record; how sure the app was is not. Small changes under “Changes” come from video compression. Keys: ↑↓ item, ←→ frame, Space loop, 1 and 2 answer, U undo.</p>
        </div>
      </div>
    </section>
  );
}
