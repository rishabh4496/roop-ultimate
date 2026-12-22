import React, { useEffect, useRef, useState } from 'react';
import { create } from 'zustand';
import { AlertTriangle, Loader2 } from 'lucide-react';
import { ARMED, SUBMITTING, ACK, ERROR, useTwoStep } from '../engine/twoStep';
import { notify } from './controls';

// The question before anything that cannot be undone. Opening it arms the action on what it is about (`digest`); the red button
// runs it only while that is still true, once, and the dialog closes only when the engine has answered. Escape, a click outside,
// Cancel, leaving the screen or a minute without an answer put it away with nothing done. While the engine works the dialog can be
// put away too, so it never stands between the user and Stop; a failure is then a notification.
const TTL = 60_000;
const useAsk = create(() => ({ ask: null }));

/**
 * ask = { title, facts: [text], verb, safe?: true when nothing is destroyed, digest: () => string, blocked?: () => string | null, run: async () => void (throws on failure) }.
 * `digest` and `blocked` are read again when the button is pressed, so they must read the current state.
 */
export function askFirst(ask) {
  if (!useAsk.getState().ask) useAsk.setState({ ask: { ...ask, opener: document.activeElement } });
}

function Question({ ask, onClose }) {
  const step = useTwoStep(Date.now, TTL);
  const [note, setNote] = useState('');
  const box = useRef(null);
  const cancel = useRef(null);
  const sent = useRef(false);
  const { state, arm } = step;
  const working = state === SUBMITTING;
  const wasArmed = useRef(false);

  useEffect(() => { arm(ask.digest()); cancel.current?.focus(); }, [arm, ask]);
  useEffect(() => () => { (ask.opener?.isConnected && ask.opener !== document.body ? ask.opener : document.getElementById('main'))?.focus?.(); }, [ask]);
  useEffect(() => {
    if (state === ARMED) wasArmed.current = true;
    else if (state === ACK || (state === 'IDLE' && wasArmed.current)) onClose();
  }, [state, onClose]);
  useEffect(() => {
    window.addEventListener('hashchange', onClose);
    return () => window.removeEventListener('hashchange', onClose);
  }, [onClose]);
  // Runs only once the press was accepted: in time, and about the same thing.
  const { ack, fail } = step;
  const open = useRef(true);
  useEffect(() => { open.current = true; return () => { open.current = false; }; }, []);
  useEffect(() => {
    if (!working || sent.current) return;
    sent.current = true;
    ask.run().then(ack, (e) => {
      const why = e?.message || String(e);
      if (open.current) fail(why); else notify(`${ask.title} ${why}`, 'error');
    });
  }, [working, ask, ack, fail]);

  const go = () => {
    if (state !== ARMED) return;
    const why = ask.blocked?.();
    if (why) { setNote(`${why} Nothing was done.`); return; }
    const digest = ask.digest();
    if (digest !== step.digest) { setNote('This changed while the question was open, so nothing was done. Close it and look again.'); return; }
    step.confirm(digest);
  };
  const onKeyDown = (e) => {
    e.stopPropagation();
    if (e.key === 'Escape') { e.preventDefault(); onClose(); return; }
    if (e.key !== 'Tab') return;
    const f = [...box.current.querySelectorAll('button:not(:disabled)')];
    if (!f.length) { e.preventDefault(); return; }
    const to = e.shiftKey ? f[0] : f[f.length - 1];
    if (document.activeElement === to) { e.preventDefault(); (e.shiftKey ? f[f.length - 1] : f[0]).focus(); }
  };
  return (
    <div className="sh-scrim ts-scrim" onMouseDown={(e) => { if (e.target === e.currentTarget) onClose(); }}>
      <div ref={box} className="panel ts-box" role="alertdialog" aria-modal="true" aria-labelledby="ts-title" aria-describedby="ts-facts" data-state={state}
        data-testid="two-step" onKeyDown={onKeyDown}>
        <h2 id="ts-title" className="ts-title"><AlertTriangle size={16} aria-hidden="true" /> {ask.title}</h2>
        <ul id="ts-facts" className="ts-facts">{ask.facts.filter(Boolean).map((f) => <li key={f}>{f}</li>)}</ul>
        <p className="ts-note" role="status">{state === ERROR ? step.error : note || (working ? 'Waiting for the engine…' : '')}</p>
        <div className="ts-actions">
          <button ref={cancel} type="button" className="btn" onClick={onClose} data-testid="two-step-cancel">{working ? 'Hide' : state === ERROR || note ? 'Close' : 'Cancel'}</button>
          {state !== ERROR && (
            <button type="button" className={`btn ${ask.safe ? 'btn-primary' : 'btn-danger'}`} disabled={working || !!note} onClick={go} data-testid="two-step-go">
              {working && <Loader2 size={14} className="animate-spin" />} {ask.verb}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

const close = () => useAsk.setState({ ask: null });

/** Mount once (App). */
export default function TwoStepDialog() {
  const ask = useAsk((s) => s.ask);
  return ask ? <Question ask={ask} onClose={close} /> : null;
}
