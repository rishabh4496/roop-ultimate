import { useCallback, useEffect, useId, useRef, useState } from 'react';
import { AnimatePresence } from 'framer-motion';
import { closeAsk, useAsk, type Ask } from '@state/ask';
import { notify } from '@state/notices';
import { Button } from './Button';
import { Modal } from './Dialog';
import { ARMED_FOR, refusal } from './twoStep';

// The question before anything that cannot be undone. The first press, on the screen, opens it and arms the action on what it is about;
// the second, here, runs it once, only while that is still true. The dialog closes when the engine has answered. While it works it can
// be put away too, so it never stands between the user and Stop; a failure is then a notice.
function Question({ ask }: { ask: Ask }) {
  const id = useId();
  const cancel = useRef<HTMLButtonElement>(null);
  const shown = useRef(true);
  const [armed] = useState(() => ({ digest: ask.digest(), at: Date.now() }));
  const [working, setWorking] = useState(false);
  const [note, setNote] = useState('');
  const close = useCallback(() => { if (shown.current) { shown.current = false; closeAsk(); } }, []);

  useEffect(() => { shown.current = true; cancel.current?.focus(); return () => { shown.current = false; }; }, []);
  // Leaving the page is an answer: no.
  useEffect(() => { window.addEventListener('hashchange', close); return () => window.removeEventListener('hashchange', close); }, [close]);
  useEffect(() => {
    if (working || note) return;
    const wait = (ask.ttl ?? ARMED_FOR) + 1;
    if (wait > 2 ** 31 - 1) return;
    const timer = setTimeout(close, wait);
    return () => clearTimeout(timer);
  }, [ask, working, note, close]);

  const go = async () => {
    const why = refusal(ask, armed, Date.now());
    if (why) { setNote(why); return; }
    setWorking(true);
    try {
      await ask.run();
      close();
    } catch (e) {
      const said = e instanceof Error ? e.message : String(e);
      if (shown.current) { setNote(said); setWorking(false); } else notify(`${ask.title} ${said}`, 'error');
    }
  };
  return (
    <Modal className="dialog" role="alertdialog" onClose={close} labelledBy={`${id}t`} describedBy={`${id}f`}>
      <div className="floating-bar"><h2 id={`${id}t`}>{ask.title}</h2></div>
      <div className="floating-body" data-testid="two-step" data-state={note ? 'refused' : working ? 'working' : 'armed'}>
        <ul id={`${id}f`} className="facts">{ask.facts.filter(Boolean).map((f) => <li key={f}>{f}</li>)}</ul>
        <p role="status" className={note ? 'wrong mt-3' : 'm-0'}>{note}</p>
      </div>
      <div className="floating-foot">
        <Button ref={cancel} onClick={close} data-testid="two-step-cancel">{working ? 'Hide' : note ? 'Close' : 'Cancel'}</Button>
        {!note && <Button variant={ask.safe ? 'key' : 'danger'} size="md" busy={working} onClick={() => { void go(); }} data-testid="two-step-go">{ask.verb}</Button>}
      </div>
    </Modal>
  );
}

/** Mounted once by the shell. Ask with askFirst() or confirmFirst() from @state/ask. */
export function TwoStepDialog() {
  const ask = useAsk((s) => s.ask);
  return <AnimatePresence>{ask && <Question key={ask.title} ask={ask} />}</AnimatePresence>;
}
