import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react';
import { getJSON, postJSON } from '@engine/api';
import { Button, CheckBox } from '../ui';
import { useAutoRetry } from './retry';
import { termsFrom, type Terms } from './terms';

const reason = (e: unknown) => (e instanceof Error ? e.message : String(e));
const load = (): Promise<Terms> => getJSON('/api/terms', { timeout: 8000 }).then(termsFrom, (e: unknown): Terms => ({ state: 'failed', why: reason(e) }));
/** Records that this version was accepted. Null when the engine confirmed it, else why not. */
const record = (version: string): Promise<string | null> => postJSON('/api/terms/acknowledge', { version, accept: true })
  .then((answer: { acknowledged?: unknown } | null) => (answer?.acknowledged === true ? null : 'The engine did not confirm it. Try again.'), reason);

function Asking({ terms, onAnswer }: { terms: Extract<Terms, { state: 'asking' }>; onAnswer: (next: Terms) => void }) {
  const [ticked, setTicked] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const accept = async () => {
    setBusy(true);
    setError('');
    const why = await record(terms.version);
    if (!why) { onAnswer({ state: 'accepted' }); return; }
    setError(why);
    // 409: the text changed since it was shown. The new text must be read, and the box ticked again.
    const now = await load();
    setBusy(false);
    if (now.state === 'accepted' || (now.state === 'asking' && now.version !== terms.version)) onAnswer(now);
  };
  return (
    <>
      <h1 id="terms-title" tabIndex={-1} ref={(el) => el?.focus()} className="outline-none">Before you start: intended use</h1>
      <p>The engine does not render until these terms, from NOTICE.md, are accepted on this computer.</p>
      {/* oxlint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- a scrolling region must be reachable by keyboard */}
      <div className="gate-text" tabIndex={0} role="region" aria-label="The terms" data-testid="terms-text">{terms.text}</div>
      <CheckBox checked={ticked} onChange={setTicked} label="I have the right to use the material I process here and the informed consent of the people whose likenesses are involved, and I will label output as synthetic where that is required." />
      <div className="gate-actions">
        <p role="alert" className="wrong flex-1">{error}</p>
        <Button variant="key" busy={busy} disabled={!ticked} why="Tick the statement first" onClick={() => { void accept(); }} data-testid="terms-accept">Accept the terms</Button>
      </div>
    </>
  );
}

function Failed({ why, retry }: { why: string; retry: () => Promise<unknown> }) {
  const { seconds, checking, retryNow } = useAutoRetry(retry);
  return (
    <>
      <h1 id="terms-title">The intended-use terms could not be read</h1>
      <p>Nothing opens until the engine says whether they were accepted on this computer. If the app was just started, the engine may still be loading.</p>
      <div className="gate-actions">
        <p role="alert" className="wrong flex-1">{why}</p>
        <span className="count">{checking ? 'Asking now' : `Again in ${seconds} s`}</span>
        <Button busy={checking} onClick={retryNow} data-testid="terms-retry">Try now</Button>
      </div>
    </>
  );
}

/** Keeps the whole app inert until the engine says the terms are accepted. A failed request is a failure, never an acceptance. */
export function TermsGate({ children }: { children: ReactNode }) {
  const [terms, setTerms] = useState<Terms>({ state: 'checking' });
  const read = useCallback(() => load().then(setTerms), []);
  useEffect(() => { void read(); }, [read]);
  const shut = terms.state !== 'accepted';
  const wasShut = useRef(shut);
  useEffect(() => {
    if (wasShut.current && !shut) document.getElementById('main')?.focus({ preventScroll: true });
    wasShut.current = shut;
  }, [shut]);
  return (
    <>
      <div className="contents" inert={shut}>{children}</div>
      {shut && (
        <div className="gate" role="dialog" aria-modal="true" aria-labelledby="terms-title" data-gate={terms.state} data-waiting={terms.state === 'checking' ? '' : undefined} data-testid="terms-gate">
          <div className="gate-sheet">
            {terms.state === 'checking' && <p id="terms-title" role="status">Asking the engine about the intended-use terms</p>}
            {terms.state === 'failed' && <Failed why={terms.why} retry={read} />}
            {terms.state === 'asking' && <Asking key={terms.version} terms={terms} onAnswer={setTerms} />}
          </div>
        </div>
      )}
    </>
  );
}
