import { useState } from 'react';
import { Button, CheckBox } from '../ui';

export interface ConsentGateProps {
  /** What is being authorized: "Swap faces from this camera". */
  title: string;
  /** Exactly which camera, people and sources, one per line. */
  facts: string[];
  /** The button: "Start the camera". */
  verb: string;
  busy?: boolean;
  error?: string | null;
  /** Only ever called by the press, after the statement was ticked. */
  onAuthorize: () => void;
  onCancel?: () => void;
}

/** The question before a live camera swaps anyone: what is authorized, a statement to tick, and one explicit press. Key it by its facts, so a changed scope asks again. */
export function ConsentGate({ title, facts, verb, busy, error, onAuthorize, onCancel }: ConsentGateProps) {
  const [ticked, setTicked] = useState(false);
  return (
    <section className="grid max-w-160 gap-3 p-4" aria-labelledby="consent-title" data-testid="consent-gate">
      <h2 id="consent-title" className="m-0 text-lead">{title}</h2>
      <ul className="facts">{facts.map((f) => <li key={f}>{f}</li>)}</ul>
      <CheckBox checked={ticked} onChange={setTicked} label="I have the right to use these materials and the informed consent of everyone whose likeness is involved, the people in front of the camera included. I will label the output as synthetic where that is required." />
      <p className="m-0 text-label text-text-3">This is your own statement. The app cannot check it.</p>
      <p role="alert" className="wrong empty:hidden">{error}</p>
      <div className="flex gap-2">
        <Button variant="key" busy={busy} disabled={!ticked} why="Tick the statement first" onClick={onAuthorize} data-testid="consent-authorize">{verb}</Button>
        {onCancel && <Button size="lg" onClick={onCancel}>Cancel</Button>}
      </div>
    </section>
  );
}
