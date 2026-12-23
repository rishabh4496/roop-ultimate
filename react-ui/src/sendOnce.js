// A command that must not run twice: starting a render, adding to the queue.
//
// The body goes out with a `command_id`. When no answer came back (dropped connection, timeout, a proxy error) nobody
// knows whether the engine acted, so the next identical command repeats the SAME request, id included, and the engine
// answers from its ledger (app/command_ledger.py) instead of running it again.
import { newRequestId } from './components/faceswap/processingSelection.js';

const unanswered = new Map();
// Fresh on every rebuild of the same command.
const REBUILT = ['request_id', 'group'];
const contentOf = (body) => JSON.stringify(body, (key, value) => (REBUILT.includes(key) ? undefined : value));

/** `send(body)` makes the request and rejects with an ApiError. */
export async function sendOnce(path, body, send) {
  const content = contentOf(body);
  const held = unanswered.get(path);
  const command = held?.content === content ? held : { content, body: { ...body, command_id: newRequestId() } };
  unanswered.set(path, command);
  const settle = () => { if (unanswered.get(path) === command) unanswered.delete(path); };
  try {
    const answer = await send(command.body);
    settle();
    return answer;
  } catch (e) {
    if (e?.kind === 'http' && e.status < 500 && !e.body?.command_pending) settle();
    throw e;
  }
}
