// Answers the app's own questions in these checks, the way ui/TwoStep.jsx does when its button is pressed.
import { closeAsk, useAsk } from '../src/engine/ask.js';

/** `yes` is asked with the question's whole text and says whether to press the button. */
export const answerWith = (yes) => useAsk.subscribe(({ ask }) => {
  if (ask) queueMicrotask(async () => { if (yes([ask.title, ...ask.facts].join('\n'))) await ask.run(); closeAsk(); });
});
