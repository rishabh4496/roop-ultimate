import { Unplug } from 'lucide-react';
import { Button } from '../ui';
import { useAutoRetry } from './retry';

/** Under the header while the engine does not answer: why, when it is asked again, and a way to ask now. Mount it only while offline. */
export function OfflineBanner({ stalled, reconnect }: { stalled: boolean; reconnect: () => Promise<unknown> }) {
  const { seconds, checking, tries, retryNow } = useAutoRetry(reconnect);
  return (
    <div className="offline">
      <Unplug aria-hidden="true" />
      <p role="alert">{stalled
        ? 'The engine is busy. Most likely it prepares a model for its first use, which can take several minutes. Leave it running: your setup is kept.'
        : 'The engine does not answer. Your setup is kept. Renders and previews wait until it is back.'}</p>
      <span className="count">{checking ? 'Asking now' : `Again in ${seconds} s${tries ? `, try ${tries + 1}` : ''}`}</span>
      <Button size="sm" busy={checking} onClick={retryNow}>Try now</Button>
    </div>
  );
}
