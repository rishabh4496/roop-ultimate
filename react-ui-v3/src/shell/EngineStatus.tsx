import { Tally } from '../ui';
import type { EngineLink } from './engineLink';

/** What the engine is doing, as a light and a word. */
export function EngineStatus({ online, stalled, socket, provider, processing, paused, stopping }: Pick<EngineLink, 'online' | 'stalled' | 'socket' | 'provider' | 'processing' | 'paused' | 'stopping'>) {
  if (online === null) return <Tally state="idle">Connecting</Tally>;
  if (!online) return <Tally state="caution">{stalled ? 'Engine busy' : 'Engine offline'}</Tally>;
  if (processing) return <Tally state={paused || stopping ? 'caution' : 'program'}>{stopping ? 'Stopping' : paused ? 'Paused' : 'Rendering'}</Tally>;
  return <span data-tip={socket ? 'Live numbers by socket' : 'No socket: the numbers are polled'}><Tally state="ready">Ready{provider && <span className="count">{provider}</span>}</Tally></span>;
}
