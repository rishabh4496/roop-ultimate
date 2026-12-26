import { Search } from 'lucide-react';
import { Button, Kbd } from '../ui';
import type { EngineLink } from './engineLink';
import { EngineStatus } from './EngineStatus';
import { NotificationCenter } from './Notices';
import { hrefOf } from './router';
import { RunControls } from './RunControls';
import { RunProgress } from './RunProgress';
import { mod } from './shellCommands';
import { showShell } from './shellStore';
import { StyleDeck } from './StyleDeck';

export function Header({ engine }: { engine: EngineLink }) {
  return (
    <header className="head">
      <a href={hrefOf('studio')} className="head-name">
        <svg width="18" height="16" viewBox="0 0 18 16" aria-hidden="true"><path d="M4 1h10L9 8z" fill="var(--engrave)" /><path d="M1.5 15V11M5.5 15V12.5M9 15V10.500M12.500 15V12.5M16.500 15V11" stroke="var(--text-2)" fill="none" /></svg>
        Roop Ultimate
      </a>
      <span className="head-clip">{engine.clip ?? 'No clip open'}</span>
      <div className="head-group gap-2"><EngineStatus {...engine} /><RunProgress processing={engine.processing} paused={engine.paused} /></div>
      <RunControls {...engine} />
      <div className="head-group">
        <Button variant="quiet" icon={Search} className="head-find" onClick={() => showShell({ palette: true })} aria-haspopup="dialog"><span>Find</span><Kbd keys={mod('K')} /></Button>
        <NotificationCenter />
        <StyleDeck />
      </div>
    </header>
  );
}
