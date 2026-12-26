import { motion } from 'framer-motion';
import { SquareTerminal } from 'lucide-react';
import { Button } from '../ui';
import { MachineFigures } from './MachineFigures';
import { PAGES, pageKey } from './pages';
import { hrefOf, PAGE_IDS, type PageId } from './router';
import { mod } from './shellCommands';
import { toggleTerminal, useShell } from './shellStore';

/** The ten pages. `queued` is the number on Batch. */
export function PageBar({ current, queued, processing }: { current: PageId; queued: number; processing: boolean }) {
  const terminal = useShell((s) => s.terminal);
  return (
    <footer className="barrel-bar">
      <div className="bar-side"><MachineFigures processing={processing} /></div>
      <nav aria-label="Pages">
        <ul className="pages">
          {PAGE_IDS.map((id, i) => {
            const { label, icon: Icon } = PAGES[id];
            return (
              <li key={id}>
                <a href={hrefOf(id)} aria-current={id === current ? 'page' : undefined} aria-keyshortcuts={pageKey(i).replace(' ', '+')} data-tip={`${label} (${pageKey(i)})`}>
                  {id === current && <motion.span layoutId="witness" className="witness" transition={{ duration: 0.28, ease: [0.2, 0.8, 0.2, 1] }} aria-hidden="true" />}
                  <Icon aria-hidden="true" /><span>{label}</span>
                  {id === 'batch' && queued > 0 && <span className="count">{queued}<span className="sr-only"> waiting</span></span>}
                </a>
              </li>
            );
          })}
        </ul>
      </nav>
      <div className="bar-side"><Button variant="quiet" icon={SquareTerminal} onClick={toggleTerminal} aria-expanded={terminal} tip={`Show or hide the terminal (${mod('`')})`}><span>Terminal</span></Button></div>
    </footer>
  );
}
