import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { motion, MotionConfig } from 'framer-motion';
import { useStore } from 'zustand';
import { motionStore } from '@motion3d/motionGovernor';
import { termLog } from '@state/termFeed';
import DropOverlay from './shell/DropOverlay';
import { useEngineLink } from './shell/engineLink';
import { Header } from './shell/Header';
import { LiveNotices } from './shell/Notices';
import { OfflineBanner } from './shell/OfflineBanner';
import { PageBar } from './shell/PageBar';
import { PAGES } from './shell/pages';
import { travel, useRoute, type PageId } from './shell/router';
import { ScreenBoundary } from './shell/ScreenBoundary';
import { useShellCommands } from './shell/shellCommands';
import { useShell } from './shell/shellStore';
import { ShortcutsOverlay } from './shell/ShortcutsOverlay';
import { TermsGate } from './shell/TermsGate';
import { Skeleton } from './ui';
import { TooltipLayer } from './ui/Tooltip';
import { TwoStepDialog } from './ui/TwoStepDialog';

const CommandPalette = lazy(() => import('./shell/CommandPalette'));
const TerminalDock = lazy(() => import('./telemetry/TerminalDock'));

/** The open page. It fades in from the side it lies on along the page bar, and takes the keyboard with it. */
function PageHost({ page }: { page: PageId }) {
  const main = useRef<HTMLElement>(null);
  const [{ shown, side }, setMove] = useState({ shown: page, side: 0 });
  if (shown !== page) setMove({ shown: page, side: travel(shown, page) });
  const first = useRef(true);
  useEffect(() => {
    termLog(`page ${page}`, 'info', 'nav');
    if (first.current) first.current = false; else main.current?.focus({ preventScroll: true });
  }, [page]);
  const { label, View } = PAGES[page];
  return (
    <main ref={main} id="main" tabIndex={-1} aria-label={label} className="page-host">
      <motion.div key={page} className="page" initial={side ? { opacity: 0, x: side * 8 } : false} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.18, ease: [0.2, 0.8, 0.2, 1] }}>
        <ScreenBoundary page={page}><Suspense fallback={<div className="p-4"><Skeleton lines={6} label={`Loading ${label}`} /></div>}><View /></Suspense></ScreenBoundary>
      </motion.div>
    </main>
  );
}

export default function App() {
  const engine = useEngineLink();
  const { id } = useRoute();
  const still = useStore(motionStore, (s) => s.reduced || s.tier === 'lite');
  const asked = useShell((s) => s.palette);
  const terminal = useShell((s) => s.terminal);
  const [everAsked, setEverAsked] = useState(false);
  const [everTerminal, setEverTerminal] = useState(false);
  if (asked && !everAsked) setEverAsked(true);
  if (terminal && !everTerminal) setEverTerminal(true);
  useShellCommands();
  return (
    <MotionConfig reducedMotion={still ? 'always' : 'user'}>
      <TermsGate>
        <a href="#main" className="skip push" data-variant="key" onClick={(e) => { e.preventDefault(); document.getElementById('main')?.focus(); }}>Skip to the page</a>
        <div className="frame-shell">
          <Header engine={engine} />
          <div>{engine.online === false && <OfflineBanner stalled={engine.stalled} reconnect={engine.reconnect} />}</div>
          <PageHost page={id} />
          {everTerminal && <Suspense><TerminalDock open={terminal} onClose={() => useShell.getState().terminal && useShell.setState({ terminal: false })} /></Suspense>}
          <PageBar current={id} queued={engine.queued} processing={engine.processing} />
        </div>
        <DropOverlay />
        {everAsked && <Suspense><CommandPalette /></Suspense>}
        <ShortcutsOverlay />
        <TwoStepDialog />
        <LiveNotices />
      </TermsGate>
      <TooltipLayer />
    </MotionConfig>
  );
}
