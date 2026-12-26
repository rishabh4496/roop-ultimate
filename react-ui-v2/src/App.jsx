import React, { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion, MotionConfig } from 'framer-motion';
import { Clapperboard, Layers, Library as LibraryIcon, Boxes, FolderOpen, Settings2, TerminalSquare, Zap, WifiOff, RefreshCw, ScanFace, SlidersHorizontal, History as HistoryIcon, Video, Search, PanelLeftOpen, Loader2 } from 'lucide-react';
import { setFailureToast } from '@engine/failureLog';
import { useStudio } from './engine/studio';
import { useRun, useRunSync } from './engine/run';
import Studio from './studio/Studio';
import { RunControls } from './studio/RunDeck';
import HorizonCanvas from './fx/HorizonCanvas';
import TerminalDock from './fx/TerminalDock';
import BootSequence from './fx/BootSequence';
import FxPanel from './fx/FxPanel';
import StyleDeck from './ui/StyleDeck';
import { Dock, SplitText } from './fx/effects';
import { useFxStore } from './fx/fxStore';
import { useMotionGovernor } from './fx/motionGovernor';
import { variantsFor } from './fx/transitions';
import { termLog } from './fx/termFeed';
import { Toasts, notify } from './ui/controls';
import TermsGate, { useTerms } from './ui/TermsGate';
import TwoStepDialog from './ui/TwoStep';
import CommandPalette from './ui/CommandPalette';
import ScreenBoundary from './shell/ScreenBoundary';
import StatusBar from './shell/StatusBar';
import NotificationCenter from './shell/NotificationCenter';
import ShortcutsOverlay from './shell/ShortcutsOverlay';
import DropOverlay from './shell/DropOverlay';
import OfflineBanner, { useAutoRetry } from './shell/OfflineBanner';
import NavRail from './shell/NavRail';
import Breadcrumb from './shell/Breadcrumb';
import RunLifecycle from './shell/RunLifecycle';
import { useShellPrefs, useLite, navOf } from './shell/prefs';
import { useStyle } from './ui/workstations';
import { useMedia } from './ui/Split';
import { useApplyPrefs } from './shell/applyPrefs';
import { useStatusPolls, useShellStatus } from './shell/status';
import { emitShell } from './shell/events';
import { HINTS } from './shell/shortcuts';

// React UI 2.0 - the shell. Hash routes, the boot sequence, the top bar (route trail, engine state,
// the render's Pause/Stop, palette, notifications, effects), the dock or side rail, the status
// bar, the terminal and the transitions. Preferences that change how it looks live in shell/prefs.

// Every screen but the Studio loads on first visit, which keeps the start-up chunk small.
const Batch = lazy(() => import('./screens/Batch'));
const Library = lazy(() => import('./screens/Library'));
const Models = lazy(() => import('./screens/Models'));
const Outputs = lazy(() => import('./screens/Outputs'));
const Settings = lazy(() => import('./screens/Settings'));
const Editor = lazy(() => import('./screens/Editor'));
const History = lazy(() => import('./screens/History'));
const FaceManager = lazy(() => import('./screens/FaceManager'));
const Live = lazy(() => import('./screens/Live'));

const SCREENS = [
  { id: 'studio', label: 'Studio', icon: Clapperboard, kbd: 'Alt 1', render: (p) => <Studio {...p} /> },
  { id: 'batch', label: 'Batch', icon: Layers, kbd: 'Alt 2', render: () => <Batch /> },
  { id: 'library', label: 'Library', icon: LibraryIcon, kbd: 'Alt 3', render: () => <Library /> },
  { id: 'faces', label: 'Face Manager', icon: ScanFace, kbd: 'Alt 4', render: (p) => <FaceManager {...p} /> },
  { id: 'models', label: 'Models', icon: Boxes, kbd: 'Alt 5', render: (p) => <Models initialTab={p.initialTab} /> },
  { id: 'editor', label: 'Editor', icon: SlidersHorizontal, kbd: 'Alt 6', render: (p) => <Editor {...p} /> },
  { id: 'outputs', label: 'Outputs', icon: FolderOpen, kbd: 'Alt 7', render: () => <Outputs /> },
  { id: 'history', label: 'History', icon: HistoryIcon, kbd: 'Alt 8', render: () => <History /> },
  { id: 'settings', label: 'Settings', icon: Settings2, kbd: 'Alt 9', render: () => <Settings /> },
  { id: 'live', label: 'Live', icon: Video, kbd: 'Alt 0', render: () => <Live /> },
];
const ids = SCREENS.map((s) => s.id);
const hashParts = (raw = window.location.hash) => {
  const [pathPart = '', query = ''] = String(raw || '').replace(/^#\/?/, '').split('?');
  return { id: pathPart.split('/')[0], query };
};
const legacyHashTarget = (raw) => {
  const { id, query } = hashParts(raw);
  if (id !== 'model-center') return null;
  const params = new URLSearchParams(query);
  if (!params.get('tab')) params.set('tab', 'readiness');
  return `#/models?${params.toString()}`;
};
const fromHash = (raw = window.location.hash) => {
  const { id } = hashParts(raw);
  if (id === 'model-center') return 'models';
  return ids.includes(id) ? id : 'studio';
};
const modelsTabFromHash = (raw) => {
  const { id, query } = hashParts(raw);
  if (id === 'model-center') return new URLSearchParams(query).get('tab') || 'readiness';
  if (id === 'models') return new URLSearchParams(query).get('tab') || undefined;
  return undefined;
};

function EngineChip() {
  const online = useRun((r) => r.online);
  const socket = useRun((r) => r.socket);
  const meta = useStudio((s) => s.meta);
  if (!online) return <span className="badge badge-danger"><WifiOff size={12} /> engine unreachable</span>;
  return (
    // `.chip` is unlayered CSS, so it beat Tailwind's layered `hidden`: the chip showed on a phone and
    // covered the screen title. The important variant wins over it.
    <span className="chip max-md:!hidden" title={socket ? 'Live telemetry socket connected' : 'Polling (socket not connected)'}>
      <span className={socket ? 'live-dot' : 'h-[7px] w-[7px] rounded-full bg-[var(--warn)]'} />
      <Zap size={12} /> {meta?.active_provider || '…'}{meta?.tensorrt_active ? ' · trt' : ''}
    </span>
  );
}

export default function App() {
  const [screen, setScreen] = useState(fromHash);
  const [hash, setHash] = useState(() => window.location.hash);
  const [error, setError] = useState(null);
  const booted = useStudio((s) => s.booted);
  const meta = useStudio((s) => s.meta);
  const settings = useStudio((s) => s.settings);
  const processing = useRun((r) => r.progress.processing);
  const progress = useRun((r) => r.progress);
  const transition = useFxStore((s) => s.transition);
  const palette = useFxStore((s) => s.palette);
  const grain = useFxStore((s) => s.grain);
  const sunray = useFxStore((s) => s.sunray);
  const terminal = useFxStore((s) => s.terminal);
  const toggleFx = useFxStore((s) => s.toggleFx);
  const style = useStyle();
  const { nav, collapsed: railCollapsed } = navOf(useShellPrefs(), style, useMedia('(min-width: 1280px)'));
  const statusbar = useShellPrefs((s) => s.statusbar);
  const setPref = useShellPrefs((s) => s.setPref);
  const queuePending = useShellStatus((s) => s.queue.pending);
  const mainRef = useRef(null);

  const lite = useLite(!!processing);
  useApplyPrefs(lite);
  const motionMode = useMotionGovernor(lite);

  const termsState = useTerms(booted);
  const gated = !!termsState.terms && !termsState.terms.acknowledged;

  useRunSync();
  useStatusPolls({ enabled: booted && !gated, processing: !!processing, telemetry: statusbar });
  useEffect(() => setFailureToast((msg, type) => notify(msg, type === 'warning' ? 'warn' : type)), []);
  useEffect(() => { document.documentElement.dataset.palette = palette; }, [palette]);
  useEffect(() => { document.documentElement.classList.toggle('no-sunray', !sunray || lite); }, [sunray, lite]);

  const boot = useCallback(async () => {
    setError(null);
    try { await useStudio.getState().boot(); } catch (e) { setError(e.message || String(e)); }
  }, []);
  useEffect(() => { boot(); }, [boot]);
  // Another tab may have saved settings while this one was away.
  useEffect(() => {
    const sync = () => { useStudio.getState().syncSettings().catch(() => {}); };
    window.addEventListener('focus', sync);
    return () => window.removeEventListener('focus', sync);
  }, []);
  // The first boot failed: keep trying, with a countdown, until the engine answers.
  const bootAttempt = useCallback(async () => {
    try { await useStudio.getState().boot(); setError(null); return true; } catch (e) { setError(e.message || String(e)); return false; }
  }, []);
  const retry = useAutoRetry(!!error && !booted, bootAttempt);

  /** go('settings', 'q=key') -> #/settings?q=key */
  const go = useCallback((id, query) => {
    if (id === 'model-center') {
      const params = new URLSearchParams(query || '');
      if (!params.get('tab')) params.set('tab', 'readiness');
      id = 'models';
      query = params.toString();
    }
    if (!ids.includes(id)) return;
    const next = `#/${id}${query ? `?${query}` : ''}`;
    if (window.location.hash !== next) window.location.hash = next;
    setScreen(id);
    setHash(next);
  }, []);
  useEffect(() => {
    const redirected = legacyHashTarget(window.location.hash);
    if (redirected) {
      window.history.replaceState(null, '', redirected);
      setScreen('models');
      setHash(redirected);
    } else if (!window.location.hash) {
      window.history.replaceState(null, '', `#/${screen}`);
    }
    const onHash = () => {
      const next = legacyHashTarget(window.location.hash);
      if (next) {
        window.history.replaceState(null, '', next);
        setScreen('models');
        setHash(next);
        return;
      }
      setScreen(fromHash());
      setHash(window.location.hash);
    };
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { termLog(`goto ${screen}`, 'info', 'nav'); }, [screen]);
  useEffect(() => {
    const onKey = (e) => {
      if (!e.altKey || e.ctrlKey || e.metaKey) return;
      // Alt 1-9 are the first nine screens, Alt 0 the tenth, Alt M jumps to Models (Readiness).
      const i = e.key === '0' ? 9 : Number(e.key) - 1;
      if (/^[0-9]$/.test(e.key) && i >= 0 && i < SCREENS.length) { e.preventDefault(); go(SCREENS[i].id); }
      else if (e.code === 'KeyM' && !e.shiftKey) { e.preventDefault(); go('models', 'tab=readiness'); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [go]);

  const toggleTerminal = useCallback(() => { if (!useFxStore.getState().terminal) toggleFx('terminal'); toggleFx('terminalOpen'); }, [toggleFx]);

  const current = SCREENS.find((s) => s.id === screen) || SCREENS[0];
  const Title = ['studio', 'batch'].includes(current.id) ? 'h1' : 'div';
  const navItems = [
    ...SCREENS.map((s) => ({ id: s.id, label: s.label, icon: s.icon, kbd: s.kbd, badge: s.id === 'batch' ? queuePending : 0 })),
    { sep: true, key: 'sep' },
    { id: 'terminal', label: 'Terminal', icon: TerminalSquare, kbd: 'Ctrl `' },
  ];
  const onNav = (id) => {
    if (id === 'terminal') { toggleTerminal(); return; }
    go(id);
  };

  // The fixed bottom layers (status bar, then the terminal, then the dock) must never cover content.
  const reserve = `var(--sh-status-h, 0px) + ${terminal && !gated ? 'var(--term-reserve, 33px)' : '0px'}`;
  const bottomPad = `calc(${reserve} + ${nav === 'dock' ? '86px' : '12px'})`;

  return (
    <MotionConfig reducedMotion={lite || motionMode === 'instant' ? 'always' : 'user'}>
      <button type="button" className="sr-only focus:not-sr-only focus:fixed focus:left-3 focus:top-3 focus:z-[60] focus:rounded-lg focus:border focus:border-[var(--rule-strong)] focus:bg-[var(--ink-2)] focus:px-3 focus:py-2 focus:text-[13px]" onClick={() => mainRef.current?.focus()}>Skip to content</button>
      <HorizonCanvas busy={!!processing} lite={lite || !style.ambient} />
      {grain && !lite && <div className="v2-grain" aria-hidden="true" />}
      <BootSequence meta={meta} settings={settings} error={error} />

      <TermsGate {...termsState} />
      <RunLifecycle />
      <div className="relative z-10 flex h-full flex-col" inert={gated || undefined} aria-hidden={gated || undefined}>
        <header className="topbar">
          {nav === 'hidden' && (
            <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Show navigation" title="Show navigation" onClick={() => setPref({ nav: 'style' })} data-testid="show-nav"><PanelLeftOpen size={16} /></button>
          )}
          {/* On a phone, Pause and Stop need the room of the logo; the navigation still leads to the Studio. */}
          <a href="#/studio" className={`flex items-center gap-2.5 ${processing ? 'max-sm:hidden' : ''}`} aria-label="Roop Ultimate 2.0, Studio">
            <span className="brand-mark"><Zap size={15} /></span>
            <span className="hidden leading-tight sm:block">
              <span className="block text-[13.5px] font-semibold tracking-tight"><span className="sunray">Roop Ultimate</span> <span className="font-mono text-[11px] text-[var(--accent-2)]">2.0</span></span>
              <span className="block font-mono text-[10px] text-[var(--fg-faint)]">{meta?.git_version || 'engine'}{meta?.installed_commit?.short ? ` · ${String(meta.installed_commit.short).slice(0, 7)}` : ''}</span>
            </span>
          </a>
          <span className="mx-1 hidden h-6 w-px bg-white/10 md:block" aria-hidden="true" />
          <div className="min-w-0">
            <Breadcrumb screen={screen} label={current.label} hash={hash} go={go} />
            {/* Every other screen has its own h1. */}
            <Title className="truncate text-[15px] font-semibold leading-tight"><SplitText key={screen} text={current.label} /></Title>
          </div>
          <div className="ml-auto flex items-center gap-2">
            <EngineChip />
            <StyleDeck />
            <RunControls compact />
            <button type="button" className="btn btn-sm sh-palette-btn" onClick={() => emitShell('palette')} aria-label="Open the command palette" title={`Command palette (${HINTS.palette()})`} data-testid="open-palette">
              <Search size={14} /> <span className="max-lg:hidden">Search</span> <kbd className="sh-kbd max-lg:!hidden">{HINTS.palette()}</kbd>
            </button>
            <NotificationCenter />
            <FxPanel />
          </div>
        </header>

        {booted && <OfflineBanner />}

        <div className="flex min-h-0 flex-1">
          {nav === 'rail' && !gated && (
            <NavRail items={navItems} active={screen} onSelect={onNav} collapsed={railCollapsed} onToggle={() => setPref({ railCollapsed: !railCollapsed })} />
          )}
          <main id="main" ref={mainRef} tabIndex={0} aria-label={current.label} className="relative min-h-0 min-w-0 flex-1 overflow-y-auto overflow-x-hidden px-3 pt-3" style={{ paddingBottom: bottomPad }}>
            {error && !booted ? (
              <div className="mx-auto mt-16 max-w-lg panel p-6 text-center" role="alert">
                <WifiOff size={28} className="mx-auto text-[var(--danger)]" />
                <div className="mt-2 text-lg font-semibold">Can't reach the engine</div>
                <div className="mt-1 text-[13px] text-[var(--fg-dim)] selectable">{error}</div>
                <div className="mt-2 text-[12px] text-[var(--fg-faint)] tnum" data-testid="boot-retry-eta">{retry.checking ? 'Checking…' : `Retrying in ${retry.secs}s`}</div>
                <button type="button" className="btn btn-primary mt-4" onClick={retry.retryNow} disabled={retry.checking}>
                  {retry.checking ? <Loader2 size={15} className="animate-spin" /> : <RefreshCw size={15} />} Retry now
                </button>
              </div>
            ) : !booted ? (
              <div className="grid h-[60vh] place-items-center"><div className="bar indeterminate w-64"><i /></div></div>
            ) : (
              // Every screen shares this one scroller: without the reset a screen opened at the offset the
              // previous one was scrolled to (History scrolled down -> Models opened with its heading hidden).
              // It runs once the old screen has left and before the new one mounts, so a screen that
              // scrolls itself (Settings ?q=, History #run) still wins.
              <AnimatePresence mode="wait" onExitComplete={() => { if (mainRef.current) mainRef.current.scrollTop = 0; }}>
                <motion.div key={screen} variants={variantsFor(lite ? 'none' : transition)} initial="initial" animate="animate" exit="exit"
                  data-transition={lite || motionMode !== 'signature' ? 'none' : transition} className={screen === 'studio' ? 'lg:h-full lg:min-h-[640px]' : ''}>
                  <ScreenBoundary key={screen} name={screen} onHome={() => go('studio')}>
                    <Suspense fallback={<div className="grid h-[40vh] place-items-center" role="status" aria-label={`Loading ${current.label}`}><div className="bar indeterminate w-64"><i /></div></div>}>
                      {current.render({ onOpenLibrary: () => go('library'), meta, initialTab: screen === 'models' ? modelsTabFromHash(hash) : undefined })}
                    </Suspense>
                  </ScreenBoundary>
                </motion.div>
              </AnimatePresence>
            )}
          </main>
        </div>
      </div>

      {!gated && nav === 'dock' && <Dock items={navItems} active={screen} onSelect={onNav} />}
      {!gated && booted && <CommandPalette screens={SCREENS} screen={screen} go={go} toggleTerminal={toggleTerminal} />}
      {!gated && <ShortcutsOverlay screens={SCREENS} />}
      {!gated && <TwoStepDialog />}
      {!gated && booted && <DropOverlay />}
      {terminal && !gated && <TerminalDock progress={progress} tabs={SCREENS} onNavigate={go} onOpenPalette={() => emitShell('palette')} />}
      {statusbar && !gated && booted && <StatusBar go={go} lite={lite} />}
      <Toasts />
    </MotionConfig>
  );
}
