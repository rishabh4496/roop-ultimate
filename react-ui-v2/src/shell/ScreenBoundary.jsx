import React from 'react';
import { RefreshCw, Copy, ClipboardCopy, Clapperboard } from 'lucide-react';
import { useStudio } from '../engine/studio';
import { termLog, termLines } from '../fx/termFeed';
import { notify } from '../ui/controls';

// One screen's render error must not blank the shell (the top bar's Pause/Stop stay reachable).
// The panel offers a reload, the error text, and a diagnostic report to paste into an issue.

async function copy(text, what) {
  try { await navigator.clipboard.writeText(text); notify(`${what} copied`, 'info'); }
  catch { notify('The clipboard is not available in this window', 'warn'); }
}

/** The plain-text report: what broke, where, in which build, and the terminal's last lines. */
export function errorReport({ screen, error, componentStack }) {
  const meta = useStudio.getState().meta;
  const tail = termLines().slice(-15).map((l) => `${l.t} [${l.level}] ${l.src}: ${l.msg}`).join('\n');
  return [
    `Roop Ultimate 2.0: screen "${screen}" crashed`,
    `when: ${new Date().toISOString()}`,
    `url: ${window.location.href}`,
    `engine: ${meta?.git_version || 'unknown'}${meta?.installed_commit?.short ? ` (${meta.installed_commit.short})` : ''}`,
    `browser: ${navigator.userAgent}`,
    '',
    `error: ${error?.message || String(error)}`,
    error?.stack ? `stack:\n${error.stack}` : '',
    componentStack ? `component stack:${componentStack}` : '',
    '',
    `last terminal lines:\n${tail || '(none)'}`,
  ].filter((x) => x !== '').join('\n');
}

export default class ScreenBoundary extends React.Component {
  constructor(props) { super(props); this.state = { error: null, componentStack: '' }; }
  static getDerivedStateFromError(error) { return { error }; }
  componentDidCatch(error, info) {
    this.setState({ componentStack: info?.componentStack || '' });
    termLog(`screen ${this.props.name} crashed: ${error?.message || error}`, 'error', 'ui');
  }
  render() {
    const { error, componentStack } = this.state;
    if (!error) return this.props.children;
    const message = String(error?.message || error);
    return (
      <div className="mx-auto mt-16 max-w-xl panel p-6 text-center" role="alert" data-testid="screen-error">
        <div className="text-lg font-semibold">This screen hit an error</div>
        <div className="mt-1 font-mono text-[12px] text-[var(--fg-dim)] selectable">{message}</div>
        <div className="mt-4 flex flex-wrap justify-center gap-2">
          <button type="button" className="btn btn-primary" onClick={() => this.setState({ error: null, componentStack: '' })}><RefreshCw size={15} /> Reload screen</button>
          <button type="button" className="btn" onClick={() => copy(message, 'Error')} data-testid="screen-error-copy"><Copy size={14} /> Copy error</button>
          <button type="button" className="btn" onClick={() => copy(errorReport({ screen: this.props.name, error, componentStack }), 'Report')} data-testid="screen-error-report"><ClipboardCopy size={14} /> Copy report</button>
          {this.props.name !== 'studio' && <button type="button" className="btn btn-ghost" onClick={this.props.onHome}><Clapperboard size={14} /> Back to Studio</button>}
        </div>
        {error?.stack && (
          <details className="mt-4 text-left">
            <summary className="text-[12px] text-[var(--fg-faint)]">Technical details</summary>
            <pre className="selectable mt-2 max-h-56 overflow-auto whitespace-pre-wrap rounded-lg border border-[var(--rule)] bg-black/40 p-3 font-mono text-[11px] text-[var(--fg-dim)]">{error.stack}{componentStack}</pre>
          </details>
        )}
      </div>
    );
  }
}
