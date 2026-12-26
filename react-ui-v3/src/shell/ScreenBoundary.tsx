import { Component, type ErrorInfo, type ReactNode } from 'react';
import { notify } from '@state/notices';
import { termLines, termLog } from '@state/termFeed';
import { Button, ErrorState } from '../ui';
import { go, type PageId } from './router';

interface Props { page: PageId; children: ReactNode }

/** One page's error does not take the shell with it: Pause and Stop stay in reach. */
export class ScreenBoundary extends Component<Props, { error: Error | null; stack: string }> {
  override state = { error: null as Error | null, stack: '' };
  static getDerivedStateFromError(error: unknown) { return { error: error instanceof Error ? error : new Error(String(error)) }; }
  override componentDidCatch(error: unknown, info: ErrorInfo) {
    this.setState({ stack: info.componentStack ?? '' });
    termLog(`page ${this.props.page} failed: ${error instanceof Error ? error.message : String(error)}`, 'error', 'ui');
  }
  report = async () => {
    const { error, stack } = this.state;
    const tail = termLines().slice(-15).map((l) => `${l.t} [${l.level}] ${l.src}: ${l.msg}`).join('\n');
    try {
      await navigator.clipboard.writeText(`Roop Ultimate 3.0, page "${this.props.page}"\n${new Date().toISOString()}\n${navigator.userAgent}\n\n${error?.stack ?? error?.message}\n${stack}\n\nLast terminal lines:\n${tail || 'none'}`);
      notify('Report copied', 'info');
    } catch { notify('This window does not allow the clipboard', 'warn'); }
  };
  override render() {
    const { error } = this.state;
    if (!error) return this.props.children;
    return (
      <ErrorState title="This page stopped working" error={error} onRetry={() => this.setState({ error: null, stack: '' })}
        action={<><Button onClick={() => { void this.report(); }}>Copy a report</Button>{this.props.page !== 'studio' && <Button onClick={() => go('studio')}>Go to Studio</Button>}</>} />
    );
  }
}
