// What is open in the shell, and the chassis. Any screen may open the palette or the terminal through this.
import { create } from 'zustand';

export type Chassis = 'carbon' | 'surround';
interface ShellState { palette: boolean; shortcuts: boolean; terminal: boolean; chassis: Chassis }

const KEY = 'roop.v3.chassis';
const saved = (): Chassis => { try { return localStorage.getItem(KEY) === 'surround' ? 'surround' : 'carbon'; } catch { return 'carbon'; } };

export const useShell = create<ShellState>()(() => ({ palette: false, shortcuts: false, terminal: false, chassis: saved() }));
export const showShell = useShell.setState;
export const toggleTerminal = (): void => useShell.setState((s) => ({ terminal: !s.terminal }));

export function setChassis(chassis: Chassis): void {
  try { localStorage.setItem(KEY, chassis); } catch { /* storage unavailable: this session only */ }
  document.documentElement.dataset.chassis = chassis;
  useShell.setState({ chassis });
}
/** Before the first paint, so the wrong grey never shows. */
export const paintChassis = (): void => { document.documentElement.dataset.chassis = useShell.getState().chassis; };
