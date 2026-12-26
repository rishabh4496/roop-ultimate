import { Dialog, Kbd } from '../ui';
import { useRegistry } from './commands';
import { showShell, useShell } from './shellStore';

/** Every key that does something now: the shell's, and those of the open page. */
export function ShortcutsOverlay() {
  const open = useShell((s) => s.shortcuts);
  const groups = useRegistry((s) => s.shortcuts).flat();
  return (
    <Dialog open={open} onClose={() => showShell({ shortcuts: false })} title="Keyboard shortcuts" size="lg">
      <div className="columns-2 gap-8">
        {groups.map((g) => (
          <section key={g.title} className="mb-6 break-inside-avoid">
            <h3 className="m-0">{g.title}</h3>
            {g.note && <p className="m-0 text-label text-text-3">{g.note}</p>}
            <dl className="m-0 mt-1">
              {g.items.map((s) => (
                <div key={s.label} className="flex min-h-7 items-center justify-between gap-4 border-b border-line py-1">
                  <dt className="text-text-2">{s.label}</dt>
                  <dd className="m-0 flex shrink-0 gap-2">{s.keys.map((k) => <Kbd key={k} keys={k} />)}</dd>
                </div>
              ))}
            </dl>
          </section>
        ))}
      </div>
    </Dialog>
  );
}
