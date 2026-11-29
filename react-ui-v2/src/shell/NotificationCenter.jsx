import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Bell, CheckCircle2, AlertTriangle, XCircle, Info, Trash2, X } from 'lucide-react';
import { useNotifications, ago } from './notifications';

// The bell in the top bar: every toast of this session, with an unread count, a level filter and
// Clear. The toasts themselves (controls.jsx) are unchanged.

const ICON = { success: CheckCircle2, info: Info, warn: AlertTriangle, error: XCircle };
const TONE = { success: 'var(--ok)', info: 'var(--accent-2)', warn: 'var(--warn)', error: 'var(--danger)' };
const FILTERS = [
  ['all', 'All'], ['error', 'Errors'], ['warn', 'Warnings'], ['info', 'Info'], ['success', 'Done'],
];

export default function NotificationCenter() {
  const items = useNotifications((s) => s.items);
  const markAllRead = useNotifications((s) => s.markAllRead);
  const clear = useNotifications((s) => s.clear);
  const remove = useNotifications((s) => s.remove);
  const [open, setOpen] = useState(false);
  const [level, setLevel] = useState('all');
  const [, tick] = useState(0);
  const wrap = useRef(null);

  const unread = useMemo(() => items.reduce((n, i) => n + (i.read ? 0 : 1), 0), [items]);
  const counts = useMemo(() => items.reduce((o, i) => { o[i.type] = (o[i.type] || 0) + 1; return o; }, {}), [items]);
  const shown = useMemo(() => items.filter((i) => level === 'all' || i.type === level).slice().reverse(), [items, level]);

  // Opening reads everything; what arrives while it is open is read at once.
  useEffect(() => { if (open && unread) markAllRead(); }, [open, unread, markAllRead]);
  useEffect(() => {
    if (!open) return undefined;
    const h = setInterval(() => tick((n) => n + 1), 20000); // keep "3m" honest
    const onDown = (e) => { if (wrap.current && !wrap.current.contains(e.target)) setOpen(false); };
    const onKey = (e) => { if (e.key === 'Escape') setOpen(false); };
    document.addEventListener('pointerdown', onDown);
    document.addEventListener('keydown', onKey);
    return () => { clearInterval(h); document.removeEventListener('pointerdown', onDown); document.removeEventListener('keydown', onKey); };
  }, [open]);

  return (
    <div ref={wrap} className="relative">
      <button type="button" className={`btn btn-ghost btn-sm btn-icon sh-bell ${open ? 'is-on' : ''}`} onClick={() => setOpen((o) => !o)}
        aria-expanded={open} aria-haspopup="dialog" data-testid="notifications-toggle"
        aria-label={unread ? `Notifications, ${unread} unread` : 'Notifications'} title="Notifications">
        <Bell size={15} />
        {unread > 0 && <span className="sh-bell-count" aria-hidden="true">{unread > 9 ? '9+' : unread}</span>}
      </button>
      {open && (
        <div className="sh-pop sh-notes" role="dialog" aria-label="Notifications" data-testid="notifications">
          <div className="sh-notes-head">
            <span className="sh-pop-title">Notifications</span>
            <button type="button" className="btn btn-ghost btn-sm" onClick={clear} disabled={!items.length} data-testid="notifications-clear"><Trash2 size={13} /> Clear</button>
          </div>
          <div className="sh-notes-filter" role="group" aria-label="Filter by level">
            {FILTERS.map(([id, label]) => (
              <button key={id} type="button" className={`chip ${level === id ? 'on' : ''}`} aria-pressed={level === id} onClick={() => setLevel(id)}>
                {label}{id !== 'all' && counts[id] ? <b>{counts[id]}</b> : null}
              </button>
            ))}
          </div>
          <ul className="sh-notes-list">
            {shown.map((n) => {
              const Ico = ICON[n.type] || Info;
              return (
                <li key={n.id} className="sh-note" data-level={n.type}>
                  <Ico size={14} style={{ color: TONE[n.type] }} className="mt-0.5 shrink-0" aria-hidden="true" />
                  <span className="selectable min-w-0 flex-1 break-words">{n.message}{n.count > 1 && <b className="sh-note-count"> ×{n.count}</b>}</span>
                  <time className="sh-note-time" dateTime={new Date(n.at).toISOString()}>{ago(n.at)}</time>
                  <button type="button" className="sh-note-x" aria-label="Remove notification" onClick={() => remove(n.id)}><X size={12} /></button>
                </li>
              );
            })}
            {!shown.length && <li className="sh-notes-empty">{items.length ? 'Nothing at this level.' : 'Nothing yet. Toasts you see are kept here.'}</li>}
          </ul>
        </div>
      )}
    </div>
  );
}
