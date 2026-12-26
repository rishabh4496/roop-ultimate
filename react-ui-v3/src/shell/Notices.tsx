import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { Bell, CircleAlert, CircleCheck, Info, TriangleAlert, X } from 'lucide-react';
import { useNotices, type Notice, type NoticeType } from '@state/notices';
import { Button, Empty, IconButton, Popover, Segmented } from '../ui';

const ICON = { success: CircleCheck, info: Info, warn: TriangleAlert, error: CircleAlert } as const;
const WORD: Record<NoticeType, string> = { success: 'Done', info: 'Note', warn: 'Warning', error: 'Error' };
const FILTERS = [{ value: 'all', label: 'All' }, { value: 'error', label: 'Errors' }, { value: 'warn', label: 'Warnings' }] as const;
const clock = (at: number) => new Date(at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

const Line = ({ n, onDrop }: { n: Notice; onDrop?: () => void }) => {
  const Icon = ICON[n.type];
  return (
    <>
      <Icon aria-hidden="true" />
      <p><span className="sr-only">{WORD[n.type]}: </span>{n.message}{!onDrop && <> <time dateTime={new Date(n.at).toISOString()}>{clock(n.at)}</time></>}</p>
      {onDrop && <IconButton icon={X} size="sm" label="Dismiss" onClick={onDrop} />}
    </>
  );
};

/** The newest messages, over everything, a dialog included: it goes to the browser's top layer again with each new one. */
export function LiveNotices() {
  const live = useNotices((s) => s.live);
  const drop = useNotices((s) => s.drop);
  const box = useRef<HTMLDivElement>(null);
  const newest = live.at(-1)?.id;
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    if (!newest) { if (el.matches(':popover-open')) el.hidePopover(); return; }
    if (el.matches(':popover-open')) el.hidePopover();
    el.showPopover();
  }, [newest]);
  return (
    <div ref={box} popover="manual" role="log" aria-label="Messages" aria-live="polite" className="live-notices">
      <AnimatePresence initial={false}>
        {live.map((n) => (
          <motion.div key={n.id} layout="position" className="notice glass" data-type={n.type} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, transition: { duration: 0.09 } }} transition={{ duration: 0.18 }}>
            <Line n={n} onDrop={() => drop(n.id)} />
          </motion.div>
        ))}
      </AnimatePresence>
    </div>
  );
}

/** Every message of this session, newest first. */
export function NotificationCenter() {
  const history = useNotices((s) => s.history);
  const [filter, setFilter] = useState<(typeof FILTERS)[number]['value']>('all');
  const [open, setOpen] = useState(false);
  const unread = history.filter((n) => !n.read).length;
  useEffect(() => { if (open && unread) useNotices.getState().markRead(); }, [open, unread]);
  const shown = history.filter((n) => filter === 'all' || n.type === filter);
  return (
    <Popover label="Messages" onOpenChange={setOpen} trigger={(t) => (
      <span className="relative inline-flex">
        <IconButton {...t} icon={Bell} label={unread ? `Messages, ${unread} new` : 'Messages'} />
        {unread > 0 && <span className="bell-count" aria-hidden="true">{unread}</span>}
      </span>
    )}>
      {() => (
        <div className="grid w-88 gap-1">
          <div className="flex items-center gap-2 p-1">
            <Segmented hideLabel label="Show" className="flex-1" value={filter} options={FILTERS} onChange={setFilter} />
            <Button size="sm" variant="quiet" disabled={!history.length} why="There are no messages" onClick={() => useNotices.getState().clear()}>Clear</Button>
          </div>
          {shown.length ? <ul className="m-0 list-none p-0">{shown.map((n) => <li key={n.id} className="notice" data-type={n.type}><Line n={n} /></li>)}</ul>
            : <Empty title={history.length ? 'None of this kind' : 'No messages yet'}>{history.length ? null : 'What the app tells you is kept here until you close it'}</Empty>}
        </div>
      )}
    </Popover>
  );
}
