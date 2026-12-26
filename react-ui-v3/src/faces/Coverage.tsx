// Which way the faces of the builder look, what is missing, and the engine's own clean-up of blurry and repeated ones.
import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { askFirst } from '@state/ask';
import { notify } from '@state/notices';
import { queries } from '@state/queries';
import { messageOf, postJSON } from '../engine/api';
import type { FaceRadar } from '../engine/server';
import { Button, ErrorState, Section, Skeleton } from '../ui';

const spread = (value: number, range: number) => 50 + Math.max(-1, Math.min(1, value / range)) * 46;
const turn = (v: number, plus: string, minus: string) => (Math.abs(v) < 1 ? '' : `${Math.round(Math.abs(v))}° ${v > 0 ? plus : minus}`);

export function Coverage<R>({ count, onReply, onPick }: { count: number; onReply: (reply: R) => void; onPick: (index: number) => void }) {
  const radar = useQuery({ ...queries.faceRadar(count), enabled: count > 0 });
  const [busy, setBusy] = useState(false);
  if (!count) return null;
  const data = radar.data;
  const tidy = () => {
    setBusy(true);
    void postJSON<{ plan?: FaceRadar['prune_preview'] }>('/api/facemgr/auto_prune', { dry_run: true }).then(({ plan }) => {
      const drop = plan?.remove ?? [];
      const blurry = drop.filter((d) => d.reason === 'blurry').length;
      if (!drop.length) { notify('Nothing to remove: no blurry or repeated faces', 'info'); return; }
      askFirst({
        title: `Remove ${drop.length} face${drop.length === 1 ? '' : 's'} from the builder?`,
        facts: [`${blurry} blurry, ${drop.length - blurry} repeated.`, `Faces ${drop.map((d) => d.index + 1).join(', ')}.`, 'The only face of a direction is always kept.'],
        verb: 'Remove', digest: () => String(count),
        run: async () => { const reply = await postJSON<R & { removed?: number }>('/api/facemgr/auto_prune', {}); onReply(reply); notify(`Removed ${reply.removed ?? 0} faces`); },
      });
    }).catch((e: unknown) => notify(messageOf(e), 'error')).finally(() => setBusy(false));
  };
  return (
    <Section title="Directions covered" aside={<Button size="sm" busy={busy} disabled={!data} onClick={tidy}>Remove blurry and repeated</Button>}>
      {radar.isError ? <ErrorState title="The directions could not be read" error={radar.error} onRetry={() => { void radar.refetch(); }} /> : !data ? <Skeleton lines={3} label="Reading the directions" /> : (
        <div className="fm-coverage">
          <div className="fm-radar">
            <span className="fm-radar-up">up</span><span className="fm-radar-left">left</span><span className="fm-radar-right">right</span><span className="fm-radar-down">down</span>
            {data.faces.map((f) => (
              <button key={f.index} type="button" className="fm-dot" style={{ left: `${spread(f.yaw, 90)}%`, top: `${spread(f.pitch, 60)}%` }}
                aria-label={`Show face ${f.index + 1}: ${[turn(f.yaw, 'right', 'left'), turn(f.pitch, 'down', 'up')].filter(Boolean).join(', ') || 'straight ahead'}`} onClick={() => onPick(f.index)} />
            ))}
          </div>
          <dl className="fm-buckets">
            {data.bucket_order.map((id) => { const b = data.buckets[id]; return b && <div key={id} data-missing={b.count ? undefined : ''}><dt>{b.label}</dt><dd className="figures">{b.count || 'none'}</dd></div>; })}
          </dl>
          {data.missing.length > 0 && <p className="fm-muted">In a direction with no face, the swap uses the nearest one.</p>}
        </div>
      )}
    </Section>
  );
}
