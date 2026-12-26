// Mix two to five identities into a new one. The engine does the maths and says how close the result is to each of them.
import { useState } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { ScanFace } from 'lucide-react';
import { notify } from '@state/notices';
import { queries } from '@state/queries';
import { messageOf, postJSON } from '../engine/api';
import { confirmAuthorization } from '../engine/consent';
import type { MorphRequest } from '../engine/server';
import { useStudio } from '../engine/studio';
import { Button, CheckBox, Empty, ErrorState, Meter, Section, Segmented, Skeleton, Slider, TextInput } from '../ui';

const KIND = { source: 'In the cast', library: 'Library', facemgr: 'Builder' };
const flip = (list: string[], id: string) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id]);

export function Blend() {
  const candidates = useQuery(queries.morphCandidates());
  const [picked, setPicked] = useState<string[]>([]);
  const [weights, setWeights] = useState<Record<string, number>>({});
  const [mode, setMode] = useState<MorphRequest['mode']>('slerp');
  const [avoid, setAvoid] = useState<string[]>([]);
  const [limit, setLimit] = useState(0.3);
  const [name, setName] = useState('');
  const [busy, setBusy] = useState('');
  const list = candidates.data ?? [];
  const labelOf = (id: string) => list.find((c) => c.id === id)?.label ?? id;
  const body: MorphRequest = {
    components: picked.map((id) => ({ id, weight: weights[id] ?? 1 })), mode,
    deidentify: { enabled: avoid.length > 0, references: avoid, ...(avoid.length ? { max_cosine: limit } : {}) },
  };
  const ready = picked.length > 1;
  const blend = useQuery({ ...queries.morphBlend(body), enabled: ready, placeholderData: keepPreviousData });
  const send = (what: 'preview' | 'save') => {
    void confirmAuthorization(what === 'save' ? 'saving this blended identity' : 'previewing this blended identity', [picked.map(labelOf).join(', ')]).then(async (allowed) => {
      if (!allowed) return;
      setBusy(what);
      if (what === 'save') {
        const r = await postJSON<{ saved: string }>('/api/facemgr/morph/save', { ...body, name: name.trim(), consent_attested: true }, { timeout: 0 });
        notify(`Saved “${r.saved}” to the faceset library`);
        setName('');
        void candidates.refetch();
      } else {
        await postJSON('/api/facemgr/morph/preview', { ...body, consent_attested: true }, { timeout: 0 });
        await useStudio.getState().refresh();
        void candidates.refetch();
        notify('The blend is now the last face of the cast. Open the Studio to see it on your clip.');
      }
    }).catch((e: unknown) => notify(messageOf(e), 'error')).finally(() => setBusy(''));
  };
  if (candidates.isError) return <ErrorState title="The identities could not be read" error={candidates.error} onRetry={() => { void candidates.refetch(); }} />;
  if (!candidates.data) return <Skeleton lines={4} label="Reading the identities" />;
  if (!list.length) return <Empty title="No identities yet" icon={ScanFace}>Add faces to the cast or save a faceset, then mix them here.</Empty>;
  return (
    <div className="fm-blend">
      <div>
        <p className="fm-muted">Choose two to five identities.</p>
        <ul className="fm-identities" aria-label="Identities">
          {list.map((c) => (
            <li key={c.id}>
              <CheckBox checked={picked.includes(c.id)} disabled={!c.available} onChange={() => setPicked(flip(picked, c.id))}
                label={<span className="fm-identity">{c.thumb ? <img src={c.thumb} alt="" /> : <ScanFace aria-hidden="true" />}<span><strong>{c.label}</strong><small>{c.available ? `${KIND[c.kind]}${c.faces ? `, ${c.faces} faces` : ''}` : c.reason}</small></span></span>} />
            </li>
          ))}
        </ul>
      </div>
      <div className="fm-mix">
        {!ready ? <Empty title="Nothing to mix yet">{picked.length ? 'Choose one more identity.' : 'Choose at least two identities.'}</Empty> : <>
          {picked.map((id) => <Slider key={id} label={`Share of ${labelOf(id)}`} value={weights[id] ?? 1} min={0} max={1} step={0.01} defaultValue={1} onCommit={(v) => setWeights((w) => ({ ...w, [id]: v }))} />)}
          <Segmented label="Mixing" layout="stack" value={mode} onChange={setMode} hint="Curved keeps the result a full-strength identity; plain takes the average." options={[{ value: 'slerp', label: 'Curved' }, { value: 'linear', label: 'Plain' }]} />
          <Section title="Keep away from" defaultOpen={false} aside={avoid.length ? <span className="count">{avoid.length}</span> : undefined}>
            <p className="fm-muted">The result is pushed away from these people.</p>
            {list.filter((c) => c.available).map((c) => <CheckBox key={c.id} label={c.label} checked={avoid.includes(c.id)} onChange={() => setAvoid(flip(avoid, c.id))} />)}
            {avoid.length > 0 && <Slider label="Most alike allowed" value={limit} min={0} max={1} step={0.01} defaultValue={0.3} onCommit={setLimit} />}
          </Section>
          {blend.isError ? <p className="fm-error" role="alert">{messageOf(blend.error)}</p> : blend.data ? <div className="fm-likeness" aria-busy={blend.isPlaceholderData}>
            <h3>How alike the result is</h3>
            {blend.data.components.map((c, i) => <Meter key={c.id} label={c.label} value={Math.max(0, blend.data.cosine_to_each[i] ?? 0)} text={(blend.data.cosine_to_each[i] ?? 0).toFixed(3)} />)}
            {blend.data.warning && <p className="fm-caution">{blend.data.warning}</p>}
            {blend.data.deidentify?.satisfied === false && <p className="fm-caution">The result could not be moved far enough away{blend.data.deidentify.reason ? `: ${blend.data.deidentify.reason}` : ''}.</p>}
          </div> : <Skeleton lines={2} label="Mixing" />}
          <div className="fm-blend-actions">
            <Button busy={busy === 'preview'} disabled={!blend.data || blend.isError || !!busy} onClick={() => send('preview')}>Try it in the Studio</Button>
            <TextInput label="Name of the new faceset" value={name} onChange={setName} />
            <Button variant="key" busy={busy === 'save'} disabled={!blend.data || blend.isError || !name.trim() || !!busy} why={name.trim() ? undefined : 'Give it a name first'} onClick={() => send('save')}>Save to the library</Button>
          </div>
        </>}
      </div>
    </div>
  );
}
