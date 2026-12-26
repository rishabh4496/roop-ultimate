// What is on disk, and whether its bytes are the ones the app expects.
import { useState } from 'react';
import { Copy, RefreshCw } from 'lucide-react';
import { useHelperModels, useModelIntegrity } from '@state/queries';
import type { IntegrityFile } from '../engine';
import { bytes } from '../engine/models/format';
import { fileState } from '../engine/models/modelCapability';
import { copyText } from '../engine/models/outputActions';
import { Button, Empty, ErrorState, IconButton, Meter, SearchBox, Select, Skeleton, Tally, VirtualList, type TallyState } from '../ui';

const WORD: Partial<Record<string, [TallyState, string]>> = {
  ok: ['ready', 'Verified'], verifying: ['idle', 'Verifying'], downloading: ['idle', 'Downloading'], pending: ['idle', 'Waiting'],
  missing: ['caution', 'Missing'], corrupt: ['program', 'Corrupt'], blocked: ['caution', 'Not approved'],
};
const ATTENTION = ['missing', 'corrupt', 'blocked'];
const BUSY = ['verifying', 'downloading', 'pending'];
const plural = (n: number, one: string) => `${n} ${one}${n === 1 ? '' : 's'}`;
type Row = IntegrityFile & { state: string };

export function ModelFiles() {
  const { data, error, refetch, isFetching } = useModelIntegrity();
  const helpers = useHelperModels();
  const [query, setQuery] = useState('');
  const [family, setFamily] = useState('');
  const [only, setOnly] = useState<'all' | 'attention' | 'busy' | 'ok'>('all');
  if (error && !data) return <ErrorState title="The model files could not be checked" error={error} retrying={isFetching} onRetry={() => { void refetch(); }} />;
  if (!data) return <div className="p-3"><Skeleton lines={8} height={28} label="Reading the model files" /></div>;
  const files: Row[] = (data.files ?? []).map((f) => ({ ...f, state: fileState(f) }));
  const ok = files.filter((f) => f.state === 'ok');
  const bad = files.filter((f) => ATTENTION.includes(f.state));
  const needed = bad.filter((f) => f.required).length;
  const busy = files.filter((f) => BUSY.includes(f.state)).length;
  const families = [...new Set(files.map((f) => f.family || 'other'))].sort();
  const needle = query.trim().toLowerCase();
  const shown = files.filter((f) => (!family || (f.family || 'other') === family) && (!needle || `${f.file} ${f.family ?? ''}`.toLowerCase().includes(needle))
    && (only === 'all' || (only === 'ok' ? f.state === 'ok' : (only === 'busy' ? BUSY : ATTENTION).includes(f.state))));
  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="strip">
        <Tally state={needed ? 'program' : bad.length ? 'caution' : files.length && !busy ? 'ready' : 'idle'}>
          {!files.length ? 'No file list yet' : needed ? `${plural(needed, 'required file')} cannot be used` : bad.length ? `${plural(bad.length, 'optional file')} cannot be used` : busy ? `Checking ${plural(busy, 'file')}` : 'Every file is verified'}
        </Tally>
        {files.length > 0 && <span className="count">{ok.length} of {files.length} verified, {bytes(ok.reduce((n, f) => n + (f.bytes_total ?? 0), 0))} on disk</span>}
        {data.message && <span className="note">{data.message}</span>}
        {data.download_percent != null && <span className="w-48"><Meter label="Download" value={data.download_percent} max={100} text={`${Math.round(data.download_percent)}%`} /></span>}
        <span className="ml-auto"><Button icon={RefreshCw} busy={isFetching} tip="Reads the engine’s status again. The files themselves are hashed when the engine starts." onClick={() => { void refetch(); }}>Refresh</Button></span>
      </div>
      {!files.length && <Empty title="The engine has not listed any model files yet">It checks them when it starts.</Empty>}
      {files.length > 0 && (
        <>
          <div className="toolbar">
            <SearchBox label="Search the model files" className="w-56 max-w-full" value={query} onChange={setQuery} />
            <Select label="Family" hideLabel className="w-40" value={family} options={[{ value: '', label: 'Every family' }, ...families.map((f) => ({ value: f, label: f }))]} onChange={setFamily} />
            <Select label="Status" hideLabel className="w-40" value={only} options={[{ value: 'all', label: 'Any status' }, { value: 'attention', label: 'Needs attention' }, { value: 'busy', label: 'In progress' }, { value: 'ok', label: 'Verified' }]} onChange={setOnly} />
            <span className="count">{shown.length} shown</span>
          </div>
          <div className="model-files roll-head" aria-hidden="true"><span>File</span><span>Status</span><span className="wide">Family</span><span className="wide">Needed</span><span className="num wide">Size</span><span /></div>
          <div className="min-h-0 flex-1">
            {shown.length ? (
              <VirtualList label="Model files" className="model-files" items={shown} getKey={(f) => f.file} rowHeight={40} render={(f) => (
                <div className="roll-row">
                  <span className="min-w-0"><span className="figures block truncate select-text" title={`models/${f.file}`}>{f.file}</span>{f.error && <span className="warned block truncate text-xs" title={f.error}>{f.error}</span>}</span>
                  <span className="min-w-0">
                    <Tally state={(WORD[f.state] ?? ['idle'])[0]}>{WORD[f.state]?.[1] ?? f.state}</Tally>
                    {f.state === 'downloading' && f.bytes_total ? <span className="figures block">{bytes(f.bytes_done)} of {bytes(f.bytes_total)}</span> : null}
                  </span>
                  <span className="note wide truncate">{f.family}</span>
                  <span className="note wide">{f.required ? 'Always' : 'If chosen'}{f.admission_status === 'owner_local' ? ', this PC only' : ''}</span>
                  <span className="figures num wide">{f.bytes_total ? bytes(f.bytes_total) : ''}</span>
                  <IconButton icon={Copy} size="sm" label={`Copy the path of ${f.file}`} onClick={() => { void copyText(`models/${f.file}`, 'Path copied'); }} />
                </div>
              )} />
            ) : <Empty title="No file matches" action={<Button onClick={() => { setQuery(''); setFamily(''); setOnly('all'); }}>Show all {files.length}</Button>} />}
          </div>
        </>
      )}
      {(helpers.data?.length ?? 0) > 0 && (
        <section className="helpers" aria-label="Helper models">
          {helpers.data?.map((h) => {
            const here = h.files.filter((f) => f.present);
            const gone = h.files.filter((f) => !f.present).map((f) => f.file);
            return (
              <div key={h.id}>
                <span className="font-medium">{h.title}</span>
                <Tally state={h.ready ? 'ready' : 'caution'}>{h.ready ? 'Ready' : 'Missing'}</Tally>
                <span className="count">{here.length} of {plural(h.files.length, 'file')}, {bytes(here.reduce((n, f) => n + f.bytes, 0))}</span>
                {gone.length > 0 && <span className="note break-all">Not on disk: {gone.join(', ')}. {h.ready ? 'These are optional.' : 'Nothing downloads them by itself: they have to be installed first.'}</span>}
              </div>
            );
          })}
        </section>
      )}
      {helpers.error && <p className="warned p-3" role="status">The helper models could not be checked.</p>}
    </div>
  );
}
