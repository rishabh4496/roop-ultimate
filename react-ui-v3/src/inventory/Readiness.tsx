// Can the setup in the Studio render on this PC, and if not, which part stops it.
import { useEngines, useHelperModels, useMeta, useModelIntegrity, useProvenance } from '@state/queries';
import { swapperLabel } from '../engine';
import { joinCapabilities } from '../engine/models/modelCapability';
import { useStudio } from '../engine/studio';
import { Facts } from '../screens/desk';
import { hrefOf } from '../shell/router';
import { Empty, ErrorState, Section, Skeleton, Tally } from '../ui';
import { StateTally } from './Inventory';

export function Readiness() {
  const meta = useMeta();
  const settings = useStudio((s) => s.settings);
  const integrity = useModelIntegrity();
  const engines = useEngines();
  const helpers = useHelperModels();
  const signing = useProvenance();
  if (meta.error && !meta.data) return <ErrorState title="The engine did not say what it can run" error={meta.error} retrying={meta.isFetching} onRetry={() => { void meta.refetch(); }} />;
  if (!meta.data || !settings || engines.isPending || signing.isPending) return <div className="p-3"><Skeleton lines={8} height={28} label="Checking the current setup" /></div>;
  const cap = joinCapabilities({ meta: meta.data, settings, integrity: integrity.data, helpers: helpers.data, engines: engines.data, signing: signing.data });
  const stopped = cap.setup.filter((s) => s.state === 'unavailable').length;
  const ready = cap.setup.length > 0 && cap.setup.every((s) => s.state === 'ready');
  const others = cap.families.map((f) => ({ ...f, ready: f.options.filter((o) => o.state === 'ready').length, blocked: f.options.filter((o) => o.state === 'unavailable').length }));
  return (
    <div className="readiness">
      <div>
        <h2 className="m-0 mb-1 text-lg font-medium" role="status">{stopped ? `${stopped} part${stopped === 1 ? '' : 's'} of the current setup cannot run` : ready ? 'The current setup can run on this PC' : 'The current setup is not fully checked'}</h2>
        <p className="note mb-3">What the Studio is set to now. Change a part in <a className="link" href={hrefOf('models')}>the inventory</a>.</p>
        <table className="ledger">
          <thead><tr><th>Part</th><th>Set to</th><th>State</th></tr></thead>
          <tbody>
            {cap.setup.map((s) => (
              <tr key={s.key}>
                <td className="text-text-2">{s.title}</td>
                <td><span className="font-medium">{s.key === 'swap_model' ? swapperLabel(s.name) : s.key === 'signing' ? 'Signed receipt in every output' : s.name}</span>{s.state !== 'ready' && s.reason && <span className={`${s.state === 'unavailable' ? 'warned' : 'note'} block text-xs`}>{s.reason}</span>}</td>
                <td className="whitespace-nowrap"><StateTally state={s.state} /></td>
              </tr>
            ))}
          </tbody>
        </table>
        {!cap.setup.length && <Empty title="No model is selected yet" />}
      </div>
      <div className="grid content-start gap-1">
        <Section title="Provider" aside={<span className="count">{cap.provider.active ?? 'unknown'}</span>}>
          <Facts rows={[['Asked for', cap.provider.requested ?? 'unknown'], ['Allowed on this GPU', cap.provider.admitted ?? 'unknown'], ['Running now', cap.provider.active ?? 'unknown']]} />
          {cap.provider.reason && <p className="warned">Not running as asked: {cap.provider.reason}</p>}
          {cap.provider.restart && <p className="warned">{String(settings.provider)} is saved. Restart the app to use it.</p>}
        </Section>
        <Section title="Required files" aside={<span className="count">{cap.checked ? `${cap.blocked.length} cannot be used` : 'checking'}</span>}>
          {cap.blocked.length === 0 && <p className="note">{cap.checked ? 'Every required file can be used.' : 'The engine is still checking the files.'}</p>}
          {cap.blocked.map((b) => <p key={b.file} className="m-0 mb-2"><span className="figures block break-all">{b.file}</span><span className="warned text-xs">{b.reason}</span></p>)}
        </Section>
        {cap.helpers.length > 0 && (
          <Section title="Helpers" aside={<span className="count">{cap.helpers.filter((h) => h.ready).length} of {cap.helpers.length} ready</span>}>
            <Facts rows={cap.helpers.map((h) => [h.title, <Tally key={h.id} state={h.ready ? 'ready' : 'caution'}>{h.ready ? 'Ready' : 'Missing'}</Tally>])} />
          </Section>
        )}
        <Section title="What else can run here" aside={<span className="count">choices</span>}>
          <Facts rows={others.map((f) => [f.title, <a key={f.key} className="link" href={hrefOf('models', { family: f.key })}>{f.ready} of {f.options.length} ready{f.blocked ? `, ${f.blocked} cannot run` : ''}</a>])} />
        </Section>
      </div>
    </div>
  );
}
