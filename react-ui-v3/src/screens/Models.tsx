// The models this PC has, which of them a render may use, and how they run.
import { useQueryClient } from '@tanstack/react-query';
import { keys } from '@state/queries';
import { EngineRoom } from '../inventory/EngineRoom';
import { Inventory } from '../inventory/Inventory';
import { ModelFiles } from '../inventory/ModelFiles';
import { Readiness } from '../inventory/Readiness';
import { useCommands, type Command } from '../shell/commands';
import { go, useRoute } from '../shell/router';
import { Tabs } from '../ui';
import '../inventory/inventory.css';

const TABS = [{ id: 'inventory', label: 'Inventory' }, { id: 'readiness', label: 'Readiness' }, { id: 'files', label: 'Files' }, { id: 'engine', label: 'Provider and engines' }] as const;
type Tab = (typeof TABS)[number]['id'];
const show = (tab: Tab, family?: string) => go('models', { tab: tab === 'inventory' ? undefined : tab, family });

export default function Models() {
  const client = useQueryClient();
  const { query } = useRoute();
  const tab = TABS.find((t) => t.id === query.tab)?.id ?? 'inventory';
  const family = query.family ?? 'swap_model';
  const commands: Command[] = [
    ...TABS.map((t) => ({ id: `models.${t.id}`, label: `Models: ${t.label.toLowerCase()}`, group: 'Models', run: () => show(t.id) })),
    { id: 'models.refresh', label: 'Read the model status again', group: 'Models', run: () => { [keys.integrity, keys.engines, keys.helpers, keys.meta, keys.trtCache].forEach((queryKey) => { void client.invalidateQueries({ queryKey }); }); } },
  ];
  useCommands(commands);
  return (
    <div className="flex h-full min-h-0 flex-col bg-panel">
      <h1 className="sr-only">Models</h1>
      <Tabs label="Models" className="flex-1 [&>[role=tabpanel]]:@container" value={tab} onChange={(id) => show(id)} tabs={TABS}>
        {tab === 'inventory' && <Inventory family={family} onFamily={(key) => show('inventory', key === 'swap_model' ? undefined : key)} />}
        {tab === 'readiness' && <Readiness />}
        {tab === 'files' && <ModelFiles />}
        {tab === 'engine' && <EngineRoom />}
      </Tabs>
    </div>
  );
}
