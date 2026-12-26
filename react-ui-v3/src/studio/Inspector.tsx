import { Tabs } from '../ui';
import { ClipTab } from './ClipTab';
import { setDeck, useDeck, type InspectorTab } from './deck';
import { FineTab } from './FineTab';
import { RenderTab } from './RenderTab';
import { SetupTab } from './SetupTab';

const TABS: { id: InspectorTab; label: string }[] = [{ id: 'setup', label: 'Set up' }, { id: 'clip', label: 'Clip' }, { id: 'fine', label: 'Fine-tune' }, { id: 'render', label: 'Render' }];
const BODY = { setup: SetupTab, clip: ClipTab, fine: FineTab, render: RenderTab };

/** Four tasks, one open section each: choose, work on the clip, refine, render. */
export function Inspector() {
  const tab = useDeck((d) => d.tab);
  const Body = BODY[tab];
  return <Tabs label="What to change" tabs={TABS} value={tab} onChange={(t) => setDeck({ tab: t })} className="st-inspector"><Body /></Tabs>;
}
