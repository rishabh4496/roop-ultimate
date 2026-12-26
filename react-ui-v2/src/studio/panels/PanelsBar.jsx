import React, { useMemo, useState } from 'react';
import { Search, X, ChevronsDownUp, ChevronsUpDown, Undo2, Redo2, SlidersHorizontal, GitCompareArrows } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { describeStep } from '../../engine/presets';
import { useStudioUi, FILTERABLE_IDS, SECTION_IDS, sectionHits, isOpen } from './uiStore';
import { DiffDialog, PresetsDrawer, SetupsDrawer } from './Presets';
import { stepSettings } from './keys';
import { notify } from '../../ui/controls';

const PRESET_PREF = 'rop2.atier.preset';
const readChosenPreset = () => {
  try {
    const id = localStorage.getItem(PRESET_PREF) || '';
    return ({ realtime: 'fast', cinema: 'cinematic', extreme: 'occlusion' })[id] || id;
  } catch { return ''; }
};
const writeChosenPreset = (id) => {
  try { if (id) localStorage.setItem(PRESET_PREF, id); else localStorage.removeItem(PRESET_PREF); } catch { /* storage unavailable */ }
};

/**
 * The toolbar above the Studio's right column (sticky): filter the controls, fold or open every
 * section, undo / redo the setup, keep two setups to flip between (A / B), and quality presets.
 */
export default function PanelsBar() {
  const query = useStudioUi((s) => s.filter);
  const setFilter = useStudioUi((s) => s.setFilter);
  const setAll = useStudioUi((s) => s.setAll);
  const anyOpen = useStudioUi((s) => SECTION_IDS.some((id) => isOpen(s, id)));
  const past = useStudio((s) => s.hist.past);
  const future = useStudio((s) => s.hist.future);
  const active = useStudio((s) => s.activeSlot);
  const [drawer, setDrawer] = useState(null);     // null | 'presets' | 'setups'
  const [pending, setPending] = useState(null);   // a DiffDialog spec
  const [chosenPreset, setChosenPreset] = useState(readChosenPreset);

  const matches = useMemo(() => FILTERABLE_IDS.filter((id) => sectionHits(query, id)?.any).length, [query]);
  const undoTip = past.length ? `Undo ${describeStep(past[past.length - 1], 'from')} (Ctrl+Z)` : 'Nothing to undo';
  const redoTip = future.length ? `Redo ${describeStep(future[future.length - 1], 'to')} (Ctrl+Shift+Z)` : 'Nothing to redo';

  const apply = (spec) => {
    useStudio.getState().setSettings(spec.patch);
    setChosenPreset(spec.presetId || '');
    writeChosenPreset(spec.presetId || '');
    setPending(null);
    notify(`${spec.title} applied. Ctrl+Z undoes it`, 'info');
  };
  const toggle = (name) => setDrawer((d) => (d === name ? null : name));

  return (
    <div className="st-bar" data-testid="panels-bar" role="toolbar" aria-label="Panel tools">
      <div className="st-filter">
        <Search size={13} aria-hidden="true" className="st-filter-icon" />
        <label className="sr-only" htmlFor="st-filter">Filter controls</label>
        <input id="st-filter" type="search" className="input st-filter-input" placeholder="Filter controls…" value={query} autoComplete="off" data-testid="panel-filter"
          onChange={(e) => setFilter(e.target.value)} onKeyDown={(e) => { if (e.key === 'Escape' && query) { e.stopPropagation(); setFilter(''); } }} />
        {query && <button type="button" className="st-filter-clear" aria-label="Clear the filter" onClick={() => setFilter('')}><X size={12} /></button>}
      </div>
      <div className="st-bar-row">
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label={anyOpen ? 'Collapse all sections' : 'Expand all sections'} title={anyOpen ? 'Collapse all sections' : 'Expand all sections'}
          onClick={() => setAll(!anyOpen)} data-testid="sections-toggle-all">{anyOpen ? <ChevronsDownUp size={15} /> : <ChevronsUpDown size={15} />}</button>
        <span className="st-bar-sep" aria-hidden="true" />
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Undo setting change" title={undoTip} disabled={!past.length} onClick={() => stepSettings(false)} data-testid="settings-undo"><Undo2 size={15} /></button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Redo setting change" title={redoTip} disabled={!future.length} onClick={() => stepSettings(true)} data-testid="settings-redo"><Redo2 size={15} /></button>
        <span className="st-bar-sep" aria-hidden="true" />
        <button type="button" className="chip st-bar-chip" aria-pressed={drawer === 'setups'} aria-expanded={drawer === 'setups'} onClick={() => toggle('setups')} title="Keep two setups and flip between them" data-testid="setups-toggle">
          <GitCompareArrows size={12} aria-hidden="true" /> A/B{active ? <b>{active}</b> : null}
        </button>
        <button type="button" className="chip st-bar-chip" aria-pressed={drawer === 'presets'} aria-expanded={drawer === 'presets'} onClick={() => toggle('presets')} title="Quality presets and your saved setups" data-testid="presets-toggle">
          <SlidersHorizontal size={12} aria-hidden="true" /> Presets
        </button>
      </div>
      {query && <div className="st-bar-status" role="status">{matches ? `${matches} section${matches === 1 ? '' : 's'} match` : `Nothing matches “${query}”`}</div>}
      {drawer === 'presets' && <PresetsDrawer onRequest={setPending} chosenPreset={chosenPreset} />}
      {drawer === 'setups' && <SetupsDrawer />}
      {pending && <DiffDialog spec={pending} onApply={apply} onCancel={() => setPending(null)} />}
    </div>
  );
}
