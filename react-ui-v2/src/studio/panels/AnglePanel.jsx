import React, { useMemo } from 'react';
import { useShallow } from 'zustand/react/shallow';
import { Plus, Sparkles, Loader2, ScanFace, WifiOff, Crosshair } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { useAway, useRun } from '../../engine/run';
import { peopleOf, hueOf, isSelectedPerson } from '../people';
import { Section } from './ui';

// ── Capture angle: more views of one target person ───────────────────────────
// Lives in the left column, beside the cast and the media. It acts on the person selected in the
// People panel (or picked from the row of faces here): "Angle here" captures them again from the
// frame in the viewport, "Find angles" scans the clip for them at other poses.
export function AnglePanel() {
  const view = useStudio(useShallow((s) => ({
    targetPersonIds: s.targetPersonIds, targetGroups: s.targetGroups, targetNames: s.targetNames, targetFaces: s.targetFaces, targetFacesInfo: s.targetFacesInfo,
    selectedTargetPersonId: s.selectedTargetPersonId, selTargetFace: s.selTargetFace, faceMapping: s.faceMapping,
  })));
  const frame = useStudio((s) => s.frame);
  const busy = useStudio((s) => s.busy);
  const hasTargets = useStudio((s) => s.targets.length > 0);
  const online = useRun((r) => r.online);
  const away = useAway();
  const people = useMemo(() => peopleOf(view), [view]);
  const person = people.find((p) => isSelectedPerson(view, p)) || null;
  const finding = !!person && busy === `angles:${person.id}`;
  const act = useStudio.getState();

  return (
    <Section id="angles" title="Capture angle" accent={person ? person.name : undefined} data-testid="angle-panel">
      {!online && <div className="st-note st-note-warn mb-2"><WifiOff size={12} aria-hidden="true" /> {away}: angles cannot be captured.</div>}
      {!people.length ? (
        <p className="st-note"><Crosshair size={12} aria-hidden="true" /> {hasTargets ? 'Click a face on the viewport to make it a target person, then capture more angles of them here.' : 'Add media first, then pick a person on the viewport.'}</p>
      ) : (<>
        {people.length > 1 && (
          <div className="st-angle-people" role="radiogroup" aria-label="Person to capture" data-testid="angle-people">
            {people.map((p) => {
              const on = person?.id === p.id;
              return (
                <button key={p.id} type="button" role="radio" aria-checked={on} className={`st-angle-person ${on ? 'is-on' : ''}`}
                  style={{ borderColor: on ? hueOf(p.rank) : undefined }} title={`Capture angles of ${p.name}`} aria-label={p.name}
                  onClick={() => act.selectPerson(p.id, p.faceIndex)}>
                  {p.thumb ? <img src={p.thumb} alt="" /> : <ScanFace size={14} />}
                </button>
              );
            })}
          </div>
        )}
        {person ? (
          <div className="flex flex-wrap items-center gap-1.5" data-testid="angle-tools">
            <button type="button" className="btn btn-sm" disabled={!online} title={`Capture ${person.name} again from frame ${frame}`}
              onClick={() => act.addAngle(person)} data-testid="person-add-angle"><Plus size={12} /> Angle here</button>
            <button type="button" className="btn btn-ghost btn-sm" disabled={finding || !online} title={`Scan the clip for ${person.name} at other poses`}
              onClick={() => act.findAngles(person)} data-testid="person-find-angles">
              {finding ? <Loader2 size={12} className="animate-spin" /> : <Sparkles size={12} />} Find angles
            </button>
            <span className="ml-auto font-mono text-[10.5px] text-[var(--fg-faint)]" title="The frame Angle here captures from">frame {frame}</span>
          </div>
        ) : (
          <p className="st-note mt-2">Pick a person above, or in the People panel, to capture more angles of them.</p>
        )}
        {person?.faceIndices?.length > 1 && <p className="st-note mt-2">{person.faceIndices.length} angles of {person.name} captured.</p>}
      </>)}
    </Section>
  );
}
