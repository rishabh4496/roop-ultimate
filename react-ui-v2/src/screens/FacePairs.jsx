// Face Manager additions: the pose bucket of each faceset face, and who becomes whom in a multi-person
// video (the Studio's own mapping: drag a cast face onto a person, or pick from the list).
import React, { useMemo, useState } from 'react';
import { useShallow } from 'zustand/react/shallow';
import { ArrowRight, ScanFace } from 'lucide-react';
import { useStudio } from '../engine/studio';
import { sourceNameAt } from '../engine/payload';
import { mappedSource, peopleOf, hueOf } from '../studio/people';
import { Panel } from '../fx/effects';
import { notify } from '../ui/controls';

/** Yaw (degrees, the pose radar's: positive = looking right) past which a face counts as a side view. */
export const SIDE_YAW = 25;
export const POSE_BUCKETS = ['Frontal', 'Left', 'Right'];

export function poseBucket(yaw) {
  if (!Number.isFinite(yaw)) return null;
  if (yaw >= SIDE_YAW) return 'Right';
  if (yaw <= -SIDE_YAW) return 'Left';
  return 'Frontal';
}

/** { [faceIndex]: bucket } from the radar's faces. */
export function bucketsByIndex(radarFaces) {
  const out = {};
  (radarFaces || []).forEach((f, i) => {
    const bucket = poseBucket(f?.yaw);
    if (bucket) out[Number.isInteger(f.index) ? f.index : i] = bucket;
  });
  return out;
}

export function PoseSummary({ buckets }) {
  const values = Object.values(buckets);
  if (!values.length) return null;
  return (
    <div className="mt-2 flex flex-wrap items-center gap-1.5" data-testid="pose-buckets">
      <span className="text-[11px] text-[var(--fg-faint)]">Poses</span>
      {POSE_BUCKETS.map((b) => {
        const n = values.filter((v) => v === b).length;
        return <span key={b} className={`badge ${n ? 'badge-ok' : 'badge-warn'}`} data-testid={`pose-${b.toLowerCase()}`}>{b} {n}</span>;
      })}
    </div>
  );
}

const DRAG = 'application/x-roop-source';

export function SwapPairs() {
  const view = useStudio(useShallow((s) => ({
    targetPersonIds: s.targetPersonIds, targetGroups: s.targetGroups, targetNames: s.targetNames, targetFaces: s.targetFaces, targetFacesInfo: s.targetFacesInfo,
    selectedTargetPersonId: s.selectedTargetPersonId, selTargetFace: s.selTargetFace, faceMapping: s.faceMapping,
  })));
  const sources = useStudio((s) => s.sources);
  const sourcesInfo = useStudio((s) => s.sourcesInfo);
  const mapPerson = useStudio((s) => s.mapPerson);
  const people = useMemo(() => peopleOf(view), [view]);
  const [over, setOver] = useState(null);
  const nameOf = (i) => sourceNameAt({ sources, sourcesInfo }, i);
  const bind = (p, i) => { mapPerson(p.id, i); if (Number.isInteger(i) && i >= 0) notify(`${p.name} becomes ${nameOf(i)}`, 'info'); };

  return (
    <Panel title="Swap pairs" accent={people.length ? `${people.length} ${people.length === 1 ? 'person' : 'people'}` : undefined} data-testid="swap-pairs">
      {!people.length && (
        <p className="text-[12px] text-[var(--fg-dim)]">No target people yet. In the Studio, capture each person in the video (click their face, or use Scan), then pair them with cast faces here.</p>
      )}
      {sources.length > 0 && people.length > 0 && (
        <div className="mb-2 flex flex-wrap gap-1.5" role="list" aria-label="Cast faces: drag one onto a person">
          {sources.map((src, i) => (
            <div key={i} role="listitem" draggable onDragStart={(e) => { e.dataTransfer.setData(DRAG, String(i)); e.dataTransfer.effectAllowed = 'copy'; }}
              className="flex cursor-grab items-center gap-1.5 rounded-lg border border-[var(--rule)] bg-black/40 py-0.5 pl-0.5 pr-2" data-testid={`pair-source-${i}`}>
              <img src={src} alt="" className="h-8 w-8 rounded-md object-cover" draggable={false} />
              <span className="max-w-[9rem] truncate text-[11.5px]">{nameOf(i)}</span>
            </div>
          ))}
        </div>
      )}
      {!sources.length && people.length > 0 && <p className="mb-2 text-[12px] text-[var(--warn)]">Add a face to the cast first.</p>}
      <div className="space-y-1.5">
        {people.map((p) => {
          const src = mappedSource(view, p.id, sourcesInfo);
          return (
            <div key={p.id} data-testid="pair-person" className={`tile flex items-center gap-2 p-1.5 ${over === p.id ? 'st-drop' : ''}`}
              onDragOver={(e) => { if (e.dataTransfer?.types?.includes(DRAG)) { e.preventDefault(); setOver(p.id); } }}
              onDragLeave={() => setOver(null)}
              onDrop={(e) => {
                if (!e.dataTransfer?.types?.includes(DRAG)) return;
                e.preventDefault(); setOver(null);
                const i = Number(e.dataTransfer.getData(DRAG));
                if (Number.isInteger(i) && i >= 0 && i < sources.length) bind(p, i);
              }}>
              <span className="h-9 w-9 shrink-0 overflow-hidden rounded-full border-2" style={{ borderColor: hueOf(p.rank) }}>
                {p.thumb ? <img src={p.thumb} alt="" className="h-full w-full object-cover" /> : <ScanFace size={16} className="m-auto mt-2" />}
              </span>
              <span className="min-w-0 max-w-[10rem] truncate text-[12.5px] font-semibold text-white">{p.name}</span>
              <ArrowRight size={13} className="shrink-0 text-[var(--fg-faint)]" aria-hidden="true" />
              <select className="select !h-8 min-w-0 flex-1 text-[12px]" aria-label={`${p.name} becomes`} value={src == null ? 'auto' : String(src)}
                onChange={(e) => bind(p, e.target.value === 'auto' ? undefined : Number(e.target.value))}>
                <option value="auto">Automatic</option>
                {sources.map((_, i) => <option key={i} value={i}>{nameOf(i)}</option>)}
                <option value="-1">Leave untouched</option>
              </select>
            </div>
          );
        })}
      </div>
    </Panel>
  );
}
