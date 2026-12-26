// Which way the saved faces of a faceset look. The edges are the engine's own (app/roop/faceset_v2.py: _pose_bin and
// POSE_MATRIX_PITCH_EDGES), so a cell that is empty here is one the swap has no reference for.
import type { FacesetMember } from '../engine/models/facesetFile';

export const TURNS = ['Left profile', 'Left', 'Front', 'Right', 'Right profile'] as const;
export const TILTS = ['Up', 'Level', 'Down'] as const;
export interface Angle { turn: number; tilt: number; name: string; count: number; best: FacesetMember | null }
export interface Portfolio { cells: Angle[]; /** Faces with no pose in the file. */ unknown: number; /** Turns with no face at any tilt. */ missing: string[] }

const turnOf = (yaw: number) => (yaw <= -65 ? 0 : yaw <= -25 ? 1 : yaw < 25 ? 2 : yaw < 65 ? 3 : 4);
const tiltOf = (pitch: number | null) => (pitch === null || Math.abs(pitch) <= 15 ? 1 : pitch > 0 ? 0 : 2);

export function portfolioOf(members: readonly FacesetMember[]): Portfolio {
  const cells: Angle[] = TILTS.flatMap((tilt, t) => TURNS.map((turn, i) => ({ turn: i, tilt: t, name: t === 1 ? turn : `${turn}, looking ${tilt.toLowerCase()}`, count: 0, best: null })));
  let unknown = 0;
  for (const m of members) {
    if (m.yaw === null) { unknown += 1; continue; }
    const cell = cells[tiltOf(m.pitch) * TURNS.length + turnOf(m.yaw)];
    cell.count += 1;
    if (!cell.best || (m.score ?? -1) > (cell.best.score ?? -1)) cell.best = m;
  }
  const posed = unknown < members.length;
  return { cells, unknown, missing: posed ? TURNS.filter((_, i) => cells.every((c) => c.turn !== i || !c.count)) : [] };
}
