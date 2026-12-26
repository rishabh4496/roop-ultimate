import { peopleOf, type Person } from '../engine/models/people';
import { useStudio } from '../engine/studio';

/** The people of the open clip, in capture order. */
export function usePeople(): Person[] {
  const targetPersonIds = useStudio((s) => s.targetPersonIds);
  const targetGroups = useStudio((s) => s.targetGroups);
  const targetNames = useStudio((s) => s.targetNames);
  const targetFacesInfo = useStudio((s) => s.targetFacesInfo);
  const targetFaces = useStudio((s) => s.targetFaces);
  return peopleOf({ targetPersonIds, targetGroups, targetNames, targetFacesInfo, targetFaces });
}
