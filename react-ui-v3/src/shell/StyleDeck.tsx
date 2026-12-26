import { Contrast } from 'lucide-react';
import { useStore } from 'zustand';
import { motionStore, setMotionTier, stillBecause } from '@motion3d/motionGovernor';
import { IconButton, Popover, Segmented } from '../ui';
import { CHASSIS, TIERS } from './shellCommands';
import { setChassis, useShell } from './shellStore';

/** The chassis grey and how much moves. */
export function StyleDeck() {
  const chassis = useShell((s) => s.chassis);
  const motion = useStore(motionStore);
  const still = stillBecause(motion);
  return (
    <Popover label="Look and motion" trigger={(t) => <IconButton {...t} icon={Contrast} label="Look and motion" />}>
      {() => (
        <div className="grid w-72 gap-3 p-2">
          <Segmented layout="stack" label="Chassis" value={chassis} options={CHASSIS} onChange={setChassis} hint={chassis === 'carbon' ? 'Near black, for a dim room' : 'The 18% grey that colour is graded against'} />
          <Segmented layout="stack" label="Motion" value={motion.tier} options={TIERS} onChange={setMotionTier} hint={still ? `The 3D is still. ${still}.` : motion.tier === 'cinematic' ? 'Everything moves, with light on the cards' : 'The 3D runs at half resolution'} />
        </div>
      )}
    </Popover>
  );
}
