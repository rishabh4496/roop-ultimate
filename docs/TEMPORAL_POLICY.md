# Temporal policy

What earlier frames may do to the current one, and when they are dropped.

## Time

- Frame 0 is the first frame of this run, after a trim or a resume. Frames are in presentation order, whichever worker finishes first.
- A constant-rate clip uses `1 / fps`. A variable-rate clip uses each frame's own timestamp (`vfr_timing.frame_times`) for:
  face-geometry smoothing in the pre-pass and in the live path, and the position of a face filled in between two detections.
- Filter: first-order low-pass, `alpha = 2*pi*fc*dt / (1 + 2*pi*fc*dt)`. The cutoff `fc` (Hz) opens with movement above 3 px per frame.
  The pre-pass runs it in both directions, so it adds no lag. Each run is extended by mirroring at both ends; without that a slowly moving
  face was drawn away from its true position next to every cut.

## When the history is dropped

| Event | Face geometry | Mask and texture | Enhancer | Identity decision |
|---|---|---|---|---|
| Scene cut | dropped | dropped | dropped | new shot |
| Repeated or invalid timestamp; a step over 0.25 s (or 3 average steps, if longer) | dropped | dropped | dropped | same shot |
| Track break: missing frames, or a jump | dropped | dropped | kept up to 8 frames, less of it the longer the gap; changed areas are released | track rules |
| New clip, trim, or resumed part | dropped | dropped | dropped | new run |

## Pixels

- **An object that covers the face is never delayed.** A smoothed mask protects at least the solid inside of the current mask
  (`one_euro.keep_solid`). Only a rim of 1/64 of the crop width is still smoothed. The swap returns gradually after the object leaves.
- **Motion check.** The mask history is moved with optical flow and used only where the brightness agrees. The texture history also needs forward and
  backward flow to agree. Neither can prove what a surface is, which is why the rule above does not depend on them.
- Coasting and gap filling place geometry only. They never cross a cut, and they do not authorize a swap.

## Not covered

- Enhancer and mask strength are still set per frame, not per second.
- Coasting past the last detection counts frames, also on variable-rate clips.
- Nothing in a render calls `temporal_generation.decide_temporal_step`; it states the reset rules for tests.
