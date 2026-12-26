// Where an audition track should be for the frame on screen.

/** Seconds into the audio heard at `frame`; negative = the track has not started yet. Positive offset = heard later. */
export function auditionTime(frame: number, fps: number, offsetMs = 0): number {
  const rate = fps > 0 ? fps : 30;
  return Math.max(0, (frame || 1) - 1) / rate - (Number(offsetMs) || 0) / 1000;
}

/** The frame a playback started at `from` has reached after `elapsedMs`, never past `end`. */
export function playbackFrame(from: number, elapsedMs: number, fps: number, end: number): number {
  const rate = fps > 0 ? fps : 30;
  return Math.min(end, from + Math.round((elapsedMs / 1000) * rate));
}
