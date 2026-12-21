// The opt-in detent click: a short Web Audio blip, muted unless the user turns it on. The context is
// created on the first call, which always comes from a click, so browsers allow it to start.
import { useFxStore } from './fxStore';

let ctx = null;

export function playDetent() {
  if (!useFxStore.getState().detentAudio) return;
  try {
    ctx ??= new (window.AudioContext || window.webkitAudioContext)();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const t = ctx.currentTime;
    osc.frequency.value = 1800;
    gain.gain.setValueAtTime(0.04, t);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.012);
    osc.connect(gain).connect(ctx.destination);
    osc.start(t);
    osc.stop(t + 0.015);
  } catch { /* no audio device: the click is silent, the action is unaffected */ }
}
