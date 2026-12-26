import assert from 'node:assert/strict';
import { decorativeAllowed, stillBecause, type MotionState } from '@motion3d/motionGovernor';

export default async function (): Promise<void> {
  const cases: Array<{ state: MotionState; allowed: boolean; reason: string | null }> = [
    { state: { tier: 'cinematic', reduced: false, hidden: false, rendering: false }, allowed: true, reason: null },
    { state: { tier: 'balanced', reduced: false, hidden: false, rendering: false }, allowed: true, reason: null },
    { state: { tier: 'lite', reduced: false, hidden: false, rendering: false }, allowed: false, reason: 'Motion is set to Lite' },
    { state: { tier: 'cinematic', reduced: true, hidden: false, rendering: false }, allowed: false, reason: 'Your system asks for reduced motion' },
    { state: { tier: 'cinematic', reduced: false, hidden: true, rendering: false }, allowed: false, reason: 'The window is hidden' },
    { state: { tier: 'cinematic', reduced: false, hidden: false, rendering: true }, allowed: false, reason: 'A render is running, so the GPU is left to it' },
  ];
  for (const entry of cases) {
    assert.equal(decorativeAllowed(entry.state), entry.allowed);
    assert.equal(stillBecause(entry.state), entry.reason);
  }
}
