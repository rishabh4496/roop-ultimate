import { ok } from './unit-engine-env';

export default async function () {
  const { awayText } = await import('../src/engine/run');
  ok('online engine is not marked away', awayText({ online: true, stalled: false }) === null);
  ok('timed out engine reports model loading', awayText({ online: false, stalled: true })?.includes('busy') === true);
  ok('offline engine reports no response', awayText({ online: false, stalled: false })?.includes('not answering') === true);
}
