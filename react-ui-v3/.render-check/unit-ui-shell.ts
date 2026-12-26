// The shell without a browser: addresses, the palette's ranking, retry waits, and what counts as accepted terms.
import assert from 'node:assert/strict';
import { hrefOf, PAGE_IDS, parseRoute, travel } from '../src/shell/router';
import { rank, segments } from '../src/shell/fuzzy';
import { paletteSections, registerCommands, registeredCommands, type Command } from '../src/shell/commands';
import { waitSeconds } from '../src/shell/retry';
import { termsFrom } from '../src/shell/terms';

const cmd = (id: string, label: string, group = 'Render', extra: Partial<Command> = {}): Command => ({ id, label, group, run: () => {}, ...extra });

export default function () {
  assert.equal(PAGE_IDS.length, 10);
  assert.deepEqual(parseRoute(''), { id: 'studio', query: {} });
  assert.deepEqual(parseRoute('#/settings?q=swap_model&tab=engine'), { id: 'settings', query: { q: 'swap_model', tab: 'engine' } });
  assert.deepEqual(parseRoute('#/nowhere'), { id: 'studio', query: {} });
  assert.deepEqual(parseRoute('#/toString'), { id: 'studio', query: {} }, 'only our own names are pages');
  assert.deepEqual(parseRoute('#/model-center'), { id: 'models', query: { tab: 'readiness' } }, 'an old 2.0 address still works');
  assert.deepEqual(parseRoute('#/model-center?tab=dfm'), { id: 'models', query: { tab: 'dfm' } });
  assert.equal(hrefOf('batch'), '#/batch');
  assert.equal(hrefOf('settings', { q: 'a b', tab: undefined }), '#/settings?q=a+b');
  assert.deepEqual(parseRoute(hrefOf('settings', { q: 'a&b=c' })).query, { q: 'a&b=c' });
  assert.equal(travel('studio', 'live'), 1);
  assert.equal(travel('live', 'faces'), -1);
  assert.equal(travel('live', 'live'), 0);

  // Every word must match; the start of a word beats the middle; letters may be skipped.
  assert.equal(rank('render zebra', cmd('a', 'Start render')), null);
  assert.ok(rank('strt rnd', cmd('a', 'Start render')));
  const score = (q: string, label: string) => rank(q, cmd('x', label))?.score ?? -1;
  assert.ok(score('render', 'Render now') > score('render', 'Prerender now'));
  assert.ok(score('batch', 'Batch') > score('batch', 'Add to the batch'));
  assert.ok(rank('colour', cmd('a', 'Surround', 'Look', { keywords: ['colour'] })), 'keywords match too');
  assert.deepEqual(segments('Start render', [[0, 2], [6, 7]]).filter((s) => s.hit).map((s) => s.text), ['St', 'r']);
  assert.equal(segments('Start render', [[0, 2], [6, 7]]).map((s) => s.text).join(''), 'Start render');

  // Registering returns the way out, and the same id from two places does not list twice.
  const off = registerCommands([cmd('one', 'One'), cmd('two', 'Two')]);
  const offAgain = registerCommands([cmd('two', 'Two again')]);
  assert.deepEqual(registeredCommands().map((c) => c.label), ['One', 'Two again']);
  offAgain();
  assert.deepEqual(registeredCommands().map((c) => c.label), ['One', 'Two']);
  off();
  assert.deepEqual(registeredCommands(), []);

  const all = [cmd('go', 'Go to Batch', 'Pages'), cmd('start', 'Start render')];
  const settings = [{ key: 'swap_model', label: 'Render swapper', section: 'Swap' }];
  assert.deepEqual(paletteSections(all, '', ['start', 'gone'], settings).map((s) => [s.title, s.items.length]), [['Recent', 1], ['Pages', 1], ['Render', 1]]);
  const found = paletteSections(all, 'render', [], settings);
  assert.equal(found[0].items[0].command.id, 'start', 'an action outranks a setting of the same name');
  assert.equal(found[1].items[0].command.id, 'setting:swap_model');
  assert.deepEqual(paletteSections(all, 'zzzz', [], settings), []);

  assert.deepEqual([0, 1, 2, 3, 4, 40].map(waitSeconds), [3, 5, 8, 12, 15, 15]);

  // Anything but a clear yes keeps the gate shut.
  assert.equal(termsFrom({ acknowledged: true, text: 'T', version: '1' }).state, 'accepted');
  assert.deepEqual(termsFrom({ acknowledged: false, text: 'T', version: '1' }), { state: 'asking', text: 'T', version: '1' });
  for (const odd of [null, undefined, {}, '<html>', { acknowledged: 'yes' }, { acknowledged: false }, { acknowledged: false, text: '', version: '1' }]) {
    assert.equal(termsFrom(odd).state, 'failed', JSON.stringify(odd));
  }
}
