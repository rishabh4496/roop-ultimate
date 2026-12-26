// Output URLs keep cache keys, and the engine's gated file route serves output names in both desktop and mock builds.
import { installBrowser, ok } from './unit-engine-env';

export default async function () {
  installBrowser();
  const { srcOf } = await import('../src/outputs/files');
  const base = { name: 'render one.mp4', mtime: 123, size: 456 };
  const routed = srcOf({ ...base, url: '/outputs/render one.mp4' });
  ok('output names go through the engine file route', routed.includes('/api/file?path=render%20one.mp4&v=123-456'));
  ok('other engine URLs keep their route and receive a cache key', srcOf({ ...base, url: '/api/output/source' }).endsWith('/api/output/source?v=123-456'));
};
