// Refuse missing or stale dist/ before Playwright starts serving it.
import { existsSync, readdirSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const uiRoot = join(dirname(fileURLToPath(import.meta.url)), '..');
const repoRoot = join(uiRoot, '..');

function newestMtime(path: string): number {
  if (!existsSync(path)) return 0;
  const st = statSync(path);
  if (!st.isDirectory()) return st.mtimeMs;
  let newest = 0;
  for (const entry of readdirSync(path, { withFileTypes: true })) {
    newest = Math.max(newest, newestMtime(join(path, entry.name)));
  }
  return newest;
}

export default function globalSetup(): void {
  const index = join(uiRoot, 'dist', 'index.html');
  if (!existsSync(index)) {
    throw new Error('react-ui-v3/dist is missing. Run `npm run build` in react-ui-v3 first.');
  }
  const built = statSync(index).mtimeMs;
  const inputs = [
    join(uiRoot, 'index.html'),
    join(uiRoot, 'src'),
    join(uiRoot, 'public'),
    join(repoRoot, 'react-ui', 'src'),
    join(repoRoot, 'app', 'settings.schema.json'),
  ];
  const stale = inputs.filter((p) => newestMtime(p) > built);
  if (stale.length > 0) {
    throw new Error(
      `react-ui-v3/dist is older than ${stale.join(', ')}. Run \`npm run build\` in react-ui-v3 first.`,
    );
  }
}
