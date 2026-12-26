import { defineConfig, type Plugin, type UserConfig } from 'vite';
import react, { reactCompilerPreset } from '@vitejs/plugin-react';
import babel from '@rolldown/plugin-babel';
import { mkdirSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, relative, resolve } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const SRC = resolve(here, 'src');
const ENGINE = resolve(here, '../react-ui/src');
const SCHEMA = resolve(here, '../app/settings.schema.json');
const api = `127.0.0.1:${process.env.ROOP_API_PORT || '8001'}`;

// ROOP_COMPILER_REPORT=1: dist/compiler-report.json says which components the React Compiler memoized and why any was skipped.
type CompilerEvent = { kind: string; fnName?: string | null; detail?: unknown; reason?: string };
const report = process.env.ROOP_COMPILER_REPORT === '1' ? ([] as Array<{ file: string; kind: string; name: string | null; reason: string | null }>) : null;
const logger = {
  logEvent(file: string | null, event: CompilerEvent) {
    if (!report || !file || !/^Compile(Success|Error|Skip)$|^PipelineError$/.test(event.kind)) return;
    const detail = event.detail as { reason?: string; options?: { reason?: string } } | undefined;
    report.push({ file: relative(here, file).replaceAll('\\', '/'), kind: event.kind, name: event.fnName ?? null, reason: event.reason ?? detail?.reason ?? detail?.options?.reason ?? null });
  },
};
const compilerReport: Plugin = {
  name: 'roop-compiler-report',
  apply: 'build',
  closeBundle() {
    if (!report) return;
    const compiled = report.filter((r) => r.kind === 'CompileSuccess').length;
    const out = { compiled, total: report.length, coverage: report.length ? compiled / report.length : 0, failures: report.filter((r) => r.kind !== 'CompileSuccess') };
    mkdirSync(resolve(here, 'dist'), { recursive: true });
    writeFileSync(resolve(here, 'dist/compiler-report.json'), JSON.stringify(out, null, 2));
  },
};

// The mock backend has no V3 routes. ROOP_V3_DEV_STUBS=1 answers them here, in `npm run dev` only.
const devStubs: Plugin = {
  name: 'roop-v3-dev-stubs',
  apply: 'serve',
  async configureServer(server) {
    if (process.env.ROOP_V3_DEV_STUBS !== '1') return;
    const { meshPreviewStub } = await import('./scripts/mesh-stub.mjs');
    server.middlewares.use((req, res, next) => {
      const path = (req.url || '').split('?')[0];
      const catalog = path === '/api/models/catalog';
      if (!catalog && path !== '/api/v2/engine3d/mesh-preview' && path !== '/api/v2/desktop/register-local-paths') return next();
      const mesh = path.endsWith('mesh-preview');
      res.statusCode = mesh || catalog ? 200 : 401;
      res.setHeader('Content-Type', 'application/json');
      res.end(JSON.stringify(catalog ? { status: 'unavailable', models: {}, swappers: [], maskers: [], restorers: [] } : mesh ? meshPreviewStub() : { message: 'desktop token required' }));
    });
  },
};

const compiler = reactCompilerPreset({ logger, panicThreshold: 'none' } as Parameters<typeof reactCompilerPreset>[0]);
const proxy = {
  '/api': { target: `http://${api}`, changeOrigin: true },
  '/ws': { target: `ws://${api}`, ws: true, changeOrigin: true },
  '/outputs': { target: `http://${api}`, changeOrigin: true },
};

const config: UserConfig = {
  // app/api.py serves dist/ at /v3/. Routes are hashes, so only asset URLs carry the prefix.
  base: '/v3/',
  plugins: [react(), babel({ include: /[\\/]react-ui-v3[\\/]src[\\/].*\.tsx?(?:$|\?)/, presets: [compiler] }), compilerReport, devStubs],
  resolve: {
    alias: {
      // The engine contract is 1.0's LOGIC modules, imported and never copied (docs/UI_V2_VISUAL_AUDIT.md says why).
      '@engine': ENGINE,
      '@schema': SCHEMA,
      '@state': resolve(SRC, 'state'),
      '@viewport': resolve(SRC, 'viewport'),
      '@motion3d': resolve(SRC, 'motion3d'),
      '@desktop': resolve(SRC, 'desktop'),
    },
    dedupe: ['react', 'react-dom', 'zustand'],
  },
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            { name: 'three-3d', test: /node_modules[\\/]three[\\/]/ },
            { name: 'motion', test: /node_modules[\\/](framer-motion|motion-dom|motion-utils)[\\/]/ },
            { name: 'query', test: /node_modules[\\/]@tanstack[\\/](react-)?query/ },
            { name: 'react', test: /node_modules[\\/](react|react-dom|scheduler|zustand)[\\/]/ },
            { name: 'vendor', test: /node_modules[\\/]/ },
            { name: 'schema', test: /app[\\/]settings\.schema\.json$/ },
            { name: 'engine', test: /react-ui[\\/]src[\\/]/ },
          ],
        },
      },
    },
  },
  server: { host: '127.0.0.1', port: Number(process.env.PORT) || 5175, strictPort: false, proxy, fs: { allow: [here, ENGINE, SCHEMA] } },
  preview: { host: '127.0.0.1', port: Number(process.env.PORT) || 5175, proxy },
};
export default defineConfig(config);
