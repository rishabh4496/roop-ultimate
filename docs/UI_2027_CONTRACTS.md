# React UI 3.0 contracts

2026-12-26. The types are the contract: `react-ui-v3/src/state/contracts.ts` and `transientStore.ts`. This page holds what a type cannot say.

## A. Transient store (`src/state/transientStore.ts`)

Everything that changes per frame lives here and is read with `transientStore.subscribe(selector, fn)` or `getState()`, never through a
React hook. Scrubbing, playback, panning, pointer parallax and telemetry must cause **0** React renders. `renderCounter.ts` counts them
when a test sets `window.__ROOP_RENDERS__ = {}`; each host calls `countRender('<Name>')` once per render.

Low-frequency data (which clip, which faces, preview pictures, zones after release) travels as props. The hosts import neither the
Studio store nor a screen, so either side can be tested alone.

`renderActive` is written by the run sync only (`src/engine/run.ts`).

## B. `/ws/frames` (`app/routes_frames.py`)

Version 1 stays byte-identical: 20-byte little-endian header (`version u8, kind u8, flags u16, stream u32, frame u32, width u32,
height u32`), then a JPEG; JSON control `live`, `play`, `credit`, `stop`. The client reuses `@engine/transport/*` and
`@engine/workers/frameDecoder.worker.ts`. A `play` message may add `"codec": "webp"`. Only then may the payload be WebP, still under
version 1 framing, with a flag bit saying so. A client that does not ask gets exactly today's bytes.

## C. `GET /api/v2/engine3d/mesh-preview` (`app/routes_engine3d_preview.py`)

Returns `MeshPreview`. Read-only and CPU-only: it never loads a model, never takes a GPU lock, never starts a fit. `mode` is `"live"`
only when the numbers came from real engine state; otherwise the deterministic built-in head with `mode: "fallback"`. Never label one
as the other. The router is exported as `router`; the orchestrator mounts it.

## D. Desktop bridge (`src/desktop/bridge.ts`, `app/routes_desktop_bridge.py`)

```ts
interface RoopDesktopBridge {
  isDesktop: boolean;
  runtime: 'tauri-v2' | 'browser';
  backendUrl: string;
  onNativeFileDrop(handler: (paths: string[]) => void): () => void;
  pickFiles(options?: { multiple?: boolean; kinds?: ('image' | 'video')[] }): Promise<string[]>;
  revealInExplorer(path: string): Promise<boolean>;
  notify(title: string, body?: string): Promise<void>;
  getBackendStatus(): Promise<{ running: boolean; url: string; pid?: number }>;
}
```

In a browser `bridge` is the fallback: `isDesktop: false`, `pickFiles` resolves `[]`, drag and drop uploads as usual.

`POST /api/v2/desktop/register-local-paths` body `{"paths": [...], "kind": "source" | "target"}`. In order: loopback client only (403);
`X-Roop-Desktop-Token` compared with `hmac.compare_digest` against `ROOP_DESKTOP_TOKEN` (401 when missing or wrong; the route
refuses everyone when the server has no token); then per path `safe_paths.is_unc`, `canonical`, existence, `kind_of_extension`,
`check_magic`, `register_root`. Video bytes are never copied. The answer lists accepted paths and, for each refusal, why.

## E. Motion governor (`src/motion3d/motionGovernor.ts`)

Decorative motion runs only through `governedLoop()`. While `renderActive`, a hidden tab, reduced motion or the Lite tier applies, no
animation frame is scheduled: zero ticks, not cheap ticks. Interactive 3D (orbiting the inspector) draws on demand from input events.

## F. Chunks and offline

`three-3d` loads only through `React.lazy`; the first page never requests it. No URL to another host anywhere in `dist/`.

## Ownership

One owner per path at a time, as the plan lists. `react-ui-v2/`, `react-ui/`, `app/ui/`, `start.js`, `start_react.js` are read-only.
