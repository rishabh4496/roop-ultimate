# Roop Ultimate Desktop (Tauri 2)

Thin offline Tauri 2 wrapper around the existing local FastAPI backend and React UI 3.0.

## Why the window navigates to `http://127.0.0.1:<port>/v3/`

React UI 3.0 is built with `base: '/v3/'` and calls same-origin `/api`, `/ws`, and `/outputs`.
If the WebView stayed on `tauri://localhost` (or `http://tauri.localhost`), it would have to
rewrite every REST, WebSocket, and media URL across the frontend and widen CORS/Origin rules
for the custom scheme.

Instead, the window opens on a dark `#0e0e0f` `about:blank` splash rendered locally with no
network requests while `backend_manager.rs` attaches to an existing backend or launches Python
on a free loopback port. Once `GET /api/ui/status` responds with HTTP 200, the window navigates
to `http://127.0.0.1:<port>/v3/`. That keeps `/api`, `/ws`, and `/outputs` strictly same-origin,
matches `vite.config.ts` and `app/api.py`, and avoids any proxy hop or URL rewriting.

Tauri IPC access is restricted via `src-tauri/capabilities/default.json` to `local: true` and
`remote.urls: ["http://127.0.0.1:*"]`, so only pages from this computer can invoke desktop commands. Tauri compares the
`Origin` header, which has no path: a pattern with `/v3/` in it never matches and blocks every command. The four app
commands are declared in `build.rs` and allowed one by one in the capability.

## Health route

`app/api.py` does not expose `/api/health`. The wrapper probes `GET /api/ui/status`, which is
a lightweight read-only route that returns JSON without loading models or touching the GPU.

## Attach vs. spawn and `ROOP_DESKTOP_TOKEN`

- **Attach mode:** if a backend already answers `GET /api/ui/status` on the configured port
  (`ROOP_API_PORT`, default `8001`), the wrapper attaches to it and does **not** spawn a second
  process. Because the wrapper did not start that backend, it has no `ROOP_DESKTOP_TOKEN`;
  `get_backend_info` returns `desktopToken: null`, native path registration is disabled, and
  the UI falls back to normal browser uploads.
- **Spawn mode:** otherwise the wrapper binds a free loopback port (preferring `ROOP_API_PORT`
  when available), generates a 32-byte CSPRNG `ROOP_DESKTOP_TOKEN`, locates `app/env` Python
  (or `ROOP_PYTHON` override), and runs `python run.py --ui react` from `app/` with the same
  environment variables as `start_react.js` (`ROOP_API_PORT`, `ROOP_GRADIO_PORT`,
  `ROOP_REACT_CLIENT=1`, `NO_ALBUMENTATIONS_UPDATE=1`, `ROOP_TEMPORAL_STEP=1`,
  `PYTHONUNBUFFERED=1`, plus `ROOP_DESKTOP_TOKEN`). `ROOP_*` lines from the repository's `ENVIRONMENT` file, such as the
  owner's model approval, are passed on too unless they are already set.

## Process lifetime

- **Windows:** the child Python process is created with `CREATE_SUSPENDED`, assigned to a
  Job Object configured with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`, and only then resumed via
  `ResumeThread`. That prevents the backend from spawning any grandchild before it belongs to
  the job. Closing the desktop app (or dropping `BackendManager` on crash/restart) closes the
  job handle and terminates the entire backend process tree.
- **POSIX:** the child is placed in its own process group (`process_group(0)`), and shutdown
  sends `SIGTERM` to `-pid`.

## Media intake contract

- **Target clips/images:** after `POST /api/v2/desktop/register-local-paths`, the backend's
  `POST /api/target/add_path` accepts local files directly without copying bytes.
- **Source images/facesets:** `app/routes_desktop_bridge.py` validates the local path first and
  hands accepted source files to `app/api.py`'s bound `source_add` handler (same checks as an
  upload; video clips are never copied). If `source_add` rejects a file, it is moved from
  `accepted` to `rejected`.

## Regenerating icons

From the repository root:

```powershell
G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe desktop-tauri/scripts/gen_icons.py
```

## Build & check

Build React UI 3.0 first, then verify or compile the desktop shell:

```powershell
cd react-ui-v3 && npm run build
cd ../desktop-tauri && npm ci && npm run tauri:check
npm run tauri:build -- --no-bundle
```
