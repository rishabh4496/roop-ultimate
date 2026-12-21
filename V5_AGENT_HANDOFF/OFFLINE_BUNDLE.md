# Offline / portable version

Code: `<worktree>\portable\` where `<worktree>` = `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`.
User-facing instructions: `portable\README.md`. Stage: **P1C (accepted, PASS_WITH_LIMITS)**.

## What is on disk now

| Path (under portable\) | Content | Size | In git? |
|---|---|---|---|
| `run.bat`, `run.sh`, `bootstrap.py`, `README.md` | launcher code | small | tracked, modified, uncommitted |
| `wheels\` | 140 wheels + `bundle.json` (created 2026-12-20T23:30:28; Windows AMD64, Python 3.10.18, NVIDIA; 185 file hashes) | 5.3 GB | **ignored** |
| `vendor\` | `uv-x86_64-pc-windows-msvc.zip`, `ffmpeg-8.1.2-essentials_build.zip` | 125 MB | **ignored** |
| `runtime\` | installed uv, CPython 3.10, venv, cache, FFmpeg | 9.7 GB | **ignored** |

`wheels\`, `vendor\` and `runtime\` exist **only on this machine**. Deleting the worktree deletes them.

## Commands (run from the worktree)

Build the bundle (needs internet and Node 20+):

```powershell
portable\run.bat --build-bundle
```

Install from the bundle with no network:

```powershell
portable\run.bat --setup-only --offline
```

Start the app:

```powershell
portable\run.bat
```

## Behaviour

- If `portable\wheels\bundle.json` exists, `run.bat` / `run.sh` are **offline by default**. `--online`
  overrides; `--offline` forces.
- To move to another PC copy the repository folder with `portable\wheels`, `portable\vendor` and
  `portable\runtime\python`; leave out `portable\runtime\venv` (not relocatable, rebuilt on the target).
- **Models are not in the bundle.** They are in `G:\pinokio\api\roop-ultimate\app\models` (8.1 GB, main
  checkout). The worktree's `app\models` is nearly empty; copy them across or let the splash download them
  on a connected first start.

## Verified

- `portable\run.bat --build-bundle` exit 0 (`docs/audits/2027-v5/evidence/logs/P1C-bundle-build-rebuild-20261220.log`).
- `portable\run.bat --setup-only --offline` exit 0 on this PC (RTX 4070), providers TensorRT / CUDA / CPU
  reported (`P1C-portable-windows-20261220T180921Z.log`).
- SBOM: `docs/audits/2027-v5/evidence/P1C-bundle-sbom.cdx.json` (CycloneDX, 140 wheels + 2 archives).

## NOT verified

- Starting the app or rendering from the bundle.
- A clean second machine, Linux, macOS, RTX 3060 / 6 GB cards.
- The code changes made after P1C was accepted (stabiliser restore etc.) under the portable runtime.

## Carried limits (to P8G; the owner has NOT accepted them)

- macOS FFmpeg archives are pinned trust-on-first-use.
- `start_react.js` has an unguarded `npm ci` repair / numpy step.
- `--extra-index-url` mixes indexes; no hash-locked dependency closure.
- The installer manifest does not compare the repository commit.
