# Engine routing

Which engine a render uses, and what happens when it cannot run.

## Rules

- **The requested engine runs, or the job is refused.** `model_registry.resolve_swap_model_key` rejects unknown names.
  `utilities.conditional_download` rejects files that are missing, unapproved or altered, and never downloads during a render. No other engine is started instead.
- **Every network counts.** `realswap` is HyperSwap plus HiFiFace. If either cannot load, the engine is released and the next try is refused too.
- **A refusal costs nothing.** "Clear output folder before each run" happens only after every engine of the run has loaded (`on_engines_ready` in `core.batch_process_regular`).
- **Provider is not engine.** The same network may fall back from TensorRT to CUDA or CPU. The provider it really got is in `load_history`.

## `GET /api/models/engines`

Read-only. It checks names, paths, sizes and approvals; it loads nothing and hashes nothing.

| Field | Meaning |
|---|---|
| `swap_engines[]` | `name`, `state` (`ready` or `unavailable`), `reason`, and `files[]` with each file's `state`, `rights` and expected `sha256` |
| `load_history[]` | Swap engines loaded since the app started, with provider and precision. Not "loaded now" |
| `optional_engines[]` | Research slots with licence status and reason |
| `geometry_bridge` | `requested`, `active` (always false today), `engine`, `reason` |

`rights` is `STRICT_FREE` (approved in `app/artifact_registry.json`), `OWNER_LOCAL` (approved on this machine through
`ROOP_OWNER_LOCAL_RIGHTS`), or the registry's reason for blocking. `ready` can still be refused at load if the file's bytes do not match.

`/api/meta` still lists every engine name in `swap_models`. The React UIs do not read this endpoint yet, so they still offer engines that cannot run.

## Status

| Engine | State | Licence | Limits |
|---|---|---|---|
| Table swappers (30 names) | Per machine, see the endpoint | No file is `STRICT_FREE` today | Memory is planned by `vram_governor`; one render at a time |
| DFM models | Blocked | No exact approval | - |
| CanonSwap, 3DGS, DreamID-V | Unavailable, no adapter | `UNREVIEWED` | Never measured |
| 3D geometry bridge | Never active | No licensed head asset, UV map or calibrated shot (`docs/3dmm_stage_status.md`) | - |

## Adding an optional engine

1. Review the licence of the code, every checkpoint and every dependency. Then fill in its `EngineSlot` in `engine3d/capabilities.py`: licence,
   visibility tiers, permissions, qualified `(provider, precision)` pairs, colour contracts and measured memory. An empty field refuses.
2. Implement `EngineAdapter` (`prepare`, `render`, `close`) and run it only through `engine3d/adapter_host.run_adapter`. That checks `supports()`
   first, passes read-only input, stops on cancel and always closes the engine. An output with the wrong frame ID, time, shape or type, or with a
   non-finite value, becomes the untouched plate. Protected pixels are always the plate's own.
3. Connect it inside the existing job, so its output goes through the same ledger and finalize step.

Nothing in the app calls `run_adapter` yet. It is tested with a stand-in engine only.
