# P3C - Engine capability routing and optional cinema or 3D slots

**Disposition:** `PASS_WITH_LIMITS`. The hash-bound receipt (`P3C.json`, 2026-12-20) and the ledger are unchanged; this file records the
follow-up of 2026-12-22 (branch `v5-p3c-engine-routing`, on top of `v5-p3b-compositing`) and is not a new receipt.
Rules, endpoint and status table: `docs/ENGINE_ROUTING.md`.

| Defect found in the running route | Before | After | Test (`app/tests/test_p3c_engine_routing.py`) |
|---|---|---|---|
| Output folder cleared before the engines load ("clear output" is on by default) | An engine that could not load still deleted the earlier results | Cleared only once every engine is ready | `RefusedEngineKeepsResults` |
| `realswap` marked loaded before its second network | With another engine loaded first, the second try ran on HyperSwap alone, labelled `realswap` | Refused every time | `RealSwapNeedsBothNetworks` |
| Hardware benchmark given an engine without a table entry | Timed `inswapper` under the requested name | Warning, not timed | `BenchmarkNeverTimesAnotherEngine` |
| 30 engine names offered with no word on which can run | - | `GET /api/models/engines` | `Inventory` |

`realswap` is the default in `app/settings.py`, and its HiFiFace files are not installed on the owner's machine. The first two defects were therefore reachable there.
Each fix was taken out in turn; its test then failed.

Contract work (L0/L1, stand-in engine only): `supports()` now also needs provider, precision, free memory and colour contract.
`adapter_host.run_adapter` enforces frame ID, time, shape, finite output, protected pixels, cancel and close.

## Gate

P3C route, contract, inventory and rights tests (11 files): 212 passed, 1 skipped, 0 failed.

Full non-GPU suite on the final code (25 parts, 5 at a time): 9,893 passed, 2 failed (`test_capability_memo`, `test_project_io_nle`). Both
files pass when run alone.

One independent read-only review could not break the new folder-clear order. Its reachable findings are fixed: an engine could reach the original
picture through a read-only view, a half-loaded second network was not released, and the registry lookup was case-sensitive. Not changed: the
adapter host has no job generation, because it hands each result straight to its caller and keeps nothing between runs. An engine that returns
an old picture under the right frame ID and time would not be caught.

## UNVERIFIED / NOT RUN

- No optional engine exists, so none was run. CanonSwap, 3DGS and DreamID-V licences are unreviewed and nothing was downloaded.
- `run_adapter` has no production caller. The 3D bridge stays off.
- No GPU render for this change. It alters error handling and the time of the folder clear; the last real render (P3B record) used the same loader.
- `engine_inventory` compares sizes, not hashes. The loader hashes.
- The React UIs do not use the endpoint. `core.dispatch_adaptive_lod` can pick another engine by face size, but no render turns it on.
