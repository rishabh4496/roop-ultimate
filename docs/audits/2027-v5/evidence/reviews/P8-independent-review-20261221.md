# P8A–P8F Independent Read-Only Code Review — 2026-12-21

**Reviewer:** independent read-only subagent (`d97fe88f-b146-49ce-a16c-cc4986fe04f3`)  
**Worktree:** `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`  
**Verdict:** **`PASS_WITH_LIMITS`** (no safeguard weakening, no fabricated metrics, no public API breaks)

## Reviewed files (13)
- `face_engine/pipeline/provenance.py`
- `app/roop/backend_manager.py`
- `app/roop/precision_policy.py`
- `app/roop/vram_governor.py`
- `app/roop/runtime_optimizer.py`
- `app/roop/session_pool.py`
- `app/roop/sparse_range_scan.py`
- `app/roop/procmgr_batch.py`
- `app/roop/processors/graph_tune.py`
- `app/routes_autotune.py`
- `app/roop/distributed_render.py`
- `app/roop/journal.py`
- `app/project_checkpoint.py`

## Findings resolved immediately after review
1. **HIGH — `app/roop/distributed_render.py:670-672`:** Guarded `available_gb` against `None` before formatting (`"unknown"`).
2. **MEDIUM — `app/routes_autotune.py:371-375`:** Stopped `autotune_start()` from re-inserting an unadmitted `provider` back into `providers`; falls back to `providers[0]` with note.
3. **MEDIUM — `app/roop/backend_manager.py:365`:** `provider_admission()` now reports `admitted=False` when `requested="tensorrt"` and `tensorrt_allowed=False`.
4. **LOW — `app/roop/backend_manager.py:447-460`:** Locked `_DRIVER_SMI_CACHE` reads/writes under `_lock`.
5. **LOW — `app/roop/processors/graph_tune.py:276`:** Extended `_copy()` device switch guard from `device_id > 0` to `device_id >= 0`.

## Remaining carried-forward findings / caveats
- `face_engine/pipeline/provenance.py:56-62,278-281` (temp key/sidecar collision risk under concurrent cold start), `:249-259` (trailing 1–11 bytes after PNG chunks), `:336-343` (embedded video provenance signature-only when no detached sidecar).
- `app/roop/procmgr_batch.py:266,628-630,657-670` (minor logging/None-guard cleanup).
- `app/roop/journal.py:376-377` (missing `journal_schema` accepted; mismatch rejected) and `app/project_checkpoint.py:336-338` (non-Mapping items skipped in namespace check).
- `app/roop/vram_governor.py:371-376` (pre-existing Step 3 GPEN downgrade preserved for `test_vram_governor.py`).
- `app/roop/distributed_render.py` (`conservative_on_unknown=False` default for direct callers preserved for `test_distributed_render.py`; `auto` mode passes `True`).
- `app/roop/session_pool.py:751-757` (`pressure()` returns `True` when `free_mb <= 0`, clamping admission on GPU-less hosts).
- `app/roop/processors/graph_tune.py:930` (`attach_model()` lacks the empty-list guard added to `attach()`).
- **UNVERIFIED:** physical RTX 4070 / RTX 3060 Laptop / multi-GPU / CPU-only runs, 600-frame counterbalanced A/B with null controls, soaks, real-media tests, `-m gpu` / `-m perf` suites, and clean-host live update/install.
