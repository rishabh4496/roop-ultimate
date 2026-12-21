# P1A independent review — 2026-12-20 03:45 UTC

**Decision:** `PASS_WITH_LIMITS` for the P1A inventory and policy stage only. The candidate report, four check records, rights overlay and manifest were read from the pinned worktree. Their reviewed hashes are recorded in the companion JSON.

## Basis

The manifest's five required checks and two mandatory commands match the current four completed check records and hash-bound logs; the independent-review check remains to be integrated. The registry has 126 records (103 `BLOCKED_UNKNOWN`, 15 `BLOCKED_INCOMPATIBLE`, 8 `CANDIDATE`), zero `STRICT_FREE`, and zero acquisition URLs. The census has 324 matching lines, 96 raw unique paths and 95 after excluding generated `app/--help`. The counts and focused test summaries match the logs.

The P1A playbook states that PASS means the inventory and policy are complete; it does not require a positive grant for every artifact. It separately says the strict face-swap core stays blocked without a complete, legitimately permissive and compatible swapper/recognizer closure. The present candidate preserves that distinction. The unresolved dependency records do not support a qualified closure, installation or release claim.

Official-source spot checks support the conservative dispositions: the [InsightFace license section](https://github.com/deepinsight/insightface#license) distinguishes code terms from model/training-data terms and points to separate licensing for inswapper/Buffalo; the [CodeFormer repository](https://github.com/sczhou/CodeFormer) identifies NTU S-Lab License 1.0; the [SAM 2 README](https://github.com/facebookresearch/sam2) states Apache 2.0 for checkpoints and code, but does not establish this app's exact-byte/runtime qualification; the [FaceFusion model repository](https://huggingface.co/facefusion/models-3.3.0) currently has no model card or displayed license.

## Findings carried forward

- MuseTalk and KEEP repository/package/checkpoint closure, arbitrary Tile Diffusion bundles, and runtime/FFmpeg platform closure remain unresolved and blocked. P1A may accept their inventory as explicitly unresolved; strict availability remains blocked until P1B/P1C/P7C qualify the relevant closures.
- `app/roop/recognition_registry.py` still has a direct `requests.get()` acquisition path with no rights-overlay admission check. The crosswalk accurately states that this path is mapped but not technically blocked. P1B must close and test it before strict-free release.

The current limitations state both findings, and the companion JSON assigns them to the sequential P1B owner. No external asset was downloaded, no app runtime or inference was tested, and no legal or release certification is made. Final P1A acceptance still requires integration of this review and a passing whole-prefix ledger validator.
