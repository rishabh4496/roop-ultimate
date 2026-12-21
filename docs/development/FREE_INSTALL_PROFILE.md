# Free-install profile: P1A policy contract

**Status:** P1A is accepted as `PASS_WITH_LIMITS` for inventory/policy scope; this is not strict-free release certification. Snapshot 2026-12-20. See the [P1A stage report](../audits/2027-v5/P1A.md), [V5 artifact rights register](../audits/V5_ARTIFACT_RIGHTS_REGISTER.md), machine-readable [artifact rights overlay](../../app/artifact_registry.json), [P1A rights-source evidence](../audits/2027-v5/evidence/P1A-rights-primary-sources.md), and [P1A runtime/license evidence](../audits/2027-v5/evidence/P1A-runtime-license-sources.md). No package/model was installed or fetched and no model bytes, user files, or inference were tested for this profile.

## Current P1A checkpoint — 2026-12-20 03:30 UTC

P0A–P0D and P1A are accepted (`PASS_WITH_LIMITS`); final prefix validation reports `valid=true`, no errors and `next_stage=P1B`. The current rights overlay has 126 records: 103 `BLOCKED_UNKNOWN`, 15 `BLOCKED_INCOMPATIBLE`, 8 `CANDIDATE`, zero `STRICT_FREE`, and zero acquisition URLs. The exact P1A model command passed 67 tests; the loader census exited 0 with 324 matches across 96 raw unique paths (95 after excluding generated `app/--help`). Supplemental registry closure, DFM adapter and DFM readiness tests passed 19, 11 and 3 (16 deselected).

This inventory does not establish permission, exact bytes, runtime closure or a working strict-free swap chain. MuseTalk, KEEP, arbitrary Tile Diffusion and platform package closures remain blocked/unqualified. The current recognition resolver has a direct `requests.get()` route without rights-overlay admission; it is mapped but not technically blocked. P1B must fix and test enforcement before strict-free release. The full light suite remains a baseline failure with 25 collection errors caused by tracked tests importing modules absent from the pinned tree. No package/model install or inference was run.

## Previous P1A checkpoint — 2026-12-20 02:51 UTC (superseded)

P0A–P0D remain accepted (`PASS_WITH_LIMITS`); `stage-ledger.json` still points to P1A. No P1A receipt, five required check records, or accepted independent review exists. The current rights overlay contains 112 records: 89 `BLOCKED_UNKNOWN`, 15 `BLOCKED_INCOMPATIBLE`, and 8 `CANDIDATE`; it has zero `STRICT_FREE` admissions and zero acquisition URLs. A blocked strict swap chain is an explicit product limitation; it does not by itself prevent an inventory-stage PASS, but the P1A dependency-closure gate is not yet proven.

The latest candidate records now map recognition aliases, MuseTalk components, CLIPSeg’s ViT-B/16 plus `rd64-uni-refined.pth`, KEEP, FastSAM, MobileSAM, face occluder, Wav2Lip, production RetinaFace 10G, the app SAM2 directory, YOLOFace/XSeg3 source declarations, and dynamic Tile Diffusion. An independent re-review verified those mappings but found remaining unresolved closures for MuseTalk’s repository/package assets, KEEP’s source and package environment, and arbitrary Tile Diffusion bundles. Do not treat record presence or source-declared metadata as verified rights, bytes, or a closed dependency graph.

Current evidence: the exact mandatory P1A model-test command exits 2 during collection because `onnx` and `insightface` are absent from the available Python 3.10 environment; this is unverified test evidence, not a demonstrated source regression. The mandatory loader census exits 0 but is static. The supplemental focused rights suite passes 29 tests, including paid/account gating, restricted grants, unsupported/not-supported platforms, alias denial, and non-mutation; pytest emits an ignored pyreadline teardown OSError after the passing summary. No package install, model download, app runtime, media render, or hardware check was performed.

No P1A receipt or check artifacts were created. Keep P1B unaccepted. Resolve the remaining closure records, run the exact mandatory command in an already available rights-compliant test environment, obtain a review against the frozen candidate, then create a receipt only if all manifest gates are evidenced. Mixed-stage `utilities.py` and `model_integrity.py` ownership remains unresolved.

## Meaning of “free”

The goal is a GitHub-installable workstation profile with no subscription, paid API key, required per-use software fee, credentials, or access-control workaround in its qualified default software/artifact closure. “Free download” is not public domain, a copyright waiver, proof of commercial-use rights, or proof of redistribution rights. Hardware/computer/GPU, OS, internet, power, storage, cooling and maintenance costs are excluded. Patent/codec obligations remain jurisdiction- and build-specific.

The application is inherited AGPL-3.0. Preserve LICENSE, attribution, notices and changes; meet conveyance/corresponding-source requirements, including network-use obligations where applicable. The AGPL on app code does not grant rights to model weights, datasets, software dependencies, or vendor SDKs.

For **each artifact**, record separately: (1) upstream code license, (2) exact checkpoint/model grant, (3) training-data provenance and conditions, (4) personal/non-commercial/commercial use, (5) redistribution and modification permission, (6) zero-fee/account/anonymous-access facts, (7) notices, dependencies, platform/byte identity, and tests. Use explicit `null`, `UNVERIFIED`, `BLOCKED`, `NOT_RUN` where evidence is absent. Do not infer a permission from availability, a mirror, a file suffix, code license, sidecar digest, model conversion, or local presence.

## Admission tiers

* **`STRICT_FREE`** — exact model/artifact and complete closure have positive evidence of zero-fee software dependencies, public anonymous access, intended legitimate personal and commercial use, redistribution/modification permissions needed by the distribution, compatible notices, training-data conditions, exact bytes/revision, and current platform/install qualification. No unqualified dependency. This is an admission condition, not a claim that every item can qualify.
* **`OPTIONAL_RESTRICTED`** — separate, explicit user-provided or explicit acquisition path only where authoritative terms for the exact artifact cover that user's intended use. Never fetch silently, bypass accounts/terms, or assume a user's possession authorizes redistribution. If no explicit permission route is established, leave blocked.
* **`BLOCKED_UNKNOWN`** — rights, lineage, identity, dependencies, access/cost or platform qualification unresolved.
* **`BLOCKED_PAID_OR_GATED`** — known paid or credential/access gate without a qualified permitted route.
* **`BLOCKED_INCOMPATIBLE`** — known incompatible license, use restriction, artifact mismatch or dependency.
* **`CANDIDATE`** — research-only; not fetchable or selectable as a production dependency.

Do not apply a family-level label to every variant. A genuinely empty dependency closure (e.g., code-only component) is `NOT_APPLICABLE`, not “verified free”; still audit code license, notices and runtime dependencies.

## Current profile result

No face-swap + matching recognition-embedding chain has evidence to meet `STRICT_FREE`. The strict swap core is **BLOCKED**, not replaced with a no-op and not represented as a functioning swapper. Existing app feature names/configuration and owner files remain intact; strict admission must disable an unqualified feature rather than delete/overwrite it. Optional lawful compatibility is only possible after exact terms are documented. No incompatible embedding coercion (e.g., SFace 128-D into a 512-D swapper), paid API, mirror that strips restrictions, hidden fallback, or access-gate bypass is permitted.

In particular, the HyperSwap/Alpha entry stays **BLOCKED**: `NOTICE.md` says FaceFusion model terms are research/non-commercial while `roop_3d/audit/model_and_license_register.csv` claims commercial permission for HyperSwap. Until exact permission from the checkpoint rights holder resolves the discrepancy and suspicious digest/identity declarations are reconciled, use the restrictive blocked status. Do not infer permission from HF listing or local possession. InsightFace weights have a non-commercial research restriction; CodeFormer terms are non-commercial absent a separate grant; GPEN lacks an affirmative commercial grant; VisoMaster GPL-3.0 code does not license its separate assets. The per-source notes explain remaining evidence needs.

**An inventory PASS is not a model PASS.** P1A may pass as a complete inventory/policy deliverable while the strict swap core remains blocked. This document and registry do not claim P1A complete, a qualified install, validated hardware, or all models safe/usable.

## Dependency and size rules

For a feature `f`, calculate `C(f) = {f} ∪ ⋃ C(d)` for every declared dependency. Fail closed on unknown nodes, cycles, dangling/ambiguous aliases, duplicate paths with different identity, mismatched size/hash/signature, unqualified licenses/provenance, incompatible embedding/contracts, unsupported platform, or unqualified runtime dependencies. A model, converter, recognizer, config, tensor shard, tokenizer, exporter, native library, or lazily fetched asset is part of the closure if its consumer needs it.

For verified content IDs `h` (digest), estimate downloaded bytes only once per identical digest: `B_unique = Σ size(h)` over the unique digest closure. If digest identity is unknown, do not deduplicate. If two declarations share a digest but disagree on size/signature/rights, block and reconcile; even identical bytes do not transfer rights. Disk planning adds staging, unpacked size, backup, planned outputs and safe reserve. `null`/unknown sizes are not zero.

## Qualification ladder / offline boundary

1. Obtain a dated authoritative grant and immutable artifact/release revision; separate code, weights and training-data terms.
2. Resolve anonymous/account/fee access and redistribution conditions without bypassing them.
3. Clean-environment acquisition only after authorization; verify exact size, SHA-256 and signature/attestation if available.
4. Inspect graph/opset/config/tokenizer/native dependencies, exporter lineage, notices and rights closure.
5. Authorized synthetic-input smoke test, then separate hardware/quality acceptance on each claimed platform.
6. Record results and platform/runtime identity. No network access to acquire/resolve artifacts while processing a provisioned offline job.

Static source review, a registry hash field, paper/model card, public file listing, successful import, or static call-site census is not a substitute for any step above. The present P1A work stops at static inventory.

## Distribution/runtime rules

* Keep the baseline vendor-neutral and no-fee once its exact dependencies are qualified; do not make CUDA/TensorRT mandatory. Optional accelerators need version-specific EULA, redistributable schedule, exact payload identities, notices and access/cost review. NVIDIA availability does not imply a free/open SDK license.
* Python package ranges, platform markers, `--no-deps`, online `uv` resolution, vendor indexes, unpinned optional wheels, and the `npm install --legacy-peer-deps` fallback prevent a locked closure claim. Qualify each target OS/architecture/Python ABI/provider with exact wheel filenames, versions, sources, SHA-256, licenses/native payloads and an SPDX/CycloneDX SBOM before calling it reproducible or strict-free.
* Portable mode requires the supplied wheelhouse to operate offline; the source tree does not contain a complete signed/hash-qualified wheelhouse. Pin `uv` version and artifact hash/provenance before bundling it.
* Do not redistribute portable FFmpeg until the exact archive and executable hashes, source revision, build/configure flags, full dependency licenses/notices, corresponding source obligations, and codec/patent review are recorded. `ROOP_FFMPEG_URL` overrides and PATH discovery are not provenance.
* Review model loader/prewarm routes beyond `app/model_manifest.json`; legacy `required` flags are not license approvals. Block unqualified assets in strict profile even if an optional user path supports a permitted use.
* User-supplied `.dfm` files are not exempt: import/format checks do not establish license, training provenance, intended-use permission or distribution rights. The current dynamic DFM class is blocked at upload, discovery and direct-load boundaries because no exact artifact is qualified; existing files are left untouched. Do not delete/modify imported data during profile enforcement.

## Evidence, ownership and limitations

Use `app/artifact_registry.json` as a versioned **rights overlay**. Keep `app/model_manifest.json`, `app/roop/recognition_registry.py`, `app/roop/processors/FaceSwapInsightFace.py`, and `face_engine/models/zoo.py` as their existing loader identities until a separately scoped migration reconciles them; never create a second competing runtime registry. Provenance links in the overlay are references, never installer download URLs.

Open evidence needs include exact model/checkpoint grants and training-data lineage, the HyperSwap/NOTICE-vs-CSV conflict, suspected model digest anomalies, per-asset immutable source revision/size/hash/signature, transitive model and DFM closure, platform-resolved Python/Node/native dependency SBOMs, TensorRT/CUDA rights and access, FFmpeg build/source/codec review, `uv` provenance, offline wheelhouse qualification, and actual authorized platform/quality tests. This inventory made no downloads or installations, performed no model-byte tests or inference, ran no stage receipt, and did not claim completion.
