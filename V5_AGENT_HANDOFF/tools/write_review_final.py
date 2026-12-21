import json, sys, datetime
root = sys.argv[1]
ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%MZ")
base = "docs/audits/2027-v5/evidence/reviews/P1B-independent-review-final-" + ts
OWNER = "P1B safe-acquisition and model-integrity owner"
C1 = ("Residual P1B limits: admission and the parser reopen a path by name (verify-to-open race, also for the re-hashed derived graphs in face_swapper.py, codeformer_w32.checked_path and "
      "onnx_batch/execution derived files); DFM uploads fail closed because the .part path is never a registry record; O_NOFOLLOW is unavailable on Windows; NativeEngine reads a mutable "
      "sidecar json only to pick primary_output; retinaface_gpu_engine silently falls back from the registry copy to the app copy (both admitted); codeformer_w32.checked_path falls back to the "
      "float64 original (now logged through degrade.swallowed).")
C2 = "Zero STRICT_FREE production artifacts are admitted; real pinned-artifact download/smoke remains UNVERIFIED."
C3 = ("Non-production or tool-only model loads still have no admission: inference_optimizer.audit_model_onnx (app/roop/inference_optimizer.py:277, test-only caller), "
      "optimized_processor.dynamic_batch_model_bytes (app/roop/optimized_processor.py:816, test-only caller), tools/bench_restorer_batch.py, tools/bench_codeformer_rf_trt.py, "
      "tools/calibrate_aux_canary_2026_12_06.py, and app/clip/clipseg.py CLIPSegMultiLabel (external general_utils.load_model, no caller in app/); "
      "aux_canary._reference_session cannot admit the derived w32 CodeFormer graph, so that canary fails open (passed=None) for the derived graph; "
      "TensorRT/ORT engine-cache deserialization inside ORT, retinaface detector engine load and tools/convert_dynamic_shapes were not traced.")
C4 = ("UI and CI limits not changed by this stage: ModelSplash.jsx:66-81 can render download_percent=100 while verifying (no verified-positive-bytes gate), the requested-vs-actual "
      "model/provider display is not evidenced in the diff, app/requirements-ci.txt installed by the python-p1b-admission CI job uses unpinned >= ranges (the P1B file is fully pinned), "
      "and the CI pytest suites were not shown to be network-free; app/sidecar_keep/setup_sidecar.py clones an unpinned git HEAD and runs pip installs.")
rec = {
    "reviewer_id": "P1BFinalReviewHaiku_" + ts,
    "writer_id": "ClaudeCode-orchestrator",
    "model": "claude-haiku subagents (effort high, read-only): lane A, lane B, lane C UI/CI, delta x3",
    "decision": "PASS_WITH_LIMITS",
    "scope": ("Final P1B read-only review across all P1B-owned paths: 22 loader files (lane A), 22 loader/download files (lane B), 11 UI/CI files (lane C), then delta reviews of the fixes made for "
              "every production NOT_ADMITTED finding: TensorRTFaceSwapper derived graph (pinned when written, re-hashed after the engine loaded it, temp dir cleaned on failure), face_util._guard_aux_models rebuild (admission before InferenceSession), "
              "codeformer_w32 derived graph (re-hash via checked_path in Enhance_CodeFormer and Enhance_UltraMax session factories), plus the earlier trt_quant source binding and "
              "trt_session_builder admission-before-onnx.load fixes. Not legal clearance, production model adoption, real-media inference or release certification."),
    "reviewed_manifest_sha256": "ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39",
    "prior_review_note": ("Review history in this session: review 1 FAIL (trt_quant source binding, onnx.load before admission) -> fixed -> delta review PASS_WITH_LIMITS; "
                          "lane A FAIL (face_util _build, Enhance_CodeFormer/UltraMax derived graph), lane B FAIL (face_swapper derived graph, codeformer_w32) -> all production findings fixed -> "
                          "delta review 2 FAIL on the codeformer re-hash timing -> checked_path added -> delta review 3 PASS_WITH_LIMITS; lane C PASS_WITH_LIMITS; an owner-requested ponytail review then led to a post-load swapper check, logged codeformer fallbacks and a face_util admission test -> delta review 4 PASS_WITH_LIMITS (its GAPs were fixed: engine release, stale comment, strict double-log). "
                          "Reviewer outputs are model reports; the orchestrator re-read the cited call sites before each fix."),
    "findings": [
        {"status": "resolved", "summary": "All production NOT_ADMITTED model loads found by the lane reviews are fixed and delta-reviewed: face_swapper.py:155-186, face_util.py:218-220, codeformer_w32.py:118-130 with Enhance_CodeFormer.py:104 and Enhance_UltraMax.py:536, trt_quant source binding, trt_session_builder admission order."},
        {"status": "carried_forward", "owner": OWNER, "target_stage": "P1C", "summary": C1},
        {"status": "carried_forward", "owner": OWNER, "target_stage": "P1C", "summary": C2},
        {"status": "carried_forward", "owner": OWNER, "target_stage": "P1C", "summary": C3},
        {"status": "carried_forward", "owner": OWNER, "target_stage": "P1C", "summary": C4},
    ],
}
open(root + "/" + base + ".json", "w", encoding="utf-8", newline="\n").write(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
md = f"""# P1B independent final review ({ts})

Reviewer: `{rec['reviewer_id']}` (writer `{rec['writer_id']}`), decision **PASS_WITH_LIMITS**.

Scope: {rec['scope']}

{rec['prior_review_note']}

## Findings
- RESOLVED: {rec['findings'][0]['summary']}
- CARRIED to P1C: {C1}
- CARRIED to P1C: {C2}
- CARRIED to P1C: {C3}
- CARRIED to P1C: {C4}

Unverified by the reviewers: nothing was executed by them. Test evidence is the orchestrator's: the P1B-*-final-<tag>.log files named in the receipt
and the supplemental log (exit 1; all 25 failing ids also fail on a clean HEAD checkout).
"""
open(root + "/" + base + ".md", "w", encoding="utf-8", newline="\n").write(md)
print(base + ".json\n" + base + ".md")
