#!/usr/bin/env python3
"""Quality lock: SHA-256 digests of the files that decide which faces are swapped and with which pixels.

Build: python scripts/verification/make_quality_lock.py --matrix M --evidence E [--out OUT]
Check: python scripts/verification/make_quality_lock.py --check [--out OUT]   (exit 1 when the code moved)
Stdlib only.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = "docs/audits/2027-v5/QUALITY_LOCK.json"
DECISION_SENTENCE = ("These files decide which faces are swapped and with which pixels. "
                     "Go back through the P2-P4 quality gate before keeping the change.")

LOCKED = {
    "source": (
        "app/roop/FaceSet.py", "app/roop/faceset_v2.py", "app/roop/faceset_manager.py", "app/source_gallery.py",
    ),
    "detector": (
        "app/roop/face_util.py", "app/roop/face_detector.py", "app/roop/face_analyser.py",
        "app/roop/retinaface.py", "app/roop/retinaface_gpu_engine.py", "app/roop/yoloface.py",
        "app/roop/yunet.py", "app/roop/nms.py", "app/roop/observation_geometry.py",
        "app/roop/rescue_budget.py",
    ),
    "identity and routing": (
        "app/roop/selected_routing.py", "app/roop/target_selection.py", "app/roop/track_permission.py",
        "app/roop/procmgr_tracking.py", "app/roop/association_cost.py", "app/roop/bystander_bank.py",
        "app/roop/identity_lock.py", "app/roop/face_contact.py", "app/roop/recognition_registry.py",
        "app/roop/recognizer_adaface.py", "app/roop/artifact_registry.py", "app/roop/face_sanity.py",
        "app/roop/visibility_alignment.py", "app/roop/pose_source_selector.py", "app/roop/source_portfolio.py",
    ),
    "swapper": (
        "app/roop/swapper_contract.py", "app/roop/processors/FaceSwapInsightFace.py",
        "app/roop/processors/frame/model_registry.py", "app/roop/precision_policy.py",
        "app/roop/swap_batcher.py", "app/roop/identity_strength.py", "app/roop/appearance_conditioning.py",
    ),
    "masks and ownership": (
        "app/roop/ownership_receipt.py", "app/roop/procmgr_masking.py", "app/roop/mask_engine.py",
        "app/roop/mask_fusion.py", "app/roop/occlusion_mask.py", "app/roop/face_overlap.py",
        "app/roop/oral_cavity.py", "app/roop/mouth_custody.py", "app/roop/processors/Mask_XSeg.py",
        "app/roop/processors/Mask_Occluder.py", "app/roop/mask_roi.py", "app/roop/profile_feather.py",
        "app/roop/roto_polygons.py", "app/roop/restore_regions.py",
    ),
    "compositing": (
        "app/roop/ProcessMgr.py", "app/roop/compositor.py", "app/roop/compositing_engine.py",
        "app/roop/linear_blend.py", "app/roop/procmgr_merger.py", "app/roop/procmgr_color.py",
        "app/roop/procmgr_tiling.py", "app/roop/stage4_settings.py", "app/roop/grain_match.py",
        "app/roop/light_harmonizer.py", "app/roop/source_color.py", "app/roop/dense_warp.py",
        "app/roop/identity_detail.py", "app/roop/smart_restorer_bypass.py", "app/roop/color_grade.py",
        "app/roop/expression_fidelity.py", "app/roop/enhance_blend.py",
        "app/roop/processors/Enhance_RestoreFormerPPlus.py",
    ),
    "temporal": (
        "app/roop/temporal_generation.py", "app/roop/temporal_tracker.py", "app/roop/temporal_smoother.py",
        "app/roop/temporal_occlusion.py", "app/roop/temporal_compositing.py",
        "app/roop/procmgr_stabilization.py", "app/roop/flow_backend.py", "app/roop/flow_coast.py",
        "app/roop/scene_detector.py", "app/roop/trajectory_cache.py",
        "app/roop/one_euro.py", "app/roop/one_euro_vec.py", "app/roop/temporal_stabilizer.py",
        "app/roop/temporal_expression.py", "app/roop/temporal_smart_skip.py", "app/roop/stab_dedup.py",
    ),
    "output": (
        "app/roop/core.py", "app/roop/procmgr_batch.py", "app/roop/procmgr_runtime.py",
        "app/roop/video_stream.py", "app/roop/vfr_timing.py", "app/roop/segment_writer.py",
        "app/roop/ffmpeg_writer.py", "app/roop/finalize_output.py", "app/roop/util_ffmpeg.py",
        "app/roop/provenance.py", "app/roop/provenance_v2.py",
    ),
    "review records": (
        "app/roop/applied_face.py", "app/roop/quality_event.py", "app/roop/face_ledger.py",
    ),
    "settings and models": (
        "app/settings.py", "app/model_manifest.json", "app/requirements.txt",
    ),
}


# One scene per stratum of the challenge matrix. "turns" needs photos of real people, "talk" the drawn ones.
REQUIRED_SCENES = frozenset({"rolls", "views", "away", "crossing", "twin", "hand", "vfr cut"})


def digest(path: Path) -> str:
    # CRLF and LF checkouts of the same file must agree.
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def locked_digests(root) -> dict:
    """{path: digest} of every locked file that exists under `root`."""
    root = Path(root)
    return {rel: digest(root / rel) for paths in LOCKED.values() for rel in paths if (root / rel).is_file()}


def _head(root: Path):
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                             text=True, check=True, timeout=30)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _challenge(matrix, root):
    if matrix is None:
        return None
    path = Path(matrix)
    data = json.loads(path.read_text(encoding="utf-8"))
    settings = data.get("settings", {})
    return {
        "path": (path.resolve().relative_to(root.resolve()).as_posix()
                 if path.resolve().is_relative_to(root.resolve()) else path.name),
        "sha256": digest(path),
        "rendered_with_this_code": data.get("code") == locked_digests(root),
        "scenes_not_run": sorted(REQUIRED_SCENES - {s.get("scene") for s in data.get("scenes", [])}),
        "gpu": data.get("gpu"),
        "settings": settings,
        "settings_sha256": hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
        "models": data.get("models", {}),
        "scenes": [{"scene": s.get("scene"), "clip_sha256": s.get("clip_sha256"),
                    "hard_failures": s.get("hard_failures") or []}
                   for s in data.get("scenes", [])],
    }


def build_lock(root, matrix=None, evidence=None) -> dict:
    root = Path(root)
    files, missing = {}, []
    for group, paths in LOCKED.items():
        files[group] = {}
        for rel in paths:
            if (root / rel).is_file():
                files[group][rel] = digest(root / rel)
            else:
                missing.append(rel)
    challenge = _challenge(matrix, root)
    lock = {
        **(evidence or {}),
        "schema": "roop.quality_lock",
        "version": 2,
        "stage": "P4C",
        "source_commit": _head(root),
        "files": files,
        "missing_files": sorted(missing),
        "challenge": challenge,
    }
    # Never PASS: a lock with a missing file, no evidence, a hard failure, a scene not run or a
    # challenge rendered with other code is UNVERIFIED.
    passed = (not missing and challenge is not None and challenge["rendered_with_this_code"]
              and not challenge["scenes_not_run"]
              and not any(s["hard_failures"] for s in challenge["scenes"]) and bool(evidence))
    lock["status"] = "PASS_WITH_LIMITS" if passed else "UNVERIFIED"
    return lock


def compare(lock: dict, root) -> dict:
    """Return {group: [paths whose digest moved, or that are missing now or were missing at lock time]}."""
    root = Path(root)
    recorded_all = lock.get("files", {})
    changed = {}
    for group in {**LOCKED, **recorded_all}:
        recorded = recorded_all.get(group, {})
        moved = [rel for rel in dict.fromkeys((*LOCKED.get(group, ()), *recorded))
                 if not (root / rel).is_file() or recorded.get(rel) != digest(root / rel)]
        if moved:
            changed[group] = moved
    challenge = lock.get("challenge")
    if challenge:
        path = root / challenge["path"]
        if not path.is_file() or digest(path) != challenge["sha256"]:
            changed["challenge matrix"] = [challenge["path"]]
    return changed


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", help="challenge matrix JSON (gpu, settings, models, scenes)")
    parser.add_argument("--evidence", help="JSON file with hard_constraints, legal_route, tests, ...")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--check", action="store_true", help="compare the lock with the code and exit 1 on drift")
    args = parser.parse_args(argv)
    out = REPO_ROOT / args.out

    if args.check:
        try:
            lock = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            print(f"Quality lock unreadable: {out} ({exc})")
            return 1
        changed = compare(lock, REPO_ROOT)
        if not changed:
            print(f"Quality lock matches the code. Its status is {lock.get('status')}.")
            return 0
        for group, paths in changed.items():
            for rel in paths:
                print(f"{group}: {rel}")
        print(DECISION_SENTENCE)
        return 1

    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8")) if args.evidence else None
    lock = build_lock(REPO_ROOT, matrix=args.matrix, evidence=evidence)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(lock, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out} status={lock['status']} missing={len(lock['missing_files'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
