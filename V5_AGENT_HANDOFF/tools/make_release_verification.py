"""Write docs/audits/2027-v5/RELEASE_VERIFICATION.md from the live ledger + receipts (run from the worktree root).
python V5_AGENT_HANDOFF/tools/make_release_verification.py [--notes notes.md]
Nothing is claimed that a receipt does not record."""
import hashlib
import json
import sys
from pathlib import Path

A = Path("docs/audits/2027-v5")
ledger_path = A / "stage-ledger.json"
ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
manifest = json.loads((A / "evidence/v5-stage-manifest.json").read_text(encoding="utf-8"))
order = [s["id"] for s in manifest["stages"]]

# Compute live root lenient playbook SHA-256 dynamically instead of hardcoding.
root_playbook_candidates = [
    Path.cwd() / "roop_ultimate_2027_master_upgrade_playbook_v5.md",
    Path.cwd().parents[1] / "roop_ultimate_2027_master_upgrade_playbook_v5.md",
]
live_playbook_sha = "UNAVAILABLE"
for cand in root_playbook_candidates:
    if cand.is_file():
        live_playbook_sha = hashlib.sha256(cand.read_bytes()).hexdigest()
        break

done = {}
for e in ledger["stages"]:
    rp = Path(e["receipt"])
    if not rp.is_file():
        raise SystemExit(f"missing receipt file for {e['stage_id']}: {rp}")
    done[e["stage_id"]] = json.loads(rp.read_text(encoding="utf-8"))

notes = Path(sys.argv[sys.argv.index("--notes") + 1]).read_text(encoding="utf-8") if "--notes" in sys.argv else ""


def totals(r):
    """(passed, failed, skipped, unverified gates) from lenient `gates` or older `command_results`."""
    raw = r.get("gates") or {}
    g = [v for v in (raw.values() if isinstance(raw, dict) else []) if isinstance(v, dict)]
    runs = g if r.get("receipt_mode") == "lenient" else [c for c in r.get("command_results") or [] if isinstance(c, dict)]
    unv = sum(1 for v in g if v.get("decision") in ("UNVERIFIED", "NOT_RUN"))
    if r.get("receipt_mode") != "lenient":
        unv = sum(1 for v in (raw if isinstance(raw, list) else []) if isinstance(v, dict) and v.get("decision") in ("UNVERIFIED", "NOT_RUN"))
    return (
        sum((v.get("passed") or 0) for v in runs),
        sum((v.get("failed") or 0) for v in runs),
        sum((v.get("skipped") or 0) for v in runs),
        unv,
    )


rows, carried = [], []
for sid in order:
    r = done.get(sid)
    if r is None:
        rows.append(f"| {sid} | NOT BOUND | - | - | - | - |")
        continue
    p, f, s, u = totals(r)
    rows.append(f"| {sid} | {r.get('status', '?')} | {p} | {f} | {s} | {u} |")
    for item in r.get("carried_forward_unverified") or []:
        carried.append(f"- **{sid}**: {item if isinstance(item, str) else json.dumps(item)}")

bound = sum(1 for sid in order if sid in done)
ledger_sha = hashlib.sha256(ledger_path.read_bytes()).hexdigest()

device_matrix = """| Target profile | Shipping status | Notes |
|---|---|---|
| Windows x64, CPU-only CI / non-GPU unit baseline | **PARTIAL / PASS_WITH_LIMITS** | See P7D / P8A–P8F receipts for exact non-GPU counts and residuals; missing optional deps/weights stay explicit. |
| Windows x64, RTX 4070 Desktop 12 GB | **UNVERIFIED** | No physical 600-frame counterbalanced A/B, null control, or soak run recorded in this ledger. |
| Windows x64, RTX 3060 Laptop 6 GB | **UNVERIFIED** | Separate target; TensorRT not admitted; no physical hardware run or RSS gate closure recorded. |
| Linux / macOS / AMD / DirectML / Multi-GPU | **UNVERIFIED** | No platform-native smoke or performance evidence recorded. |
| Clean-host install / live update / publisher trust | **UNVERIFIED / BLOCKED** | No production publisher trust store/key/origin provisioned (fails closed). |"""

text = f"""# RELEASE_VERIFICATION (V5 lenient-gate edition)

Generated from `docs/audits/2027-v5/stage-ledger.json` and the stage receipts; nothing here is hand-edited.
Ledger-pinned (original) playbook SHA-256 `{ledger['playbook_sha256']}`; live root lenient playbook SHA-256 `{live_playbook_sha}`; manifest SHA-256 `{ledger['manifest_sha256']}`;
ledger SHA-256 `{ledger_sha}`.

## Release decision

**BLOCKED / UNVERIFIED for shipping.** {bound} of {len(order)} stages are bound in the ledger (`PASS`, `PASS_WITH_LIMITS`, and `PASS_CORE_WITH_OPTIONAL_BLOCKERS` are all accepted for a *stage*; a stage pass is not permission to ship). Physical RTX 4070 / RTX 3060 Laptop / CPU-only / multi-GPU runs, 600-frame counterbalanced A/B with null controls, long-run soaks, clean-host live updates, and production publisher trust remain unverified.

## Per-profile qualification matrix

{device_matrix}

## Stage table

| Stage | Receipt status | Passed | Failed | Skipped | Gates UNVERIFIED/NOT_RUN |
|---|---|---|---|---|---|
{chr(10).join(rows)}

Counts sum the gates recorded in each receipt. Receipts written before the lenient edition use their original field set.

## Carried forward (UNVERIFIED / NOT_RUN / limits)

{chr(10).join(carried) or '- none recorded'}

{notes}
"""
(A / "RELEASE_VERIFICATION.md").write_text(text, encoding="utf-8")
print("wrote", A / "RELEASE_VERIFICATION.md", "bound", bound, "of", len(order), "chars", len(text))
