"""add_deferred_untracked.py <worktree> <owner_stage> <owner_role> <reason> <path>...
Add DEFERRED_NOT_ACCEPTED rows for NEW (untracked) files: base_state is null, mode 100644."""
import hashlib, json, sys
root, stage, role, reason, paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
p = root + "/docs/audits/2027-v5/stage-ledger.json"
raw = open(p, "rb").read()
led = json.loads(raw.decode("utf-8"))
rows = led["deferred_worktree_paths"]
have = {r["path"] for r in rows}
for path in paths:
    assert path not in have, path
    cur = hashlib.sha256(open(root + "/" + path, "rb").read()).hexdigest()
    rows.append({"path": path, "owner_stage": stage, "owner_role": role, "reason": reason,
                 "disposition": "DEFERRED_NOT_ACCEPTED", "base_state": None,
                 "worktree_state": {"kind": "file", "mode": "100644", "sha256": cur}})
rows.sort(key=lambda r: r["path"])
out = json.dumps(led, indent=2, ensure_ascii=False)
crlf = b"\r\n" in raw
if crlf:
    out = out.replace("\n", "\r\n")
if raw.endswith(b"\n"):
    out += "\r\n" if crlf else "\n"
open(p, "wb").write(out.encode("utf-8"))
print("added", len(paths))
