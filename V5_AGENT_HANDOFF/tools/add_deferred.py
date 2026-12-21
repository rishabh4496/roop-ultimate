"""add_deferred.py <worktree> <owner_stage> <owner_role> <reason> <path>... : add DEFERRED_NOT_ACCEPTED rows for dirty tracked paths."""
import hashlib, json, os, subprocess, sys
root, stage, role, reason, paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:]
p = root + "/docs/audits/2027-v5/stage-ledger.json"
raw = open(p, "rb").read()
led = json.loads(raw.decode("utf-8"))
rt = json.dumps(led, indent=2, ensure_ascii=False)
rt = rt.replace("\n", "\r\n") if b"\r\n" in raw else rt
assert raw.decode("utf-8").rstrip("\r\n") == rt, "ledger does not round-trip"
rows = led["deferred_worktree_paths"]
was_sorted = [r["path"] for r in rows] == sorted(r["path"] for r in rows)
have = {r["path"] for r in rows}
for path in paths:
    assert path not in have, path
    mode = subprocess.check_output(["git", "ls-tree", "HEAD", path], cwd=root, text=True).split()[0]
    base = subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=root)
    cur = open(os.path.join(root, path), "rb").read()
    rows.append({"path": path, "owner_stage": stage, "owner_role": role, "reason": reason,
                 "disposition": "DEFERRED_NOT_ACCEPTED",
                 "base_state": {"kind": "file", "mode": mode, "sha256": hashlib.sha256(base).hexdigest()},
                 "worktree_state": {"kind": "file", "mode": mode, "sha256": hashlib.sha256(cur).hexdigest()}})
    print("added", path, mode)
if was_sorted:
    rows.sort(key=lambda r: r["path"])
out = json.dumps(led, indent=2, ensure_ascii=False)
crlf = b"\r\n" in raw
if crlf:
    out = out.replace("\n", "\r\n")
if raw.endswith(b"\n"):
    out += "\r\n" if crlf else "\n"
open(p, "wb").write(out.encode("utf-8"))
print("sorted" if was_sorted else "unsorted-append", len(rows))
