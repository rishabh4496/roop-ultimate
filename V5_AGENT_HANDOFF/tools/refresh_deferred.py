"""Refresh deferred_worktree_paths[*].worktree_state.sha256 for the paths named on argv (explicit allow-list only)."""
import hashlib, json, os, sys
root = sys.argv[1]
allow = set(a.replace("\\", "/") for a in sys.argv[2:])
p = root + "/docs/audits/2027-v5/stage-ledger.json"
raw = open(p, "rb").read()
led = json.loads(raw.decode("utf-8"))
_rt = json.dumps(led, indent=2, ensure_ascii=False)
_rt = _rt.replace("\n", "\r\n") if b"\r\n" in raw else _rt
assert raw.decode("utf-8").rstrip("\r\n") == _rt, "ledger does not round-trip byte-exactly; refusing"
n = 0
for rec in led["deferred_worktree_paths"]:
    if rec["path"] not in allow:
        continue
    ws = rec["worktree_state"]
    assert ws and ws["kind"] == "file", rec["path"]
    cur = hashlib.sha256(open(os.path.join(root, rec["path"]), "rb").read()).hexdigest()
    if cur != ws["sha256"]:
        print("refresh", rec["path"], ws["sha256"][:10], "->", cur[:10])
        ws["sha256"] = cur
        n += 1
missing = allow - {r["path"] for r in led["deferred_worktree_paths"]}
if missing:
    print("NOT in deferred list:", sorted(missing))
crlf = b"\r\n" in raw
out = json.dumps(led, indent=2, ensure_ascii=False)
if crlf:
    out = out.replace("\n", "\r\n")
if raw.endswith(b"\n"):
    out += "\r\n" if crlf else "\n"
open(p, "wb").write(out.encode("utf-8"))
print("updated", n)
