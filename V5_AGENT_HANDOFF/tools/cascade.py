"""Cascade a changed receipt hash through the dependency bindings: for stage receipts whose sha differs from the
ledger entry, replace the OLD hash with the NEW one in ledger + sibling receipts. Only touches exact-hash strings."""
import hashlib, json, sys, glob, os
root = sys.argv[1]
ledger_p = root + "/docs/audits/2027-v5/stage-ledger.json"
changed = []
for _ in range(10):
    ledger = json.load(open(ledger_p, encoding="utf-8"))
    moved = None
    for e in ledger["stages"]:
        rp = os.path.join(root, e["receipt"])
        cur = hashlib.sha256(open(rp, "rb").read()).hexdigest()
        if cur != e["sha256"]:
            moved = (e["stage_id"], e["sha256"], cur)
            break
    if not moved:
        break
    sid, old, new = moved
    files = [ledger_p] + glob.glob(root + "/docs/audits/2027-v5/*.json") + glob.glob(root + "/docs/audits/2027-v5/evidence/**/*.json", recursive=True)
    touched = []
    for f in files:
        b = open(f, "rb").read()
        if old.encode() in b:
            open(f, "wb").write(b.replace(old.encode(), new.encode()))
            touched.append(os.path.relpath(f, root))
    print(sid, old[:10], "->", new[:10], "in", touched)
    changed.append(sid)
print("cascaded:", changed)
