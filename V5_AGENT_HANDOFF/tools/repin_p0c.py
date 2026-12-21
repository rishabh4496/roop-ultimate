"""Repin ONLY the current-artifact hashes in P0C.json (lines 261,272,1115,1119); leave reviewed_* history alone."""
import hashlib, sys
root = sys.argv[1]
OLD_M = b"04339cf870925ff0723783651bdf36ec0bd90e257041d85f002dd5df6b598222"
OLD_V = b"65ee0993de97858d9ddac1e66760bf8e4fa0e9e61f3b70ac89dad0d8c248fac4"
new_m = hashlib.sha256(open(root + "/docs/audits/2027-v5/evidence/v5-stage-manifest.json", "rb").read()).hexdigest().encode()
new_v = hashlib.sha256(open(root + "/scripts/verification/validate_v5_stage_ledger.py", "rb").read()).hexdigest().encode()
p = root + "/docs/audits/2027-v5/P0C.json"
lines = open(p, "rb").read().split(b"\n")  # keeps any \r at line ends
for ln, old, new in ((261, OLD_M, new_m), (272, OLD_V, new_v), (1115, OLD_M, new_m), (1119, OLD_V, new_v)):
    i = ln - 1
    assert old in lines[i], (ln, lines[i])
    lines[i] = lines[i].replace(old, new)
open(p, "wb").write(b"\n".join(lines))
print("manifest", new_m.decode(), "\nvalidator", new_v.decode())
print("P0C.json sha256", hashlib.sha256(open(p, "rb").read()).hexdigest())
