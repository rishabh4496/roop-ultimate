# V5_LEDGER_PY
"""Independent V5 stage-ledger acceptance-state oracle, not the app runtime."""
import hashlib
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SHA = re.compile(r"[0-9a-f]{64}\Z")
GIT_SHA = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})\Z")
PASS = {"PASS", "PASS_CORE_WITH_OPTIONAL_BLOCKERS"}
TERMINAL = PASS | {"FAIL", "BLOCKED", "UNVERIFIED", "NOT_APPLICABLE"}
LEVEL = {f"L{i}": i for i in range(6)}

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def checked_local_log(root, rel, expected):
    """Receipt logs in a private evidence root; reject traversal and symlinks."""
    if not isinstance(rel, str) or not rel or not isinstance(expected, str) or not SHA.fullmatch(expected):
        return False
    if "\\" in rel or ":" in rel:
        return False
    parts = rel.split("/")
    if any(p in {"", ".", ".."} for p in parts):
        return False
    root = Path(root).resolve(strict=True)
    p = root
    for item in parts:
        p = p / item
        if p.is_symlink():
            return False
    try:
        return p.is_file() and p.resolve().is_relative_to(root) and digest(p) == expected
    except (OSError, ValueError):
        return False

def validate(manifest, records, root):
    """Manifest = ordered list of {id, min_level, gates, deps}; no silent gaps.
    Returns reasons; empty list means structural acceptance only.
    """
    reasons = []
    seen = {}
    if not manifest:
        return ["empty manifest"]
    valid_ids = [m["id"] for m in manifest]
    if len(valid_ids) != len(set(valid_ids)):
        return ["duplicate manifest stage"]
    if len(records) > len(manifest):
        return ["unexpected extra records"]
    if len(records) != len(manifest):
        reasons.append("ledger incomplete")
    for pos, rec in enumerate(records):
        spec = manifest[pos]
        sid = rec.get("id")
        if sid != spec["id"]:
            reasons.append(f"{pos}: stage order mismatch")
            continue
        status = rec.get("status")
        if status not in TERMINAL:
            reasons.append(f"{sid}: nonterminal/unknown status")
            continue
        # Required stages cannot be waived via NOT_APPLICABLE.
        if status not in PASS:
            reasons.append(f"{sid}: stage not accepted ({status})")
            continue
        required = set(spec.get("deps", []))
        if pos:
            required.add(manifest[pos - 1]["id"])
        if not required.issubset(seen):
            reasons.append(f"{sid}: dependency not accepted")
        deps = rec.get("dependencies", {})
        if set(deps) != required or any(deps[k] != seen.get(k) for k in deps):
            reasons.append(f"{sid}: stale/missing dependency checkpoint")
        for key in ("base_sha", "end_sha"):
            if not GIT_SHA.fullmatch(str(rec.get(key, ""))):
                reasons.append(f"{sid}: invalid {key}")
        if pos and manifest[pos - 1]["id"] in seen and rec.get("base_sha") != seen[manifest[pos - 1]["id"]]:
            reasons.append(f"{sid}: stage is not based on last accepted checkpoint")
        if not SHA.fullmatch(str(rec.get("contract_sha256", ""))):
            reasons.append(f"{sid}: invalid contract digest")
        if not rec.get("reviewer") or rec.get("reviewer") == rec.get("writer") or rec.get("chief_approval") is not True:
            reasons.append(f"{sid}: missing independent reviewer/chief approval")
        gates = rec.get("gates", {})
        if not set(spec["gates"]).issubset(gates):
            reasons.append(f"{sid}: required gate missing")
        for gate in spec["gates"]:
            g = gates.get(gate, {})
            if g.get("decision") != "PASS":
                reasons.append(f"{sid}: failed required gate {gate}")
            if LEVEL.get(g.get("level"), -1) < LEVEL[spec["min_level"]]:
                reasons.append(f"{sid}: insufficient level for {gate}")
            if not isinstance(g.get("command"), str) or not g.get("command", "").strip() or g.get("exit") != 0:
                reasons.append(f"{sid}: missing/failed command for {gate}")
            if type(g.get("failed")) is not int or g.get("failed") != 0:
                reasons.append(f"{sid}: failed/unknown test count")
            if type(g.get("passed")) is not int or g.get("passed", 0) < 1:
                reasons.append(f"{sid}: no positive test count")
            if type(g.get("skipped")) is not int or g.get("skipped") != 0:
                reasons.append(f"{sid}: mandatory gate skipped")
            if not checked_local_log(root, g.get("log_path"), g.get("log_sha256")):
                reasons.append(f"{sid}: missing/tampered evidence log for {gate}")
        blockers = rec.get("optional_blockers", [])
        if status == "PASS" and blockers:
            reasons.append(f"{sid}: PASS with blocker")
        if status == "PASS_CORE_WITH_OPTIONAL_BLOCKERS" and (
            not blockers or any(b.get("enabled") is not False or not b.get("reason") for b in blockers)
        ):
            reasons.append(f"{sid}: optional blockers not disabled and documented")
        if not any(r.startswith(f"{sid}:") for r in reasons):
            seen[sid] = rec["end_sha"]
    return reasons

class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "evidence.txt").write_text("reference test output, synthetic only\n")
        self.manifest = [{"id": "P0A", "min_level": "L1", "gates": ["audit"]},
                         {"id": "P0B", "min_level": "L2", "gates": ["recovery"], "deps": ["P0A"]}]
        def make(sid, base, end, gate, level, deps):
            return {
                "id":sid, "status":"PASS", "base_sha":base, "end_sha":end,
                "contract_sha256":"a"*64, "dependencies":deps, "writer":"writer",
                "reviewer":"independent reviewer", "chief_approval":True,
                "optional_blockers":[], "gates":{gate:{
                    "decision":"PASS", "level":level, "command":"python -m unittest",
                    "exit":0,"passed":1,"failed":0,"skipped":0,
                    "log_path":"evidence.txt","log_sha256":digest(self.root / "evidence.txt")}}}
        self.records = [make("P0A","0"*40,"1"*40,"audit","L1",{}),
                        make("P0B","1"*40,"2"*40,"recovery","L2",{"P0A":"1"*40})]
    def check(self):
        return validate(self.manifest, self.records, self.root)
    def test_valid(self): self.assertEqual(self.check(), [])
    def test_empty(self): self.assertTrue(validate([], [], self.root))
    def test_missing_stage(self): self.records.pop(); self.assertIn("ledger incomplete", self.check())
    def test_wrong_order(self): self.records.reverse(); self.assertTrue(self.check())
    def test_stale_dependency(self):
        self.records[1]["dependencies"]["P0A"]="f"*40
        self.assertTrue(any("dependency checkpoint" in s for s in self.check()))
    def test_unverified_dependency(self):
        self.records[0]["status"]="UNVERIFIED"
        self.assertTrue(any("dependency not accepted" in s for s in self.check()))
    def test_wrong_base(self):
        self.records[1]["base_sha"]="8"*40
        self.assertTrue(any("last accepted checkpoint" in s for s in self.check()))
    def test_fake_l0_pass(self):
        self.records[1]["gates"]["recovery"]["level"]="L0"
        self.assertTrue(any("insufficient level" in s for s in self.check()))
    def test_nonzero_exit(self):
        self.records[1]["gates"]["recovery"]["exit"]=1
        self.assertTrue(any("failed command" in s for s in self.check()))
    def test_skipped(self):
        self.records[0]["gates"]["audit"]["skipped"]=1
        self.assertTrue(any("mandatory gate skipped" in s for s in self.check()))
    def test_wrong_hash(self):
        (self.root / "evidence.txt").write_text("mutated")
        self.assertTrue(any("tampered evidence" in s for s in self.check()))
    def test_path_traversal(self):
        self.records[0]["gates"]["audit"]["log_path"]="../evidence.txt"
        self.assertTrue(any("tampered evidence" in s for s in self.check()))
    def test_self_review(self):
        self.records[1]["reviewer"]="writer"
        self.assertTrue(any("independent reviewer" in s for s in self.check()))
    def test_optional_blockers_disabled(self):
        self.records[1]["status"]="PASS_CORE_WITH_OPTIONAL_BLOCKERS"
        self.records[1]["optional_blockers"]=[{"enabled":False,"reason":"No eligible artifact"}]
        self.assertEqual(self.check(), [])
    def test_optional_blocker_active(self):
        self.records[1]["status"]="PASS_CORE_WITH_OPTIONAL_BLOCKERS"
        self.records[1]["optional_blockers"]=[{"enabled":True,"reason":"No eligible artifact"}]
        self.assertTrue(any("not disabled" in s for s in self.check()))

if __name__ == "__main__":
    unittest.main()


class TestPortedLedger1(LedgerTests):
    pass
