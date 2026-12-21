# V5_LICENSE_PY
from dataclasses import dataclass
import hashlib
import re
import unittest

@dataclass(frozen=True)
class Artifact:
    digest: str
    size: int
    rights: str = "STRICT_FREE"
    anonymous: bool = True
    deps: tuple = ()

def strict_closure(nodes, root):
    """Model ledger oracle only; documentary rights supplied by prior review."""
    visiting, done, by_digest = set(), set(), {}
    def visit(k):
        if k in visiting:
            raise ValueError("cycle")
        if k in done:
            return
        if k not in nodes:
            raise ValueError("unknown dependency")
        n = nodes[k]
        if n.rights != "STRICT_FREE" or not n.anonymous:
            raise ValueError("not admitted")
        if type(n.size) is not int or n.size <= 0 or not re.fullmatch("[0-9a-f]{64}", n.digest):
            raise ValueError("invalid content pin")
        if n.digest in by_digest and by_digest[n.digest] != n.size:
            raise ValueError("conflicting size")
        by_digest[n.digest] = n.size
        visiting.add(k)
        for d in n.deps:
            visit(d)
        visiting.remove(k)
        done.add(k)
    visit(root)
    return done, sum(by_digest.values())

def payload_matches(payload, expected_size, expected_digest):
    # This checks byte integrity only; signer authenticity is a separate check.
    return len(payload) == expected_size and hashlib.sha256(payload).hexdigest() == expected_digest

class RegistryOracles(unittest.TestCase):
    def test_digest_deduplicates_alias_bytes(self):
        x = Artifact("a"*64, 7)
        nodes = {"asset": x, "alias": x, "root":Artifact("b"*64, 3, deps=("asset","alias"))}
        self.assertEqual(strict_closure(nodes, "root"), ({"asset","alias","root"},10))
    def test_restricted_transitive_block(self):
        nodes={"root":Artifact("a"*64,3,deps=("pretrained",)), "pretrained":Artifact("b"*64,7,"OPTIONAL_RESTRICTED")}
        with self.assertRaisesRegex(ValueError,"not admitted"):
            strict_closure(nodes,"root")
    def test_access_gate_block(self):
        with self.assertRaisesRegex(ValueError,"not admitted"):
            strict_closure({"a":Artifact("a"*64,3,anonymous=False)},"a")
    def test_cycle_block(self):
        with self.assertRaisesRegex(ValueError,"cycle"):
            strict_closure({"a":Artifact("a"*64,3,deps=("a",))},"a")
    def test_unknown_dep(self):
        with self.assertRaisesRegex(ValueError,"unknown"):
            strict_closure({"a":Artifact("a"*64,3,deps=("missing",))},"a")
    def test_inconsistent_metadata(self):
        with self.assertRaisesRegex(ValueError,"conflicting size"):
            strict_closure({"a":Artifact("a"*64,3,deps=("b",)), "b":Artifact("a"*64,7)},"a")
    def test_no_pin(self):
        with self.assertRaisesRegex(ValueError,"invalid content pin"):
            strict_closure({"a":Artifact("",3)},"a")
    def test_substituted_content_equal_length(self):
        original=b"synthetic-fixture"
        digest=hashlib.sha256(original).hexdigest()
        self.assertTrue(payload_matches(original,len(original),digest))
        self.assertFalse(payload_matches(b"synthetic-fixturE",len(original),digest))
    def test_truncation_and_wrong_digest(self):
        original=b"x"*50
        digest=hashlib.sha256(original).hexdigest()
        self.assertFalse(payload_matches(original[:-1],len(original),digest))
        self.assertFalse(payload_matches(original,len(original),"0"*64))

if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestPortedLicense1(RegistryOracles):
    pass
