"""The output route streams the bytes it verified, not a file swapped in after verification."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

BODY = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + bytes(range(256)) * 4
TAMPERED = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + bytes(range(255, -1, -1)) * 4


class VerifiedHandleTests(unittest.TestCase):
    def setUp(self):
        import api
        from fastapi.testclient import TestClient
        from roop import provenance_v2

        self.dir = tempfile.mkdtemp(prefix="verified_handle_")
        self.addCleanup(self._cleanup)
        self.path = os.path.join(self.dir, "render.mp4")
        with open(self.path, "wb") as f:
            f.write(BODY)
        key_patch = mock.patch.object(provenance_v2, "local_signing_key_path",
                                      return_value=Path(self.dir) / "test_ed25519.key")
        key_patch.start()
        self.addCleanup(key_patch.stop)
        provenance_v2.publish_local_receipt(self.path, disclosure="Synthetic test media",
                                            generator_version="test")
        orig_out = api.roop_globals.output_path
        api.roop_globals.output_path = self.dir
        self.addCleanup(setattr, api.roop_globals, "output_path", orig_out)
        self.client = TestClient(api.app)
        self.real_verify = __import__("routes_output").verify_output_provenance

    def _cleanup(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def _tamper_after_verify(self, rewrite):
        import routes_output

        def verify_then_swap(path):
            result = self.real_verify(path)
            rewrite(path)
            return result

        return mock.patch.object(routes_output, "verify_output_provenance", side_effect=verify_then_swap)

    def test_untampered_output_is_served_with_its_verified_bytes(self):
        r = self.client.get("/outputs/render.mp4")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content, BODY)

    def test_in_place_rewrite_after_verification_is_refused(self):
        def rewrite(path):
            with open(path, "r+b") as f:  # same inode, same size, different bytes
                f.write(TAMPERED)

        with self._tamper_after_verify(rewrite):
            r = self.client.get("/outputs/render.mp4")
        self.assertEqual(r.status_code, 409, r.text)
        self.assertEqual(r.json()["provenance_status"], "CONTENT_MISMATCH")
        self.assertNotIn(TAMPERED, r.content)

    def test_file_replaced_after_verification_is_refused(self):
        def replace(path):
            os.rename(path, path + ".moved")  # a moved-aside original keeps its inode
            with open(path, "wb") as f:
                f.write(TAMPERED)

        with self._tamper_after_verify(replace):
            r = self.client.get("/outputs/render.mp4")
        self.assertEqual(r.status_code, 409, r.text)
        self.assertNotIn(TAMPERED, r.content)


if __name__ == "__main__":
    unittest.main()
