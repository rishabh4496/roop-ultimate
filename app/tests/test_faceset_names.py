"""Faceset names the user sees (found in the React UI 2.0 browser audit, 2026-12-05).

1. A cast face loaded from the library is named after its file ("raunak.fsz"). Library > Save from the
   cast offered that name, and the server added ".fsz" again: raunak.fsz.fsz.
2. The Morph Lab listed every cast face as "Source face N", although the cast knows their names.
"""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

import roop.globals as roop_globals  # noqa: E402
from routes_faceset import _slugify_faceset_name  # noqa: E402


class SaveNameDropsTheExtension(unittest.TestCase):
    def test_a_trailing_fsz_is_not_doubled(self):
        self.assertEqual(_slugify_faceset_name("raunak.fsz"), "raunak")
        self.assertEqual(_slugify_faceset_name("Mix.FSZ"), "Mix")
        self.assertEqual(_slugify_faceset_name("  riya kansal.fsz "), "riya kansal")

    def test_other_names_are_unchanged(self):
        self.assertEqual(_slugify_faceset_name("Mix A"), "Mix A")
        self.assertEqual(_slugify_faceset_name("v1.2 final"), "v1.2 final")
        self.assertEqual(_slugify_faceset_name(".fsz"), "faceset")
        self.assertEqual(_slugify_faceset_name(""), "faceset")


class MorphLabNamesTheCast(unittest.TestCase):
    def test_cast_candidates_carry_their_names(self):
        import routes_identity_lab as L
        named = SimpleNamespace(_source_path=r"G:\facesets\akansha.fsz")
        unnamed = SimpleNamespace()
        with mock.patch.object(roop_globals, "INPUT_FACESETS", [named, unnamed]), \
                mock.patch("roop.identity_algebra.faceset_identity_vector", return_value=[1.0]), \
                mock.patch("routes_faceset._library_entries", return_value=[]), \
                mock.patch.object(L.fm, "fm_faces", []):
            cands = L._candidates()
        self.assertEqual([(c["id"], c["label"]) for c in cands],
                         [("src:0", "akansha.fsz"), ("src:1", "Source face 2")])


if __name__ == "__main__":
    unittest.main()
