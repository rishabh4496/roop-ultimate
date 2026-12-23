"""P1D-R2 (an omitted digest must not skip the check) and P1D-R3 (unzip never leaves the destination missing)."""
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from unittest import mock

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from roop import faceset_v2, safe_archive  # noqa: E402
from roop.faceset_v2 import METADATA_MEMBER, read_faceset_archive, write_faceset_v2  # noqa: E402
from roop.FaceSet import FaceSet  # noqa: E402
from test_faceset_v2 import _face, _image  # noqa: E402


def _rewrite(src, dst, mutate):
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dst, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == METADATA_MEMBER:
                meta = json.loads(data)
                mutate(meta)
                data = json.dumps(meta).encode()
            zout.writestr(info.filename, data)


class OmittedDigestTest(unittest.TestCase):
    def test_a_member_missing_from_a_listed_digest_table_is_rejected(self):
        fs = FaceSet()
        fs.faces = [_face(70), _face(70, pose=(0, 35, 0))]
        with tempfile.TemporaryDirectory() as td:
            good, bad = os.path.join(td, "good.fsz"), os.path.join(td, "bad.fsz")
            write_faceset_v2(good, fs, [_image(20), _image(21)], source_name="p", min_quality=0.0)
            read_faceset_archive(good)                                  # control: untouched archive reads

            def drop_one(meta):
                table = meta["integrity"]["sha256"]
                table.pop(sorted(table)[0])
            _rewrite(good, bad, drop_one)
            with self.assertRaisesRegex(ValueError, "checksum missing"):
                read_faceset_archive(bad)


class UnzipPublishTest(unittest.TestCase):
    def test_a_failure_while_replacing_leaves_the_old_file_in_place(self):
        with tempfile.TemporaryDirectory() as td:
            archive, target = os.path.join(td, "a.zip"), os.path.join(td, "out")
            os.makedirs(target)
            old = os.path.join(target, "ref.png")
            with open(old, "wb") as fh:
                fh.write(b"OLD")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("ref.png", b"NEW")
            real = os.replace
            calls = {"n": 0}

            def crash_on_publish(src, dst, *a, **k):
                if os.path.normcase(dst) == os.path.normcase(old) and calls["n"] == 0:
                    calls["n"] += 1                      # only the publish swap fails; rollback may proceed
                    raise OSError("simulated crash before the swap")
                return real(src, dst, *a, **k)
            with mock.patch.object(safe_archive.os, "replace", crash_on_publish):
                with self.assertRaises(Exception):
                    safe_archive.unzip(archive, target)
            self.assertEqual(calls["n"], 1)
            with open(old, "rb") as fh:
                self.assertEqual(fh.read(), b"OLD")                      # never missing, never half-written

    def test_a_clean_unzip_replaces_the_file(self):
        with tempfile.TemporaryDirectory() as td:
            archive, target = os.path.join(td, "a.zip"), os.path.join(td, "out")
            os.makedirs(target)
            with open(os.path.join(target, "ref.png"), "wb") as fh:
                fh.write(b"OLD")
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("ref.png", b"NEW")
            safe_archive.unzip(archive, target)
            with open(os.path.join(target, "ref.png"), "rb") as fh:
                self.assertEqual(fh.read(), b"NEW")


class HostileArchiveTest(unittest.TestCase):
    """Found by fuzzing: each of these escaped as another exception type, or was accepted."""

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.good, self.bad = os.path.join(td.name, "good.fsz"), os.path.join(td.name, "bad.fsz")
        fs = FaceSet()
        fs.faces = [_face(70)]
        write_faceset_v2(self.good, fs, [_image(20)], source_name="p", min_quality=0.0)

    def _rejected(self):
        with self.assertRaises(ValueError):
            read_faceset_archive(self.bad)

    def test_wrong_field_types(self):
        for field, value in (("version", None), ("integrity", [1]), ("identity_details", 5), ("dermal_patch", {"texture": 5})):
            _rewrite(self.good, self.bad, lambda meta: meta.__setitem__(field, value))
            with self.subTest(field=field):
                self._rejected()
        for field in ("identity", "geometry", "identity_details"):
            _rewrite(self.good, self.bad, lambda meta: meta["sources"][0].__setitem__(field, 5))
            with self.subTest(source_field=field):
                self._rejected()

    def test_deeply_nested_json(self):
        with zipfile.ZipFile(self.bad, "w") as z:
            z.writestr(METADATA_MEMBER, "[" * 100000)
        self._rejected()

    def test_corrupt_deflate_stream(self):
        with zipfile.ZipFile(self.good) as z:
            info = z.getinfo("0.png")
            start = info.header_offset + 30 + len(info.filename)
        data = bytearray(open(self.good, "rb").read())
        data[start:start + 8] = b"\xff" * 8
        with open(self.bad, "wb") as fh:
            fh.write(data)
        self._rejected()

    def test_archive_whose_directory_claims_no_members(self):
        data = bytearray(open(self.good, "rb").read())
        end = data.rindex(b"PK\x05\x06")
        data[end + 8:end + 20] = bytes(12)
        with open(self.bad, "wb") as fh:
            fh.write(data)
        self._rejected()

    def test_small_png_that_decodes_to_too_many_pixels(self):
        with mock.patch.object(faceset_v2, "MAX_REFERENCE_PIXELS", 10):
            with self.assertRaisesRegex(ValueError, "too large"):
                faceset_v2.read_faceset_reference_images(self.good)
        self.assertEqual(len(faceset_v2.read_faceset_reference_images(self.good)), 1)


if __name__ == "__main__":
    unittest.main()
