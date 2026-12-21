"""P6D exact PTS rescale, tie policy, audio sample count, display metadata, export receipt."""
import os
import sys
import unittest
from fractions import Fraction

APP = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, APP)

from roop import pts_rescale as pr  # noqa: E402

SHA = "b" * 64


class RescaleTests(unittest.TestCase):
    def test_exact_ntsc_rescale(self):
        # src tick 1/30000 s, dst tick 1/90000 s: one src tick is exactly 3 dst ticks
        self.assertEqual(pr.rescale_pts(1, Fraction(1, 30000), Fraction(1, 90000)), 3)
        self.assertEqual(pr.rescale_pts(10, Fraction(1, 30000), Fraction(1, 90000)), 30)

    def test_tie_policies(self):
        # 1 tick of 1/2 -> 1/1 is 0.5: half_even -> 0, half_up -> 1
        self.assertEqual(pr.rescale_pts(1, Fraction(1, 2), Fraction(1, 1), "half_even"), 0)
        self.assertEqual(pr.rescale_pts(1, Fraction(1, 2), Fraction(1, 1), "half_up"), 1)
        self.assertEqual(pr.rescale_pts(3, Fraction(1, 2), Fraction(1, 1), "half_even"), 2)

    def test_collision_refused_not_dropped(self):
        self.assertEqual(pr.rescale_all([0, 1, 2], Fraction(1, 1), Fraction(1, 2)), [0, 2, 4])
        with self.assertRaises(ValueError):
            pr.rescale_all([0, 1], Fraction(1, 100), Fraction(1, 1))  # 0,0 collide

    def test_bad_inputs_refused(self):
        with self.assertRaises(ValueError):
            pr.rescale_pts(1.5, Fraction(1, 2), Fraction(1, 1))
        with self.assertRaises(ValueError):
            pr.rescale_pts(1, 0.5, Fraction(1, 1))  # float timebase
        with self.assertRaises(ValueError):
            pr.rescale_pts(-1, Fraction(1, 2), Fraction(1, 1))
        with self.assertRaises(ValueError):
            pr.rescale_pts(1, Fraction(1, 2), Fraction(1, 1), "round_down")


class AudioTests(unittest.TestCase):
    def test_exact_count(self):
        self.assertTrue(pr.audio_samples_ok(48000, Fraction(1), 48000))
        self.assertTrue(pr.audio_samples_ok(47000, Fraction(1), 48000, priming=1000))

    def test_missing_or_extra_samples_refused(self):
        self.assertFalse(pr.audio_samples_ok(47999, Fraction(1), 48000))
        self.assertFalse(pr.audio_samples_ok(48001, Fraction(1), 48000))

    def test_fractional_expected_refused(self):
        self.assertFalse(pr.audio_samples_ok(0, Fraction(1, 3), 1))  # expected 1/3 samples: never exact


class DisplayMetadataTests(unittest.TestCase):
    def test_display_matrix_rotation_and_sar(self):
        s = {"side_data_list": [{"side_data_type": "Display Matrix", "rotation": -90}],
             "sample_aspect_ratio": "1:1"}
        self.assertEqual(pr.display_metadata(s), (270, "1:1", []))

    def test_legacy_tag_and_na_sar(self):
        self.assertEqual(pr.display_metadata({"tags": {"rotate": "180"}, "sample_aspect_ratio": "N/A"}),
                         (180, "1:1", []))

    def test_bad_rotation_and_sar_reported(self):
        _, _, problems = pr.display_metadata({"tags": {"rotate": "45"}, "sample_aspect_ratio": "x"})
        self.assertEqual(len(problems), 2)


def _receipt(**over):
    r = {"schema_version": 1, "output_sha256": SHA, "frames": 240, "timebase": "1/24000",
         "audio_samples": 480000, "rotation": 0, "sample_aspect_ratio": "1:1",
         "color": {"matrix": "bt709", "primaries": "bt709", "transfer": "bt709", "range": "tv"}}
    r.update(over)
    return r


class ReceiptTests(unittest.TestCase):
    def test_valid_receipt(self):
        self.assertEqual(pr.validate_export_receipt(_receipt()), [])
        self.assertEqual(pr.validate_export_receipt(_receipt(audio_samples=None)), [])

    def test_invalid_fields_reported(self):
        self.assertTrue(pr.validate_export_receipt(_receipt(output_sha256="zz")))
        self.assertTrue(pr.validate_export_receipt(_receipt(frames=0)))
        self.assertTrue(pr.validate_export_receipt(_receipt(timebase="30")))
        self.assertTrue(pr.validate_export_receipt(_receipt(rotation=45)))
        self.assertTrue(pr.validate_export_receipt(_receipt(color={"matrix": "bt709"})))
        self.assertTrue(pr.validate_export_receipt(_receipt(schema_version=2)))

    def test_missing_field_reported(self):
        r = _receipt()
        del r["frames"]
        self.assertEqual(pr.validate_export_receipt(r), ["missing field frames"])


if __name__ == "__main__":
    unittest.main()
