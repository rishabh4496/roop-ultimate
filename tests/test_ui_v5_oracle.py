"""Tests for the V5 Stage P5F UI math oracle (scripts/verification/ui_v5_oracle.py).

Covers the six assertions of the embedded oracle (V5_UI_PY) plus edge cases:
non-finite input, zero-size rects and boundary values.

Run as pytest (the repo runner). `python tests/test_ui_v5_oracle.py` also
writes docs/audits/2027-v5/evidence/checks/P5F.UI_ORACLE.json from a unittest run.
"""
import importlib.util
import json
import math
import platform
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORACLE_PATH = ROOT / "scripts" / "verification" / "ui_v5_oracle.py"
EVIDENCE_PATH = ROOT / "docs" / "audits" / "2027-v5" / "evidence" / "checks" / "P5F.UI_ORACLE.json"

_spec = importlib.util.spec_from_file_location("ui_v5_oracle", ORACLE_PATH)
oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(oracle)

NAN = float("nan")
INF = float("inf")


class OracleEmbeddedAssertions(unittest.TestCase):
    """Mirrors the embedded oracle's own test methods, same values."""

    def test_rotation_edge_and_index(self):
        self.assertEqual(oracle.edge_cw(.5, .5, 100, 50), (49.5, .5))
        self.assertEqual(oracle.edge_cw(100, 50, 100, 50), (0, 100))
        self.assertEqual(oracle.edge_cw_inv(*oracle.edge_cw(27.5, 40.5, 100, 50), 100, 50), (27.5, 40.5))

    def test_css_roundtrip_fractional_dpr(self):
        x, y = 127.5, 52.5
        cx, cy = oracle.fit_to_css(x, y, 1920, 1080, 800, 600)
        fx, fy = oracle.css_to_edge(cx, cy, 1920, 1080, 800, 600)
        self.assertAlmostEqual(x, fx)
        self.assertAlmostEqual(y, fy)
        dpr = 1.25
        self.assertAlmostEqual(cx*dpr/dpr, cx)
        self.assertIsNone(oracle.css_to_edge(400, 1, 1920, 1080, 800, 600))

    def test_inclusive_range(self):
        self.assertEqual(31-2+1, 30)
        self.assertEqual(1-1+1, 1)

    def test_progress_unknown_or_complete(self):
        self.assertIsNone(oracle.progress(0, 0))
        self.assertIsNone(oracle.progress(11, 10))
        self.assertIsNone(oracle.progress(NAN, 100))
        self.assertIsNone(oracle.progress(True, 1))
        self.assertEqual(oracle.progress(5, 10), .5)
        self.assertEqual(oracle.progress(10, 10), 1.)

    def test_snapshots(self):
        cur = {'job': 'A', 'generation': 2, 'seq': 7}
        self.assertTrue(oracle.accept_snapshot(cur, dict(cur, seq=9)))
        self.assertFalse(oracle.accept_snapshot(cur, dict(cur, seq=7)))
        self.assertFalse(oracle.accept_snapshot(cur, dict(cur, seq=6)))
        self.assertFalse(oracle.accept_snapshot(cur, dict(cur, generation=1, seq=900)))
        self.assertFalse(oracle.accept_snapshot(cur, dict(cur, job='B', seq=100)))

    def test_motion_critical_damping(self):
        m, k = 1., 400.
        w = math.sqrt(k/m)

        def e(t):
            return (1+w*t)*math.exp(-w*t)
        self.assertEqual(e(0), 1.)
        self.assertGreater(e(.01), e(.05))
        self.assertGreater(e(.05), e(.2))
        self.assertLess(e(1), 1e-6)


class RotationEdges(unittest.TestCase):
    def test_corners_map_to_expected_edges(self):
        self.assertEqual(oracle.edge_cw(0, 0, 100, 50), (50, 0))
        self.assertEqual(oracle.edge_cw(100, 0, 100, 50), (50, 100))
        self.assertEqual(oracle.edge_cw(0, 50, 100, 50), (0, 0))

    def test_inverse_boundary(self):
        self.assertEqual(oracle.edge_cw_inv(50, 0, 100, 50), (0, 0))
        self.assertEqual(oracle.edge_cw_inv(0, 100, 100, 50), (100, 50))

    def test_zero_size_rejected(self):
        with self.assertRaises(AssertionError):
            oracle.edge_cw(0, 0, 0, 5)
        with self.assertRaises(AssertionError):
            oracle.edge_cw(0, 0, 5, 0)

    def test_out_of_range_rejected(self):
        with self.assertRaises(AssertionError):
            oracle.edge_cw(101, 0, 100, 50)
        with self.assertRaises(AssertionError):
            oracle.edge_cw_inv(51, 0, 100, 50)

    def test_non_finite_rejected(self):
        with self.assertRaises(AssertionError):
            oracle.edge_cw(NAN, 0, 100, 50)
        with self.assertRaises(AssertionError):
            oracle.edge_cw(INF, 0, 100, 50)


class FitAndCssEdges(unittest.TestCase):
    def test_letterbox_origin(self):
        # 1920x1080 into 800x600: scale 800/1920, vertical bar 75 css px.
        cx, cy = oracle.fit_to_css(0, 0, 1920, 1080, 800, 600)
        self.assertAlmostEqual(cx, 0.0)
        self.assertAlmostEqual(cy, 75.0)

    def test_exact_edge_is_inside(self):
        cx, cy = oracle.fit_to_css(1920, 1080, 1920, 1080, 800, 600)
        fx, fy = oracle.css_to_edge(cx, cy, 1920, 1080, 800, 600)
        self.assertAlmostEqual(fx, 1920)
        self.assertAlmostEqual(fy, 1080)

    def test_letterbox_bar_maps_to_none(self):
        # y=10 css lies in the top bar (bar is 0..75 css px).
        self.assertIsNone(oracle.css_to_edge(400, 10, 1920, 1080, 800, 600))
        self.assertIsNone(oracle.css_to_edge(400, 590, 1920, 1080, 800, 600))

    def test_zero_size_rejected(self):
        with self.assertRaises(AssertionError):
            oracle.fit_to_css(0, 0, 0, 1080, 800, 600)
        with self.assertRaises(AssertionError):
            oracle.fit_to_css(0, 0, 1920, 1080, 0, 600)
        with self.assertRaises(AssertionError):
            oracle.css_to_edge(0, 0, 1920, 0, 800, 600)

    def test_non_finite_css_maps_to_none(self):
        self.assertIsNone(oracle.css_to_edge(NAN, 100, 1920, 1080, 800, 600))
        self.assertIsNone(oracle.css_to_edge(INF, 100, 1920, 1080, 800, 600))
        self.assertIsNone(oracle.css_to_edge(100, -INF, 1920, 1080, 800, 600))


class ProgressEdges(unittest.TestCase):
    def test_zero_progress_boundary(self):
        self.assertEqual(oracle.progress(0, 10), 0.0)

    def test_negative_rejected(self):
        self.assertIsNone(oracle.progress(-1, 10))
        self.assertIsNone(oracle.progress(0, -1))

    def test_float_and_bool_types_rejected(self):
        self.assertIsNone(oracle.progress(5.0, 10))
        self.assertIsNone(oracle.progress(5, 10.0))
        self.assertIsNone(oracle.progress(1, True))
        self.assertIsNone(oracle.progress(None, 10))

    def test_non_finite_rejected(self):
        self.assertIsNone(oracle.progress(INF, 10))
        self.assertIsNone(oracle.progress(5, NAN))


class SnapshotEdges(unittest.TestCase):
    def test_same_seq_same_generation_rejected(self):
        cur = {'job': 'A', 'generation': 1, 'seq': 3}
        self.assertFalse(oracle.accept_snapshot(cur, dict(cur)))

    def test_sequence_gap_accepted_within_generation(self):
        cur = {'job': 'A', 'generation': 1, 'seq': 3}
        self.assertTrue(oracle.accept_snapshot(cur, dict(cur, seq=1000)))

    def test_generation_mismatch_rejected_even_when_seq_higher(self):
        cur = {'job': 'A', 'generation': 2, 'seq': 3}
        self.assertFalse(oracle.accept_snapshot(cur, dict(cur, generation=3, seq=99)))

    def test_missing_key_raises(self):
        with self.assertRaises(KeyError):
            oracle.accept_snapshot({'job': 'A', 'generation': 1}, {'job': 'A', 'generation': 1, 'seq': 1})


class DampingEnvelope(unittest.TestCase):
    def test_envelope_bounded_and_monotone(self):
        m, k = 1., 400.
        w = math.sqrt(k/m)

        def e(t):
            return (1+w*t)*math.exp(-w*t)
        samples = [e(t/100) for t in range(0, 101)]
        self.assertTrue(all(0 < v <= 1.0 for v in samples[1:]))
        self.assertTrue(all(a >= b for a, b in zip(samples, samples[1:])))


def main():
    """Run the oracle suite under unittest and write the P5F evidence JSON."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TestResult()
    suite.run(result)
    failed = len(result.failures) + len(result.errors)
    ran = result.testsRun
    evidence = {
        "stage_id": "P5F",
        "check_id": "P5F.UI_ORACLE",
        "status": "PASS_WITH_LIMITS" if failed == 0 and ran > 0 else "FAIL",
        "evidence_kind": "artifact",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "command": "python tests/test_ui_v5_oracle.py",
        "python": platform.python_version(),
        "source": "scripts/verification/ui_v5_oracle.py (port of V5_UI_PY, playbook v5 Stage P5F)",
        "counts": {
            "tests_run": ran,
            "passed": ran - failed - len(result.skipped),
            "failed": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
        },
        "limitations": [
            "Pure numerical oracle only: no browser, no rendered UI, no device run.",
            "Browser/live/visual P5F gates are not covered by this file and are UNVERIFIED here.",
        ],
    }
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evidence["counts"]))
    return 0 if failed == 0 and ran > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
