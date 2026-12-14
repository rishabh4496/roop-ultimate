"""Checkout-level integration guards for the two Pinokio-served clients."""

import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class UIIntegration(unittest.TestCase):
    def test_both_ui_entry_points_are_shipped_in_this_checkout(self):
        entries = [f"{ui}/{entry}" for ui in ("react-ui", "react-ui-v2")
                   for entry in ("index.html", "src/App.jsx", "package-lock.json")]
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", *entries],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        self.assertEqual(set(result.stdout.splitlines()), set(entries))
        self.assertTrue(all((ROOT / entry).is_file() for entry in entries))


    def test_pinokio_start_points_to_the_launcher_that_builds_and_serves_v2(self):
        self.assertIn("require('./start_react.js')", (ROOT / "start.js").read_text(encoding="utf-8"))
        launcher = (ROOT / "start_react.js").read_text(encoding="utf-8")
        self.assertIn('"react-ui-v2"', launcher)
        self.assertIn('"python run.py --ui react"', launcher)
        self.assertIn('url: "{{input.event[1]}}"', launcher)
