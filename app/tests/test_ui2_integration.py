"""Checkout-level integration guards for the Pinokio-served clients."""

import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class UIIntegration(unittest.TestCase):
    def test_all_ui_entry_points_are_shipped_in_this_checkout(self):
        entries = [f"{ui}/{entry}" for ui in ("react-ui", "react-ui-v2")
                   for entry in ("index.html", "src/App.jsx", "package-lock.json")]
        entries.extend(("react-ui-v3/index.html", "react-ui-v3/src/main.tsx",
                        "react-ui-v3/package-lock.json"))
        result = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", *entries],
            cwd=ROOT, text=True, capture_output=True, check=True,
        )
        self.assertEqual(set(result.stdout.splitlines()), set(entries))
        self.assertTrue(all((ROOT / entry).is_file() for entry in entries))


    def test_pinokio_start_points_to_the_launcher_that_builds_v2_and_v3(self):
        self.assertIn("require('./start_react.js')", (ROOT / "start.js").read_text(encoding="utf-8"))
        launcher = (ROOT / "start_react.js").read_text(encoding="utf-8")
        self.assertIn('"react-ui-v2"', launcher)
        self.assertIn('"react-ui-v3"', launcher)
        self.assertIn('"python run.py --ui react"', launcher)
        self.assertIn('url: "{{input.event[1]}}"', launcher)
