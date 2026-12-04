"""The resume journal is bookkeeping, not a render output.

roop/journal.py rewrites journal.json in the output folder during every render, so
post_swap._outputs_since reported it as a produced file - the FIRST one, so React UI 2.0's
History named each run "journal.json", and queue jobs / project checkpoints listed it as a
result. Seen in the browser on 2026-12-05. /api/output already hid it (routes_output).
"""

import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

import api  # noqa: E402
import post_swap  # noqa: E402
import roop.globals as roop_globals  # noqa: E402


class OutputsSinceSkipsJournal(unittest.TestCase):
    def test_journal_and_temp_files_are_not_outputs(self):
        with tempfile.TemporaryDirectory() as out:
            with mock.patch.object(roop_globals, "output_path", out):
                before = post_swap._snapshot_output_mtimes()
                time.sleep(0.01)
                for name in ("clip_swapped.mp4", "journal.json", "journal.json.tmp", "x.part"):
                    with open(os.path.join(out, name), "wb") as fh:
                        fh.write(b"x")
                produced = sorted(os.path.basename(p) for p in post_swap._outputs_since(before))
        self.assertEqual(produced, ["clip_swapped.mp4"])


class HistoryReadDropsJournal(unittest.TestCase):
    def test_old_entries_lose_the_journal(self):
        entries = [
            {"id": 1, "outputs": ["journal.json", "run_a.mp4"]},
            {"id": 2, "outputs": ["run_b.mp4"]},
            {"id": 3},
        ]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "history.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(entries, fh)
            with mock.patch.object(api, "HISTORY_FILE", path):
                got = api.get_history()["entries"]
                with open(path, encoding="utf-8") as fh:
                    on_disk = json.load(fh)
        self.assertEqual([e.get("outputs") for e in got], [["run_a.mp4"], ["run_b.mp4"], None])
        self.assertEqual(on_disk, entries, "a read must not rewrite the history file")


if __name__ == "__main__":
    unittest.main()
