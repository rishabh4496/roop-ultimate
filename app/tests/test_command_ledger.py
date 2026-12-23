"""P5A: the same command sent twice runs once, also after a restart."""
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import command_ledger
from fastapi.responses import JSONResponse


def _body(response):
    return json.loads(response.body)


class TheSameCommandRunsOnce(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "ledger.json")
        self.ledger = command_ledger.CommandLedger(self.path)
        self.calls = []

    def _start(self, payload):
        self.calls.append(payload)
        return {"status": "started", "project_id": f"p{len(self.calls)}", "processing_selection": {"source": "C:/private/a.fsz3d"}}

    def _run(self, payload, ledger=None, execute=None):
        return (ledger or self.ledger).run("swap", payload, execute or self._start, remember=("status", "project_id"))

    def test_a_repeat_returns_the_first_answer(self):
        first = self._run({"command_id": "c1", "blend": 0.5, "request_id": "a"})
        again = self._run({"command_id": "c1", "blend": 0.5, "request_id": "b"})      # rebuilt body, same command
        self.assertEqual(len(self.calls), 1)
        self.assertNotIn("command_id", self.calls[0])
        self.assertEqual(again, {"status": "started", "project_id": first["project_id"], "replayed": True})

    def test_a_repeat_after_a_restart_still_runs_once_and_nothing_private_is_stored(self):
        self._run({"command_id": "c1", "target": "C:/private/clip.mp4"})
        again = self._run({"command_id": "c1", "target": "C:/private/clip.mp4"}, ledger=command_ledger.CommandLedger(self.path))
        self.assertTrue(again["replayed"])
        self.assertEqual(len(self.calls), 1)
        with open(self.path, encoding="utf-8") as handle:
            self.assertNotIn("private", handle.read())

    def test_the_same_id_for_something_else_is_refused(self):
        self._run({"command_id": "c1", "blend": 0.5})
        refused = self._run({"command_id": "c1", "blend": 0.9})
        self.assertEqual((refused.status_code, len(self.calls)), (409, 1))
        self.assertTrue(_body(refused)["command_conflict"])

    def test_a_refused_command_can_be_sent_again(self):
        refusal = self._run({"command_id": "c1"}, execute=lambda _p: JSONResponse(status_code=409, content={"message": "busy"}))
        self.assertEqual(refusal.status_code, 409)
        with self.assertRaises(RuntimeError):
            self._run({"command_id": "c1"}, execute=mock.Mock(side_effect=RuntimeError("crashed")))
        self.assertEqual(self._run({"command_id": "c1"})["project_id"], "p1")

    def test_a_second_click_while_the_first_is_handled_does_not_run(self):
        entered, release = threading.Event(), threading.Event()

        def slow(payload):
            entered.set()
            release.wait(5)
            return self._start(payload)
        worker = threading.Thread(target=self._run, args=({"command_id": "c1"},), kwargs={"execute": slow})
        worker.start()
        self.assertTrue(entered.wait(5))
        second = self._run({"command_id": "c1"})
        release.set()
        worker.join(5)
        self.assertEqual((second.status_code, len(self.calls)), (409, 1))
        self.assertTrue(_body(second)["command_pending"])

    def test_no_id_keeps_todays_behaviour_and_a_bad_id_is_refused(self):
        self._run({"blend": 1})
        self._run({"blend": 1})
        self.assertEqual(len(self.calls), 2)
        self.assertFalse(os.path.exists(self.path))
        for bad in ("", " x", 7, "x" * 200):
            self.assertEqual(self._run({"command_id": bad}).status_code, 400, bad)
        self.assertEqual(self._run({"command_id": "nan", "blend": float("nan")}).status_code, 400)

    def test_a_full_disk_or_a_broken_file_never_stops_a_render(self):
        with mock.patch.object(command_ledger, "atomic_write_json", side_effect=OSError("disk full")):
            self._run({"command_id": "c1"})
            self.assertTrue(self._run({"command_id": "c1"})["replayed"])
        for broken in ("{", "[]", '{"swap:c9": 5}'):
            with open(self.path, "w", encoding="utf-8") as handle:
                handle.write(broken)
            self.assertEqual(self._run({"command_id": "c9"}, ledger=command_ledger.CommandLedger(self.path))["status"], "started")

    def test_it_forgets_the_oldest(self):
        with mock.patch.object(command_ledger, "KEEP", 3):
            for n in range(5):
                self._run({"command_id": f"c{n}"})
        with open(self.path, encoding="utf-8") as handle:
            self.assertEqual(sorted(json.load(handle)), ["swap:c2", "swap:c3", "swap:c4"])


class TheRoutesUseIt(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        ledger = command_ledger.CommandLedger(os.path.join(folder.name, "ledger.json"))
        for patch in (mock.patch.object(command_ledger, "ledger", ledger),):
            patch.start()
            self.addCleanup(patch.stop)
        self.folder = folder.name

    def test_adding_to_the_queue_twice_adds_once(self):
        import routes_queue as q
        with mock.patch.object(q, "QUEUE_FILE", os.path.join(self.folder, "queue.json")), \
                mock.patch.dict(q._queue, {"jobs": [], "running": False, "paused": False, "current": None}):
            job = {"command_id": "q1", "target_name": "a.mp4", "payload": {"blend_ratio": 1}}
            q.queue_add(dict(job))
            self.assertTrue(q.queue_add(dict(job))["replayed"])
            self.assertEqual(len(q._queue["jobs"]), 1)
            batch = {"command_id": "q2", "jobs": [job, job]}
            q.queue_add_batch(batch)
            self.assertEqual(len(q.queue_add_batch(batch)["jobs"]), 3)
            self.assertEqual(q.queue_add_batch({"command_id": "q2", "jobs": [job]}).status_code, 409)

    def test_a_repeated_start_answers_before_already_processing(self):
        import api
        started = {"status": "started", "project_id": "p1", "diagnostics": {}}
        with mock.patch.object(api, "_configuration_ready", return_value=True), \
                mock.patch.object(api, "_terms_refusal", return_value=None), \
                mock.patch.object(api, "_admit_swap", return_value=started) as admit:
            body = {"command_id": "s1", "consent_attested": True, "target_media_id": "m1"}
            self.assertEqual(api.trigger_swap(dict(body)), started)
            with mock.patch.dict(api._progress, {"processing": True}):
                self.assertEqual(api.trigger_swap(dict(body)), {"status": "started", "project_id": "p1", "replayed": True})
            self.assertEqual(api.trigger_swap({"command_id": "s1"}).status_code, 403)      # consent is asked every time
        self.assertEqual(admit.call_count, 1)


class SocketFramesCarryTheSameSequence(unittest.TestCase):
    def test_a_frame_and_a_poll_can_be_ordered(self):
        import api
        import routes_telemetry
        before = api.get_progress()
        frame = routes_telemetry.stamped(api._telemetry_snapshot())
        after = api.get_progress()
        self.assertEqual({before["snapshot_epoch"]}, {frame["snapshot_epoch"], after["snapshot_epoch"]})
        self.assertTrue(before["snapshot_seq"] < frame["snapshot_seq"] < after["snapshot_seq"])
        # Idle samples must stay equal, or the socket would send a frame every tick.
        self.assertNotIn("snapshot_seq", api._telemetry_snapshot())


if __name__ == "__main__":
    unittest.main()
