"""Every fps in the report divides frames the OUTPUT WRITER accepted, never planned or merely-processed frames.

The registry counts writer-accepted frames and measures the elapsed write window.
"""
import ast
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import stage_telemetry as st  # noqa: E402

S1, S2, S3 = st.STAGE_1_SPARSE_PRESCAN, st.STAGE_2_ACTIVE_PREPASS, st.STAGE_3_MAIN_SWAP


class _Clocks:
    """Settable wall clock (`time.time`: stage walls) and monotonic clock (`retire` window)."""
    def __init__(self):
        self.wall = 1000.0
        self.mono = 50.0


class _Base(unittest.TestCase):
    def setUp(self):
        st.reset()
        self.c = _Clocks()
        for name, attr in (("time", "wall"), ("monotonic", "mono")):
            p = mock.patch.object(st.time, name, lambda a=attr: getattr(self.c, a))
            p.start()
            self.addCleanup(p.stop)
        st._vram.stop()
        mock.patch.object(st._vram, "_probe", lambda: None).start()          # undone by stopall below: a bare assignment kept real VRAM sampling off for every later test
        mock.patch.object(st._vram, "start", lambda: st._vram.reset()).start()
        self.addCleanup(mock.patch.stopall)
        self.addCleanup(st.reset)
        mock.patch.object(st, "_smart_skip_enabled", lambda: True).start()

    def stage3(self, total=600, wall=30.0):
        st.begin_run(total)
        st.skip(S1)
        st.skip(S2)
        st.enter(S3, total)
        self.c.wall += wall


class RetireIsGatedAndCounted(_Base):
    def test_ignored_before_stage3_and_after_it(self):
        st.begin_run(10)
        st.retire(5)                                   # Stage 3 not started: a preview swap
        st.enter(S3, 10)
        st.retire(3)
        st.leave(S3)
        st.retire(4)                                   # a late write after the stage ended
        self.assertEqual(st.stage3_rates()["frames_retired"], 3)

    def test_fps_is_retired_over_wall_not_planned_over_wall(self):
        self.stage3(total=600, wall=30.0)
        st.retire(40)                                  # the stage died at frame 40 of 600
        st.leave(S3, ok=False)
        rep = st.end_run(ok=False)
        s3 = rep["stages"][S3]
        self.assertEqual(s3["frames_retired"], 40)
        self.assertEqual(s3["effective_output_fps"], round(40 / 30.0, 2))
        self.assertEqual(s3["processing_fps"], round(40 / 30.0, 2))
        self.assertNotEqual(s3["processing_fps"], round(600 / 30.0, 2))      # the old formula
        self.assertEqual(rep["effective_fps"], round(40 / 30.0, 2))

    def test_a_stage_nothing_wrote_to_is_none_not_a_made_up_rate(self):
        self.stage3(total=600, wall=30.0)
        st.leave(S3)
        s3 = st.end_run(ok=True)["stages"][S3]
        self.assertEqual(s3["frames_retired"], 0)       # entered, wrote nothing: an honest zero
        self.assertIsNone(s3["effective_output_fps"])
        self.assertIsNone(s3["processing_fps"])
        self.assertIsNone(st.build_summary()["effective_fps"])

    def test_a_stage_that_never_ran_has_no_retired_count(self):
        st.begin_run(100)
        self.assertIsNone(st.stage3_rates())
        s3 = st.build_summary()["stages"][S3]
        self.assertIsNone(s3["frames_retired"])
        self.assertIsNone(s3["effective_output_fps"])

    def test_the_basis_is_named_in_the_report(self):
        self.stage3()
        st.retire(10)
        st.leave(S3)
        rep = st.end_run(ok=True)
        self.assertIn("retired", rep["effective_fps_basis"])
        self.assertIn("retired", rep["stages"][S3]["fps_basis"])


class LiveRate(_Base):
    def test_window_rate_follows_writes_and_decays_when_they_stop(self):
        st.begin_run(1000)
        st.enter(S3, 1000)
        self.assertIsNone(st.retired_view())            # nothing written yet: caller keeps the labelled bar rate
        for _ in range(3):
            self.c.mono += 1.0
            st.retire(20)                               # 20 frames written per second
        self.assertEqual(st.retired_view()["now_fps"], 20.0)
        self.assertEqual(st.retired_view()["frames"], 60)
        self.c.mono += 10.0                             # the writer stalls for a full window
        self.assertEqual(st.retired_view()["now_fps"], 0.0)

    def test_live_stage3_fps_in_the_snapshot_is_the_retired_rate(self):
        self.stage3(total=1000, wall=0.0)
        for _ in range(3):
            self.c.mono += 1.0
            st.retire(20)
        st.set_main_progress(900, 1000)                 # workers finished 900 frames; the writer accepted 60
        s3 = st.snapshot()["stages"][S3]
        self.assertEqual(s3["frames_retired"], 60)
        self.assertEqual(s3["fps"], 20.0)
        self.assertEqual(s3["effective_output_fps"], 20.0)


class SmartSkip(_Base):
    def test_ratio_and_neural_rate_are_counted_from_executed_faces(self):
        self.stage3(wall=30.0)
        st.add(S3, "neural_inferences", 75)
        st.add(S3, "smart_skip_faces", 25)
        st.retire(600)
        st.leave(S3)
        s3 = st.end_run(ok=True)["stages"][S3]
        self.assertEqual(s3["neural_inferences"], 75)
        self.assertEqual(s3["smart_skip_faces"], 25)
        self.assertEqual(s3["smart_skip_ratio_pct"], 25.0)
        self.assertEqual(s3["neural_inference_fps"], 2.5)
        self.assertEqual(s3["effective_output_fps"], 20.0)
        self.assertGreater(s3["effective_output_fps"], s3["neural_inference_fps"])

    def test_no_faces_at_all_is_none(self):
        self.stage3()
        st.retire(600)
        st.leave(S3)
        s3 = st.end_run(ok=True)["stages"][S3]
        self.assertIsNone(s3["smart_skip_ratio_pct"])
        self.assertIsNone(s3["neural_inferences"])
        self.assertIsNone(s3["neural_inference_fps"])

    def test_every_face_skipped_reads_100_percent_not_none(self):
        self.stage3()
        st.add(S3, "smart_skip_faces", 8)
        st.retire(8)
        st.leave(S3)
        self.assertEqual(st.end_run(ok=True)["stages"][S3]["smart_skip_ratio_pct"], 100.0)


    def test_patch_is_reusable_only_for_a_real_warpable_patch(self):
        import numpy as np
        from roop.temporal_smart_skip import patch_is_reusable
        self.assertTrue(patch_is_reusable({"patch": np.zeros((4, 4, 3), np.uint8)}))
        self.assertFalse(patch_is_reusable({"patch": np.zeros((0, 4, 3), np.uint8)}))
        self.assertFalse(patch_is_reusable({"patch": [1, 2, 3]}))
        self.assertFalse(patch_is_reusable({"patch": None}))
        self.assertFalse(patch_is_reusable(None))


class ClosingLine(_Base):
    def test_line_carries_the_three_numbers_and_a_short_count(self):
        self.stage3(wall=30.0)
        st.add(S3, "neural_inferences", 75)
        st.add(S3, "smart_skip_faces", 25)
        st.retire(590)
        st.leave(S3)
        line = st.stage3_line(600)
        self.assertIn("retired 590/600 frames", line)       # a short render is printed as short
        self.assertIn("19.67 Effective Output FPS", line)
        self.assertIn("75 neural inferences = 2.5/s", line)
        self.assertIn("Smart-Skip 25.0% of 100 faces", line)

    def test_smart_skip_off_beats_a_computed_zero_percent(self):
        self.stage3(wall=30.0)
        st.add(S3, "neural_inferences", 50)
        st.retire(600)
        st.leave(S3)
        with mock.patch.object(st, "_smart_skip_enabled", lambda: False):
            self.assertIn("Smart-Skip off", st.stage3_line(600))
        self.assertIn("Smart-Skip 0.0% of 50 faces", st.stage3_line(600))     # enabled, nothing reused

    def test_none_before_stage3(self):
        st.begin_run(10)
        self.assertIsNone(st.stage3_line(10))


class WriteSitesRetire(_Base):
    """The claim "frames are counted when written" needs the real writer, not a stand-in for the counter."""


    def test_every_write_frame_site_in_processmgr_retires(self):
        """Ratchet: a new `.write_frame(` that does not retire would silently under-report fps."""
        src_path = os.path.join(APP, "roop", "ProcessMgr.py")
        with open(src_path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        parents = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node

        def enclosing_function(node):
            while node in parents:
                node = parents[node]
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return node
            return None

        def retires(func):
            return any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "retire"
                       and isinstance(n.func.value, ast.Name) and n.func.value.id == "_stage_telemetry"
                       for n in ast.walk(func))

        sites = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "write_frame"]
        self.assertGreaterEqual(len(sites), 2)           # writer thread and unified scheduler
        for call in sites:
            func = enclosing_function(call)
            self.assertTrue(func is not None and retires(func),
                            f"ProcessMgr.py:{call.lineno} writes a frame without _stage_telemetry.retire()")


if __name__ == "__main__":
    unittest.main()
