"""roop/segment_heap.py: the app relaunches itself on the Windows segment heap.

The Windows tests build (or reuse) the real ``python_segheap.exe`` in the venv and start it:
"exists" here means a process that reports the segment heap, not a manifest that says so.
"""
import os
import subprocess
import sys
import unittest
from unittest import mock

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import segment_heap  # noqa: E402

MANIFEST_WITH_SETTINGS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <application xmlns="urn:schemas-microsoft-com:asm.v3">
    <windowsSettings>
      <longPathAware xmlns="http://schemas.microsoft.com/SMI/2016/WindowsSettings">true</longPathAware>
    </windowsSettings>
  </application>
</assembly>
"""

MANIFEST_WITHOUT_SETTINGS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<assembly xmlns="urn:schemas-microsoft-com:asm.v1" manifestVersion="1.0">
  <trustInfo xmlns="urn:schemas-microsoft-com:asm.v3"/>
</assembly>
"""


class TestManifest(unittest.TestCase):
    def test_adds_heap_type_inside_existing_windows_settings(self):
        out = segment_heap.manifest_with_segment_heap(MANIFEST_WITH_SETTINGS)
        self.assertEqual(out.count("SegmentHeap</ws2:heapType>"), 1)
        self.assertLess(out.index("<windowsSettings>"), out.index("heapType"))
        self.assertLess(out.index("heapType"), out.index("</windowsSettings>"))
        self.assertIn("longPathAware", out)

    def test_adds_an_application_block_when_there_is_none(self):
        out = segment_heap.manifest_with_segment_heap(MANIFEST_WITHOUT_SETTINGS)
        self.assertIn("<windowsSettings>", out)
        self.assertLess(out.index("heapType"), out.index("</assembly>"))

    def test_is_idempotent(self):
        once = segment_heap.manifest_with_segment_heap(MANIFEST_WITH_SETTINGS)
        self.assertEqual(segment_heap.manifest_with_segment_heap(once), once)

    def test_rejects_text_that_is_not_a_manifest(self):
        with self.assertRaises(ValueError):
            segment_heap.manifest_with_segment_heap("<nope/>")


class TestRelaunchGuards(unittest.TestCase):
    """Every case where the app must carry on in its own process."""

    def test_off_windows(self):
        with mock.patch.object(segment_heap.sys, "platform", "linux"):
            self.assertIsNone(segment_heap.relaunch_if_needed(APP))
            self.assertEqual(segment_heap.process_heap_kind(), "n/a")

    def test_already_the_child(self):
        with mock.patch.dict(os.environ, {segment_heap.ENV_CHILD: str(os.getppid())}), \
                mock.patch.object(segment_heap, "ensure_interpreter") as ensure:
            self.assertTrue(segment_heap.is_relaunched_child())
            self.assertIsNone(segment_heap.relaunch_if_needed(APP))
            ensure.assert_not_called()

    def test_an_inherited_marker_does_not_stop_a_grandchild_relaunching(self):
        """A process the app spawns inherits the marker; it names the app, not this process's parent."""
        proc = mock.Mock(pid=1)
        proc.wait.return_value = 0
        with mock.patch.dict(os.environ, {segment_heap.ENV_CHILD: str(os.getppid() + 1)}), \
                mock.patch.object(segment_heap.sys, "platform", "win32"), \
                mock.patch.object(segment_heap, "process_heap_kind", return_value="nt"), \
                mock.patch.object(segment_heap, "ensure_interpreter", return_value="X:/seg.exe"), \
                mock.patch.object(segment_heap, "_kill_on_close_job", return_value=object()), \
                mock.patch.object(segment_heap.subprocess, "Popen", return_value=proc) as popen, \
                mock.patch("signal.signal"):
            os.environ.pop(segment_heap.ENV_SWITCH, None)
            self.assertFalse(segment_heap.is_relaunched_child())
            self.assertEqual(segment_heap.relaunch_if_needed(APP, argv=["py", "run.py"]), 0)
        self.assertEqual(popen.call_args.kwargs["env"][segment_heap.ENV_CHILD], str(os.getpid()))

    def test_switched_off(self):
        env = {segment_heap.ENV_SWITCH: "0"}
        with mock.patch.dict(os.environ, env), mock.patch.object(segment_heap.sys, "platform", "win32"), \
                mock.patch.object(segment_heap, "ensure_interpreter") as ensure:
            os.environ.pop(segment_heap.ENV_CHILD, None)
            self.assertIsNone(segment_heap.relaunch_if_needed(APP))
            ensure.assert_not_called()

    def test_no_interpreter_means_stay(self):
        with mock.patch.object(segment_heap.sys, "platform", "win32"), \
                mock.patch.object(segment_heap, "process_heap_kind", return_value="nt"), \
                mock.patch.object(segment_heap, "ensure_interpreter", return_value=None), \
                mock.patch.object(segment_heap.subprocess, "Popen") as popen, \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(segment_heap.ENV_CHILD, None)
            os.environ.pop(segment_heap.ENV_SWITCH, None)
            self.assertIsNone(segment_heap.relaunch_if_needed(APP))
            popen.assert_not_called()

    def test_relaunch_passes_arguments_and_returns_the_child_exit_code(self):
        proc = mock.Mock(pid=4242)
        proc.wait.return_value = 7
        with mock.patch.object(segment_heap.sys, "platform", "win32"), \
                mock.patch.object(segment_heap, "process_heap_kind", return_value="nt"), \
                mock.patch.object(segment_heap, "ensure_interpreter", return_value="X:/seg.exe"), \
                mock.patch.object(segment_heap, "_kill_on_close_job", return_value=object()), \
                mock.patch.object(segment_heap.subprocess, "Popen", return_value=proc) as popen, \
                mock.patch("signal.signal"):
            os.environ.pop(segment_heap.ENV_CHILD, None)
            os.environ.pop(segment_heap.ENV_SWITCH, None)
            rc = segment_heap.relaunch_if_needed(APP, argv=["py.exe", "-u", "run.py", "--ui", "react"])
        self.assertEqual(rc, 7)
        cmd = popen.call_args.args[0]
        self.assertEqual(cmd, ["X:/seg.exe", "-u", "run.py", "--ui", "react"])
        self.assertEqual(popen.call_args.kwargs["env"][segment_heap.ENV_CHILD], str(os.getpid()))

    def test_failed_stamp_differs_from_ok_stamp(self):
        ok = "v1|x|1|2|ok"
        self.assertEqual(segment_heap._failed(ok), "v1|x|1|2|failed")
        self.assertNotEqual(segment_heap._failed(ok), ok)


@unittest.skipUnless(sys.platform == "win32", "the segment heap is a Windows heap")
class TestRealInterpreter(unittest.TestCase):
    def test_this_test_process_reports_a_known_heap(self):
        self.assertIn(segment_heap.process_heap_kind(), ("nt", "segment"))

    def test_the_built_interpreter_runs_on_the_segment_heap(self):
        if segment_heap.target_dir() is None:
            self.skipTest("not running from a venv")
        exe = segment_heap.ensure_interpreter(APP)
        self.assertIsNotNone(exe, "python_segheap.exe could not be built or failed its probe")
        # Only Windows on the PATH: the copy must start on its own, not because conda's folder happens to be there.
        env = {**os.environ, "PATH": os.path.join(os.environ["SystemRoot"], "System32")}
        code = ("import sys; sys.path.insert(0, sys.argv[1]); from roop import segment_heap as s; "
                "s.prepare_child(); import numpy; print('KIND=' + s.process_heap_kind() + "
                "' PREFIX=' + sys.prefix)")
        out = subprocess.run([exe, "-c", code, APP], env=env, capture_output=True, text=True, timeout=120)
        self.assertIn("KIND=segment", out.stdout, out.stdout + out.stderr)
        # The copy is the venv's interpreter (pyvenv.cfg one level up), not the base install.
        self.assertIn("PREFIX=" + sys.prefix, out.stdout)

    def test_a_child_dies_with_its_parent(self):
        """The kill-on-close job: a parent killed outright must not orphan the render process."""
        if segment_heap.target_dir() is None:
            self.skipTest("not running from a venv")
        parent_code = (
            "import sys, subprocess, time; sys.path.insert(0, sys.argv[1]); "
            "from roop import segment_heap as s; "
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            "j = s._kill_on_close_job(p); print(p.pid, flush=True); time.sleep(60)")
        parent = subprocess.Popen([sys.executable, "-c", parent_code, APP], stdout=subprocess.PIPE, text=True)
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.restype = ctypes.c_void_p
        k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        SYNCHRONIZE, WAIT_OBJECT_0, WAIT_TIMEOUT = 0x00100000, 0, 0x102
        try:
            child_pid = int(parent.stdout.readline().strip())
            h = k32.OpenProcess(SYNCHRONIZE, False, child_pid)
            self.assertTrue(h, "could not open the child")
            try:
                # Alive while the parent is (not a vacuous pass on a child that never ran) ...
                self.assertEqual(k32.WaitForSingleObject(h, 500), WAIT_TIMEOUT)
                parent.kill()
                parent.wait(timeout=30)
                # ... and gone once the parent is killed outright.
                self.assertEqual(k32.WaitForSingleObject(h, 10000), WAIT_OBJECT_0, "child outlived its parent")
            finally:
                k32.CloseHandle(h)
        finally:
            if parent.poll() is None:
                parent.kill()


if __name__ == "__main__":
    unittest.main()
