"""The TensorRT precision-capability probe runs once per GPU + toolchain, not once per caller.

MEASURED 2026-12-08, RTX 4070: constructing a TensorRT ``Builder`` and reading its feature flags costs
3.9-4.3 s every time. A headless launch paid it twice (``Settings.detect_hardware`` at config load, then
``ProcessMgr.initialize`` through ``shared_hardware_profile`` whose cache is a separate object), 8.2 s of a
50 s start-up, and every ``distributed_render`` chunk process paid it again. Skipping the probe took launch
-> Stage 3 from 101.1 s to 91.6 s and moved nothing else.

These tests pin the contract of the memo, with the probe replaced by a counter so they need no GPU:
  * one probe per (device, compute capability, TensorRT present) in a process;
  * a stored answer is reused by a fresh process, but only under the SAME namespace (GPU, SM, CUDA, driver,
    TensorRT, ORT) and torch build, so a driver or TensorRT upgrade re-probes;
  * a corrupt, truncated, wrong-typed or foreign file is a miss that is rewritten, never an exception;
  * with no TensorRT nothing is written (the answer is then just torch's, which is cheap).
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop import runtime_optimizer as ro                      # noqa: E402

ANSWER = (True, True, True, True, ("bf16", "fp16", "fp8", "int8"))


class _Torch:
    __version__ = "2.7.0+cu128"


class CapabilityMemoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.namespace = "capabilities_NVIDIA_GeForce_RTX_4070_sm0809_cuda12.8_drv621.40_trt10.9.0.34_ort1.23.2"
        env = mock.patch.dict(os.environ, {"ROOP_RUNTIME_PROFILE_DIR": self.tmp.name})
        env.start()
        self.addCleanup(env.stop)
        self.calls = []

        def probe(torch_module, device_id, compute, trt_available):
            self.calls.append((device_id, tuple(compute), bool(trt_available)))
            return ANSWER

        patch_probe = mock.patch.object(ro.HardwareProfiler, "_probe_precision_capabilities",
                                        staticmethod(probe))
        patch_probe.start()
        self.addCleanup(patch_probe.stop)
        self.ns = mock.patch("roop.backend_manager.cache_namespace",
                             side_effect=lambda *_a, **_k: self.namespace)
        self.ns.start()
        self.addCleanup(self.ns.stop)
        ro.reset_capability_memo()
        self.addCleanup(ro.reset_capability_memo)

    def ask(self, trt=True, compute=(8, 9), device=0):
        return ro.HardwareProfiler._precision_capabilities(_Torch, device, compute, trt)

    def files(self):
        return sorted(n for n in os.listdir(self.tmp.name) if n.startswith("capabilities_"))

    def test_second_call_in_a_process_does_not_probe(self):
        self.assertEqual(self.ask(), ANSWER)
        self.assertEqual(self.ask(), ANSWER)
        self.assertEqual(len(self.calls), 1)

    def test_a_new_process_reuses_the_stored_answer(self):
        self.ask()
        self.assertEqual(len(self.files()), 1)
        ro.reset_capability_memo()                    # what a fresh process starts with
        self.assertEqual(self.ask(), ANSWER)
        self.assertEqual(len(self.calls), 1, "the stored answer was not used")

    def test_stored_answer_round_trips_types_exactly(self):
        self.ask()
        ro.reset_capability_memo()
        fp16, bf16, int8, fp8, cores = self.ask()
        for flag in (fp16, bf16, int8, fp8):
            self.assertIs(type(flag), bool)
        self.assertIsInstance(cores, tuple)
        self.assertEqual(cores, ANSWER[4])

    def test_a_toolchain_change_probes_again(self):
        self.ask()
        ro.reset_capability_memo()
        self.namespace = self.namespace.replace("drv621.40", "drv622.01")      # a driver upgrade
        self.ask()
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(len(self.files()), 2, "the old answer must stay valid for the old driver")

    def test_a_different_gpu_or_compute_capability_is_a_different_answer(self):
        self.ask()
        self.ask(compute=(8, 6))                                   # another compute capability
        self.assertEqual(len(self.calls), 2)
        self.namespace = self.namespace.replace("RTX_4070", "RTX_3060_Laptop_GPU")
        self.ask(device=1)                                         # another GPU model in the namespace
        self.assertEqual(len(self.calls), 3)

    def test_two_identical_cards_share_one_answer(self):
        """The namespace names the GPU model, not its index: a second 4070 has the same capabilities."""
        self.ask(device=0)
        self.ask(device=1)
        self.assertEqual(len(self.calls), 1)

    def test_no_tensorrt_means_no_file(self):
        self.ask(trt=False)
        self.assertEqual(self.files(), [])
        self.assertEqual(len(self.calls), 1)

    def test_no_gpu_means_no_file_even_with_tensorrt_importable(self):
        """Compute (0, 0) = no CUDA device: the namespace names no GPU and must not store an answer for one."""
        self.ask(trt=True, compute=(0, 0))
        self.assertEqual(self.files(), [])
        self.assertEqual(self.ask(trt=True, compute=(0, 0)), ANSWER)
        self.assertEqual(len(self.calls), 1, "the in-process memo still applies")

    def test_unusable_files_are_a_miss_that_is_rewritten(self):
        self.ask()
        path = os.path.join(self.tmp.name, self.files()[0])
        good = json.load(open(path, encoding="utf-8"))
        bad_variants = [
            "{not json",
            "",
            json.dumps({**good, "fp8": "yes"}),                    # wrong type
            json.dumps({**good, "tensor_cores": "fp16"}),          # wrong type
            json.dumps({**good, "identity": "someone else's"}),    # foreign identity
            json.dumps({**good, "format": 99}),
            json.dumps({k: v for k, v in good.items() if k != "int8"}),
        ]
        for text in bad_variants:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            before = len(self.calls)
            ro.reset_capability_memo()
            self.assertEqual(self.ask(), ANSWER, text[:40])
            self.assertEqual(len(self.calls), before + 1, "a bad file must re-probe: %r" % text[:40])
            self.assertEqual(json.load(open(path, encoding="utf-8"))["identity"], good["identity"],
                             "the bad file was not rewritten")

    def test_an_unwritable_directory_costs_only_the_next_launch(self):
        blocker = os.path.join(self.tmp.name, "blocker")
        open(blocker, "w").close()
        with mock.patch.dict(os.environ, {"ROOP_RUNTIME_PROFILE_DIR": os.path.join(blocker, "sub")}):
            self.assertEqual(self.ask(), ANSWER)                   # makedirs fails under a file; must not raise
        self.assertEqual(len(self.calls), 1)

    def test_concurrent_first_callers_probe_once(self):
        import threading
        results = []
        barrier = threading.Barrier(6)

        def worker():
            barrier.wait()
            results.append(self.ask())

        threads = [threading.Thread(target=worker) for _ in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(results, [ANSWER] * 6)
        self.assertEqual(len(self.calls), 1)


if __name__ == "__main__":
    unittest.main()
