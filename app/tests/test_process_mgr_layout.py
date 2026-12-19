"""Architecture guard for ProcessMgr's batch orchestration boundary."""

import ast
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
PROCESS_MGR = APP / "roop" / "ProcessMgr.py"
BATCH = APP / "roop" / "procmgr_batch.py"


class ProcessMgrBoundaryTest(unittest.TestCase):
    def test_batch_orchestration_lives_in_its_own_mixin(self):
        process_source = PROCESS_MGR.read_text(encoding="utf-8")
        batch_source = BATCH.read_text(encoding="utf-8")
        process_tree = ast.parse(process_source, filename=str(PROCESS_MGR))
        batch_tree = ast.parse(batch_source, filename=str(BATCH))

        process_methods = {
            node.name
            for node in ast.walk(process_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        batch_methods = {
            node.name
            for node in ast.walk(batch_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        self.assertFalse(any(isinstance(node, ast.ClassDef) and node.name == "ProcessMgr"
                             and any(isinstance(method, ast.FunctionDef) and method.name == "run_batch_inmem"
                                     for method in node.body) for node in process_tree.body))
        self.assertIn("run_batch_inmem", batch_methods)
        self.assertIn("BatchProcessingMixin", process_source)


    def test_extracted_module_has_a_single_runtime_entry_point(self):
        tree = ast.parse(BATCH.read_text(encoding="utf-8"), filename=str(BATCH))
        mixin = next(node for node in tree.body
                     if isinstance(node, ast.ClassDef)
                     and node.name == "BatchProcessingMixin")
        methods = [node.name for node in mixin.body
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
        # One public entry point. Its body may sit in one private method: run_batch_inmem wraps
        # _run_batch_inmem in recognizer_adaface.render_scope() so the crop policy lasts exactly
        # one render (test_recognition_crop_keypoints overrides that body as its seam).
        self.assertEqual(["run_batch_inmem"], [m for m in methods if not m.startswith("_")])
        self.assertLessEqual(set(m for m in methods if m.startswith("_")), {"_run_batch_inmem"})


if __name__ == "__main__":
    unittest.main()
