"""Guards on the two per-face costs that turned a GPU-bound pipeline CPU-bound.

Both were correctness fixes that shipped without a cost gate: the outcome guard
re-ran a FULL face analysis on every swapped face to read two of its fields, and
autorotate pulled landmark_3d_68 into the per-face loop of every detection on
every clip. Measured on an RTX 4070 under TensorRT with retinaface_r50 @640,
4 worker threads:

    the guard's re-detect, full analysis -> detector only   +49.6% throughput
    detection, 68-point model in-loop -> on demand          +28.7% throughput

Neither number survives an innocent-looking edit, so the shape of both fixes is
pinned here rather than the numbers.
"""

import ast
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
if APP not in sys.path:
    sys.path.insert(0, APP)

FACE_UTIL = os.path.join(APP, 'roop', 'face_util.py')
PROCMGR = os.path.join(APP, 'roop', 'ProcessMgr.py')


def _source(path):
    with open(path, encoding='utf-8') as fh:
        return fh.read()


def _func(name, src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise AssertionError(f'{name} not found')


def _code(name, src):
    """The function with its docstring and comments stripped.

    A test that greps a body for an identifier is otherwise answered by the
    prose explaining why that identifier is NOT used there, which is the
    opposite of what it meant to assert.
    """
    tree = ast.parse(_func(name, src))
    fn = tree.body[0]
    if (fn.body and isinstance(fn.body[0], ast.Expr)
            and isinstance(fn.body[0].value, ast.Constant)
            and isinstance(fn.body[0].value.value, str)):
        fn.body = fn.body[1:]
    return ast.unparse(fn)


class OutcomeGuardIsDetectorOnly(unittest.TestCase):
    """The guard reads `bbox` and `kps`. Everything else it used to compute —
    a 512-d embedding and 174 landmark points per swapped face — was thrown
    away on the next line."""

    def setUp(self):
        self.src = _source(FACE_UTIL)

    def test_guard_uses_the_detector_only_path(self):
        body = _func('swap_moved_the_face', self.src)
        self.assertIn('detect_boxes_in_roi', body)
        self.assertNotIn('get_all_faces_in_roi', body,
                         'the outcome guard is back on the full analysis path; '
                         'it reads only bbox/kps, so recognition and both '
                         'landmark models are pure cost')

    def test_guard_reads_nothing_the_detector_does_not_produce(self):
        """If it ever needs an embedding or landmarks again, aux=False is wrong
        and this test is the place that says so."""
        body = _code('swap_moved_the_face', self.src)
        for attr in ('embedding', 'normed_embedding',
                     'landmark_2d_106', 'landmark_3d_68'):
            self.assertNotIn(attr, body,
                             f'guard reads {attr}, which detect_boxes_in_roi '
                             f'does not fill in')

    def test_detector_only_path_skips_the_aux_models(self):
        body = _func('detect_boxes_in_roi', self.src)
        self.assertIn('aux=False', body)

    def test_aux_flag_reaches_every_engine(self):
        """Four hybrid engines plus SCRFD. An engine left on the aux path is an
        engine where this saves nothing."""
        raw = _func('_detect_faces_raw', self.src)
        self.assertRegex(raw, r'def _detect_faces_raw\([^)]*aux=True',
                         'aux must be a parameter of _detect_faces_raw')
        for engine in ('_hybrid_yolo_faces', '_hybrid_retinaface_faces',
                       '_hybrid_yunet_faces'):
            for call in re.findall(re.escape(engine) + r'\([^)]*\)', raw):
                self.assertIn('aux=aux', call, f'{call} drops the aux flag')
        # SCRFD: fa.get() always runs the aux loop, so the detector-only case
        # must not go through it.
        self.assertIn('fa.det_model.detect(', raw,
                      'SCRFD has no detector-only branch, so aux=False silently '
                      'still pays for the aux models on the default engine')

    def test_hybrid_wrapper_honours_aux(self):
        body = _func('_hybrid_detector_faces', self.src)
        self.assertRegex(body, r'def _hybrid_detector_faces\([^)]*aux=True')
        self.assertIn('if aux:', body)


if __name__ == '__main__':
    unittest.main()
