"""Stage 5: the restorer's place in the per-face chain.

    Swap -> Restore -> region weights -> Temporal (enhancer + flow HF) -> Colour / lighting -> Grain -> Composite

`process_face` and `paste_upscale` are straight-line code for one face; every stage below is a call site that
appears exactly once on the path that pastes a restored crop. The order of those call sites IS the order the
stages run in, so the contract is pinned on the source: a refactor that moves colour matching ahead of the
restorer (the restorer then regrades the matched tone), or grain ahead of the temporal filters (they average the
matched grain away), fails here with the two sites named.

Two paths exist. Stage 4 compositing (the live config: RealityUX mask + multiband) grades colour inside
`paste_upscale` (`crop_grade`), then camera-matches acuity and grain (`camera_match`), then blends the Laplacian
pyramid. The legacy path (no RealityUX) colour-matches the restored crop in `process_face`
(`color_match_after_enhance`) and adds grain in the merger post-ops, both after the temporal filters, then pastes.
The legacy path ALSO colour-matches the swap BEFORE the restorer (it feeds the restorer a better-exposed input);
the post-restore pass is what the paste sees.
"""
import inspect

from roop.ProcessMgr import ProcessMgr
from roop.procmgr_masking import MaskingMixin


def _positions(source, markers):
    out = []
    for name, marker in markers:
        assert source.count(marker) >= 1, f'{name}: marker {marker!r} not found'
        out.append((source.index(marker), name))
    return out


def _assert_ordered(source, markers):
    pos = _positions(source, markers)
    for (a, name_a), (b, name_b) in zip(pos, pos[1:]):
        assert a < b, f'{name_a} must run before {name_b}'


def test_process_face_restores_then_stabilises_then_grades_then_adds_grain():
    src = inspect.getsource(ProcessMgr.process_face)
    _assert_ordered(src, [
        ('restore', 'p.Run(_fs, _enh_face, enh_input)'),
        ('region weights', 'restore_regions.apply('),
        ('enhancer stabiliser', 'enhanced_frame, _enh_stab_done = self._stabilize_enhanced(\n                enhanced_frame'),
        ('flow HF stabiliser', '_hf.stabilize('),
        ('colour after restore (legacy)', "color_match_after_enhance', False)"),
        ('grain (legacy merger)', 'enhanced_frame = self.apply_merger_post('),
        ('composite', 'self.paste_upscale(fake_frame, enhanced_frame'),
    ])


def test_stage4_paste_grades_then_grains_then_blends():
    src = inspect.getsource(MaskingMixin.paste_upscale)
    _assert_ordered(src, [
        ('colour / lighting (Stage 4)', 'crop_grade('),
        ('acuity + grain (Stage 4)', 'camera_match('),
        ('Laplacian composite', 'laplacian_blend(roi_paste'),
    ])


def test_stage4_skips_the_legacy_colour_and_grain():
    """On the Stage 4 path the legacy colour pass and merger grain are off, so colour and grain each run once."""
    src = inspect.getsource(ProcessMgr.process_face)
    assert "stage4 is None and getattr(roop.globals, 'color_match_after_enhance'" in src
    assert 'stage4=stage4 is not None' in src
    from roop import procmgr_merger
    merger = inspect.getsource(procmgr_merger)
    assert "grain = 0.0 if stage4 else _cfg('merger_grain_match')" in merger


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
