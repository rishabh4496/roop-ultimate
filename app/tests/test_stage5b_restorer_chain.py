"""Stage 5B: the second restorer slot (roop/core.enhancer_plugin, get_processing_plugins) and the chain wiring."""
import os

import pytest

import roop.globals as G
from roop import core

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Every restorer name the UI offers -> the processor key it built before the helper existed.
EXPECTED = {
    'GFPGAN': 'gfpgan', 'Codeformer': 'codeformer', 'CodeFormer': 'codeformer', 'Codeformer (fp16)': 'codeformer',
    'DMDNet': 'dmdnet', 'GPEN 256': 'gpen', 'GPEN 256 Pro': 'gpen_256_pro', 'GPEN 256 Ultra': 'gpen_256_pro',
    'GPEN Realistic': 'gpen_realistic', 'GPEN': 'gpen', 'GPEN Ultimate': 'gpen_ultimate', 'GPEN 1024': 'gpen',
    'UltraMax': 'ultramax', 'Restoreformer++': 'restoreformer++', 'Restore Ultra': 'restore_ultra',
    'KEEP (sidecar)': 'keep', 'Tile Diffusion': 'tile_diffusion',
}


@pytest.mark.parametrize('name, key', sorted(EXPECTED.items()))
def test_every_restorer_name_maps_to_its_old_processor(name, key):
    assert list(core.enhancer_plugin(name)) == [key]


def test_none_adaptive_and_unknown_names_map_to_nothing():
    for name in ('None', 'Adaptive', '', None, 'nonsense'):
        assert core.enhancer_plugin(name) == {}


def _plugins(monkeypatch, r1, r2):
    monkeypatch.setattr(G, 'selected_enhancer', r1, raising=False)
    monkeypatch.setattr(G, 'restorer_2', r2, raising=False)
    return list(core.get_processing_plugins(['mask_realityux'], swap_model='inswapper'))


def test_restorer_2_runs_after_restorer_1_and_before_the_masks(monkeypatch):
    assert _plugins(monkeypatch, 'GPEN 256', 'Restore Ultra') == ['faceswap', 'gpen', 'restore_ultra', 'mask_realityux']
    assert _plugins(monkeypatch, 'GPEN 256', 'None') == ['faceswap', 'gpen', 'mask_realityux']


def test_the_same_processor_twice_and_adaptive_are_refused(monkeypatch, capsys):
    assert _plugins(monkeypatch, 'GPEN 256', 'GPEN') == ['faceswap', 'gpen', 'mask_realityux']
    assert 'second slot is ignored' in capsys.readouterr().out
    keys = _plugins(monkeypatch, 'Adaptive', 'Restore Ultra')
    assert 'restore_ultra' not in keys and 'adaptive_enhancer' in keys


def test_the_chain_feeds_restorer_2_restorer_1s_output_and_rescales_to_the_swap_crop():
    src = open(os.path.join(APP, 'roop', 'ProcessMgr.py'), encoding='utf-8').read()
    assert "_src_crop = fake_frame if _chain_in is None else _chain_in" in src
    assert "enh_input = _src_crop" in src
    assert "_invert_affine(np.asarray(M, np.float64) * _k_in)" in src
    assert "_tot = max(1, int(round(enhanced_frame.shape[1] / float(fake_frame.shape[1]))))" in src
    assert "if _enh_bypassed and p.type == 'enhance':" in src
    # the expression hook runs at the head of the chosen restorer's turn, and the post-stabiliser site only
    # when it did not
    # every restorer post-step and the HF residual take the expression-carrying chain as "the swap" once the
    # expression ran between restorers (otherwise restorer 2 recombined with fake_frame and undid the blinks)
    assert src.count("fake_frame if _swap_ref is None else _swap_ref") == 4    # dark guard, recombine, far-eye, regions
    head = src.index("_expr_slot = (_er.chain_slot(_expr_cfg.position, _enh_chain_len)")
    late = src.index("        if not _expr_done:\n")
    assert head < late


def test_the_vram_governor_budgets_restorer_2_and_liveportrait_and_keeps_old_signatures():
    from roop import vram_governor as vg
    base = vg.JobSpec(enhancer='GPEN 256')
    dual = vg.JobSpec(enhancer='GPEN 256', restorer_2='Restore Ultra', expression=True)
    p0, p1 = vg.estimate_budget_mb(base, 8, None), vg.estimate_budget_mb(dual, 8, None)
    assert 'restorer_2' not in p0 and 'expression' not in p0
    assert p1['restorer_2'] > 0 and p1['expression'] > 0
    assert base.signature() == vg.JobSpec(enhancer='GPEN 256', restorer_2='None').signature()
    assert dual.signature().endswith('|restorer2:Restore Ultra|expression')


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
