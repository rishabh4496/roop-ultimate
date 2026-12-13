"""Stage 5: the flow-guided HF stabiliser's residual band (`base=` = the swap crop the restorer was given)."""
import numpy as np

from roop.temporal_smoother import HighFrequencyFlowStabilizer


def _scene(seed=0, size=128):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    base = 120 + 40 * np.sin(xx / 9.0) * np.cos(yy / 13.0)            # structure the flow can lock onto
    swap = np.clip(np.stack([base, base * 0.9, base * 0.8], -1) + rng.normal(0, 6, (size, size, 3)), 0, 255)
    return swap.astype(np.uint8), rng


def _run(band, frames=12, weight=0.6):
    stab = HighFrequencyFlowStabilizer(weight=weight, enabled=True, vram_filter='off', backend='dis')
    swap, rng = _scene()
    outs = []
    for t in range(frames):
        hallucinated = rng.normal(0, 5, swap.shape)                    # new pore field every frame
        restored = np.clip(swap.astype(np.float32) + hallucinated, 0, 255).astype(np.uint8)
        outs.append(stab.stabilize(restored, track_id=('t', True), frame_index=t,
                                   base=swap if band == 'residual' else None).astype(np.float32))
    return outs, swap, stab


def _temporal_change(outs):
    return float(np.mean([np.abs(outs[i] - outs[i - 1]).mean() for i in range(4, len(outs))]))


def test_residual_band_locks_the_hallucinated_detail():
    off, _, _ = _run('hf', weight=0.0)
    res, _, stab = _run('residual')
    assert stab.stats()['applied'] >= 10
    assert _temporal_change(res) < 0.8 * _temporal_change(off)


def test_residual_band_keeps_the_swap_detail():
    """The swap crop's own texture is the base; carrying only the residual must not soften it."""
    res, swap, _ = _run('residual')
    hf = lambda img: img - __import__('cv2').GaussianBlur(img, (0, 0), 1.0)  # noqa: E731
    swap_hf = hf(swap.astype(np.float32))
    out_hf = hf(res[-1])
    corr = np.corrcoef(swap_hf.ravel(), out_hf.ravel())[0, 1]
    assert corr > 0.75


def test_base_of_another_size_is_resized_and_bands_do_not_share_state():
    stab = HighFrequencyFlowStabilizer(weight=0.5, enabled=True, vram_filter='off')
    swap, _ = _scene(size=64)
    big = np.repeat(np.repeat(swap, 2, 0), 2, 1)
    out = stab.stabilize(big, track_id=('t', True), frame_index=0, base=swap)
    assert out.shape == big.shape
    stab.stabilize(big, track_id=('t', True), frame_index=1)              # sigma band: its own key
    keys = set(stab._states)
    assert (('track', ('t', True), 'residual') in keys) and (('track', ('t', True)) in keys)


def test_a_scene_cut_flush_keeps_the_run_tallies():
    """scene_detector flushes the temporal filters on every cut. It used to call reset(), which also zeroed the
    counters the end-of-render summary reads: the gate clip (4 cuts) reported "applied 8/8" for 364 faces."""
    from types import SimpleNamespace
    from roop.scene_detector import flush_pipeline_temporal_buffers
    from roop.temporal_smoother import AdaptiveLandmarkSmoother
    _outs, _swap, stab = _run('hf', frames=6)
    before = stab.stats()['applied']
    assert before >= 4 and stab._states
    lm = AdaptiveLandmarkSmoother()
    lm._counts.bump('applied')
    flush_pipeline_temporal_buffers(SimpleNamespace(_hf_stabilizer=stab, _landmark_smoother=lm))
    assert not stab._states and stab.stats()['applied'] == before
    assert lm._counts.snapshot().get('applied') == 1
    stab.reset()                                   # job start still clears both
    assert stab.stats()['applied'] == 0


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
