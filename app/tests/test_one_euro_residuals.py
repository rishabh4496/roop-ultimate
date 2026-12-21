"""Residual metrics for the scalar OneEuroFilter (`roop/one_euro.py`, default parameters).

Numbers were MEASURED from the real implementation before being pinned (script run with
min_cutoff=0.05, beta=0.02, d_cutoff=1.0, dt = 1 sample, Gaussian noise sigma = 1.0):

  steady-state jitter ratio (out std / in std, samples 200..2000):
      seed 0 -> 0.448   seed 1 -> 0.457   seed 2 -> 0.439
      asserted bound: < 0.50
  step 0 -> 10 at sample 100, noiseless:
      |err| <= 0.5 first reached 5 samples after the step
      |err| <= 0.1 first reached 10 samples after the step
      y[100..103] = 5.83, 7.82, 8.67, 9.11
      asserted bound: within 0.5 (5 % of the step) in <= 7 samples
"""
import os
import sys

import numpy as np

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP not in sys.path:
    sys.path.insert(0, APP)

from roop.one_euro import OneEuroFilter  # noqa: E402


def _run(signal):
    f = OneEuroFilter()
    return np.array([f(np.array([v], dtype=np.float64), float(i))[0] for i, v in enumerate(signal)])


def test_steady_noisy_signal_loses_more_than_half_its_jitter():
    for seed in (0, 1, 2):
        noise = np.random.default_rng(seed).normal(0.0, 1.0, 2000)
        out = _run(noise)
        ratio = out[200:].std() / noise[200:].std()
        assert ratio < 0.50, f"seed {seed}: jitter ratio {ratio:.3f} (measured ~0.44-0.46)"


def test_step_settles_within_five_percent_in_a_few_samples():
    sig = np.zeros(300)
    sig[100:] = 10.0
    err = np.abs(_run(sig) - 10.0)
    settled = [i - 100 for i in range(100, 300) if err[i] <= 0.5]
    assert settled, "filter never settled to within 0.5 of the step"
    assert settled[0] <= 7, f"settled after {settled[0]} samples (measured 5)"
    # and it stays there: no overshoot back out of the band
    assert err[100 + settled[0]:].max() <= 0.5 + 1e-9


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
