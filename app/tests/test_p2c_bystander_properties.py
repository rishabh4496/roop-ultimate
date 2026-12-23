"""Seeded randomised bystander properties for compute_selected_assignment.

Expected limits are recomputed here from raw distances; no module helpers used.
"""
import os
import sys
import time
from functools import lru_cache

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from roop import selected_routing as sr  # noqa: E402

GATE, HOLD, N, SEED = 0.5, 0.75, 3000, 20261222
_ELAPSED = []

def _dist(rng):
    lo, hi = [(0.02, 0.30), (0.45, 0.55), (0.55, 0.75), (0.80, 1.20)][int(rng.integers(4))]
    return float(rng.uniform(lo, hi))

def _case(rng):
    nf = int(rng.integers(1, 5))
    groups = sorted(int(g) for g in rng.choice(6, size=int(rng.integers(1, 4)), replace=False))
    nsrc = int(rng.integers(1, 4))
    return dict(
        nf=nf, groups=groups, nsrc=nsrc,
        selected=[g for g in groups if rng.random() < 0.5],
        sel_idx=int(rng.integers(nsrc)),
        d=[{g: _dist(rng) for g in groups} for _ in range(nf)],
        shared={f for f in range(nf) if rng.random() < 0.25},
        bound=[None if rng.random() < 0.4 else int(rng.integers(nsrc)) for _ in range(nf)])

def _call(c):
    d = c['d']
    return sr.compute_selected_assignment(
        list(range(c['nf'])), list(c['groups']), list(c['groups']), set(c['selected']),
        c['sel_idx'], c['nsrc'], GATE,
        identity_match=lambda refs, f: (0, d[f][refs[0]]),  # one capture per person: datum == group id
        unreliable=lambda f: f in c['shared'],
        track_binding=lambda f: c['bound'][f],
        hold_threshold=HOLD)

def _person(c, src):
    """Selected person owning source `src`: selected_index if one selected, else rank."""
    sel = [g for g in c['groups'] if g in c['selected']]
    rank = {g: i for i, g in enumerate(sorted(c['groups']))}
    hits = [g for g in sel if (c['sel_idx'] if len(sel) == 1 else rank[g]) == src]
    return hits[0] if len(hits) == 1 else None

def _a(c, r):
    return f"swapped {r.pending} with empty selection" if not c['selected'] and r.pending else None

def _b(c, r):
    faces = [f for _, f in r.pending]
    srcs = [s for s, _ in r.pending]
    people = [p for p in (_person(c, s) for s in srcs) if p is not None]
    if len(set(faces)) != len(faces) or len(set(srcs)) != len(srcs) or len(set(people)) != len(people):
        return f"face, source or selected person used twice: {r.pending}"
    return None

def _c(c, r):
    for s, f in r.pending:
        g = _person(c, s)
        if not 0 <= s < c['nsrc']:
            return f"face {f} got source {s}, out of range for {c['nsrc']} sources"
        if g is None:
            return f"face {f} got source {s}, which no selected person owns"
        if c['d'][f][g] > HOLD:
            return f"face {f} -> person {g} at {c['d'][f][g]:.3f}, over hold gate {HOLD}"
    return None

def _d(c, r):
    bad = [f for _, f in r.pending if f in c['shared']]
    return f"crop-shared face swapped: {bad}" if bad else None

def _e(c, r):
    for s, f in r.pending:
        g = _person(c, s)
        if g is None:
            continue
        for f2 in range(c['nf']):
            if f2 != f and f2 not in c['shared'] and c['d'][f2][g] <= GATE:
                return f"face {f} swapped for person {g}; usable face {f2} within gate at {c['d'][f2][g]:.3f}"
        for q in c['selected']:
            if q != g and c['d'][f][q] <= GATE:
                return f"face {f} swapped for person {g}; within gate of selected person {q} at {c['d'][f][q]:.3f}"
    return None

def _f(c, r):
    swapped = {f for _, f in r.pending}
    if sorted(r.reasons) != list(range(c['nf'])):
        return f"reason keys {sorted(r.reasons)} != all faces"
    for f in range(c['nf']):
        if not isinstance(r.reasons[f], str) or r.reasons[f].startswith("swapped") != (f in swapped):
            return f"face {f} reason {r.reasons[f]!r} but pending={f in swapped}"
    return None

@lru_cache(maxsize=None)
def _cases():
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    out = [(c, _call(c)) for c in (_case(rng) for _ in range(N))]
    _ELAPSED.append(time.perf_counter() - t0)
    return out

def _verify(check):
    bad = [(c, r, m) for c, r in _cases() for m in [check(c, r)] if m]
    if bad:
        c, r, m = min(bad, key=lambda x: (x[0]['nf'], len(x[0]['groups']), len(x[0]['selected'])))
        raise AssertionError(f"{len(bad)}/{N} cases fail. Smallest: {m}\n"
                             f"  inputs={c}\n  pending={r.pending} reasons={r.reasons}")

def test_generation_under_20_seconds():
    _cases()
    assert _ELAPSED[0] < 20, f"took {_ELAPSED[0]:.1f}s"

@pytest.mark.parametrize("check", [_a, _b, _c, _d, _e, _f], ids=lambda f: f.__name__)
def test_property(check):
    _verify(check)

def test_two_actors_bystander_rival_nobody_swapped():
    c = dict(nf=2, groups=[0, 1], nsrc=2, selected=[0, 1], sel_idx=0,
             d=[{0: 0.10, 1: 0.45}, {0: 0.48, 1: 0.90}], shared=set(), bound=[1, None])
    r = _call(c)
    assert r.pending == [], f"nobody may be swapped; pending={r.pending} inputs={c}"


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
