"""P8E: what Auto-tune may keep: 600 measured frames, the engine that really ran, and the same picture."""
import json
import os
import sys
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import api  # noqa: E402,F401  (binds the routes)
import routes_autotune as routes  # noqa: E402
import settings as settings_mod  # noqa: E402
from roop.benchmark import autotune as at  # noqa: E402

BASE, FAST = at.Arm('tensorrt', 0), at.Arm('tensorrt', 2)


def _session(look, available=5000, frames=None, fast=20.0):
    seen = []

    def measure(arm, wanted, phase):
        seen.append((arm.key, wanted, phase))
        return at.ArmRun(arm=arm, phase=phase, frames=frames or wanted, fps=fast if arm == FAST else 10.0, swaps=100,
                         effective_batch=arm.batch, effective_provider='tensorrt', output=f'{arm.key}#{len(seen)}')

    def compare(a, b):
        same_arm = a.split('#')[0] == b.split('#')[0]
        return look[0] if same_arm else look[1]
    out = at.AutoTuneSession(measure, None, ['tensorrt'], 2, BASE, available_frames=available, compare=compare).run()
    return out, seen


def test_a_faster_setting_with_the_same_picture_is_kept():
    out, _ = _session((99.0, 99.0))
    assert out['winner']['arm'] == FAST.key and out['winner']['changed']


def test_a_faster_setting_that_changes_the_picture_is_not():
    out, _ = _session((99.0, 25.0))
    assert not out['winner']['changed']
    assert 'picture' in out['confirm'][0]['reason']


def test_a_setting_may_differ_as_much_as_the_current_one_differs_from_itself():
    out, _ = _session((30.0, 30.0))
    assert out['winner']['changed']


def test_pictures_that_could_not_be_compared_keep_the_current_setting():
    out, _ = _session((99.0, None))
    assert not out['winner']['changed']


def test_a_short_clip_changes_nothing_and_is_not_rendered_again():
    out, seen = _session((99.0, 99.0), available=240)
    assert not out['winner']['changed']
    assert not [s for s in seen if s[2] == 'confirm']


def test_a_confirmation_that_ended_early_does_not_count():
    out, _ = _session((99.0, 99.0), frames=300)
    assert not out['winner']['changed']


def test_an_arm_whose_engine_is_not_known_is_not_a_measurement():
    assert not at.ArmRun(arm=FAST, phase='screen', frames=600, fps=20.0, swaps=5, effective_batch=2,
                         effective_provider=None).honest


def test_the_engine_is_read_from_the_swapper_not_from_the_request(tmp_path):
    entry = SimpleNamespace(startframe=0, endframe=900, filename='x.mp4')

    def render(_payload, **_kw):
        routes.roop_globals.last_render_timing = {'frames': 600, 'fps': 9.0, 'swaps': 5, 'provider': 'cuda',
                                                  'output': 'x.mp4'}
        routes._progress['error'] = ''
    with mock.patch.object(routes, '_run_swap', render), mock.patch.object(routes, '_SCRATCH', str(tmp_path)), \
            mock.patch.object(routes, '_progress', {'processing': False}):
        run = routes._measure({}, entry, at.Arm('tensorrt', 0), 600, 'confirm')
    assert run.effective_provider == 'cuda' and not run.honest


def test_a_render_whose_frames_failed_is_not_a_fast_render(tmp_path):
    """2026-12-23: CUDA failed on 150 of 150 frames, wrote the original video and reported 297 swaps at 16 fps."""
    entry = SimpleNamespace(startframe=0, endframe=900, filename='x.mp4')

    def render(_payload, **_kw):
        routes.roop_globals.last_render_timing = {'frames': 600, 'fps': 16.0, 'swaps': 297, 'provider': 'tensorrt',
                                                  'failed_frames': 150}
        routes._progress['error'] = ''
    with mock.patch.object(routes, '_run_swap', render), mock.patch.object(routes, '_SCRATCH', str(tmp_path)), \
            mock.patch.object(routes, '_progress', {'processing': False}):
        run = routes._measure({}, entry, at.Arm('tensorrt', 0), 600, 'confirm')
    assert not run.honest and '150 frame(s) failed' in run.error


def test_a_render_whose_finished_file_was_rejected_is_not_a_measurement(tmp_path):
    """A clip that stops decoding early fails the frame-count check; its rate is worked out from the full range."""
    entry = SimpleNamespace(startframe=0, endframe=900, filename='x.mp4')

    def render(_payload, **_kw):
        routes.roop_globals.last_render_timing = {'frames': 600, 'fps': 16.0, 'swaps': 297, 'provider': 'tensorrt',
                                                  'failed_frames': 0, 'output': ''}
        routes._progress['error'] = ''
    with mock.patch.object(routes, '_run_swap', render), mock.patch.object(routes, '_SCRATCH', str(tmp_path)), \
            mock.patch.object(routes, '_progress', {'processing': False}):
        run = routes._measure({}, entry, at.Arm('tensorrt', 0), 600, 'confirm')
    assert not run.honest and 'finished video' in run.error
    assert not list(tmp_path.iterdir())


def test_the_bound_engine_is_the_newest_record():
    from roop import model_lifecycle as ml
    with mock.patch.object(ml, '_MODEL_REGISTRY', [
            SimpleNamespace(model='faceswap:x', provider='TensorrtExecutionProvider'),
            SimpleNamespace(model='faceswap:x', provider='CUDAExecutionProvider'),
            SimpleNamespace(model='xseg', provider='CPUExecutionProvider')]):
        assert ml.bound_provider('faceswap') == 'cuda' and ml.bound_provider('nothing') is None


def test_the_worst_block_is_what_counts():
    plain = np.full((64, 96, 3), 100, np.uint8)
    face = plain.copy()
    face[:32, :32] += 20                        # one block of six
    assert at.look_db([plain], [plain]) == 99.0
    assert at.look_db([plain], [face]) == pytest.approx(20 * np.log10(255 / 20), abs=0.1)
    assert at.look_db([plain, plain], [plain]) is None          # not the same number of frames


# ── the endpoint ──────────────────────────────────────────────────────────

@pytest.fixture
def ready(monkeypatch, tmp_path):
    entry = SimpleNamespace(startframe=0, endframe=900, filename=__file__)
    monkeypatch.setattr(api, '_terms_refusal', lambda: None)
    monkeypatch.setattr(routes, '_last_payload', {'target_index': 0})
    monkeypatch.setattr(routes, '_last_project', 'p1')
    monkeypatch.setattr(routes, '_run_swap', lambda *a, **k: None)
    monkeypatch.setattr(routes, '_progress', {'processing': False})
    monkeypatch.setattr(routes, '_session', None)
    monkeypatch.setattr(routes, '_target_entry', lambda _p: (entry, None))
    monkeypatch.setattr(at, 'RESULT_FILE', str(tmp_path / 'result.json'))
    return entry


def test_a_computer_without_an_admitted_gpu_engine_gets_a_reason(ready, monkeypatch):
    monkeypatch.setattr(routes, '_admitted_providers', lambda: ([], {'cuda': 'no NVIDIA GPU'}))
    reply = routes.autotune_start()
    assert reply.status_code == 409 and 'no NVIDIA GPU' in json.loads(reply.body)['message']


def test_a_clip_under_600_frames_is_refused_before_any_render(ready):
    ready.endframe = 240
    reply = routes.autotune_start()
    assert reply.status_code == 409 and '600' in json.loads(reply.body)['message']
    status = routes.autotune_status()
    assert not status['ready'] and '600' in status['reason']


# ── another graphics card ─────────────────────────────────────────────────

RESULT = {'applied': {'perf_batch_max': '4'}, 'previous': {'perf_batch_max': 'auto', 'provider': 'cuda'},
          'hardware_signature': 'v2|old'}


def _undo(tmp_path, config, signature='v2|new', result=RESULT):
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(result), encoding='utf-8')
    return at.undo_on_other_hardware(config, signature, str(path))


def test_a_tuned_value_does_not_follow_the_settings_to_another_card(tmp_path):
    assert _undo(tmp_path, {'perf_batch_max': '4', 'provider': 'tensorrt'}) == {'perf_batch_max': 'auto'}


def test_a_value_the_user_set_afterwards_stays(tmp_path):
    assert _undo(tmp_path, {'perf_batch_max': '8'}) == {}


def test_a_result_of_this_card_stays(tmp_path):
    assert _undo(tmp_path, {'perf_batch_max': '4'}, signature='v2|old') == {}


def test_the_settings_apply_it_when_the_card_changed(tmp_path):
    config = tmp_path / 'config.yaml'
    config.write_text("hardware_signature: 'v2|aaaaaaaaaaaaaaaaaaaaaaaa'\nperf_batch_max: '4'\n", encoding='utf-8')
    path = tmp_path / 'result.json'
    path.write_text(json.dumps(RESULT), encoding='utf-8')
    with mock.patch.object(at, 'RESULT_FILE', str(path)), \
            mock.patch.object(settings_mod, 'hardware_signature', lambda *_a: 'v2|bbbbbbbbbbbbbbbbbbbbbbbb'):
        assert settings_mod.Settings(str(config)).perf_batch_max == 'auto'


def load_tests(loader, tests, pattern):
    """Expose this module's bare `test_*` functions to `unittest discover`."""
    try:
        from tests.unittest_shim import load_tests_for
    except ImportError:  # discovery started from inside tests/
        from unittest_shim import load_tests_for
    return load_tests_for(globals())
