import os
import sys
import numpy as np
import pytest

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, APP)

from roop import model_integrity, session_pool, strict_session, utilities  # noqa: E402
from roop.processors import Enhance_VQFR as vqfr  # noqa: E402

class Binding:
    def __init__(self, session):
        self.session, self.inputs, self.output = session, {}, None
    def bind_cpu_input(self, name, value):
        self.inputs[name] = value
    def bind_output(self, name, device):
        self.output = (name, device)
    def copy_outputs_to_cpu(self):
        return [self.session.output]

class Session:
    def __init__(self):
        self.output = np.zeros((1, 3, 512, 512), np.float32)
        self.calls = 0
    def io_binding(self):
        return Binding(self)
    def run_with_iobinding(self, binding):
        self.calls += 1
        self.binding = binding

@pytest.fixture
def make_enhancer(monkeypatch):
    sessions = []
    monkeypatch.setenv('ROOP_AUTO_BYPASS_RESTORER_NATIVE_SWAP', '0')
    monkeypatch.setattr(vqfr, 'resolve_relative_path', lambda _: 'VQFRv2.onnx')
    monkeypatch.setattr(model_integrity, 'require_admitted_model_file', lambda path: path)
    monkeypatch.setattr(vqfr, 'providers_for', lambda *args: (['CPUExecutionProvider'], None))
    monkeypatch.setattr(utilities, 'get_onnx_session_options', lambda: None)
    def build(*args, **kwargs):
        sessions.append(Session())
        return sessions[-1]
    monkeypatch.setattr(strict_session, 'create_strictly_accelerated_session', build)
    monkeypatch.setattr(session_pool, 'pooling_enabled', lambda: False)
    def make(pool_failure=False):
        if pool_failure:
            monkeypatch.setattr(session_pool, 'pooling_enabled', lambda: True)
            monkeypatch.setattr(session_pool, 'pool_size', lambda **_: 2)
            def fail_pool(*args, **kwargs):
                raise RuntimeError('test pool failure')
            monkeypatch.setattr(session_pool, 'SessionPool', fail_pool)
        enhancer = vqfr.Enhance_VQFR()
        enhancer.Initialize({'devicename': 'cpu'})
        return enhancer, sessions
    return make

def frame(size=512):
    y, x = np.indices((size, size))
    out = np.empty((size, size, 3), np.uint8)
    out[..., 0], out[..., 1], out[..., 2] = x % 256, y % 256, (x * 7 + y * 3) % 256
    return out

def test_run_binds_main_dec_and_roundtrips_asymmetric_bgr(make_enhancer):
    enhancer, sessions = make_enhancer()
    source = frame()
    lut = np.arange(256, dtype=np.float32) / 127.5 - 1.0
    expected = lut[source.transpose(2, 0, 1)[::-1]][None]
    sessions[0].output = expected.copy()
    restored, scale = enhancer.Run(None, None, source)
    binding = sessions[0].binding
    np.testing.assert_array_equal(binding.inputs['x_lq'], expected)
    assert binding.inputs['x_lq'].dtype == np.float32
    assert binding.inputs['fidelity_ratio'].dtype == np.float32
    assert binding.inputs['fidelity_ratio'].shape == ()
    assert binding.output == ('main_dec', 'cpu')
    assert scale == 1
    np.testing.assert_allclose(restored[0, 7], source[0, 7], atol=1)

@pytest.mark.parametrize('kind', ['nonfinite', 'collapsed'])
def test_bad_model_output_falls_back_to_input(make_enhancer, kind):
    enhancer, sessions = make_enhancer()
    source = frame()
    if kind == 'nonfinite':
        output = np.random.default_rng(4).uniform(-0.8, 0.8, (1, 3, 512, 512)).astype(np.float32)
        output[0, 1, 13, 19] = np.nan
    else:
        output = np.full((1, 3, 512, 512), 0.1, np.float32)
    sessions[0].output = output
    restored, scale = enhancer.Run(None, None, source)
    assert scale == 1
    np.testing.assert_array_equal(restored, source)

def test_values_below_minus_one_clip_to_black(make_enhancer):
    enhancer, sessions = make_enhancer()
    output = np.random.default_rng(7).uniform(-0.8, 0.8, (1, 3, 512, 512)).astype(np.float32)
    output[0, 2, 8, 11] = -1.25
    sessions[0].output = output
    restored, _ = enhancer.Run(None, None, frame())
    assert restored[8, 11, 0] == 0

def test_256_crop_uses_512_output_and_sized_scale(make_enhancer):
    enhancer, sessions = make_enhancer()
    sessions[0].output = np.random.default_rng(9).uniform(-0.8, 0.8, (1, 3, 512, 512)).astype(np.float32)
    restored, scale = enhancer.Run(None, None, frame(256))
    assert restored.shape == (512, 512, 3)
    assert scale == 2

def test_empty_frame_skips_inference(make_enhancer):
    enhancer, sessions = make_enhancer()
    empty = np.empty((0, 0, 3), np.uint8)
    assert enhancer.Run(None, None, empty) == (empty, 1)
    assert sessions[0].calls == 0

def test_pool_creation_failure_uses_single_session(make_enhancer):
    enhancer, sessions = make_enhancer(pool_failure=True)
    assert enhancer.pool is None
    enhancer.Run(None, None, frame())
    assert [session.calls for session in sessions] == [1, 0]

def test_release_then_initialize_builds_a_fresh_session(make_enhancer):
    enhancer, sessions = make_enhancer()
    first = enhancer.model_vqfr
    enhancer.Release()
    enhancer.Initialize({'devicename': 'cpu'})
    assert enhancer.model_vqfr is not first
    enhancer.Run(None, None, frame())
    assert sessions[1].calls == 1

def test_ui_name_resolves_through_process_manager_to_vqfr_class():
    from roop import core
    from roop.ProcessMgr import ProcessMgr
    selection = core.enhancer_plugin('VQFR v2')
    assert selection == {'vqfr': {}}
    class_name = ProcessMgr.plugins[next(iter(selection))]
    plugin = utilities.str_to_class(f'roop.processors.{class_name}', class_name)
    assert isinstance(plugin, vqfr.Enhance_VQFR)
    assert plugin.processorname == 'vqfr'

def test_canary_feeds_the_scalar_and_reads_the_picture_not_the_first_output():
    from types import SimpleNamespace as N
    from roop import aux_canary
    session = N(get_inputs=lambda: [N(name='x_lq', shape=[1, 3, 512, 512], type='tensor(float)'),
                                    N(name='fidelity_ratio', shape=[], type='tensor(float)')],
                get_outputs=lambda: [N(name=n) for n in ('enc_feat', 'quant_logit', 'texture_dec', 'main_dec')])
    feed = aux_canary.build_feeds('vqfrv2', session)[0]
    assert feed['fidelity_ratio'].shape == () and feed['fidelity_ratio'] == vqfr.Enhance_VQFR.FIDELITY
    assert aux_canary._first_output(session) == ['main_dec']

def test_mixed_tensorrt_is_kept_because_its_fp32_engine_paints_a_wrong_face(tmp_path):
    from roop.precision_policy import providers_for
    providers, decision = providers_for('vqfr', [('TensorrtExecutionProvider', {
        'trt_fp16_enable': True, 'trt_engine_cache_path': str(tmp_path)})], requested='mixed')
    assert decision.effective == 'mixed'
    assert providers[0][1]['trt_fp16_enable'] is True


TRT = [('TensorrtExecutionProvider', {'trt_fp16_enable': 'True'}), 'CUDAExecutionProvider', 'CPUExecutionProvider']


def _names(chain):
    return [p if isinstance(p, str) else p[0] for p in chain]


def test_asking_for_fp32_never_builds_the_broken_tensorrt_engine():
    from roop.precision_policy import providers_for
    chain, _ = providers_for('vqfr', TRT, None, requested='fp32')
    assert _names(chain) == ['CUDAExecutionProvider', 'CPUExecutionProvider']
    kept, _ = providers_for('codeformer', TRT, None, requested='fp32')
    assert 'TensorrtExecutionProvider' in _names(kept)


def test_a_failed_check_goes_straight_to_cuda(monkeypatch):
    from roop import aux_canary, trt_health
    built = []
    monkeypatch.setattr(trt_health, 'guard_session', lambda session, *_: session)
    monkeypatch.setattr(aux_canary, '_record_downgrade', lambda *_: None)
    monkeypatch.setattr(aux_canary, 'check_session',
                        lambda *_: aux_canary.CanaryResult('vqfrv2', False, 'wrong picture'))
    _session, used = aux_canary.guarded_build('vqfrv2', 'VQFRv2.onnx', TRT, lambda chain: built.append(_names(chain)))
    assert built == [_names(TRT), ['CUDAExecutionProvider', 'CPUExecutionProvider']] and _names(used) == built[1]


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())
