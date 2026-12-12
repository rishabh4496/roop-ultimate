import logging
import time

import cv2
import numpy as np
import pytest

from roop.one_euro import MaskStabilizer
from roop.temporal_stabilizer import TemporalStabilizer, similarity_matrix, smooth_track
from roop.trt_health import guard_session, run_with_cuda_replay


POINTS = np.array([(38, 53), (73, 53), (56, 74), (42, 92), (69, 92)], np.float32)
PLATE = np.zeros((64, 64, 3), np.uint8)


def observation(points, dense=None):
    face = {'kps': points.copy(), 'bbox': np.r_[points.min(0) - 22, points.max(0) + 22]}
    if dense is not None:
        face.update(dense)
    return face


@pytest.mark.parametrize('offline', [False, True])
def test_static_landmark_jitter_variance_drops_at_least_80_percent(offline):
    rng = np.random.default_rng(26)
    raw = POINTS + rng.normal(0, 0.9, (600, 5, 2)).astype(np.float32)
    dense = {key: rng.normal(60, 0.9, (600, n, dim)).astype(np.float32)
             for key, n, dim in [('landmark_3d_68', 68, 3), ('landmark_2d_106', 106, 2),
                                 ('landmark_2d_203', 203, 2)]}
    faces = {i: observation(points, {k: v[i] for k, v in dense.items()})
             for i, points in enumerate(raw)}
    if offline:
        smooth_track(faces, (), 30)
    else:
        engine = TemporalStabilizer()
        for i, face in faces.items():
            engine.begin_frame(PLATE, i)
            engine.geometry(50, face)
    for key, signal in {'kps': raw, **dense}.items():
        filtered = np.stack([f[key] for f in faces.values()])
        ratio = filtered[30:-30].var(axis=0).mean() / signal[30:-30].var(axis=0).mean()
        assert ratio <= 0.20, (key, ratio)


def test_fast_pan_and_turn_have_less_than_1_5_px_instantaneous_lag():
    engine = TemporalStabilizer()
    center = POINTS.mean(axis=0)
    errors = []
    for i in range(90):
        moved = np.clip(i - 15, 0, 45)
        angle = 0.035 * moved
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        raw = (POINTS - center) @ rotation.T + center + [8.0 * moved, 0]
        face = observation(raw.astype(np.float32))
        engine.begin_frame(PLATE, i)
        engine.geometry(50, face)
        if 16 <= i <= 60:
            errors.append(np.linalg.norm(face['kps'] - raw, axis=1).max())
    assert max(errors) < 1.5, max(errors)


def test_cut_and_bbox_teleport_reset_on_the_first_frame():
    engine = TemporalStabilizer()
    for i in range(15):
        engine.begin_frame(PLATE, i)
        face = observation(POINTS + i * 0.2)
        engine.geometry(10, face)
        engine.affine(10, similarity_matrix([0, 0, i * 0.2, 0]))
    cut_plate = np.full_like(PLATE, 220)
    assert engine.begin_frame(cut_plate, 15)
    for i, shift in [(15, 1), (16, 300)]:
        if i == 16:
            assert not engine.begin_frame(cut_plate, i)
        points = POINTS + shift
        face = observation(points)
        face['swap_weight'] = np.float32(0.4)
        matrix = similarity_matrix([0, 0, shift, 0])
        engine.geometry(10, face)
        np.testing.assert_array_equal(face['kps'], points)
        np.testing.assert_array_equal(engine.affine(10, matrix), matrix)
        assert face['swap_weight'] == np.float32(0.4)


def test_offline_forward_backward_affine_is_symmetric_and_never_crosses_a_cut():
    rng = np.random.default_rng(83)
    raw = [POINTS + rng.normal(0, .9, (5, 2)).astype(np.float32) for _ in range(40)]
    raw[20:] = [points + [1, 0] for points in raw[20:]]
    forward = {i: observation(points) for i, points in enumerate(raw)}
    reverse = {i: observation(points) for i, points in enumerate(reversed(raw))}
    isolated = {i: observation(raw[i]) for i in range(20, 40)}
    for track in forward, reverse, isolated:
        smooth_track(track, {20}, 30, template='arcface', size=112)
    for i, face in forward.items():
        matrix = face['_stabilized_affine']
        np.testing.assert_allclose(matrix, reverse[39 - i]['_stabilized_affine'], atol=1e-5)
        np.testing.assert_allclose(matrix[:, :2].T @ matrix[:, :2],
                                   np.eye(2) * np.linalg.det(matrix[:, :2]), atol=1e-9)
        if i >= 20:
            np.testing.assert_array_equal(matrix, isolated[i]['_stabilized_affine'])


def test_expired_tracks_do_not_accumulate_over_50_000_frames():
    engine = TemporalStabilizer()
    for i in range(50_001):
        engine.begin_frame(PLATE, i)
        if i % 20 == 0:
            engine.geometry(i, observation(POINTS))
        assert len(engine.tracks) <= 1
    engine.begin_frame(PLATE, 50_001)
    engine.begin_frame(PLATE, 50_002)
    assert not engine.tracks


def test_flow_mask_tracks_translation_and_releases_a_hand_immediately():
    rng = np.random.default_rng(14)
    guide = rng.integers(25, 110, (112, 112), np.uint8)
    mask = np.zeros(guide.shape, np.float32)
    mask[:, 40:] = 1
    filt = MaskStabilizer(strength=.9, motion_beta=0, flow_warp=True, confidence_flow=True)
    filt.apply(mask, POINTS, 0, guide=guide, track_id=7)
    repeat = mask.copy()
    repeat[:, 39] = .4
    stable = filt.apply(repeat, POINTS, 1, guide=guide, track_id=7)
    assert stable[:, 39].mean() < .2
    moved = np.roll(guide, 5, axis=1)
    moved_mask = np.roll(mask, 5, axis=1)
    warped = filt.apply(moved_mask, POINTS, 2, guide=moved, track_id=7)
    assert warped[12:-12, 43].mean() < .3
    moved[30:80, 10:35] = 240
    moved_mask[30:80, 10:35] = 1
    released = filt.apply(moved_mask, POINTS, 3, guide=moved, track_id=7)
    np.testing.assert_array_equal(released[35:75, 15:30], 1)
    assert filt.flow_stats['applied'] == 3


@pytest.mark.parametrize('failure', ['zero', 'nan', 'inf', 'exception', 'timeout'])
def test_tensorrt_failure_replays_same_inference_on_cuda(failure, caplog):
    def primary():
        if failure == 'exception':
            raise RuntimeError('TensorRT execute failed')
        if failure == 'timeout':
            raise TimeoutError('TensorRT timed out')
        return [np.array([{'zero': 0, 'nan': np.nan, 'inf': np.inf}[failure]])]

    frame = np.arange(36).reshape(6, 6)
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            output = run_with_cuda_replay(f'test:{failure}', primary, lambda: [frame + 1])
            np.testing.assert_array_equal(output[0], frame + 1)
    assert sum(f'test:{failure}' in record.message for record in caplog.records) == 1


def test_guarded_ort_binding_replays_into_the_same_output_buffer(monkeypatch):
    from roop import trt_health

    class Value:
        def __init__(self, target):
            self.target = target
            self._ortvalue = self

        def device_name(self):
            return 'cpu'

        def numpy(self):
            return self.target

    class Binding:
        def bind_cpu_input(self, name, value):
            self.feed = value

        def bind_ortvalue_output(self, name, value):
            self.target = value

        def get_outputs(self):
            return [self.target]

        def synchronize_outputs(self):
            pass

    class Session:
        def __init__(self, tensorrt):
            self.tensorrt = tensorrt

        def get_providers(self):
            return [trt_health.TRT if self.tensorrt else trt_health.CUDA]

        def get_provider_options(self):
            return {}

        def disable_fallback(self):
            pass

        def io_binding(self):
            return Binding()

        def run_with_iobinding(self, binding, run_options=None):
            binding.target.target[:] = 0 if self.tensorrt else binding.feed * 2

    monkeypatch.setattr(trt_health, 'cuda_replay_session', lambda *_: Session(False))
    session = guard_session(Session(True), 'test_model.onnx', [trt_health.TRT])
    frame = np.arange(10)
    buffer = np.empty_like(frame)
    binding = session.io_binding()
    binding.bind_cpu_input('input', frame)
    binding.bind_ortvalue_output('output', Value(buffer))
    session.run_with_iobinding(binding)
    np.testing.assert_array_equal(buffer, frame * 2)


def test_ort_deadline_requests_termination_before_cuda_replay(monkeypatch):
    from roop import trt_health

    monkeypatch.setenv('ROOP_TRT_FRAME_TIMEOUT', '0.1')

    class Session:
        def get_providers(self):
            return [trt_health.TRT]

        def disable_fallback(self):
            pass

        def run(self, names, feed, options):
            stop = time.monotonic() + 2
            while not options.terminate:
                assert time.monotonic() < stop
                time.sleep(.002)
            raise TimeoutError('ORT acknowledged termination')

    class CUDA:
        def run(self, names, feed):
            return [feed['x'] * 2]

    monkeypatch.setattr(trt_health, 'cuda_replay_session', lambda *_: CUDA())
    session = guard_session(Session(), 'test_timeout.onnx', [trt_health.TRT])
    out = session.run(None, {'x': np.array([3.0])})
    np.testing.assert_array_equal(out[0], [6])


def test_render_frame_stops_even_if_a_processor_catches_double_provider_failure():
    from roop.gpu_recovery import run_frame
    from roop.trt_health import TensorRTReplayError

    def fail():
        raise RuntimeError('synthetic provider failure')

    def process():
        try:
            run_with_cuda_replay('test:both-providers', fail, fail)
        except RuntimeError:
            return PLATE

    with pytest.raises(TensorRTReplayError, match='both failed'):
        run_frame(process)


def test_crop_landmarks_are_role_scoped_and_retry_is_idempotent():
    engine = TemporalStabilizer()
    base = np.full((203, 2), 100, np.float32)
    engine.begin_frame(PLATE, 0)
    engine.crop_landmarks(25, 'swap', base)
    engine.crop_landmarks(25, 'target', base + 10)
    engine.begin_frame(PLATE, 1)
    swap = engine.crop_landmarks(25, 'swap', base + 1)
    target = engine.crop_landmarks(25, 'target', base + 11)
    assert base[0, 0] < swap[0, 0] < base[0, 0] + 1
    np.testing.assert_allclose(target - swap, 10)
    np.testing.assert_array_equal(engine.crop_landmarks(25, 'swap', base + 1), swap)


@pytest.mark.gpu
def test_live_tensorrt_cuda_replay_writes_back_to_a_bound_device_buffer(tmp_path, monkeypatch):
    import onnx
    import onnxruntime as ort
    import torch
    from roop import trt_health
    from roop.backend_manager import is_trt_allowed_for_device
    from roop.trt_session_builder import prepare_tensorrt_runtime

    if not torch.cuda.is_available() or not is_trt_allowed_for_device():
        pytest.skip('TensorRT-admitted NVIDIA device required')
    if trt_health.TRT not in ort.get_available_providers():
        pytest.skip('TensorRT EP required')
    prepare_tensorrt_runtime()
    helper = onnx.helper
    value_type = onnx.TensorProto.FLOAT
    shape = [1, 1, 8, 8]
    graph = helper.make_graph(
        [helper.make_node('Add', ['x', 'x'], ['y'])], 'stage2_runtime_replay',
        [helper.make_tensor_value_info('x', value_type, shape)],
        [helper.make_tensor_value_info('y', value_type, shape)])
    path = str(tmp_path / 'replay.onnx')
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8), path)
    providers = [trt_health.TRT, trt_health.CUDA]
    session = ort.InferenceSession(path, providers=providers)
    if session.get_providers()[0] != trt_health.TRT:
        pytest.skip('TensorRT runtime unavailable')
    original = trt_health.cuda_replay_session
    replay_providers = []

    def inspect(*args):
        cuda = original(*args)
        replay_providers.append(cuda.get_providers()[0])
        return cuda

    monkeypatch.setattr(trt_health, 'cuda_replay_session', inspect)
    binding = guard_session(session, path, providers).io_binding()
    output = torch.full(shape, np.inf, device='cuda')
    binding.bind_cpu_input('x', np.zeros(shape, np.float32))
    binding.bind_output('y', 'cuda', 0, np.float32, shape, output.data_ptr())
    session.run_with_iobinding(binding)
    assert replay_providers == [trt_health.CUDA]
    np.testing.assert_array_equal(output.cpu().numpy(), 0)
    binding.bind_cpu_input('x', np.full(shape, 2, np.float32))
    session.run_with_iobinding(binding)
    np.testing.assert_array_equal(output.cpu().numpy(), 4)
