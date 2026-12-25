"""Stage 6 enhancer audit: faults found by reading every restorer, each one pinned here. No model and no GPU."""
import cv2
import numpy as np
import pytest

torch = pytest.importorskip('torch')


def test_the_shared_finish_does_not_darken_the_picture():
    """Two of its steps cut decimals off, so every sharpened picture came out a little darker."""
    from roop.processors.enhance_common import inject_reference_detail
    noise = np.random.default_rng(0).normal(128, 60, (256, 256, 3)).clip(0, 255).astype(np.uint8)
    swap = cv2.GaussianBlur(noise, (0, 0), 1.5)
    restored = cv2.GaussianBlur(swap, (0, 0), 1.0)
    out = inject_reference_detail(restored, swap, 0.3, 0.3)
    assert abs(out.mean() - restored.mean()) < 0.04


def load_tests(loader, tests, pattern):
    from tests.unittest_shim import load_tests_for
    return load_tests_for(globals())

from roop.ProcessMgr import _face_view_for_enhancer
from roop.processors import Enhance_DMDNet as dmd


class FakeFace(dict):
    __getattr__ = dict.get


class Net:
    """Stands in for the DMDNet network: keeps what it is given and hands the picture back."""

    def __init__(self):
        self.calls, self.dictionaries, self.grad = [], 0, []

    def __call__(self, lq, loc, sp_256=None, sp_128=None, sp_64=None):
        self.calls.append((lq.clone(), loc.clone(), sp_256))
        return lq, None if sp_256 is None else lq

    def generate_specific_dictionary(self, sp_imgs, sp_locs):
        self.dictionaries += 1
        self.grad.append(torch.is_grad_enabled())
        self.references = sp_imgs.clone()
        return {'a': sp_locs}, {'a': sp_locs}, {'a': sp_locs}


def points(size, at=(0.0, 0.0)):
    """106 points spread over a crop of `size`, somewhere in a frame."""
    rng = np.random.default_rng(3)
    return (rng.uniform(0.3, 0.7, (106, 2)) * size + at).astype(np.float32)


def restorer():
    e = dmd.Enhance_DMDNet()
    e.model_dmdnet, e.torchdevice = Net(), torch.device('cpu')
    return e


def reference_set(n, size=512):
    red = np.zeros((size, size, 3), np.uint8)
    red[..., 2] = 200
    unit = np.eye(2, 3)
    return FakeFace(faces=[FakeFace(landmark_2d_106=points(size), matrix=unit) for _ in range(n)], ref_images=[red] * n)


def face_at(size, at=(0.0, 0.0)):
    M = np.array([[1.0, 0.0, -at[0]], [0.0, 1.0, -at[1]]])
    return FakeFace(bbox=np.array([0, 0, 64, 64], np.float32), landmark_2d_106=points(size, at), matrix=M)


def test_dmdnet_reads_and_returns_the_right_colours():
    e, red = restorer(), np.zeros((512, 512, 3), np.uint8)
    red[..., 2] = 200                                           # BGR, as every crop here
    out = e.enhance_face(reference_set(1), red, face_at(512))
    seen = e.model_dmdnet.calls[0][0][0]
    assert seen[0].mean() > 0.5 and seen[2].mean() < -0.99, 'the network was trained on RGB'
    assert np.abs(out.astype(int) - red).max() <= 1
    grey = np.repeat(np.arange(256, dtype=np.uint8), 1024).reshape(512, 512)[..., None].repeat(3, 2)
    assert np.array_equal(e.enhance_face(reference_set(1), grey, face_at(512)), grey), 'rounded, not cut off'


def test_dmdnet_gives_the_face_back_when_the_network_breaks_down():
    """Not a number became 0 in the uint8 picture before anybody looked: a black face."""
    e = restorer()

    class Broken(Net):
        def __call__(self, lq, **k):
            return lq * float('nan'), None
    e.model_dmdnet = Broken()
    assert (e.Run(None, face_at(512), np.full((512, 512, 3), 90, np.uint8))[0] == 90).all()


def test_restoreformer_starts_with_one_session_when_the_card_is_full(monkeypatch):
    from types import SimpleNamespace
    from roop import aux_canary, model_integrity, strict_session
    from roop.processors import Enhance_RestoreFormerPPlus as rf
    made = []

    class Session:
        def io_binding(self):
            return SimpleNamespace(bind_output=lambda *a: None)

        def get_outputs(self):
            return [SimpleNamespace(name='out')]

        def get_inputs(self):
            return [SimpleNamespace(name='input')]

        def get_providers(self):
            return ['CPUExecutionProvider']

    def create(*a, **k):
        if made:
            raise RuntimeError('out of memory')
        made.append(Session())
        return made[0]
    monkeypatch.setattr(model_integrity, 'require_admitted_model_file', lambda *a, **k: None)
    monkeypatch.setattr(rf, 'providers_for', lambda *a: (['CPUExecutionProvider'], None))
    monkeypatch.setattr(strict_session, 'create_strictly_accelerated_session', create)
    monkeypatch.setattr(rf.baseline_probe, 'log_session', lambda *a, **k: None)
    monkeypatch.setattr(aux_canary, 'guard', lambda _n, session, _p, providers, _b: (session, providers, None))
    monkeypatch.setattr(rf.graph_tune, 'plan_for', lambda *a, **k: (SimpleNamespace(use=False), None, 0))
    monkeypatch.setattr(rf.session_pool, 'pooling_enabled', lambda: True)
    monkeypatch.setattr(rf.session_pool, 'pool_size', lambda **k: 2)
    monkeypatch.delenv('ROOP_RESTORER_NATIVE_ENGINE', raising=False)
    e = rf.Enhance_RestoreFormerPPlus()
    e.Initialize({'devicename': 'cpu'})
    assert e.model_restoreformerpplus is made[0] and e.pool is None


def test_dmdnet_references_are_rgb_too():
    e = restorer()
    e.enhance_face(reference_set(2), np.zeros((512, 512, 3), np.uint8), face_at(512))
    seen = e.model_dmdnet.references[0]
    assert seen[0].mean() > 0.5 and seen[2].mean() < -0.99


@pytest.mark.parametrize('size', (256, 512))
def test_dmdnet_looks_for_eyes_and_mouth_inside_the_crop(size):
    here, away = restorer(), restorer()
    crop = np.zeros((size, size, 3), np.uint8)
    here.enhance_face(reference_set(1), crop, face_at(size))
    away.enhance_face(reference_set(1), crop, face_at(size, at=(900.0, 300.0)))
    a, b = here.model_dmdnet.calls[0][1], away.model_dmdnet.calls[0][1]
    assert torch.abs(a - b).max() <= 1, 'the same face elsewhere in the frame'


def test_dmdnet_follows_the_matrix_of_this_call():
    e, face = restorer(), face_at(512, at=(900.0, 300.0))
    face['_aligned_M'], face['matrix'] = face['matrix'], np.eye(2, 3)
    e.enhance_face(reference_set(1), np.zeros((512, 512, 3), np.uint8), face)
    plain = restorer()
    plain.enhance_face(reference_set(1), np.zeros((512, 512, 3), np.uint8), face_at(512))
    assert torch.abs(e.model_dmdnet.calls[0][1] - plain.model_dmdnet.calls[0][1]).max() <= 1


@pytest.mark.parametrize('spread', (0.0, 3.0, 2000.0))
def test_dmdnet_parts_always_have_a_size_and_lie_in_the_picture(spread):
    rng = np.random.default_rng(1)
    box = dmd.get_component_location(rng.normal(256, max(spread, 1e-9), (68, 2)))
    assert box.min() >= 0 and box.max() <= 512
    assert (box[:, 2:] - box[:, :2]).min() >= 8, 'below 8 pixels a part is empty in the smallest layer'


def test_dmdnet_reads_the_references_once_and_without_gradients():
    e, refs = restorer(), reference_set(3)
    for _ in range(3):
        e.enhance_face(refs, np.zeros((512, 512, 3), np.uint8), face_at(512))
    assert e.model_dmdnet.dictionaries == 1 and e.model_dmdnet.grad == [False]
    e.enhance_face(reference_set(3), np.zeros((512, 512, 3), np.uint8), face_at(512))
    assert e.model_dmdnet.dictionaries == 2
    for _ in range(20):                                                       # a preview session tries many facesets
        e.enhance_face(reference_set(2), np.zeros((512, 512, 3), np.uint8), face_at(512))
    assert len(e._references) <= 8, 'they hold memory on the graphics card'


def test_the_second_restorer_gets_the_matrix_of_the_larger_picture_it_is_given():
    crop, M = np.zeros((256, 256, 3), np.uint8), np.array([[0.5, 0.0, 10.0], [0.0, 0.5, 20.0]])
    view = _face_view_for_enhancer(FakeFace(kps=np.zeros((5, 2))), crop, M, 2.0)
    assert view.aligned_img.shape == (512, 512, 3)
    assert np.allclose(np.asarray(view._aligned_M) @ [100.0, 60.0, 1.0], 2.0 * (M @ [100.0, 60.0, 1.0]))
    same = _face_view_for_enhancer(FakeFace(kps=np.zeros((5, 2))), crop, M)
    assert same.aligned_img is crop and same._aligned_M is M


def _pro_both_ways(crop, source=None):
    """GPEN 256 Pro's filter as the graphics card does it (here on the CPU) and as the CPU does it."""
    from roop.processors.Enhance_GPEN256Pro import Enhance_GPEN256Pro as Pro
    source = crop if source is None else source
    there = [torch.from_numpy(x.copy()).float().permute(2, 0, 1)[None] for x in (crop, source)]
    card = Pro._gpu_filter_core(*there, crop.shape[0])[0].permute(1, 2, 0).numpy()
    return card.astype(int), Pro._enhance_textures_and_sharpness_cpu(crop, source, crop.shape[0]).astype(int)


def _skin(size=256, texture=12.0):
    """A soft face-like surface with fine texture."""
    rng = np.random.default_rng(5)
    y, x = np.mgrid[:size, :size] / size
    base = 120 + 40 * np.sin(3 * x) * np.cos(2 * y)
    return np.clip(base[..., None] + rng.normal(0, texture, (size, size, 3)), 0, 255).astype(np.uint8)


def test_gpen_256_pro_is_as_bright_on_the_card_as_on_the_cpu(monkeypatch):
    monkeypatch.setenv('ROOP_GPEN256PRO_SIZE', '256')
    card, cpu = _pro_both_ways(_skin())
    assert abs((card - cpu).mean()) < 0.05, 'cutting the fraction off darkens every pixel by half a level'
    assert np.abs(card - cpu).max() <= 1


def test_gpen_256_pro_treats_the_edge_of_the_crop_like_the_rest(monkeypatch):
    monkeypatch.setenv('ROOP_GPEN256PRO_SIZE', '256')
    card, cpu = _pro_both_ways(np.full((256, 256, 3), 128, np.uint8))
    assert np.abs(card - cpu)[[0, -1]].max() <= 1 and np.abs(card - cpu)[:, [0, -1]].max() <= 1


def test_gpen_256_pro_first_faces_on_two_devices_do_not_share_tables():
    from roop.processors.Enhance_GPEN256Pro import Enhance_GPEN256Pro as Pro
    assert Pro._filter_tables(torch.device('cpu'))[0].device.type == 'cpu'
    assert Pro._filter_tables(torch.device('meta'))[0].device.type == 'meta'


@pytest.mark.parametrize('card', (False, True))
def test_ultramax_lifts_the_softer_eye_gradually(card):
    """Two eyes just over the point where the lift starts must not differ by a step from two just under it."""
    from roop.processors.Enhance_UltraMax import Enhance_UltraMax as Max
    if card and not torch.cuda.is_available():
        pytest.skip('no graphics card')
    noise = np.random.default_rng(2).normal(0, 1, (512, 512, 1)).astype(np.float32)

    def lift(ratio):
        amp = np.full((512, 512, 1), 20.0, np.float32)
        amp[:, 256:] *= ratio
        image = np.repeat(np.clip(128 + noise * amp, 0, 255), 3, 2).round()
        if card:
            image = torch.from_numpy(image).cuda()
            return float((Max._rebalance_eye_detail_gpu(image) - image).abs().max())
        return float(np.abs(Max._rebalance_eye_detail(image.astype(np.uint8)) - image).max())
    steps = [lift(r) for r in np.linspace(1.0, 1.35, 36)]
    assert steps[0] == 0.0 and steps[-1] > 1.0
    assert max(np.diff(steps)) < 0.25 * steps[-1]


def _menu():
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path(__file__).parents[1].joinpath('api.py').read_text(encoding='utf-8'))
    return next(ast.literal_eval(v) for node in ast.walk(tree) if isinstance(node, ast.Dict)
                for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and k.value == 'enhancers')


def test_every_offered_enhancer_has_code_and_can_get_its_model():
    """The menu offered GPEN 1024 and 2048, whose files have no approved source: choosing one ended the render."""
    from roop import core, engine_inventory, model_integrity
    from roop.processors.Enhance_GPENRealistic import Enhance_GPENRealistic
    known = {u for e in model_integrity.load_manifest() for u in e.urls}
    assert set(url for _, url in Enhance_GPENRealistic._SIZES.values()) <= known
    for name in _menu():
        assert name in ('None', 'Adaptive') or core.enhancer_plugin(name), name
    assert not {'GPEN 1024', 'GPEN 2048'} & set(_menu())


def test_the_batch_cards_name_for_keep_is_understood():
    from roop import core
    assert core.enhancer_plugin('KEEP') == core.enhancer_plugin('KEEP (sidecar)') != {}


def test_the_memory_plan_counts_gpen_realistic_at_the_size_it_runs():
    from roop import vram_governor
    from roop.processors.Enhance_GPENRealistic import Enhance_GPENRealistic
    table = next(v for v in vars(vram_governor).values() if isinstance(v, dict) and 'GPEN Realistic' in v)
    assert table['GPEN Realistic'][1] == Enhance_GPENRealistic._SIZE


def test_the_c64_filter_paints_with_the_colours_of_its_palette():
    from roop.processors.Frame_Filter import Frame_Filter
    red = np.zeros((200, 320, 3), np.uint8)
    red[..., 2] = 255
    c64 = Frame_Filter()
    b, g, r = c64.RenderC64Screen(red)[100, 160].astype(int)
    assert np.abs(np.asarray(c64.c64_palette, int) - (r, g, b)).sum(1).min() <= 3, 'a colour the C64 does not have'


def test_the_upscaler_joins_tiles_without_a_canvas_of_eight_byte_numbers():
    import tracemalloc
    from roop.processors.Frame_Upscale import Frame_Upscale
    u, frame = Frame_Upscale(), np.random.default_rng(0).integers(0, 255, (270, 480, 3), np.uint8)
    size = (256, 8, 2)
    tiles, w, h = u.create_tile_frames(frame, size)
    tracemalloc.start()
    out = u.merge_tile_frames(tiles, 480, 270, w, h, size)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert np.array_equal(out, frame) and out.dtype == np.uint8
    assert peak < 2 * w * h * 3


def test_ultramax_keeps_its_eye_patches():
    from roop.processors.Enhance_UltraMax import Enhance_UltraMax as Max
    Max._patch_cache.clear()
    first = Max._patch(10, 6, ('k', 5))
    for rx in range(11, 60):
        Max._patch(rx, 6, ('k', 5))
    assert Max._patch(10, 6, ('k', 5)) is first


def test_ultramax_comparison_mode_leaves_the_restored_picture_alone(monkeypatch):
    """ROOP_ULTRAMAX_CHROMA=1 shows the plain network result; the edge sharpening still ran."""
    from roop.processors.Enhance_UltraMax import Enhance_UltraMax as Max
    monkeypatch.setenv('ROOP_ULTRAMAX_CHROMA', '1')
    assert Max._structure_sharpen() == 0.0
    monkeypatch.delenv('ROOP_ULTRAMAX_CHROMA')
    assert Max._structure_sharpen() == pytest.approx(Max._STRUCTURE_SHARPEN)


@pytest.mark.parametrize('kind', ('EnhancerStabilizer', 'MaskStabilizer'))
def test_the_stabilizers_forget_faces_that_are_gone(kind):
    """A face that is never matched again kept its whole float crop until some other face was: 3 MB each."""
    from roop import one_euro
    s = getattr(one_euro, kind)()
    kps = np.array([[20, 20], [40, 20], [30, 30], [22, 42], [38, 42]], np.float32)
    crop = np.zeros((64, 64, 3), np.uint8) if kind == 'EnhancerStabilizer' else np.zeros((64, 64), np.float32)
    for t in range(60):
        s.apply(crop, kps, t, track_id=t)
    assert len(s.tracks) <= s.max_missing + 1


# ── the adaptive choice: steady per person, and it knows how far the head is turned ─────────────────────────
class _Restorer:
    def Run(self, _faceset, _face, crop):
        return crop, 1


def _adaptive():
    from roop.adaptive_enhancer import AdaptiveEnhancer
    it = AdaptiveEnhancer()
    it._candidate = lambda name: _Restorer()
    return it


def _choices(it, qualities, track=1):
    crop, out = np.zeros((64, 64, 3), np.uint8), []
    for q in qualities:
        face = {"_track_id": track, "_adaptive_metrics": dict(quality=q, pose=1.0, temporal_stability=1.0, confidence=0.9)}
        out.append(it.Run(None, face, crop)[0] is not None)
    return out


def test_one_odd_frame_does_not_switch_the_adaptive_restorer():
    on = _choices(_adaptive(), [0.6] * 20 + [0.9] + [0.6] * 20 + [0.9, 0.9] + [0.6] * 5)
    assert all(on)
    turned_good = _choices(_adaptive(), [0.6] * 20 + [0.9] * 30)
    assert not turned_good[-1] and sum(a != b for a, b in zip(turned_good, turned_good[1:])) == 1


def test_a_covered_or_unsure_face_is_never_restored_by_majority():
    it = _adaptive()
    _choices(it, [0.6] * 20)
    for odd in (dict(pose=0.17), dict(confidence=0.2), dict(occlusion=0.8)):
        face = {"_track_id": 1, "_adaptive_metrics": {**dict(quality=0.6, pose=1.0, temporal_stability=1.0, confidence=0.9), **odd}}
        assert it.Run(None, face, np.zeros((8, 8, 3), np.uint8))[0] is None, odd
    assert all(_choices(it, [0.6] * 3))                                  # and it is no vote for later


def test_the_adaptive_votes_go_by_frame_and_not_by_which_worker_is_first():
    """Eight workers are at eight places of the clip: a dark shot must not decide about the bright one 400 frames on."""
    def run(order):
        it, out = _adaptive(), {}
        for f in order:
            q = 0.6 if f < 100 else 0.9
            face = {"_track_id": 1, "_frame_index": f, "_adaptive_metrics": dict(
                quality=q, pose=1.0, temporal_stability=1.0, confidence=0.9)}
            out[f] = it.Run(None, face, np.zeros((8, 8, 3), np.uint8))[0] is not None
        return [out[f] for f in range(200)]
    mixed = [f for k in range(100) for f in (k, 100 + k)]                # two workers side by side
    assert run(mixed)[:100] == [True] * 100 and not any(run(mixed)[116:])


def test_the_adaptive_choice_sees_a_profile():
    from roop.adaptive_enhancer import evaluate_face_frame
    crop = np.zeros((128, 128, 3), np.uint8)
    front = np.array([(40, 50), (88, 50), (64, 78), (45, 100), (83, 100)], np.float32)
    side = np.array([(60, 50), (66, 50), (100, 78), (62, 100), (68, 100)], np.float32)
    got = [evaluate_face_frame({"kps": k, "bbox": np.array([0, 0, 128, 128]), "det_score": 0.9}, crop) for k in (front, side)]
    assert got[0]["pose"] == 1.0 and got[1]["pose"] < 0.6 and abs(got[1]["yaw"]) > 45


def test_the_adaptive_report_counts_every_face():
    it = _adaptive()
    _choices(it, [0.6] * 30 + [0.9] * 500)
    told = it.telemetry()
    assert sum(told["decisions"].values()) == 530 and "gpen_realistic" in told["decisions"]


def test_the_upscaler_leaves_no_seams_between_its_tiles(monkeypatch):
    from types import SimpleNamespace
    from roop.processors.Frame_Upscale import Frame_Upscale
    monkeypatch.setenv("ROOP_UPSCALE_TILE", "128")

    def model(_names, feeds):                                                 # looks three pixels far, like a 7x7 filter
        blurred = [cv2.blur(x.transpose(1, 2, 0), (7, 7), borderType=cv2.BORDER_CONSTANT) for x in feeds["input"]]
        return [np.stack([np.repeat(np.repeat(x, 2, 0), 2, 1).transpose(2, 0, 1) for x in blurred])]
    upscale = Frame_Upscale()
    upscale.scale, upscale.prev_type, upscale._tile_batch_unsupported = 2, "stub", True
    upscale.model_inputs, upscale.model_upscale = [SimpleNamespace(name="input")], SimpleNamespace(run=model)
    frame = np.random.default_rng(7).integers(0, 256, (200, 300, 3), np.uint8)
    whole = model(None, {"input": np.pad(frame, ((9, 9), (9, 9), (0, 0))).astype(np.float32).transpose(2, 0, 1)[None] / 255})[0][0]
    whole = (whole.transpose(1, 2, 0)[18:-18, 18:-18] * 255).clip(0, 255)
    assert np.abs(upscale.RunThreadSafe(frame) - whole).max() <= 1.01


@pytest.mark.parametrize("bgr", [(0, 0, 255), (90, 90, 90), (255, 0, 0)])
def test_the_colorizer_keeps_the_lightness_of_the_picture(bgr):
    from types import SimpleNamespace
    from roop.processors.Frame_Colorizer import Frame_Colorizer
    frame, answer = np.full((16, 16, 3), bgr, np.uint8), np.full((1, 3, 256, 256), 128.0, np.float32)
    answer[0, 0] = 260.0                                                      # a little too red: may not wrap to black
    colour = Frame_Colorizer()
    colour.model_inputs, colour.model_colorizer = [SimpleNamespace(name="input")], SimpleNamespace(run_with_iobinding=lambda io: None)
    colour.io_binding = SimpleNamespace(bind_cpu_input=lambda *a: None, copy_outputs_to_cpu=lambda: [answer])
    want, got = (cv2.cvtColor(x, cv2.COLOR_BGR2LAB)[0, 0].astype(int) for x in (frame, colour.Run(frame)))
    assert abs(want[0] - got[0]) <= 6 and got[1] > 150


def _noisy_skin(seed=5, size=128):
    """Skin-coloured noise on a slope: no colour and no brightness stands out, so any change of the average is an error."""
    slope = np.linspace(-20, 20, size)[:, None, None]
    noise = np.random.default_rng(seed).normal(0, 9, (size, size, 3))
    return np.clip(np.rint(np.array([96, 122, 178]) + slope + cv2.GaussianBlur(noise, (0, 0), 0.8)), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("mode", ["lct", "rct", "mkl", "idt"])
def test_colours_matched_to_themselves_twice_stay_the_same(mode):
    """The transfer runs before and after the restorer; cutting decimals off took 0.7 to 1.4 levels each time, red most."""
    from roop.procmgr_color import ColorTransferMixin
    skin, mix = _noisy_skin(), ColorTransferMixin()
    out = skin
    for _ in range(2):
        out = getattr(mix, f"_color_transfer_{mode}")(out, skin)
    assert np.abs(out.mean((0, 1)) - skin.mean((0, 1))).max() < 0.25


@pytest.mark.parametrize("finish", ["knee", "knee_mixed", "sharpen", "eyes", "detail"])
def test_the_finish_after_a_restorer_does_not_darken_the_face(finish):
    from roop.processors import enhance_common as ec
    skin, ref = _noisy_skin(), _noisy_skin(6)
    out = {
        "knee": lambda: ec._inject_bilateral_detail(skin, ref, 25.0, 3.0, 2.0, 0.35),
        "knee_mixed": lambda: ec._inject_bilateral_detail(skin.astype(np.float32), ref, 25.0, 3.0, 2.0, 0.35),
        "sharpen": lambda: ec.apply_anti_halo_sharpen(skin, 0.6),
        "eyes": lambda: ec.enhance_eyes_clarity(skin),
        "detail": lambda: ec.inject_reference_detail(skin, ref, 0.35, 0.0),
    }[finish]()
    assert np.abs(out.mean((0, 1)) - skin.mean((0, 1))).max() < 0.2


def test_the_restorer_rounds_its_answer():
    from roop.restore_ultra_optimizer import BUFFER_POOL
    grey = np.full((3, 512, 512), 100.9 / 127.5 - 1.0, np.float32)
    assert BUFFER_POOL.postprocess_model_output(grey)[0, 0].tolist() == [101] * 3


def test_a_restorer_that_does_not_start_is_not_started_again_for_every_face():
    from roop.adaptive_enhancer import AdaptiveEnhancer
    it, tries = AdaptiveEnhancer(), []

    def build(name):
        tries.append(name)
        raise OSError("model file is missing")
    it._build = build
    assert not any(_choices(it, [0.6] * 30)) and len(tries) == 1
    assert sum(it.fallback_counts().values()) == 30


def _colourful(size=256):
    """Skin with red lips, blue eyes and a green ice lolly."""
    face = _noisy_skin(3, size)
    for centre, r, bgr in (((128, 190), 26, (70, 50, 200)), ((85, 100), 10, (190, 130, 70)), ((170, 100), 10, (190, 130, 70)),
                           ((190, 215), 24, (60, 220, 190))):
        cv2.circle(face, centre, r, bgr, -1)
    return face


def test_the_finish_keeps_red_lips_and_blue_eyes(monkeypatch):
    """Clarity squeezed every strong colour towards the mean of the crop: lips came out brown and blue eyes grey."""
    import roop.globals
    from roop.procmgr_merger import MergerMixin
    for key in ("merger_hist_match", "merger_sharpen", "merger_motion_blur", "merger_grain_match", "merger_degrade"):
        monkeypatch.setattr(roop.globals, key, 0.0, raising=False)
    monkeypatch.setattr(roop.globals, "merger_clarity", 1.0, raising=False)

    class Merger(MergerMixin):
        pass
    face = _colourful()

    def ab(p, at):
        return cv2.cvtColor(p, cv2.COLOR_BGR2LAB)[at[1] - 5:at[1] + 6, at[0] - 5:at[0] + 6, 1:].astype(float).mean((0, 1))
    out = Merger().apply_merger_post(face.copy(), face)
    for at in ((128, 190), (85, 100), (190, 215), (60, 150)):
        assert np.abs(ab(out, at) - ab(face, at)).max() < 1.0
    # what is stronger than anything in the picture is still toned down
    neon = face.copy()
    cv2.circle(neon, (60, 150), 14, (0, 0, 255), -1)
    red = np.hypot(*(ab(neon, (60, 150)) - 128)) - np.hypot(*(ab(Merger().apply_merger_post(neon, face), (60, 150)) - 128))
    assert red > 5


@pytest.mark.parametrize("effect", ["hist", "grain"])
def test_matching_a_picture_to_itself_does_not_darken_it(effect):
    from roop.procmgr_merger import MergerMixin

    class Merger(MergerMixin):
        pass
    skin, merger = _noisy_skin(9, 256), Merger()
    out = merger.apply_hist_match(skin, skin, 1.0) if effect == "hist" else merger.apply_grain_match(
        cv2.GaussianBlur(skin, (0, 0), 2), skin, 1.0)
    assert np.abs(out.mean((0, 1)) - skin.mean((0, 1))).max() < 0.2


def test_the_next_job_tries_a_restorer_that_did_not_start_again():
    from roop.adaptive_enhancer import AdaptiveEnhancer
    it = AdaptiveEnhancer()
    it._broken["gpen_realistic"] = MemoryError("for a moment")
    it.Initialize({"devicename": "cpu"})
    assert not it._broken


# ── a restorer brings detail, never another eye colour ──────────────────────────────────────────────────────
KEEPS = {"GPEN": True, "GPENUltimate": True, "GFPGAN": True, "CodeFormer": True, "DMDNet": True, "RestoreFormerPPlus": True,
         "RestoreUltra": False, "GPENRealistic": False, "GPEN256Pro": False, "UltraMax": False}   # False: does it by itself


@pytest.mark.parametrize("name", KEEPS)
def test_every_restorer_that_paints_its_own_colours_says_so(name):
    from importlib import import_module
    cls = getattr(import_module(f"roop.processors.Enhance_{name}"), f"Enhance_{name}")
    assert getattr(cls, "paints_own_colour", False) is KEEPS[name]


@pytest.mark.parametrize("larger", [1, 2])
def test_the_eye_colour_of_the_swap_survives_the_restorer(larger):
    """GPEN made grey-blue eyes brown and lids orange, Codeformer green, GFPGAN one of each."""
    from tests.test_p3b_production_compositing import _run

    def lab(own):
        class Brown:
            type, processorname, paints_own_colour, self_excluding = "enhance", "gpen", own, True

            def Run(self, _faceset, _face, crop):
                out = np.clip(crop.astype(int) + (-50, 0, 30), 0, 255).astype(np.uint8)
                return cv2.resize(out, None, fx=larger, fy=larger), larger
        out, _ = _run(extra=(Brown(),))
        return cv2.cvtColor(out[230:270, 250:330], cv2.COLOR_BGR2LAB).astype(float).mean((0, 1))
    swap = cv2.cvtColor(_run()[0][230:270, 250:330], cv2.COLOR_BGR2LAB).astype(float).mean((0, 1))
    assert np.abs(lab(False) - swap)[1:].max() > 8                       # the stub does recolour
    assert np.abs(lab(True) - swap)[1:].max() < 1.5


def test_cleaning_up_a_faceset_picture_keeps_its_eye_colour(monkeypatch):
    import routes_facemgr as fm

    class Brown:
        def Run(self, _faceset, _face, crop):
            return cv2.resize(np.clip(crop.astype(int) + (-50, 0, 30), 0, 255).astype(np.uint8), None, fx=2, fy=2), 2
    monkeypatch.setattr(fm, "_get_fm_restorer", Brown)
    face = _colourful()
    out = fm._restore_crop(face)
    assert out.shape == (512, 512, 3)
    ab = [cv2.cvtColor(p, cv2.COLOR_BGR2LAB)[..., 1:].astype(float).mean((0, 1)) for p in (out, face)]
    assert np.abs(ab[0] - ab[1]).max() < 1.0
