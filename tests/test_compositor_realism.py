"""Stage 4 gates for aligned mask protection, color and inverse-warp compositing."""

from types import SimpleNamespace
import threading

import cv2
import numpy as np
import pytest

from roop import color_engine
from roop.compositor import Stage4Layer, camera_match, laplacian_blend
from roop.mask_engine import SIZE, build_mask
from roop.stage4_settings import Stage4Settings, values


def _overlay():
    hand = np.zeros((SIZE, SIZE), np.uint8)
    cv2.rectangle(hand, (61, 112), (106, 181), 1, -1)
    for x, tip in ((65, 82), (76, 72), (87, 77), (98, 87)):
        cv2.line(hand, (x, 122), (x, tip), 1, 7)
    glasses = np.zeros_like(hand)
    cv2.ellipse(glasses, (131, 107), (21, 13), 0, 0, 360, 1, 3)
    cv2.ellipse(glasses, (182, 108), (21, 13), 0, 0, 360, 1, 3)
    cv2.line(glasses, (151, 108), (161, 108), 1, 3)
    labels = np.ones_like(hand)
    labels[glasses > 0] = 6
    return hand.astype(bool), glasses.astype(bool), labels


@pytest.mark.parametrize("size", [(319, 401), (719, 1281), (1081, 1923), (2161, 3841)])
def test_live_paste_preserves_hand_and_glasses_at_arbitrary_scale(size):
    from roop.procmgr_masking import MaskingMixin

    stub = MaskingMixin()
    stub.options = SimpleNamespace(show_face_area_overlay=False, blend_ratio=1.0)
    stub._tls = threading.local()
    hand, glasses, labels = _overlay()
    seen = []

    def stabilize(layer, mask):
        seen.append(layer)
        # Deliberately emulate prior-frame flow carrying a visible face.
        return mask * .75

    bundle = build_mask((~hand).astype(np.float32), labels, np.ones_like(labels),
                        gaussian_blur=4, stabilize=stabilize)
    assert seen == ["xseg", "semantic", "boundary"]
    h, w = size
    plate = np.full((h, w, 3), (25, 54, 100), np.uint8)
    inverse = cv2.getRotationMatrix2D((128, 128), 7.0, min(h, w) / 340)
    inverse[:, 2] += (w / 2 - 128, h / 2 - 128)
    matrix = cv2.invertAffineTransform(inverse)
    expected = cv2.warpAffine((hand | glasses).astype(np.float32), inverse, (w, h)) >= .55
    swapped = np.full((SIZE, SIZE, 3), 190, np.uint8)
    settings = Stage4Settings.from_values(values({
        "stage4_color_mode": "none", "stage4_lighting_strength": 0,
        "stage4_acuity_strength": 0, "stage4_grain_strength": 0,
    }))
    layer = Stage4Layer(settings, bundle, bundle.final_alpha, swapped, plate)
    out = stub.paste_upscale(swapped, swapped, matrix, plate, 1, None, stage4=layer)
    # Compare only inside a test window whose pixels belong to the face crop.
    interior = np.zeros((SIZE, SIZE), np.float32)
    interior[44:208, 44:218] = 1
    interior = cv2.warpAffine(interior, inverse, (w, h)) >= .99
    # 55% target coverage expressed in the compositor's linear-light space.
    threshold = np.sqrt(.55 * 25 ** 2 + .45 * 190 ** 2)
    observed = (out[..., 0] <= round(threshold)) & interior
    iou = (observed & expected).sum() / (observed | expected).sum()
    assert iou > .95
    opaque = cv2.warpAffine((hand | glasses).astype(np.float32), inverse, (w, h)) >= 1
    # ROI-local and full-frame warpAffine can round to adjacent interpolation
    # bins at an edge. Compare exact ownership in the opaque interior.
    opaque = cv2.erode(opaque.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    np.testing.assert_array_equal(out[opaque], plate[opaque])
    assert np.array_equal(out[0], plate[0])


@pytest.mark.parametrize("mode", ["DFL_MKL", "HM_MVGD_CFG", "RCT", "LAB_Reinhard", "SOT", "IDT"])
@pytest.mark.parametrize("source_value,target_value", [(10, 245), (245, 10), (10, 10), (245, 245)])
def test_color_extremes_are_finite_unclipped_and_ignore_background(mode, source_value, target_value):
    src = np.full((67, 93, 3), source_value, np.uint8)
    dst = np.full_like(src, target_value)
    skin = np.zeros(src.shape[:2], bool)
    skin[10:57, 13:79] = True
    dst[~skin] = [255, 0, 255]
    out = color_engine.transfer(src, dst, skin, mode)
    assert np.isfinite(out).all()
    assert out.min() > 0 and out.max() < 255
    np.testing.assert_allclose(out[26:49, 26:70], target_value, atol=.55)
    np.testing.assert_array_equal(out[~skin], src[~skin])


@pytest.mark.parametrize("shape", [(71, 103), (41, 82), (3, 11), (135, 197)])
@pytest.mark.parametrize("levels", [3, 4, 5])
def test_laplacian_boundary_has_no_halo_on_odd_rois(shape, levels):
    h, w = shape
    alpha = np.broadcast_to(np.clip((np.arange(w) - 2) / max(1, w - 5), 0, 1), shape)
    target = np.full((h, w, 3), 30, np.uint8)
    source = np.full_like(target, 225)
    output = laplacian_blend(source, target, alpha, levels)
    np.testing.assert_array_equal(output[alpha == 0], target[alpha == 0])
    np.testing.assert_array_equal(output[alpha == 1], source[alpha == 1])
    assert np.all(np.diff(output[..., 0].astype(int), axis=1) >= 0)
    np.testing.assert_array_equal(laplacian_blend(target, target, alpha, levels), target)


def test_anatomical_controls_and_semantic_switches_are_independent():
    hand, glasses, labels = _overlay()
    outline = np.zeros_like(labels)
    outline[20:240, 20:240] = 1
    visible = (~hand).astype(np.float32)
    base = build_mask(visible, labels, outline)
    expanded = build_mask(visible, labels, outline, erode_dilate=10, occluder_size=40)
    assert expanded.final_alpha[15, 125] > base.final_alpha[15, 125]
    assert expanded.final_alpha[130, 58] < base.final_alpha[130, 58]
    switched = build_mask(visible, labels, outline, preserve=(), border_fade=(64, 0, 0, 0))
    assert np.all(switched.final_alpha[glasses] > .9)
    assert switched.final_alpha[43, 195] < base.final_alpha[43, 195]
    assert not base.skin[hand | glasses].any()


def test_lighting_and_expression_keep_skin_frequency_and_protection():
    yy, xx = np.indices((128, 128))
    pores = ((xx + yy) % 2) * 8
    src = np.repeat((110 + pores)[..., None], 3, axis=2).astype(np.float32)
    dst = np.repeat((95 + xx * .55)[..., None], 3, axis=2).astype(np.float32)
    skin = np.ones(src.shape[:2], bool)
    skin[:, :15] = False
    matched = color_engine.match_lighting(src, dst, skin)
    assert (matched[90, 100] - matched[90, 40]).mean() > 12
    assert (matched[90, 101] - matched[90, 100]).mean() > 8
    np.testing.assert_array_equal(matched[~skin], src[~skin])
    points = np.array([[44, 57], [82, 57], [63, 71], [49, 93], [78, 93]])
    dst[45:47, 59:68] -= 16
    detailed = color_engine.expression_detail(src, dst, skin, points)
    assert np.max(np.abs(detailed[42:50, 58:70] - src[42:50, 58:70])) > .5
    np.testing.assert_array_equal(detailed[:24], src[:24])


def test_profile_taper_contracts_only_far_cheek():
    from roop.profile_feather import far_cheek_weight

    angle = np.linspace(0, 2 * np.pi, 106, endpoint=False)
    points = np.column_stack((128 + 90 * np.cos(angle), 128 + 100 * np.sin(angle)))
    kps = np.array([[88, 90], [159, 92], [155, 132], [108, 174], [164, 170]])
    taper = far_cheek_weight(points, kps, np.eye(2, 3), (SIZE, SIZE), 74)
    assert taper[128, 214] < .5
    assert taper[128, 60] == 1.
    assert far_cheek_weight(points, kps, np.eye(2, 3), (SIZE, SIZE), 0) is None


def test_region_rgb_offsets_are_local_and_respect_preserved_hair():
    labels = np.array([[1, 2, 12, 17, 17]], np.uint8)
    alpha = np.array([[1, 1, 1, 1, 0]], np.float32)
    source = np.full((1, 5, 3), 100, np.float32)
    result = color_engine.grade_regions(source, labels, alpha, {
        "skin": (10, 0, 0, 0, 0), "eyebrows": (0, 8, 0, 0, 0),
        "lips": (0, 0, 6, 0, 0), "hair": (7, 0, 0, 0, 0),
    })
    np.testing.assert_array_equal(result[0], [
        [100, 100, 110], [100, 108, 100], [106, 100, 100], [100, 100, 107], [100, 100, 100],
    ])


def test_camera_matching_reduces_acuity_and_adds_deterministic_chroma_grain():
    rng = np.random.default_rng(4)
    shape = (97, 121, 3)
    source = np.full(shape, 120, np.float32)
    target = source + rng.normal(0, 2.5, shape).astype(np.float32)
    skin = np.ones(shape[:2], bool)
    first = camera_match(source, target, skin, ~skin, acuity=0, grain=1, seed=32)
    np.testing.assert_array_equal(
        first, camera_match(source, target, skin, ~skin, acuity=0, grain=1, seed=32))
    assert 1 < (first[..., 0] - first[..., 2]).std() < 7
    source[:, ::4] = 160
    target = cv2.GaussianBlur(source, (0, 0), 1.8)
    matched = camera_match(source, target, skin, ~skin, acuity=.8, grain=0, seed=32)
    assert matched.std() < source.std() * .75
