"""A stable TensorRT profile keeps swap engines independent of worker count."""

from __future__ import annotations

from roop.trt_shape_profile import apply_swap_batch_profile


TRT = "TensorrtExecutionProvider"


def _options(providers):
    return next(options for name, options in providers if name == TRT)


def test_swap_batch_profile_covers_the_default_batch_range_and_names_it_in_cache():
    providers = [(TRT, {"trt_engine_cache_path": "cache"}), "CUDAExecutionProvider"]
    input_shapes = {
        "target": (None, 3, 256, 256),
        "source": (None, 512),
    }

    profiled = apply_swap_batch_profile(providers, input_shapes, max_batch=8)
    options = _options(profiled)

    assert options["trt_profile_min_shapes"] == "target:1x3x256x256,source:1x512"
    assert options["trt_profile_opt_shapes"] == "target:4x3x256x256,source:4x512"
    assert options["trt_profile_max_shapes"] == "target:8x3x256x256,source:8x512"
    assert "batch_1_4_8" in options["trt_engine_cache_prefix"]
    assert "trt_profile_max_shapes" not in providers[0][1]


def test_explicit_small_batch_cap_does_not_reserve_a_larger_profile():
    profiled = apply_swap_batch_profile(
        [(TRT, {"trt_engine_cache_path": "cache", "trt_engine_cache_prefix": "swap"})],
        {"target": (None, 3, 128, 128), "source": (None, 512)},
        max_batch=3,
    )

    options = _options(profiled)
    assert options["trt_profile_min_shapes"] == "target:1x3x128x128,source:1x512"
    assert options["trt_profile_opt_shapes"] == "target:3x3x128x128,source:3x512"
    assert options["trt_profile_max_shapes"] == "target:3x3x128x128,source:3x512"
    assert options["trt_engine_cache_prefix"] == "swap_batch_1_3_3"


def test_unprofileable_shapes_leave_provider_options_untouched():
    providers = [(TRT, {"trt_engine_cache_path": "cache"}), "CUDAExecutionProvider"]

    profiled = apply_swap_batch_profile(
        providers,
        {"target": (None, 3, None, 256), "source": (None, 512)},
        max_batch=8,
    )

    assert profiled == providers
    assert "trt_profile_max_shapes" not in profiled[0][1]
