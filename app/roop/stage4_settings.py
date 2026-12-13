"""Shared defaults and validation for Stage 4 preview, render and saved settings."""

from dataclasses import dataclass
from math import isfinite

REGION_NAMES = ("skin", "eyebrows", "eyes", "nose", "upper_lip", "inner_mouth",
                "lower_lip", "hair", "glasses", "neck")
GRADE_REGIONS = ("skin", "eyebrows", "lips", "hair")
GRADE_CHANNELS = ("red", "green", "blue", "exposure", "saturation")
BORDERS = ("top", "bottom", "left", "right")
PRESERVED = frozenset(("inner_mouth", "hair", "glasses", "neck"))

CHOICES = {
    "compositing_mode": ("multiband", "soft_alpha", "legacy"),
    "stage4_color_mode": ("none", "DFL_MKL", "HM_MVGD_CFG", "RCT", "LAB_Reinhard", "SOT", "IDT"),
}
BOUNDS = {
    "multiband_laplacian_levels": (3, 5, 4),
    "mask_erode_dilate": (-24, 24, 0),
    "mask_gaussian_blur": (0, 16, 2.0),
    "occluder_size": (-100, 100, 0),
    "stage4_lighting_strength": (0, 1, .6),
    "dynamic_detail_strength": (0, 1, .35),
    "stage4_acuity_strength": (0, 1, .65),
    "stage4_grain_strength": (0, 2, 1.0),
    **{f"mask_fade_{side}": (0, 64, 0) for side in BORDERS},
    **{f"grade_{region}_{channel}": (-limit, limit, 0.0)
       for region in GRADE_REGIONS
       for channel, limit in zip(GRADE_CHANNELS, (20, 20, 20, .5, .5))},
}
DEFAULTS = {key: values[0] for key, values in CHOICES.items()}
DEFAULTS["stage4_color_mode"] = "DFL_MKL"
DEFAULTS.update({key: bounds[2] for key, bounds in BOUNDS.items()})
DEFAULTS.update({f"preserve_{region}": region in PRESERVED for region in REGION_NAMES})


def values(overrides, fallback=None):
    result = {}
    for key, default in DEFAULTS.items():
        value = overrides.get(key, getattr(fallback, key, default))
        if key in CHOICES:
            value = next((option for option in CHOICES[key]
                          if option.lower() == str(value).lower()), default)
        elif key in BOUNDS:
            lo, hi, _ = BOUNDS[key]
            try:
                parsed = float(value)
                value = type(default)(max(lo, min(hi, parsed))) if isfinite(parsed) else default
            except (ValueError, TypeError, OverflowError):
                value = default
        elif not isinstance(value, bool):
            value = {"1": True, "true": True, "0": False, "false": False}.get(
                str(value).lower(), default)
        result[key] = value
    return result


@dataclass(frozen=True)
class Stage4Settings:
    mode: str
    color_mode: str
    levels: int
    erode_dilate: int
    border_fade: tuple
    gaussian_blur: float
    occluder_size: int
    preserve: frozenset
    lighting: float
    dynamic_detail: float
    acuity: float
    grain: float
    grades: dict

    @classmethod
    def from_values(cls, settings):
        get = settings.__getitem__
        return cls(
            mode=get("compositing_mode"), color_mode=get("stage4_color_mode"),
            levels=get("multiband_laplacian_levels"), erode_dilate=get("mask_erode_dilate"),
            border_fade=tuple(get(f"mask_fade_{side}") for side in BORDERS),
            gaussian_blur=get("mask_gaussian_blur"), occluder_size=get("occluder_size"),
            preserve=frozenset(region for region in REGION_NAMES if get(f"preserve_{region}")),
            lighting=get("stage4_lighting_strength"), dynamic_detail=get("dynamic_detail_strength"),
            acuity=get("stage4_acuity_strength"), grain=get("stage4_grain_strength"),
            grades={region: tuple(get(f"grade_{region}_{channel}") for channel in GRADE_CHANNELS)
                    for region in GRADE_REGIONS},
        )
