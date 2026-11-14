"""Validated local-cell registration settings."""

from .registration import (
    DEFAULT_CELL_WEIGHT,
    DEFAULT_DNA_MASK_RADIUS_PX,
    DEFAULT_DNA_WEIGHT,
    DEFAULT_MAX_CHANNEL_ANGLE_DISAGREEMENT_DEG,
    DEFAULT_MAX_CHANNEL_DISAGREEMENT_PX,
    DEFAULT_MAX_ROTATION_DEG,
    DEFAULT_MAX_SCALE_CHANGE,
    DEFAULT_MAX_SHEAR,
    DEFAULT_MAX_SHIFT_PX,
    DEFAULT_MIN_REGISTRATION_SCORE,
    DEFAULT_WINDOW_SIZE_PX,
    DEFAULT_TRANSFORM_MODEL,
)

_DEFAULT_REGISTRATION_OPTIONS = {
    "window_size_px": DEFAULT_WINDOW_SIZE_PX,
    "max_shift_px": DEFAULT_MAX_SHIFT_PX,
    "cell_weight": DEFAULT_CELL_WEIGHT,
    "dna_weight": DEFAULT_DNA_WEIGHT,
    "dna_mask_radius_px": DEFAULT_DNA_MASK_RADIUS_PX,
    "min_registration_score": DEFAULT_MIN_REGISTRATION_SCORE,
    "max_channel_disagreement_px": DEFAULT_MAX_CHANNEL_DISAGREEMENT_PX,
    "transform_model": DEFAULT_TRANSFORM_MODEL,
    "max_rotation_deg": DEFAULT_MAX_ROTATION_DEG,
    "max_scale_change": DEFAULT_MAX_SCALE_CHANGE,
    "max_shear": DEFAULT_MAX_SHEAR,
    "max_channel_angle_disagreement_deg": DEFAULT_MAX_CHANNEL_ANGLE_DISAGREEMENT_DEG,
}

_REGISTRATION_OPTIONS = dict(_DEFAULT_REGISTRATION_OPTIONS)


def get_registration_options():
    return dict(_REGISTRATION_OPTIONS)


def get_default_registration_options():
    return dict(_DEFAULT_REGISTRATION_OPTIONS)


def set_registration_options(options):
    unknown = set(options).difference(_REGISTRATION_OPTIONS)
    if unknown:
        raise ValueError(
            "Unknown registration options: {0}".format(", ".join(sorted(unknown)))
        )
    updated = dict(_REGISTRATION_OPTIONS)
    updated.update(options)
    if int(updated["window_size_px"]) < 32:
        raise ValueError("Registration window must be at least 32 pixels")
    if int(updated["window_size_px"]) % 2:
        raise ValueError("Registration window must be an even number")
    if (
        int(updated["max_shift_px"]) < 1
        or int(updated["max_shift_px"]) >= int(updated["window_size_px"]) // 2
    ):
        raise ValueError("Maximum shift must be positive and less than half the window")
    if float(updated["cell_weight"]) <= 0:
        raise ValueError("Cell-channel weight must be positive")
    if float(updated["dna_weight"]) < 0:
        raise ValueError("DNA-channel weight cannot be negative")
    if str(updated["transform_model"]) not in ("translation", "rigid", "affine"):
        raise ValueError("Transform model must be translation, rigid, or affine")
    if float(updated["max_rotation_deg"]) <= 0:
        raise ValueError("Maximum rotation must be positive")
    if (
        float(updated["max_scale_change"]) < 0
        or float(updated["max_scale_change"]) >= 1
    ):
        raise ValueError("Maximum scale change must be between 0 and 1")
    if float(updated["max_shear"]) < 0:
        raise ValueError("Maximum shear must be non-negative")
    if float(updated["max_channel_angle_disagreement_deg"]) <= 0:
        raise ValueError("Maximum channel angle disagreement must be positive")
    _REGISTRATION_OPTIONS.clear()
    _REGISTRATION_OPTIONS.update(updated)
