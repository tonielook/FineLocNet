"""Cell registration and DNA motion relative to the attached cell."""

from typing import Dict, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from skimage.feature import match_template


DEFAULT_WINDOW_SIZE_PX = 256
DEFAULT_MAX_SHIFT_PX = 32
DEFAULT_CELL_WEIGHT = 0.80
DEFAULT_DNA_WEIGHT = 0.20
DEFAULT_DNA_MASK_RADIUS_PX = 18
DEFAULT_MIN_REGISTRATION_SCORE = 0.40
DEFAULT_MAX_CHANNEL_DISAGREEMENT_PX = 3.0
DEFAULT_MAX_CHANNEL_ANGLE_DISAGREEMENT_DEG = 3.0
DEFAULT_TRANSFORM_MODEL = "affine"
DEFAULT_MAX_ROTATION_DEG = 10.0
DEFAULT_MAX_SCALE_CHANGE = 0.12
DEFAULT_MAX_SHEAR = 0.12


def _extract_patch(
    frame: np.ndarray, center_x: float, center_y: float, size: int
) -> np.ndarray:
    half = int(size // 2)
    x0 = int(round(center_x)) - half
    y0 = int(round(center_y)) - half
    x1 = x0 + int(size)
    y1 = y0 + int(size)
    pad_left = max(0, -x0)
    pad_top = max(0, -y0)
    pad_right = max(0, x1 - frame.shape[1])
    pad_bottom = max(0, y1 - frame.shape[0])
    clipped = frame[
        max(0, y0) : min(frame.shape[0], y1),
        max(0, x0) : min(frame.shape[1], x1),
    ]
    if pad_left or pad_top or pad_right or pad_bottom:
        clipped = np.pad(
            clipped,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="reflect",
        )
    return np.asarray(clipped, dtype=np.float32)


def _registration_image(patch: np.ndarray) -> np.ndarray:
    smooth = gaussian_filter(patch, 1.0)
    background = gaussian_filter(patch, 16.0)
    image = smooth - background
    image -= float(image.mean())
    std = float(image.std())
    if std < 1e-6:
        raise ValueError("Cell-reference patch has insufficient contrast")
    return image / std


def _quadratic_offset(left: float, center: float, right: float) -> float:
    denominator = left - 2.0 * center + right
    if abs(denominator) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (left - right) / denominator, -1.0, 1.0))


def _correlation_surface(
    reference: np.ndarray, moving: np.ndarray, max_shift_px: int
) -> np.ndarray:
    reference_image = _registration_image(reference)
    moving_image = _registration_image(moving)
    radius = int(max_shift_px)
    if min(reference_image.shape) <= 2 * radius + 8:
        raise ValueError("Registration patch is too small for the search radius")
    template = reference_image[radius:-radius, radius:-radius]
    return match_template(moving_image, template, pad_input=False)


def _surface_peak(search: np.ndarray, radius: int):
    peak_y, peak_x = np.unravel_index(np.argmax(search), search.shape)
    boundary = peak_y in (0, search.shape[0] - 1) or peak_x in (0, search.shape[1] - 1)
    if boundary:
        return (
            float(peak_x - radius),
            float(peak_y - radius),
            float(search[peak_y, peak_x]),
            True,
        )
    sub_y = _quadratic_offset(
        search[peak_y - 1, peak_x],
        search[peak_y, peak_x],
        search[peak_y + 1, peak_x],
    )
    sub_x = _quadratic_offset(
        search[peak_y, peak_x - 1],
        search[peak_y, peak_x],
        search[peak_y, peak_x + 1],
    )
    return (
        float(peak_x + sub_x - radius),
        float(peak_y + sub_y - radius),
        float(search[peak_y, peak_x]),
        False,
    )


def estimate_frame_translation(
    reference: np.ndarray, moving: np.ndarray, max_shift_px: int = DEFAULT_MAX_SHIFT_PX
) -> Tuple[float, float, float]:
    """Estimate how far ``moving`` translated from ``reference`` in x/y pixels."""
    radius = int(max_shift_px)
    search = _correlation_surface(reference, moving, radius)
    motion_dx, motion_dy, registration_score, boundary = _surface_peak(search, radius)
    if boundary:
        raise ValueError(
            "Cell motion reached the {0}px registration search boundary".format(radius)
        )
    return motion_dx, motion_dy, registration_score


def _mask_dna_spots(
    patch: np.ndarray,
    center_x: float,
    center_y: float,
    spots,
    radius_px: int,
    *,
    background_from_unmasked: bool = False,
) -> np.ndarray:
    if not spots:
        return patch
    output = np.asarray(patch, dtype=np.float32).copy()
    half = output.shape[0] // 2
    patch_x0 = int(round(center_x)) - half
    patch_y0 = int(round(center_y)) - half
    yy, xx = np.ogrid[: output.shape[0], : output.shape[1]]
    mask = np.zeros(output.shape, dtype=bool)
    for spot_x, spot_y in spots:
        local_x = float(spot_x) - patch_x0
        local_y = float(spot_y) - patch_y0
        if (
            -radius_px <= local_x < output.shape[1] + radius_px
            and -radius_px <= local_y < output.shape[0] + radius_px
        ):
            mask |= (xx - local_x) ** 2 + (yy - local_y) ** 2 <= float(radius_px) ** 2
    sigma = max(3.0, float(radius_px) / 2.0)
    if background_from_unmasked:
        weights = gaussian_filter((~mask).astype(np.float64), sigma)
        if np.any(weights[mask] <= 1e-12):
            raise ValueError(
                "DNA masks leave insufficient unmasked reference background"
            )
        background = gaussian_filter(
            np.where(mask, 0.0, output).astype(np.float64), sigma
        )
        output[mask] = background[mask] / weights[mask]
    else:
        background = gaussian_filter(output, sigma)
        output[mask] = background[mask]
    return output


def estimate_dual_channel_translation(
    reference_cell: np.ndarray,
    moving_cell: np.ndarray,
    reference_dna: np.ndarray,
    moving_dna: np.ndarray,
    max_shift_px: int = DEFAULT_MAX_SHIFT_PX,
    cell_weight: float = DEFAULT_CELL_WEIGHT,
    dna_weight: float = DEFAULT_DNA_WEIGHT,
) -> dict:
    """Estimate one translation from a weighted CY5/CFP similarity surface."""
    if cell_weight < 0 or dna_weight < 0 or cell_weight + dna_weight <= 0:
        raise ValueError("Registration channel weights must be non-negative")
    total_weight = float(cell_weight + dna_weight)
    cell_weight = float(cell_weight) / total_weight
    dna_weight = float(dna_weight) / total_weight
    radius = int(max_shift_px)
    cell_surface = _correlation_surface(reference_cell, moving_cell, radius)
    if dna_weight > 0:
        dna_surface = _correlation_surface(reference_dna, moving_dna, radius)
        joint_surface = cell_weight * cell_surface + dna_weight * dna_surface
    else:
        dna_surface = None
        joint_surface = cell_surface

    dx, dy, score, boundary = _surface_peak(joint_surface, radius)
    cell_dx, cell_dy, cell_score, cell_boundary = _surface_peak(cell_surface, radius)
    if dna_surface is None:
        dna_dx = dna_dy = dna_score = np.nan
        dna_boundary = False
        disagreement = np.nan
    else:
        dna_dx, dna_dy, dna_score, dna_boundary = _surface_peak(dna_surface, radius)
        disagreement = float(np.hypot(cell_dx - dna_dx, cell_dy - dna_dy))
    return {
        "dx": dx,
        "dy": dy,
        "registration_score": score,
        "cell_channel_score": cell_score,
        "dna_channel_score": dna_score,
        "cell_channel_dx": cell_dx,
        "cell_channel_dy": cell_dy,
        "dna_channel_dx": dna_dx,
        "dna_channel_dy": dna_dy,
        "channel_disagreement_px": disagreement,
        "search_boundary": bool(
            boundary or cell_boundary or (dna_weight > 0 and dna_boundary)
        ),
    }


def _matrix_metrics(matrix: np.ndarray, center_x: float, center_y: float):
    linear = np.asarray(matrix[:, :2], dtype=np.float64)
    translation = np.asarray(matrix[:, 2], dtype=np.float64)
    center = np.asarray([center_x, center_y], dtype=np.float64)
    transformed_center = linear.dot(center) + translation
    center_displacement = transformed_center - center

    scale_x = float(np.hypot(linear[0, 0], linear[1, 0]))
    if scale_x <= 1e-8:
        return {
            "dx": float(center_displacement[0]),
            "dy": float(center_displacement[1]),
            "rotation_deg": np.nan,
            "scale_x": scale_x,
            "scale_y": np.nan,
            "shear": np.nan,
            "determinant": float(np.linalg.det(linear)),
        }
    first_axis = linear[:, 0] / scale_x
    shear_projection = float(np.dot(first_axis, linear[:, 1]))
    second_axis = linear[:, 1] - shear_projection * first_axis
    scale_y = float(np.linalg.norm(second_axis))
    shear = float(shear_projection / scale_y) if scale_y > 1e-8 else np.nan
    return {
        "dx": float(center_displacement[0]),
        "dy": float(center_displacement[1]),
        "rotation_deg": float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0]))),
        "scale_x": scale_x,
        "scale_y": scale_y,
        "shear": shear,
        "determinant": float(np.linalg.det(linear)),
    }


def _aligned_correlation(
    reference: np.ndarray, moving: np.ndarray, matrix: np.ndarray, margin: int
) -> float:
    height, width = reference.shape
    aligned = cv2.warpAffine(
        moving,
        np.asarray(matrix, dtype=np.float32),
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT,
    )
    if margin > 0:
        reference = reference[margin:-margin, margin:-margin]
        aligned = aligned[margin:-margin, margin:-margin]
    reference_values = reference.astype(np.float64, copy=False).ravel()
    aligned_values = aligned.astype(np.float64, copy=False).ravel()
    reference_values -= reference_values.mean()
    aligned_values -= aligned_values.mean()
    denominator = float(
        np.linalg.norm(reference_values) * np.linalg.norm(aligned_values)
    )
    if denominator <= 1e-12:
        return np.nan
    return float(np.dot(reference_values, aligned_values) / denominator)


def _estimate_ecc_matrix(
    reference: np.ndarray,
    moving: np.ndarray,
    initial_matrix: np.ndarray,
    transform_model: str,
    max_shift_px: int,
):
    motion_type = {
        "rigid": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
    }.get(transform_model)
    if motion_type is None:
        raise ValueError("ECC registration requires rigid or affine transform model")
    mask = np.zeros(reference.shape, dtype=np.uint8)
    margin = int(max_shift_px)
    mask[margin:-margin, margin:-margin] = 255
    matrix = np.asarray(initial_matrix, dtype=np.float32).copy()
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        100,
        1e-5,
    )
    try:
        _, matrix = cv2.findTransformECC(
            np.asarray(reference, dtype=np.float32),
            np.asarray(moving, dtype=np.float32),
            matrix,
            motion_type,
            criteria,
            inputMask=mask,
            gaussFiltSize=5,
        )
    except cv2.error as error:
        raise ValueError(
            "ECC {0} registration did not converge: {1}".format(
                transform_model, str(error).splitlines()[0]
            )
        )
    return np.asarray(matrix, dtype=np.float64)


def estimate_dual_channel_transform(
    reference_cell: np.ndarray,
    moving_cell: np.ndarray,
    reference_dna: np.ndarray,
    moving_dna: np.ndarray,
    transform_model: str = DEFAULT_TRANSFORM_MODEL,
    max_shift_px: int = DEFAULT_MAX_SHIFT_PX,
    cell_weight: float = DEFAULT_CELL_WEIGHT,
    dna_weight: float = DEFAULT_DNA_WEIGHT,
    max_rotation_deg: float = DEFAULT_MAX_ROTATION_DEG,
    max_scale_change: float = DEFAULT_MAX_SCALE_CHANGE,
    max_shear: float = DEFAULT_MAX_SHEAR,
) -> dict:
    transform_model = str(transform_model).lower()
    if transform_model not in ("translation", "rigid", "affine"):
        raise ValueError("Transform model must be translation, rigid, or affine")
    translation = estimate_dual_channel_translation(
        reference_cell,
        moving_cell,
        reference_dna,
        moving_dna,
        max_shift_px=max_shift_px,
        cell_weight=cell_weight,
        dna_weight=dna_weight,
    )
    initial_matrix = np.asarray(
        [
            [1.0, 0.0, translation["dx"]],
            [0.0, 1.0, translation["dy"]],
        ],
        dtype=np.float64,
    )
    center_x = (reference_cell.shape[1] - 1) / 2.0
    center_y = (reference_cell.shape[0] - 1) / 2.0

    if transform_model == "translation":
        metrics = _matrix_metrics(initial_matrix, center_x, center_y)
        result = dict(translation)
        result.update(metrics)
        result.update(
            {
                "matrix": initial_matrix,
                "cell_matrix": np.asarray(
                    [
                        [1.0, 0.0, translation["cell_channel_dx"]],
                        [0.0, 1.0, translation["cell_channel_dy"]],
                    ],
                    dtype=np.float64,
                ),
                "dna_matrix": np.asarray(
                    [
                        [1.0, 0.0, translation["dna_channel_dx"]],
                        [0.0, 1.0, translation["dna_channel_dy"]],
                    ],
                    dtype=np.float64,
                ),
                "channel_angle_disagreement_deg": 0.0,
                "joint_cell_disagreement_px": float(
                    np.hypot(
                        translation["dx"] - translation["cell_channel_dx"],
                        translation["dy"] - translation["cell_channel_dy"],
                    )
                ),
                "joint_cell_angle_disagreement_deg": 0.0,
                "model_bounds_valid": True,
                "transformed_template_in_bounds": True,
                "optimization_converged": True,
                "registration_error": "",
            }
        )
        return result

    cell_weight = float(cell_weight)
    dna_weight = float(dna_weight)
    total_weight = cell_weight + dna_weight
    if cell_weight <= 0 or dna_weight < 0 or total_weight <= 0:
        raise ValueError("Registration channel weights are invalid")
    cell_weight /= total_weight
    dna_weight /= total_weight

    reference_cell_image = _registration_image(reference_cell)
    moving_cell_image = _registration_image(moving_cell)
    if dna_weight > 0:
        reference_dna_image = _registration_image(reference_dna)
        moving_dna_image = _registration_image(moving_dna)
        reference_joint = (
            cell_weight * reference_cell_image + dna_weight * reference_dna_image
        )
        moving_joint = cell_weight * moving_cell_image + dna_weight * moving_dna_image
    else:
        reference_dna_image = moving_dna_image = None
        reference_joint = reference_cell_image
        moving_joint = moving_cell_image

    joint_matrix = _estimate_ecc_matrix(
        reference_joint,
        moving_joint,
        initial_matrix,
        transform_model,
        max_shift_px,
    )
    cell_matrix = _estimate_ecc_matrix(
        reference_cell_image,
        moving_cell_image,
        joint_matrix,
        transform_model,
        max_shift_px,
    )
    dna_matrix = (
        _estimate_ecc_matrix(
            reference_dna_image,
            moving_dna_image,
            joint_matrix,
            transform_model,
            max_shift_px,
        )
        if dna_weight > 0
        else None
    )
    margin = int(max_shift_px)
    joint_score = _aligned_correlation(
        reference_joint, moving_joint, joint_matrix, margin
    )
    cell_score = _aligned_correlation(
        reference_cell_image, moving_cell_image, joint_matrix, margin
    )
    dna_score = (
        _aligned_correlation(
            reference_dna_image, moving_dna_image, joint_matrix, margin
        )
        if dna_weight > 0
        else np.nan
    )
    metrics = _matrix_metrics(joint_matrix, center_x, center_y)
    cell_metrics = _matrix_metrics(cell_matrix, center_x, center_y)
    dna_metrics = (
        _matrix_metrics(dna_matrix, center_x, center_y)
        if dna_matrix is not None
        else None
    )
    disagreement = (
        float(
            np.hypot(
                cell_metrics["dx"] - dna_metrics["dx"],
                cell_metrics["dy"] - dna_metrics["dy"],
            )
        )
        if dna_metrics is not None
        else np.nan
    )
    angle_disagreement = (
        abs(float(cell_metrics["rotation_deg"] - dna_metrics["rotation_deg"]))
        if dna_metrics is not None
        else np.nan
    )
    joint_cell_disagreement = float(
        np.hypot(
            metrics["dx"] - cell_metrics["dx"],
            metrics["dy"] - cell_metrics["dy"],
        )
    )
    joint_cell_angle_disagreement = abs(
        float(metrics["rotation_deg"] - cell_metrics["rotation_deg"])
    )
    search_boundary = bool(
        abs(metrics["dx"]) >= float(max_shift_px) - 0.25
        or abs(metrics["dy"]) >= float(max_shift_px) - 0.25
    )
    height, width = reference_cell.shape
    template_corners = np.asarray(
        [
            [margin, margin],
            [width - margin - 1, margin],
            [width - margin - 1, height - margin - 1],
            [margin, height - margin - 1],
        ],
        dtype=np.float64,
    )
    transformed_corners = (
        template_corners.dot(joint_matrix[:, :2].T) + joint_matrix[:, 2]
    )
    transformed_template_in_bounds = bool(
        np.all(transformed_corners[:, 0] >= 0)
        and np.all(transformed_corners[:, 0] < width)
        and np.all(transformed_corners[:, 1] >= 0)
        and np.all(transformed_corners[:, 1] < height)
    )
    model_bounds_valid = bool(
        np.isfinite(metrics["rotation_deg"])
        and np.isfinite(metrics["scale_x"])
        and np.isfinite(metrics["scale_y"])
        and np.isfinite(metrics["shear"])
        and metrics["determinant"] > 0
        and abs(metrics["rotation_deg"]) <= float(max_rotation_deg)
        and abs(metrics["scale_x"] - 1.0) <= float(max_scale_change)
        and abs(metrics["scale_y"] - 1.0) <= float(max_scale_change)
        and abs(metrics["shear"]) <= float(max_shear)
        and transformed_template_in_bounds
    )
    return {
        "dx": metrics["dx"],
        "dy": metrics["dy"],
        "registration_score": joint_score,
        "cell_channel_score": cell_score,
        "dna_channel_score": dna_score,
        "cell_channel_dx": cell_metrics["dx"],
        "cell_channel_dy": cell_metrics["dy"],
        "dna_channel_dx": (dna_metrics["dx"] if dna_metrics is not None else np.nan),
        "dna_channel_dy": (dna_metrics["dy"] if dna_metrics is not None else np.nan),
        "channel_disagreement_px": disagreement,
        "channel_angle_disagreement_deg": angle_disagreement,
        "joint_cell_disagreement_px": joint_cell_disagreement,
        "joint_cell_angle_disagreement_deg": joint_cell_angle_disagreement,
        "search_boundary": search_boundary,
        "matrix": joint_matrix,
        "cell_matrix": cell_matrix,
        "dna_matrix": dna_matrix,
        "rotation_deg": metrics["rotation_deg"],
        "scale_x": metrics["scale_x"],
        "scale_y": metrics["scale_y"],
        "shear": metrics["shear"],
        "determinant": metrics["determinant"],
        "model_bounds_valid": model_bounds_valid,
        "transformed_template_in_bounds": transformed_template_in_bounds,
        "optimization_converged": True,
        "registration_error": "",
    }


def _spots_by_frame(tracks: pd.DataFrame, pixel_size_nm: float):
    spots = {}
    for _, row in tracks.iterrows():
        frame0 = int(row["frame"]) - 1
        spots.setdefault(frame0, []).append(
            (
                float(row["x"]) / float(pixel_size_nm),
                float(row["y"]) / float(pixel_size_nm),
            )
        )
    return spots


def track_attached_cells_dual(
    cell_stack: np.ndarray,
    dna_stack: np.ndarray,
    tracks: pd.DataFrame,
    pixel_size_nm: float,
    window_size_px: int = DEFAULT_WINDOW_SIZE_PX,
    max_shift_px: int = DEFAULT_MAX_SHIFT_PX,
    cell_weight: float = DEFAULT_CELL_WEIGHT,
    dna_weight: float = DEFAULT_DNA_WEIGHT,
    dna_mask_radius_px: int = DEFAULT_DNA_MASK_RADIUS_PX,
    min_registration_score: float = DEFAULT_MIN_REGISTRATION_SCORE,
    max_channel_disagreement_px: float = DEFAULT_MAX_CHANNEL_DISAGREEMENT_PX,
    transform_model: str = DEFAULT_TRANSFORM_MODEL,
    max_rotation_deg: float = DEFAULT_MAX_ROTATION_DEG,
    max_scale_change: float = DEFAULT_MAX_SCALE_CHANGE,
    max_shear: float = DEFAULT_MAX_SHEAR,
    max_channel_angle_disagreement_deg: float = DEFAULT_MAX_CHANNEL_ANGLE_DISAGREEMENT_DEG,
    *,
    mask_cell_spots: bool = False,
) -> pd.DataFrame:
    """Track local cell translation against each track's first valid frame."""
    required = {"frame", "id", "x", "y"}
    missing = required.difference(tracks.columns)
    if missing:
        raise ValueError(
            "Tracks are missing required columns: {0}".format(
                ", ".join(sorted(missing))
            )
        )
    if cell_stack.shape != dna_stack.shape:
        raise ValueError("CFP and CY5 stacks must have matching T/Y/X shapes")
    if window_size_px < 32 or window_size_px % 2:
        raise ValueError("Cell registration window must be an even value >= 32")
    if max_shift_px < 1 or max_shift_px >= window_size_px // 2:
        raise ValueError("Cell registration max shift is outside the window")
    if cell_weight <= 0 or dna_weight < 0:
        raise ValueError(
            "Cell weight must be positive and DNA weight must be non-negative"
        )
    if min_registration_score < -1 or min_registration_score > 1:
        raise ValueError("Minimum registration score must be between -1 and 1")
    if max_channel_disagreement_px <= 0:
        raise ValueError("Maximum channel disagreement must be positive")
    transform_model = str(transform_model).lower()
    if transform_model not in ("translation", "rigid", "affine"):
        raise ValueError("Transform model must be translation, rigid, or affine")
    if max_rotation_deg <= 0:
        raise ValueError("Maximum rotation must be positive")
    if max_scale_change < 0 or max_scale_change >= 1:
        raise ValueError("Maximum scale change must be between 0 and 1")
    if max_shear < 0:
        raise ValueError("Maximum shear must be non-negative")
    if max_channel_angle_disagreement_deg <= 0:
        raise ValueError("Maximum channel angle disagreement must be positive")
    if mask_cell_spots and dna_mask_radius_px <= 0:
        raise ValueError(
            "Shared-channel registration requires a positive DNA masking radius"
        )

    all_spots = _spots_by_frame(tracks, pixel_size_nm)
    rows = []
    for track_id, trajectory in tracks.groupby("id"):
        trajectory = trajectory.sort_values("frame")
        first = trajectory.iloc[0]
        first_frame0 = int(first["frame"]) - 1
        last_frame0 = int(trajectory["frame"].max()) - 1
        if first_frame0 < 0 or last_frame0 >= cell_stack.shape[0]:
            raise ValueError(
                "Track {0} references frames outside the TIFF stack".format(
                    int(track_id)
                )
            )
        center_x = float(first["x"]) / float(pixel_size_nm)
        center_y = float(first["y"]) / float(pixel_size_nm)
        reference_cell = _extract_patch(
            cell_stack[first_frame0], center_x, center_y, window_size_px
        )
        if mask_cell_spots:
            reference_cell = _mask_dna_spots(
                reference_cell,
                center_x,
                center_y,
                all_spots.get(first_frame0, []),
                dna_mask_radius_px,
                background_from_unmasked=True,
            )
        reference_dna = _mask_dna_spots(
            _extract_patch(dna_stack[first_frame0], center_x, center_y, window_size_px),
            center_x,
            center_y,
            all_spots.get(first_frame0, []),
            dna_mask_radius_px,
        )
        registration_details = {
            "reference_center_x_px": center_x,
            "reference_center_y_px": center_y,
            "reference_patch_x0_px": (int(round(center_x)) - int(window_size_px // 2)),
            "reference_patch_y0_px": (int(round(center_y)) - int(window_size_px // 2)),
            "pixel_size_nm": float(pixel_size_nm),
            "registration_window_size_px": int(window_size_px),
            "registration_max_shift_px": int(max_shift_px),
            "cell_channel_weight": float(cell_weight),
            "dna_channel_weight": float(dna_weight),
            "dna_mask_radius_px": int(dna_mask_radius_px),
            "reference_shared_channel": bool(mask_cell_spots),
            "min_registration_score": float(min_registration_score),
            "max_channel_disagreement_px": float(max_channel_disagreement_px),
            "transform_model": transform_model,
            "max_rotation_deg": float(max_rotation_deg),
            "max_scale_change": float(max_scale_change),
            "max_shear": float(max_shear),
            "max_channel_angle_disagreement_deg": float(
                max_channel_angle_disagreement_deg
            ),
        }
        previous_dx = 0.0
        previous_dy = 0.0
        last_matrix = np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        rows.append(
            {
                "frame": first_frame0 + 1,
                "id": int(track_id),
                "reference_frame": first_frame0 + 1,
                "cell_dx_px": 0.0,
                "cell_dy_px": 0.0,
                "cell_dx_nm": 0.0,
                "cell_dy_nm": 0.0,
                "step_dx_px": 0.0,
                "step_dy_px": 0.0,
                "registration_score": 1.0,
                "cell_channel_score": 1.0,
                "dna_channel_score": 1.0,
                "channel_disagreement_px": 0.0,
                "channel_angle_disagreement_deg": 0.0,
                "joint_cell_disagreement_px": 0.0,
                "joint_cell_angle_disagreement_deg": 0.0,
                "search_boundary": False,
                "affine_m00": 1.0,
                "affine_m01": 0.0,
                "affine_m02": 0.0,
                "affine_m10": 0.0,
                "affine_m11": 1.0,
                "affine_m12": 0.0,
                "rotation_deg": 0.0,
                "scale_x": 1.0,
                "scale_y": 1.0,
                "shear": 0.0,
                "transform_determinant": 1.0,
                "model_bounds_valid": True,
                "transformed_template_in_bounds": True,
                "optimization_converged": True,
                "registration_error": "",
                "registration_valid": True,
                **registration_details,
            }
        )

        for frame0 in range(first_frame0 + 1, last_frame0 + 1):
            moving_cell = _extract_patch(
                cell_stack[frame0], center_x, center_y, window_size_px
            )
            if mask_cell_spots:
                moving_cell = _mask_dna_spots(
                    moving_cell,
                    center_x,
                    center_y,
                    all_spots.get(frame0, []),
                    dna_mask_radius_px,
                    background_from_unmasked=True,
                )
            moving_dna = _mask_dna_spots(
                _extract_patch(dna_stack[frame0], center_x, center_y, window_size_px),
                center_x,
                center_y,
                all_spots.get(frame0, []),
                dna_mask_radius_px,
            )
            try:
                estimate = estimate_dual_channel_transform(
                    reference_cell,
                    moving_cell,
                    reference_dna,
                    moving_dna,
                    transform_model=transform_model,
                    max_shift_px=max_shift_px,
                    cell_weight=cell_weight,
                    dna_weight=dna_weight,
                    max_rotation_deg=max_rotation_deg,
                    max_scale_change=max_scale_change,
                    max_shear=max_shear,
                )
                last_matrix = np.asarray(estimate["matrix"], dtype=np.float64)
            except ValueError as error:
                if transform_model == "translation":
                    raise
                metrics = _matrix_metrics(
                    last_matrix,
                    (window_size_px - 1) / 2.0,
                    (window_size_px - 1) / 2.0,
                )
                estimate = {
                    "dx": metrics["dx"],
                    "dy": metrics["dy"],
                    "registration_score": np.nan,
                    "cell_channel_score": np.nan,
                    "dna_channel_score": np.nan,
                    "channel_disagreement_px": np.nan,
                    "channel_angle_disagreement_deg": np.nan,
                    "joint_cell_disagreement_px": np.nan,
                    "joint_cell_angle_disagreement_deg": np.nan,
                    "search_boundary": False,
                    "matrix": last_matrix,
                    "rotation_deg": metrics["rotation_deg"],
                    "scale_x": metrics["scale_x"],
                    "scale_y": metrics["scale_y"],
                    "shear": metrics["shear"],
                    "determinant": metrics["determinant"],
                    "model_bounds_valid": False,
                    "transformed_template_in_bounds": False,
                    "optimization_converged": False,
                    "registration_error": str(error),
                }
            dx = float(estimate["dx"])
            dy = float(estimate["dy"])
            valid = bool(
                not estimate["search_boundary"]
                and estimate["registration_score"] >= min_registration_score
                and estimate["cell_channel_score"] >= min_registration_score
                and (
                    dna_weight <= 0
                    or (
                        estimate["channel_disagreement_px"]
                        if transform_model == "translation"
                        else estimate["joint_cell_disagreement_px"]
                    )
                    <= max_channel_disagreement_px
                )
                and (
                    dna_weight <= 0
                    or transform_model == "translation"
                    or estimate["joint_cell_angle_disagreement_deg"]
                    <= max_channel_angle_disagreement_deg
                )
                and estimate["model_bounds_valid"]
                and estimate["optimization_converged"]
            )
            matrix = np.asarray(estimate["matrix"], dtype=np.float64)
            rows.append(
                {
                    "frame": frame0 + 1,
                    "id": int(track_id),
                    "reference_frame": first_frame0 + 1,
                    "cell_dx_px": dx,
                    "cell_dy_px": dy,
                    "cell_dx_nm": dx * float(pixel_size_nm),
                    "cell_dy_nm": dy * float(pixel_size_nm),
                    "step_dx_px": dx - previous_dx,
                    "step_dy_px": dy - previous_dy,
                    "registration_score": estimate["registration_score"],
                    "cell_channel_score": estimate["cell_channel_score"],
                    "dna_channel_score": estimate["dna_channel_score"],
                    "channel_disagreement_px": (estimate["channel_disagreement_px"]),
                    "channel_angle_disagreement_deg": (
                        estimate["channel_angle_disagreement_deg"]
                    ),
                    "joint_cell_disagreement_px": (
                        estimate["joint_cell_disagreement_px"]
                    ),
                    "joint_cell_angle_disagreement_deg": (
                        estimate["joint_cell_angle_disagreement_deg"]
                    ),
                    "search_boundary": estimate["search_boundary"],
                    "affine_m00": float(matrix[0, 0]),
                    "affine_m01": float(matrix[0, 1]),
                    "affine_m02": float(matrix[0, 2]),
                    "affine_m10": float(matrix[1, 0]),
                    "affine_m11": float(matrix[1, 1]),
                    "affine_m12": float(matrix[1, 2]),
                    "rotation_deg": estimate["rotation_deg"],
                    "scale_x": estimate["scale_x"],
                    "scale_y": estimate["scale_y"],
                    "shear": estimate["shear"],
                    "transform_determinant": estimate["determinant"],
                    "model_bounds_valid": estimate["model_bounds_valid"],
                    "transformed_template_in_bounds": estimate[
                        "transformed_template_in_bounds"
                    ],
                    "optimization_converged": estimate["optimization_converged"],
                    "registration_error": estimate["registration_error"],
                    "registration_valid": valid,
                    **registration_details,
                }
            )
            previous_dx = dx
            previous_dy = dy
    return pd.DataFrame(rows).sort_values(["id", "frame"]).reset_index(drop=True)


def track_attached_cells(
    cell_stack: np.ndarray,
    tracks: pd.DataFrame,
    pixel_size_nm: float,
    window_size_px: int = DEFAULT_WINDOW_SIZE_PX,
    max_shift_px: int = DEFAULT_MAX_SHIFT_PX,
) -> pd.DataFrame:
    required = {"frame", "id", "x", "y"}
    missing = required.difference(tracks.columns)
    if missing:
        raise ValueError(
            "Tracks are missing required columns: {0}".format(
                ", ".join(sorted(missing))
            )
        )
    if window_size_px < 32 or window_size_px % 2:
        raise ValueError("Cell registration window must be an even value >= 32")
    if max_shift_px < 1 or max_shift_px >= window_size_px // 2:
        raise ValueError("Cell registration max shift is outside the window")

    rows = []
    for track_id, trajectory in tracks.groupby("id"):
        trajectory = trajectory.sort_values("frame")
        first = trajectory.iloc[0]
        first_frame0 = int(first["frame"]) - 1
        last_frame0 = int(trajectory["frame"].max()) - 1
        if first_frame0 < 0 or last_frame0 >= cell_stack.shape[0]:
            raise ValueError(
                "Track {0} references frames outside the TIFF stack".format(
                    int(track_id)
                )
            )

        center_x = float(first["x"]) / float(pixel_size_nm)
        center_y = float(first["y"]) / float(pixel_size_nm)
        cumulative_x = 0.0
        cumulative_y = 0.0
        rows.append(
            {
                "frame": first_frame0 + 1,
                "id": int(track_id),
                "cell_dx_px": 0.0,
                "cell_dy_px": 0.0,
                "cell_dx_nm": 0.0,
                "cell_dy_nm": 0.0,
                "step_dx_px": 0.0,
                "step_dy_px": 0.0,
                "registration_score": np.nan,
            }
        )

        for frame0 in range(first_frame0 + 1, last_frame0 + 1):
            reference = _extract_patch(
                cell_stack[frame0 - 1], center_x, center_y, window_size_px
            )
            moving = _extract_patch(
                cell_stack[frame0], center_x, center_y, window_size_px
            )
            step_x, step_y, registration_score = estimate_frame_translation(
                reference, moving, max_shift_px=max_shift_px
            )
            cumulative_x += step_x
            cumulative_y += step_y
            center_x += step_x
            center_y += step_y
            rows.append(
                {
                    "frame": frame0 + 1,
                    "id": int(track_id),
                    "cell_dx_px": cumulative_x,
                    "cell_dy_px": cumulative_y,
                    "cell_dx_nm": cumulative_x * float(pixel_size_nm),
                    "cell_dy_nm": cumulative_y * float(pixel_size_nm),
                    "step_dx_px": step_x,
                    "step_dy_px": step_y,
                    "registration_score": registration_score,
                }
            )
    return pd.DataFrame(rows).sort_values(["id", "frame"]).reset_index(drop=True)


def calculate_relative_tracks(
    tracks: pd.DataFrame, cell_motion: pd.DataFrame, allow_partial: bool = False
) -> pd.DataFrame:
    merged = tracks.merge(
        cell_motion,
        on=["frame", "id"],
        how="left",
        validate="many_to_one",
        indicator="_registration_source",
    )
    missing = merged.pop("_registration_source").eq("left_only")
    if missing.any() and not allow_partial:
        raise ValueError("Cell registration does not cover every object track frame")
    if merged.loc[~missing, ["cell_dx_nm", "cell_dy_nm"]].isna().any().any():
        raise ValueError("Saved cell registration contains missing displacements")
    if allow_partial:
        merged["registration_missing"] = missing
        valid = (
            merged["registration_valid"].notna() & merged["registration_valid"].eq(True)
            if "registration_valid" in merged
            else ~missing
        )
        merged["registration_valid"] = valid & ~missing

    merged = merged.rename(
        columns={
            "x": "x_abs_nm",
            "y": "y_abs_nm",
            "z": "z_abs_nm",
        }
    )
    matrix_columns = {
        "affine_m00",
        "affine_m01",
        "affine_m02",
        "affine_m10",
        "affine_m11",
        "affine_m12",
        "reference_patch_x0_px",
        "reference_patch_y0_px",
        "pixel_size_nm",
    }
    if matrix_columns.issubset(merged.columns):
        relative_x = []
        relative_y = []
        for _, row in merged.iterrows():
            if allow_partial and row["registration_missing"]:
                relative_x.append(np.nan)
                relative_y.append(np.nan)
                continue
            pixel_size_nm = float(row["pixel_size_nm"])
            patch_origin = np.asarray(
                [
                    float(row["reference_patch_x0_px"]),
                    float(row["reference_patch_y0_px"]),
                ]
            )
            matrix = np.asarray(
                [
                    [
                        float(row["affine_m00"]),
                        float(row["affine_m01"]),
                        float(row["affine_m02"]),
                    ],
                    [
                        float(row["affine_m10"]),
                        float(row["affine_m11"]),
                        float(row["affine_m12"]),
                    ],
                ]
            )
            absolute_local = (
                np.asarray(
                    [
                        float(row["x_abs_nm"]) / pixel_size_nm,
                        float(row["y_abs_nm"]) / pixel_size_nm,
                    ]
                )
                - patch_origin
            )
            reference_local = np.linalg.solve(
                matrix[:, :2],
                absolute_local - matrix[:, 2],
            )
            reference_global = reference_local + patch_origin
            relative_x.append(reference_global[0] * pixel_size_nm)
            relative_y.append(reference_global[1] * pixel_size_nm)
        merged["x_rel_nm"] = relative_x
        merged["y_rel_nm"] = relative_y
    else:
        merged["x_rel_nm"] = merged["x_abs_nm"] - merged["cell_dx_nm"]
        merged["y_rel_nm"] = merged["y_abs_nm"] - merged["cell_dy_nm"]
    merged["z_rel_nm"] = merged["z_abs_nm"]
    merged["x"] = merged["x_rel_nm"]
    merged["y"] = merged["y_rel_nm"]
    merged["z"] = merged["z_rel_nm"]
    merged["z_cell_correction_nm"] = 0.0
    return merged.sort_values(["id", "frame"]).reset_index(drop=True)


def relative_msd_per_track(
    tracks: pd.DataFrame, frame_interval_s: float
) -> Dict[int, pd.DataFrame]:
    """Calculate MSD using real frame-number lags, including tracks with gaps."""
    result = {}
    for track_id, trajectory in tracks.groupby("id"):
        trajectory = trajectory.sort_values("frame")
        if "registration_valid" in trajectory.columns:
            trajectory = trajectory[
                trajectory["registration_valid"].fillna(False).astype(bool)
            ]
        frames = trajectory["frame"].to_numpy(dtype=int)
        positions = trajectory[["x", "y", "z"]].to_numpy(dtype=float)
        if len(frames) < 2:
            continue
        squared_displacements = {}
        for start in range(len(frames) - 1):
            frame_lags = frames[start + 1 :] - frames[start]
            displacements = positions[start + 1 :] - positions[start]
            squared = np.sum(displacements * displacements, axis=1)
            for lag, value in zip(frame_lags, squared):
                if lag <= 0:
                    raise ValueError(
                        "Track {0} has duplicate or reversed frames".format(
                            int(track_id)
                        )
                    )
                squared_displacements.setdefault(int(lag), []).append(float(value))
        frame_lags = sorted(squared_displacements)
        times = [lag * float(frame_interval_s) for lag in frame_lags]
        result[int(track_id)] = pd.DataFrame(
            {
                "tau": times,
                "MSD": [
                    float(np.mean(squared_displacements[lag])) for lag in frame_lags
                ],
                "time": times,
                "lag_frames": frame_lags,
                "n_pairs": [len(squared_displacements[lag]) for lag in frame_lags],
            }
        )
    return result


def average_relative_msd(msd_dict: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    by_time = {}
    pair_counts = {}
    for msd in msd_dict.values():
        for _, row in msd.iterrows():
            by_time.setdefault(float(row["time"]), []).append(float(row["MSD"]))
            pair_counts.setdefault(float(row["time"]), 0)
            pair_counts[float(row["time"])] += int(row.get("n_pairs", 0))
    times = sorted(by_time)
    return pd.DataFrame(
        {
            "time": times,
            "MSD": [float(np.mean(by_time[time])) for time in times],
            "n_tracks": [len(by_time[time]) for time in times],
            "n_pairs": [pair_counts[time] for time in times],
        }
    )


def save_relative_from_existing_cell_motion(
    video_result, tracks: pd.DataFrame, frame_interval_s: float
):
    """Update relative tracks/MSD without rerunning image registration."""
    cell_motion = video_result.load_cell_motion()
    if cell_motion is None or cell_motion.empty:
        raise FileNotFoundError(
            "Saved cell registration is unavailable; run Re-register first"
        )
    relative_tracks = calculate_relative_tracks(tracks, cell_motion, allow_partial=True)
    msd_dict = relative_msd_per_track(relative_tracks, frame_interval_s)
    average = average_relative_msd(msd_dict)

    relative_tracks.to_csv(video_result.relative_tracks_path, index=False)
    video_result.relative_msd_dir.mkdir(parents=True, exist_ok=True)
    for old_file in video_result.relative_msd_dir.glob("*.csv"):
        old_file.unlink()
    for track_id, msd in msd_dict.items():
        msd.to_csv(
            video_result.relative_msd_dir
            / "relative_msd_track_{0}.csv".format(track_id),
            index=False,
        )
    average.to_csv(video_result.relative_avg_msd_path, index=False)
    metadata = video_result.load_meta()
    relative_motion = metadata.setdefault("relative_motion", {})
    missing_count = int(relative_tracks["registration_missing"].sum())
    relative_motion["n_unregistered_track_frames"] = missing_count
    relative_motion["status"] = "partial" if missing_count else "complete"
    video_result.save_meta(metadata)
    return relative_tracks, msd_dict, average


def save_relative_analysis(
    video_result,
    tracks: pd.DataFrame,
    frame_interval_s: float,
    pixel_size_nm: float,
    window_size_px: int = DEFAULT_WINDOW_SIZE_PX,
    max_shift_px: int = DEFAULT_MAX_SHIFT_PX,
    cell_weight: float = DEFAULT_CELL_WEIGHT,
    dna_weight: float = DEFAULT_DNA_WEIGHT,
    dna_mask_radius_px: int = DEFAULT_DNA_MASK_RADIUS_PX,
    min_registration_score: float = DEFAULT_MIN_REGISTRATION_SCORE,
    max_channel_disagreement_px: float = DEFAULT_MAX_CHANNEL_DISAGREEMENT_PX,
    transform_model: str = DEFAULT_TRANSFORM_MODEL,
    max_rotation_deg: float = DEFAULT_MAX_ROTATION_DEG,
    max_scale_change: float = DEFAULT_MAX_SCALE_CHANGE,
    max_shear: float = DEFAULT_MAX_SHEAR,
    max_channel_angle_disagreement_deg: float = DEFAULT_MAX_CHANNEL_ANGLE_DISAGREEMENT_DEG,
) -> Tuple[pd.DataFrame, Dict[int, pd.DataFrame], pd.DataFrame]:
    modality = video_result.modality
    if not modality.has_cell_reference:
        raise ValueError("Relative movement requires a selected cell-reference channel")
    dna_stack = video_result.read_stack()
    shared_reference = modality.cell_channel == modality.dna_channel
    cell_stack = dna_stack if shared_reference else video_result.read_cell_stack()
    if shared_reference:
        cell_weight, dna_weight = 1.0, 0.0
    cell_motion = track_attached_cells_dual(
        cell_stack,
        dna_stack,
        tracks,
        pixel_size_nm=pixel_size_nm,
        window_size_px=window_size_px,
        max_shift_px=max_shift_px,
        cell_weight=cell_weight,
        dna_weight=dna_weight,
        dna_mask_radius_px=dna_mask_radius_px,
        min_registration_score=min_registration_score,
        max_channel_disagreement_px=max_channel_disagreement_px,
        transform_model=transform_model,
        max_rotation_deg=max_rotation_deg,
        max_scale_change=max_scale_change,
        max_shear=max_shear,
        max_channel_angle_disagreement_deg=(max_channel_angle_disagreement_deg),
        mask_cell_spots=shared_reference,
    )
    if shared_reference:
        cell_motion["dna_channel_score"] = np.nan
        for column in (
            "channel_disagreement_px",
            "channel_angle_disagreement_deg",
            "joint_cell_disagreement_px",
            "joint_cell_angle_disagreement_deg",
        ):
            cell_motion[column] = np.nan
    relative_tracks = calculate_relative_tracks(tracks, cell_motion)
    msd_dict = relative_msd_per_track(relative_tracks, frame_interval_s)
    average = average_relative_msd(msd_dict)

    video_result.root.mkdir(parents=True, exist_ok=True)
    cell_motion.to_csv(video_result.cell_motion_path, index=False)
    relative_tracks.to_csv(video_result.relative_tracks_path, index=False)
    video_result.relative_msd_dir.mkdir(parents=True, exist_ok=True)
    for old_file in video_result.relative_msd_dir.glob("*.csv"):
        old_file.unlink()
    for track_id, msd in msd_dict.items():
        msd.to_csv(
            video_result.relative_msd_dir
            / "relative_msd_track_{0}.csv".format(track_id),
            index=False,
        )
    average.to_csv(video_result.relative_avg_msd_path, index=False)

    meta = video_result.load_meta()
    invalid_count = int((~cell_motion["registration_valid"].astype(bool)).sum())
    meta["relative_motion"] = {
        "status": "complete",
        "method": "fixed_reference_{0}_{1}".format(
            "single_channel_masked"
            if shared_reference
            else "dual_channel"
            if dna_weight > 0
            else "cell_channel",
            str(transform_model),
        ),
        "reference_strategy": "first_valid_track_frame",
        "transform_model": str(transform_model),
        "cell_channel_index": int(modality.cell_channel),
        "cell_channel_name": modality.cell_channel_name,
        "dna_channel_index": int(modality.dna_channel),
        "dna_channel_name": modality.dna_channel_name,
        "cell_channel_weight": float(cell_weight),
        "dna_channel_weight": float(dna_weight),
        "dna_mask_radius_px": int(dna_mask_radius_px),
        "reference_shared_channel": bool(shared_reference),
        "window_size_px": int(window_size_px),
        "max_shift_from_reference_px": int(max_shift_px),
        "minimum_registration_score": float(min_registration_score),
        "maximum_channel_disagreement_px": float(max_channel_disagreement_px),
        "maximum_channel_angle_disagreement_deg": float(
            max_channel_angle_disagreement_deg
        ),
        "maximum_rotation_deg": float(max_rotation_deg),
        "maximum_scale_change": float(max_scale_change),
        "maximum_shear": float(max_shear),
        "invalid_registration_frames": invalid_count,
        "msd_excludes_invalid_registration_frames": True,
        "lateral_cell_motion_subtracted": True,
        "axial_cell_motion_subtracted": False,
        "z_note": (
            "z_rel_nm equals absolute z because the cell-reference channel "
            "contains no axial position measurement"
        ),
    }
    video_result.save_meta(meta)
    return relative_tracks, msd_dict, average
